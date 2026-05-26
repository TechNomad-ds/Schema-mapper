"""
CanonExportBench Demo - FastAPI Web Interface
Pipeline: Upload -> CSS -> Plan -> Execute -> Verify -> Report
"""
import csv
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.css_serializer import CSSSerializer
from src.executor import PlanExecutor
from src.verifier import ExportVerifier

app = FastAPI(title="CanonExportBench Demo", version="0.1.0")
SCHEMA_DIR = PROJECT_ROOT / "configs" / "schemas"
css_serializer = CSSSerializer()
executor = PlanExecutor()
verifier = ExportVerifier()


def load_schemas() -> Dict[str, Dict]:
    schemas = {}
    for f in SCHEMA_DIR.glob("*.json"):
        with open(f, "r", encoding="utf-8") as fh:
            schema = json.load(fh)
            schemas[schema["schema_id"]] = schema
    return schemas


SCHEMAS = load_schemas()


@app.get("/", response_class=HTMLResponse)
async def index():
    template_path = Path(__file__).parent / "templates" / "index.html"
    return template_path.read_text(encoding="utf-8")


@app.get("/api/schemas")
async def list_schemas():
    result = []
    for sid, schema in SCHEMAS.items():
        result.append({
            "schema_id": sid,
            "domain": schema.get("domain", ""),
            "description": schema.get("description", ""),
            "field_count": len(schema.get("fields", [])),
        })
    return {"schemas": result}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    filename = file.filename or "upload.csv"
    ext = Path(filename).suffix.lower()
    if ext not in (".csv", ".json", ".jsonl"):
        raise HTTPException(400, "Unsupported file type. Use CSV, JSON, or JSONL.")
    content = await file.read()
    text = content.decode("utf-8", errors="replace")
    if ext == ".csv":
        data, fmt = _parse_csv_text(text), "csv"
    elif ext == ".json":
        data, fmt = json.loads(text), "json"
    else:
        data, fmt = _parse_jsonl_text(text), "jsonl"
    css_text = css_serializer.serialize_from_data(data=data, fmt=fmt, file_name=filename)
    record_count = len(data) if isinstance(data, list) else 1
    return {
        "css": css_text,
        "filename": filename,
        "format": fmt,
        "record_count": record_count,
        "source_data": data[:20] if isinstance(data, list) else data,
    }


@app.post("/api/plan")
async def generate_plan(
    css: str = Form(...),
    schema_id: str = Form(...),
    source_data: str = Form("[]"),
):
    if schema_id not in SCHEMAS:
        raise HTTPException(404, "Schema not found: " + schema_id)
    target_schema = SCHEMAS[schema_id]
    try:
        src_data = json.loads(source_data)
    except json.JSONDecodeError:
        src_data = []
    plan = _generate_rule_plan(css, target_schema, src_data)
    return {"plan": plan, "schema_id": schema_id}


@app.post("/api/execute")
async def execute_plan(
    plan: str = Form(...),
    schema_id: str = Form(...),
    source_data: str = Form("[]"),
):
    if schema_id not in SCHEMAS:
        raise HTTPException(404, "Schema not found: " + schema_id)
    target_schema = SCHEMAS[schema_id]
    try:
        plan_obj = json.loads(plan)
    except json.JSONDecodeError as e:
        raise HTTPException(400, "Invalid plan JSON: " + str(e))
    try:
        src_data = json.loads(source_data)
    except json.JSONDecodeError:
        src_data = []
    if not isinstance(src_data, list):
        src_data = [src_data]
    exec_result = executor.execute(
        source_data=src_data, plan=plan_obj, target_schema=target_schema
    )
    verification = {}
    if exec_result["export_data"]:
        verification = verifier.verify(
            export_data=exec_result["export_data"], target_schema=target_schema
        )
    return {"execution": exec_result, "verification": verification}


def _parse_csv_text(text: str) -> List[Dict]:
    reader = csv.DictReader(io.StringIO(text))
    return [dict(row) for i, row in enumerate(reader) if i < 200]


def _parse_jsonl_text(text: str) -> List[Dict]:
    records = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if line:
            records.append(json.loads(line))
        if len(records) >= 200:
            break
    return records


def _generate_rule_plan(css, target_schema, source_data):
    target_fields = target_schema.get("fields", [])
    source_fields = set()
    if source_data and isinstance(source_data, list) and source_data:
        first = source_data[0] if isinstance(source_data[0], dict) else {}
        source_fields = set(first.keys())
    if not source_fields:
        for line in css.split("\n"):
            if line.startswith("header=") or line.startswith("key="):
                source_fields.add(line.split("=", 1)[1].strip())
            elif line.startswith("path="):
                parts = line.split("=", 1)[1].strip().strip("/").split("/")
                if parts:
                    source_fields.add(parts[-1])

    actions = []
    abstentions = []
    can_export = True
    for tf in target_fields:
        tgt_name = tf["name"]
        matched_src = _find_best_match(tgt_name, source_fields)
        if matched_src:
            actions.append({"action": "MAP_FIELD", "source": matched_src, "target": tgt_name})
            if tf.get("type") == "date":
                actions.append({
                    "action": "NORMALIZE_VALUE", "field": tgt_name,
                    "op": "date_to_iso", "params": {"target_format": "YYYY-MM-DD"},
                })
        else:
            if tf.get("required") and tf.get("risk_level") == "high":
                can_export = False
                abstentions.append({"field": tgt_name, "reason": "Required high-risk field has no source match"})
            elif tf.get("required"):
                abstentions.append({"field": tgt_name, "reason": "Required field has no source match"})
                actions.append({"action": "ABSTAIN", "field": tgt_name, "reason": "no_source_match"})

    return {
        "decision": "export" if can_export else "reject",
        "actions": actions,
        "abstentions": abstentions,
        "metadata": {
            "generator": "rule_baseline",
            "matched_fields": len([a for a in actions if a["action"] == "MAP_FIELD"]),
            "total_target_fields": len(target_fields),
        },
    }


def _find_best_match(target_name, source_fields):
    tgt_lower = target_name.lower().replace("_", "").replace("-", "")
    for src in source_fields:
        if src.lower().replace("_", "").replace("-", "") == tgt_lower:
            return src
    for src in source_fields:
        src_lower = src.lower().replace("_", "").replace("-", "")
        if tgt_lower in src_lower or src_lower in tgt_lower:
            return src
    aliases = {
        "orderid": ["order_no", "orderno", "order_number"],
        "customername": ["customer", "name", "buyer"],
        "customerphone": ["phone", "tel", "mobile"],
        "orderdate": ["date", "order_time", "created_at"],
        "itemname": ["product", "item", "goods"],
        "quantity": ["qty", "count", "num"],
        "amount": ["total", "price", "money", "sum"],
        "currency": ["curr"],
        "status": ["state", "order_status"],
        "transactionid": ["txn_id", "trans_id"],
        "transactiondate": ["txn_date", "trans_date"],
        "accountnumber": ["account", "acct"],
        "description": ["desc", "memo", "note"],
        "productid": ["product_no", "sku"],
        "productname": ["product", "item_name"],
        "unitprice": ["price", "unit_cost"],
        "shipmentid": ["tracking_no", "waybill"],
        "senderaddress": ["from_address", "origin"],
        "receiveraddress": ["to_address", "destination"],
    }
    for src in source_fields:
        src_lower = src.lower().replace("_", "").replace("-", "")
        for alias in aliases.get(tgt_lower, []):
            alias_norm = alias.lower().replace("_", "").replace("-", "")
            if src_lower == alias_norm or alias_norm in src_lower:
                return src
    return None


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
