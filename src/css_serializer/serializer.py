"""
CSS (Compact Structural Serialization) Serializer

Reads source data files (CSV, Excel, JSON, JSONL) and produces a compact,
cross-format unified text representation for small language model consumption.
"""

import csv
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import openpyxl
except ImportError:
    openpyxl = None


class CSSSerializer:
    """Generates CSS (Compact Structural Serialization) from source data files."""

    DEFAULT_SAMPLE_SIZE = 5
    MAX_VALUE_LENGTH = 80

    def __init__(self, sample_size: int = DEFAULT_SAMPLE_SIZE):
        self.sample_size = sample_size

    def serialize(
        self,
        file_path: str,
        target_schema: Optional[Dict] = None,
        source_id: Optional[str] = None,
    ) -> str:
        """Serialize a source file into CSS format."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext == ".csv":
            fields = self._parse_csv(file_path)
            fmt = "csv"
        elif ext in (".xlsx", ".xls"):
            fields = self._parse_excel(file_path)
            fmt = "excel"
        elif ext == ".json":
            fields = self._parse_json(file_path)
            fmt = "json"
        elif ext == ".jsonl":
            fields = self._parse_jsonl(file_path)
            fmt = "jsonl"
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        return self._render_css(
            fields=fields,
            fmt=fmt,
            file_path=file_path,
            target_schema=target_schema,
            source_id=source_id,
        )

    def serialize_from_data(
        self,
        data: Any,
        fmt: str,
        target_schema: Optional[Dict] = None,
        source_id: Optional[str] = None,
        file_name: str = "inline_data",
    ) -> str:
        """Serialize in-memory data into CSS format."""
        if fmt == "csv" and isinstance(data, list):
            fields = self._analyze_tabular(data)
        elif fmt in ("json", "jsonl") and isinstance(data, (list, dict)):
            fields = self._analyze_json_data(data)
        else:
            raise ValueError(f"Unsupported data type for format {fmt}")

        return self._render_css(
            fields=fields,
            fmt=fmt,
            file_path=file_name,
            target_schema=target_schema,
            source_id=source_id,
        )

    def _parse_csv(self, file_path: str) -> List[Dict]:
        """Parse CSV file and extract field metadata."""
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            sample_text = f.read(1024 * 100)

        dialect = csv.Sniffer().sniff(sample_text[:4096]) if sample_text else None
        reader = csv.DictReader(io.StringIO(sample_text), dialect=dialect)

        rows = []
        for i, row in enumerate(reader):
            if i >= 200:
                break
            rows.append(row)

        if not rows:
            return []

        return self._analyze_tabular(rows, sheet_name="Sheet1")

    def _parse_excel(self, file_path: str) -> List[Dict]:
        """Parse Excel file and extract field metadata from all sheets."""
        if openpyxl is None:
            raise ImportError("openpyxl is required for Excel parsing: pip install openpyxl")

        wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
        all_fields = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            headers = None

            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i == 0:
                    headers = [str(c) if c is not None else f"col_{j}" for j, c in enumerate(row)]
                    continue
                if i > 200:
                    break
                row_dict = {}
                for j, val in enumerate(row):
                    key = headers[j] if j < len(headers) else f"col_{j}"
                    row_dict[key] = val
                rows.append(row_dict)

            if rows:
                fields = self._analyze_tabular(rows, sheet_name=sheet_name)
                all_fields.extend(fields)

        wb.close()
        return all_fields

    def _parse_json(self, file_path: str) -> List[Dict]:
        """Parse JSON file and extract field metadata."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return self._analyze_json_data(data)

    def _parse_jsonl(self, file_path: str) -> List[Dict]:
        """Parse JSONL file and extract field metadata."""
        records = []
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 200:
                    break
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        if not records:
            return []
        return self._analyze_json_data(records)

    def _analyze_json_data(self, data: Any, prefix: str = "") -> List[Dict]:
        """Recursively analyze JSON data structure."""
        fields = []

        if isinstance(data, list) and data:
            sample_records = data[: min(200, len(data))]
            if isinstance(sample_records[0], dict):
                all_keys = set()
                for rec in sample_records:
                    if isinstance(rec, dict):
                        all_keys.update(rec.keys())

                for key in sorted(all_keys):
                    path = f"{prefix}/{key}"
                    values = []
                    for rec in sample_records:
                        if isinstance(rec, dict) and key in rec:
                            val = rec[key]
                            if isinstance(val, dict):
                                sub_fields = self._analyze_json_data(
                                    [rec.get(key, {}) for rec in sample_records if isinstance(rec, dict)],
                                    prefix=path,
                                )
                                fields.extend(sub_fields)
                                values = None
                                break
                            else:
                                values.append(val)

                    if values is not None:
                        stats = self._compute_stats(values)
                        samples = self._get_samples(values)
                        fields.append({
                            "path": path,
                            "key": key,
                            "parent": prefix or "/",
                            "samples": samples,
                            "stats": stats,
                        })

        elif isinstance(data, dict):
            for key, val in data.items():
                path = f"{prefix}/{key}"
                if isinstance(val, dict):
                    sub_fields = self._analyze_json_data(val, prefix=path)
                    fields.extend(sub_fields)
                elif isinstance(val, list) and val and isinstance(val[0], dict):
                    sub_fields = self._analyze_json_data(val, prefix=path)
                    fields.extend(sub_fields)
                else:
                    samples = [str(val)] if val is not None else []
                    stats = self._compute_stats([val] if val is not None else [])
                    fields.append({
                        "path": path,
                        "key": key,
                        "parent": prefix or "/",
                        "samples": samples,
                        "stats": stats,
                    })

        return fields

    def _analyze_tabular(
        self, rows: List[Dict], sheet_name: str = "Sheet1"
    ) -> List[Dict]:
        """Analyze tabular data (list of dicts) and extract field metadata."""
        if not rows:
            return []

        fields = []
        columns = list(rows[0].keys())

        for col in columns:
            values = [row.get(col) for row in rows]
            values_non_null = [v for v in values if v is not None and str(v).strip() != ""]

            stats = self._compute_stats(values)
            samples = self._get_samples(values_non_null)

            header = col if col and not col.startswith("col_") else None

            fields.append({
                "path": f"/{sheet_name}/{col}",
                "header": header,
                "samples": samples,
                "stats": stats,
            })

        return fields

    def _compute_stats(self, values: List) -> Dict:
        """Compute statistical metadata for a field."""
        total = len(values)
        if total == 0:
            return {"type_hint": "unknown", "null_rate": 1.0, "unique_rate": 0.0}

        str_values = [str(v).strip() for v in values]
        non_null = [v for v in str_values if v and v.lower() not in ("none", "null", "nan", "")]
        null_rate = round(1 - len(non_null) / total, 3) if total > 0 else 1.0

        unique_values = set(non_null)
        unique_rate = round(len(unique_values) / len(non_null), 3) if non_null else 0.0

        type_hint = self._infer_type_hint(non_null)

        stats = {
            "type_hint": type_hint,
            "null_rate": null_rate,
            "unique_rate": unique_rate,
        }

        if type_hint == "enum_like" and len(unique_values) <= 20:
            stats["distinct_values"] = sorted(list(unique_values))[:10]

        return stats

    def _infer_type_hint(self, values: List[str]) -> str:
        """Infer the semantic type hint from sample values."""
        if not values:
            return "unknown"

        sample = values[:50]

        id_pattern = re.compile(r"^[A-Za-z]?\d{3,}$|^[A-Z]{1,3}[-_]?\d+$")
        date_pattern = re.compile(
            r"\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2}|"
            r"\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4}|"
            r"\d{1,2}\s+\w+\s+\d{4}|"
            r"民国|"
            r"\w+\s+\d{1,2},?\s+\d{4}"
        )
        phone_pattern = re.compile(r"^1[3-9]\d{9}$|^\+?\d{10,13}$")
        currency_pattern = re.compile(r"[¥$€£]|CNY|USD|EUR|RMB|JPY")
        number_pattern = re.compile(r"^-?[\d,]+\.?\d*$")
        integer_pattern = re.compile(r"^-?\d+$")

        type_scores = Counter()

        for val in sample:
            val_stripped = val.strip()
            if id_pattern.match(val_stripped):
                type_scores["id_like"] += 1
            if date_pattern.search(val_stripped):
                type_scores["date_like"] += 1
            if phone_pattern.match(val_stripped):
                type_scores["phone_like"] += 1
            if currency_pattern.search(val_stripped):
                type_scores["currency_like"] += 1
            elif number_pattern.match(val_stripped.replace(",", "")):
                if integer_pattern.match(val_stripped):
                    type_scores["integer_like"] += 1
                else:
                    type_scores["number_like"] += 1

        n = len(sample)
        unique_ratio = len(set(sample)) / n if n > 0 else 0

        if unique_ratio == 1.0 and type_scores.get("id_like", 0) > n * 0.5:
            return "id_like"
        if type_scores.get("date_like", 0) > n * 0.5:
            return "date_like"
        if type_scores.get("phone_like", 0) > n * 0.5:
            return "phone_like"
        if type_scores.get("currency_like", 0) > n * 0.3:
            return "currency_like"
        if type_scores.get("number_like", 0) + type_scores.get("integer_like", 0) > n * 0.7:
            return "number_like"

        unique_values = set(sample)
        if len(unique_values) <= 10 and n >= 5:
            return "enum_like"

        return "string_like"

    def _get_samples(self, values: List, max_samples: int = None) -> List[str]:
        """Get representative sample values."""
        if max_samples is None:
            max_samples = self.sample_size

        non_null = [v for v in values if v is not None and str(v).strip() != ""]
        if not non_null:
            return []

        unique_vals = list(dict.fromkeys(str(v) for v in non_null))
        samples = unique_vals[:max_samples]

        return [s[:self.MAX_VALUE_LENGTH] for s in samples]

    def _render_css(
        self,
        fields: List[Dict],
        fmt: str,
        file_path: str,
        target_schema: Optional[Dict] = None,
        source_id: Optional[str] = None,
    ) -> str:
        """Render the final CSS text representation."""
        lines = []

        if target_schema:
            lines.append("[TASK]")
            schema_id = target_schema.get("schema_id", "unknown")
            lines.append(f"Convert source data to target schema {schema_id}.")
            lines.append("Return a JSON transformation plan.")
            lines.append("")

            lines.append("[TARGET_SCHEMA]")
            for field in target_schema.get("fields", []):
                parts = [f"{field['name']}: {field['type']}"]
                if field.get("required"):
                    parts.append("required")
                if field.get("unique"):
                    parts.append("unique")
                if field.get("format"):
                    parts.append(f"format={field['format']}")
                if field.get("enum"):
                    parts.append(f"enum={field['enum']}")
                if field.get("constraints", {}).get("minimum") is not None:
                    parts.append(f"min={field['constraints']['minimum']}")
                if field.get("constraints", {}).get("maximum") is not None:
                    parts.append(f"max={field['constraints']['maximum']}")
                if field.get("risk_level"):
                    parts.append(f"risk={field['risk_level']}")
                lines.append(" ".join(parts))
            lines.append("")

        lines.append("[SOURCE]")
        sid = source_id or f"src_{abs(hash(file_path)) % 100000:05d}"
        lines.append(f"source_id={sid}")
        lines.append(f"format={fmt}")
        lines.append(f"file={os.path.basename(file_path)}")

        num_records = sum(1 for f in fields if f.get("path", "").count("/") <= 2) if fields else 0
        if "rows" not in str(fields):
            lines.append(f"fields={len(fields)}")
        lines.append("")

        for field in fields:
            lines.append("[FIELD]")
            lines.append(f"path={field['path']}")

            if field.get("header"):
                lines.append(f"header={field['header']}")
            elif field.get("key"):
                lines.append(f"key={field['key']}")
                if field.get("parent"):
                    lines.append(f"parent={field['parent']}")

            if field.get("samples"):
                samples_str = json.dumps(field["samples"], ensure_ascii=False)
                lines.append(f"samples={samples_str}")

            if field.get("stats"):
                stats = field["stats"]
                stats_parts = []
                for k, v in stats.items():
                    if k == "distinct_values":
                        continue
                    stats_parts.append(f"{k}:{v}")
                lines.append(f"stats={{{','.join(stats_parts)}}}")

            lines.append("")

        return "\n".join(lines)
