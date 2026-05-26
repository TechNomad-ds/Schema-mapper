"""
Rule-Based Baseline for Schema Mapping

A deterministic baseline that uses string similarity, regex patterns,
and fixed dictionaries to produce transformation plans from CSS text.
Serves as the lower-bound comparison for learned planners.
"""

import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# ── Fixed Chinese→English enum dictionary ────────────────────────────────────

_ENUM_DICT: Dict[str, Dict[str, str]] = {
    "status_order": {
        "已支付": "paid", "已付款": "paid", "完成付款": "paid",
        "待支付": "pending", "未付款": "pending", "待处理": "pending",
        "已发货": "shipped", "运输中": "shipped", "已出货": "shipped",
        "已取消": "cancelled", "取消": "cancelled", "作废": "cancelled",
        "已退款": "refunded", "退款": "refunded", "已退货": "refunded",
    },
    "status_logistics": {
        "已创建": "created", "已揽收": "created", "待取件": "created",
        "运输中": "in_transit", "在途": "in_transit", "转运中": "in_transit",
        "已签收": "delivered", "已送达": "delivered", "已到达": "delivered",
        "已退回": "returned", "退件": "returned", "拒收退回": "returned",
        "已取消": "cancelled", "作废": "cancelled",
    },
    "category_finance": {
        "差旅": "travel", "出差": "travel", "交通": "travel",
        "餐饮": "meal", "用餐": "meal", "餐费": "meal",
        "办公": "office", "办公用品": "office", "行政": "office",
        "工资": "salary", "薪资": "salary", "薪酬": "salary",
        "退款": "refund", "返还": "refund", "退回": "refund",
        "其他": "other", "杂项": "other",
    },
    "payment_method": {
        "现金": "cash",
        "银行卡": "card", "信用卡": "card", "借记卡": "card",
        "银行转账": "bank_transfer", "转账": "bank_transfer", "汇款": "bank_transfer",
        "微信": "wechat", "微信支付": "wechat",
        "支付宝": "alipay",
        "其他": "other",
    },
    "currency": {
        "人民币": "CNY", "美元": "USD", "欧元": "EUR", "日元": "JPY",
        "RMB": "CNY",
    },
    "status_product": {
        "在售": "active", "上架": "active",
        "下架": "inactive", "停售": "inactive",
        "停产": "discontinued",
        "缺货": "out_of_stock", "无库存": "out_of_stock",
    },
}

# ── Date regex patterns (source format → label) ─────────────────────────────

_DATE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$"), "YYYY/MM/DD"),
    (re.compile(r"^\d{4}\.\d{1,2}\.\d{1,2}$"), "YYYY.M.D"),
    (re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"), "MM/DD/YYYY"),
    (re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$"), "DD-MM-YYYY"),
    (re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$"), "YYYY-MM-DD"),
    (re.compile(r"^民国\d+年\d+月\d+日$"), "ROC"),
]

_CURRENCY_RE = re.compile(r"[¥$€£￥]|RMB\s|CNY\s|USD\s|EUR\s")


class RuleBaseline:
    """Deterministic rule-based baseline for schema mapping."""

    # Similarity thresholds
    HIGH_SIM = 0.80
    LOW_SIM = 0.45

    def __init__(self, schema_dir: str):
        self.schemas: Dict[str, Dict] = {}
        schema_path = Path(schema_dir)
        for schema_file in schema_path.glob("*.json"):
            with open(schema_file, "r", encoding="utf-8") as f:
                schema = json.load(f)
                self.schemas[schema["schema_id"]] = schema

    # ── public API ────────────────────────────────────────────────────────

    def predict(self, css_text: str, schema_id: str) -> Dict:
        """Generate a transformation plan from CSS text and target schema."""
        if schema_id not in self.schemas:
            raise ValueError(f"Unknown schema: {schema_id}")

        target_schema = self.schemas[schema_id]
        source_fields = self._parse_css(css_text)
        target_fields = target_schema.get("fields", [])

        mapping = self._similarity_match(source_fields, target_fields)

        actions: List[Dict] = []
        abstentions: List[Dict] = []

        for src_path, (tgt_name, confidence) in mapping.items():
            actions.append({
                "action": "MAP_FIELD",
                "source": src_path,
                "target": tgt_name,
                "confidence": round(confidence, 2),
            })

        tgt_field_map = {f["name"]: f for f in target_fields}
        mapped_targets = {v[0] for v in mapping.values()}

        for src_path, (tgt_name, _) in mapping.items():
            src_info = next((sf for sf in source_fields if sf["path"] == src_path), None)
            if src_info is None:
                continue
            tgt_spec = tgt_field_map.get(tgt_name, {})
            norm_actions = self._infer_normalization(src_info, tgt_spec, target_schema)
            actions.extend(norm_actions)

        reject = self._check_reject_conditions(mapping, target_schema)

        if reject:
            unmapped_required = reject["fields"]
            for field_name in unmapped_required:
                abstentions.append({
                    "action": "ABSTAIN",
                    "field": field_name,
                    "reason": "no_source_match_for_required_high_risk_field",
                    "risk_level": "high",
                })

        decision = "reject" if reject else "export"
        return {
            "decision": decision,
            "actions": actions,
            "abstentions": abstentions,
            "reject": reject,
        }

    def predict_batch(self, samples: List[Dict]) -> List[Dict]:
        """
        Batch prediction over a list of benchmark samples.

        Each sample must contain 'input_css' and 'target_schema' (with 'schema_id').
        """
        plans = []
        for sample in samples:
            css_text = sample.get("input_css", "")
            schema_id = sample.get("target_schema", {}).get("schema_id", "")
            try:
                plan = self.predict(css_text, schema_id)
            except (ValueError, KeyError):
                plan = {
                    "decision": "reject",
                    "actions": [],
                    "abstentions": [],
                    "reject": {"reason": "baseline_error", "fields": []},
                }
            plans.append(plan)
        return plans

    # ── CSS parsing ───────────────────────────────────────────────────────

    @staticmethod
    def _parse_css(css_text: str) -> List[Dict]:
        """
        Parse CSS text into structured field descriptors.

        Returns a list of dicts, each with keys:
            path, name, stats (dict with type_hint, null_rate, unique_rate),
            samples (list[str])
        """
        fields: List[Dict] = []
        current: Optional[Dict] = None

        for line in css_text.splitlines():
            line = line.strip()
            if not line:
                if current is not None:
                    fields.append(current)
                    current = None
                continue

            if line == "[FIELD]":
                if current is not None:
                    fields.append(current)
                current = {
                    "path": "",
                    "name": "",
                    "stats": {},
                    "samples": [],
                }
                continue

            if current is None:
                continue

            if line.startswith("path="):
                current["path"] = line[5:]
                parts = current["path"].strip("/").split("/")
                current["name"] = parts[-1] if parts else ""
            elif line.startswith("header="):
                current["name"] = line[7:]
            elif line.startswith("key="):
                current["name"] = line[4:]
            elif line.startswith("samples="):
                try:
                    current["samples"] = json.loads(line[8:])
                except json.JSONDecodeError:
                    current["samples"] = []
            elif line.startswith("stats="):
                current["stats"] = RuleBaseline._parse_stats_block(line[6:])

        if current is not None:
            fields.append(current)

        return fields

    @staticmethod
    def _parse_stats_block(raw: str) -> Dict[str, Any]:
        """Parse a stats={type_hint:string_like,null_rate:0.0,...} block."""
        stats: Dict[str, Any] = {}
        raw = raw.strip().strip("{}")
        for part in raw.split(","):
            if ":" not in part:
                continue
            key, val = part.split(":", 1)
            key = key.strip()
            val = val.strip()
            try:
                stats[key] = float(val)
            except ValueError:
                stats[key] = val
        return stats

    # ── String similarity matching ────────────────────────────────────────

    def _similarity_match(
        self,
        source_fields: List[Dict],
        target_fields: List[Dict],
    ) -> Dict[str, Tuple[str, float]]:
        """
        Match source fields to target fields using combined string similarity.

        Returns mapping of source_path -> (target_name, confidence).
        """
        target_names = [f["name"] for f in target_fields]
        mapping: Dict[str, Tuple[str, float]] = {}
        used_targets: Set[str] = set()

        scored_pairs: List[Tuple[float, str, str]] = []
        for sf in source_fields:
            src_name = sf["name"]
            src_path = sf["path"]
            for tgt_name in target_names:
                score = self._combined_similarity(src_name, tgt_name)
                scored_pairs.append((score, src_path, tgt_name))

        scored_pairs.sort(key=lambda x: -x[0])

        used_sources: Set[str] = set()
        for score, src_path, tgt_name in scored_pairs:
            if score < self.LOW_SIM:
                break
            if src_path in used_sources or tgt_name in used_targets:
                continue
            confidence = min(score, 1.0)
            mapping[src_path] = (tgt_name, confidence)
            used_sources.add(src_path)
            used_targets.add(tgt_name)

        return mapping

    @staticmethod
    def _combined_similarity(a: str, b: str) -> float:
        """Combine SequenceMatcher ratio with Jaccard similarity over character bigrams."""
        a_lower = a.lower().replace("_", "").replace("-", "").replace(" ", "")
        b_lower = b.lower().replace("_", "").replace("-", "").replace(" ", "")

        if a_lower == b_lower:
            return 1.0

        seq_ratio = SequenceMatcher(None, a_lower, b_lower).ratio()
        jaccard = RuleBaseline._jaccard_bigrams(a_lower, b_lower)

        return 0.6 * seq_ratio + 0.4 * jaccard

    @staticmethod
    def _jaccard_bigrams(a: str, b: str) -> float:
        """Jaccard similarity over character bigrams."""
        if len(a) < 2 or len(b) < 2:
            return 1.0 if a == b else 0.0
        a_bigrams = set(a[i:i+2] for i in range(len(a) - 1))
        b_bigrams = set(b[i:i+2] for i in range(len(b) - 1))
        intersection = a_bigrams & b_bigrams
        union = a_bigrams | b_bigrams
        return len(intersection) / len(union) if union else 0.0

    # ── Normalization inference ───────────────────────────────────────────

    def _infer_normalization(
        self,
        src_info: Dict,
        tgt_spec: Dict,
        target_schema: Dict,
    ) -> List[Dict]:
        """Infer NORMALIZE_VALUE, ENUM_MAP, and CONVERT_UNIT actions."""
        actions: List[Dict] = []
        tgt_type = tgt_spec.get("type", "string")
        tgt_name = tgt_spec.get("name", "")
        src_type_hint = src_info.get("stats", {}).get("type_hint", "string_like")
        samples = src_info.get("samples", [])

        if tgt_type == "date":
            date_action = self._infer_date_normalization(samples, tgt_name)
            if date_action:
                actions.append(date_action)

        elif tgt_type == "number" and src_type_hint in ("currency_like", "string_like"):
            if any(_CURRENCY_RE.search(s) for s in samples):
                actions.append({
                    "action": "NORMALIZE_VALUE",
                    "field": tgt_name,
                    "op": "currency_to_number",
                    "confidence": 0.90,
                })

        elif tgt_type == "enum":
            enum_action = self._infer_enum_mapping(samples, tgt_spec, target_schema)
            if enum_action:
                actions.append(enum_action)

        return actions

    def _infer_date_normalization(
        self, samples: List[str], tgt_name: str
    ) -> Optional[Dict]:
        """Detect source date format from samples and emit date_to_iso action."""
        for sample in samples[:5]:
            sample = sample.strip()
            if re.match(r"^\d{4}-\d{2}-\d{2}$", sample):
                return None
            for pattern, fmt_label in _DATE_PATTERNS:
                if pattern.match(sample):
                    return {
                        "action": "NORMALIZE_VALUE",
                        "field": tgt_name,
                        "op": "date_to_iso",
                        "params": {
                            "source_format": fmt_label,
                            "target_format": "YYYY-MM-DD",
                        },
                        "confidence": 0.92,
                    }
        return None

    @staticmethod
    def _infer_enum_mapping(
        samples: List[str],
        tgt_spec: Dict,
        target_schema: Dict,
    ) -> Optional[Dict]:
        """Build an ENUM_MAP action from samples against the target enum list."""
        allowed = tgt_spec.get("enum", [])
        if not allowed:
            return None
        tgt_name = tgt_spec.get("name", "")
        domain = target_schema.get("domain", "")

        dict_key = RuleBaseline._pick_enum_dict_key(tgt_name, domain)
        lookup = _ENUM_DICT.get(dict_key, {})

        forward_map: Dict[str, str] = {}
        for sample in samples:
            sample_stripped = sample.strip()
            if sample_stripped in allowed:
                continue
            mapped = lookup.get(sample_stripped)
            if mapped and mapped in allowed:
                forward_map[sample_stripped] = mapped

        if forward_map:
            return {
                "action": "ENUM_MAP",
                "field": tgt_name,
                "mapping": forward_map,
                "confidence": 0.85,
            }
        return None

    @staticmethod
    def _pick_enum_dict_key(field_name: str, domain: str) -> str:
        """Select the most relevant fixed enum dictionary key."""
        name = field_name.lower()
        if "status" in name:
            if domain == "ecommerce":
                return "status_order"
            elif domain == "logistics":
                return "status_logistics"
            return "status_order"
        if "category" in name:
            return "category_finance"
        if "payment" in name or "method" in name:
            return "payment_method"
        if "currency" in name:
            return "currency"
        return ""

    # ── Reject condition check ────────────────────────────────────────────

    @staticmethod
    def _check_reject_conditions(
        mapping: Dict[str, Tuple[str, float]],
        target_schema: Dict,
    ) -> Optional[Dict]:
        """
        Reject if any required + high-risk target field has no source mapping
        or has confidence below threshold.
        """
        mapped_targets = {tgt_name for tgt_name, _ in mapping.values()}
        confident_targets = {
            tgt_name for tgt_name, conf in mapping.values() if conf >= 0.55
        }

        missing_critical: List[str] = []
        for field in target_schema.get("fields", []):
            if field.get("required") and field.get("risk_level") == "high":
                if field["name"] not in confident_targets:
                    missing_critical.append(field["name"])

        if missing_critical:
            return {
                "reason": "required_high_risk_field_unresolved",
                "fields": missing_critical,
            }
        return None
