"""
Transformation Plan Executor

Deterministic module that executes transformation plans produced by the LM planner.
It does NOT make semantic judgments - it only executes structured actions.
"""

import re
import json
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


class ExecutionError:
    """Structured execution error."""

    def __init__(self, action: str, field: str, error_type: str, value: Any = None, message: str = ""):
        self.action = action
        self.field = field
        self.error_type = error_type
        self.value = value
        self.message = message

    def to_dict(self) -> Dict:
        return {
            "action": self.action,
            "field": self.field,
            "error_type": self.error_type,
            "value": self.value,
            "message": self.message,
            "suggested_action": "ABSTAIN",
        }


class PlanExecutor:
    """Executes transformation plans against source data."""

    DATE_FORMATS = {
        "YYYY-MM-DD": "%Y-%m-%d",
        "YYYY/MM/DD": "%Y/%m/%d",
        "YYYY.MM.DD": "%Y.%m.%d",
        "MM/DD/YYYY": "%m/%d/%Y",
        "DD/MM/YYYY": "%d/%m/%Y",
        "DD-MM-YYYY": "%d-%m-%Y",
    }

    CURRENCY_SYMBOLS = {
        "¥": "CNY",
        "$": "USD",
        "€": "EUR",
        "£": "GBP",
        "￥": "CNY",
    }

    UNIT_CONVERSIONS = {
        ("g", "kg"): 0.001,
        ("kg", "g"): 1000,
        ("lb", "kg"): 0.453592,
        ("kg", "lb"): 2.20462,
        ("ton", "kg"): 1000,
        ("kg", "ton"): 0.001,
        ("吨", "kg"): 1000,
        ("kg", "吨"): 0.001,
    }

    def execute(self, source_data: List[Dict], plan: Dict, target_schema: Dict) -> Dict:
        """
        Execute a transformation plan.

        Args:
            source_data: List of source records (dicts)
            plan: Transformation plan with actions
            target_schema: Target schema definition

        Returns:
            Execution result with export_data, status, errors, and trace
        """
        if plan.get("decision") == "reject":
            return {
                "export_data": [],
                "execution_status": "rejected",
                "execution_errors": [],
                "trace": [{"action": "REJECT_AUTO_EXPORT", "status": "applied"}],
            }

        actions = plan.get("actions", [])
        trace = []
        errors = []
        exported_records = []

        field_mapping = {}
        normalizations = []
        enum_maps = {}
        unit_conversions = []
        splits = []
        merges = []
        defaults = {}
        joins = []

        for action in actions:
            act_type = action.get("action")
            if act_type == "MAP_FIELD":
                src = action.get("source", "")
                tgt = action.get("target", "")
                field_mapping[src] = tgt
            elif act_type == "NORMALIZE_VALUE":
                normalizations.append(action)
            elif act_type == "ENUM_MAP":
                field = action.get("field", "")
                enum_maps[field] = action.get("mapping", {})
            elif act_type == "CONVERT_UNIT":
                unit_conversions.append(action)
            elif act_type == "SPLIT_FIELD":
                splits.append(action)
            elif act_type == "MERGE_FIELDS":
                merges.append(action)
            elif act_type == "FILL_DEFAULT":
                field = action.get("field", "")
                defaults[field] = action.get("value")
            elif act_type == "JOIN_SOURCES":
                joins.append(action)
            elif act_type == "ABSTAIN":
                trace.append({"action": "ABSTAIN", "field": action.get("field"), "status": "noted"})

        for record in source_data:
            try:
                exported = self._transform_record(
                    record, field_mapping, normalizations,
                    enum_maps, unit_conversions, splits, merges, defaults, target_schema
                )
                exported_records.append(exported)
                trace.append({"action": "TRANSFORM_RECORD", "status": "success"})
            except Exception as e:
                errors.append(ExecutionError(
                    action="TRANSFORM_RECORD",
                    field="*",
                    error_type="transform_failed",
                    message=str(e),
                ).to_dict())
                trace.append({"action": "TRANSFORM_RECORD", "status": "failed", "error": str(e)})

        status = "success" if not errors else "partial_failure"
        return {
            "export_data": exported_records,
            "execution_status": status,
            "execution_errors": errors,
            "trace": trace[:50],
        }

    def _transform_record(
        self,
        record: Dict,
        field_mapping: Dict[str, str],
        normalizations: List[Dict],
        enum_maps: Dict[str, Dict],
        unit_conversions: List[Dict],
        splits: List[Dict],
        merges: List[Dict],
        defaults: Dict[str, Any],
        target_schema: Dict,
    ) -> Dict:
        """Transform a single record according to the plan."""
        result = {}

        for src_path, tgt_field in field_mapping.items():
            src_key = self._resolve_path(src_path)
            value = record.get(src_key)
            if value is None:
                for k, v in record.items():
                    if k.lower().replace(" ", "_") == src_key.lower().replace(" ", "_"):
                        value = v
                        break
            result[tgt_field] = value

        for split_action in splits:
            src_key = self._resolve_path(split_action.get("source", ""))
            src_value = record.get(src_key, "")
            targets = split_action.get("targets", [])
            pattern = split_action.get("pattern", "")
            separator = split_action.get("separator", "/")

            if src_value and isinstance(src_value, str):
                parts = [p.strip() for p in src_value.split(separator)]
                for i, tgt in enumerate(targets):
                    if i < len(parts):
                        result[tgt] = parts[i]

        for merge_action in merges:
            sources = merge_action.get("sources", [])
            target = merge_action.get("target", "")
            separator = merge_action.get("separator", " ")
            parts = []
            for src_path in sources:
                src_key = self._resolve_path(src_path)
                val = record.get(src_key, "")
                if val:
                    parts.append(str(val))
            if parts:
                result[target] = separator.join(parts)

        for norm in normalizations:
            field = norm.get("field", "")
            op = norm.get("op", "")
            if field in result:
                result[field] = self._apply_normalization(result[field], op, norm.get("params", {}))

        for field, mapping in enum_maps.items():
            if field in result and result[field] is not None:
                val_str = str(result[field]).strip()
                if val_str in mapping:
                    result[field] = mapping[val_str]
                else:
                    result[field] = val_str

        for key, val in result.items():
            if isinstance(val, str):
                result[key] = val.strip()

        for conv in unit_conversions:
            field = conv.get("field", "")
            if field in result and result[field] is not None:
                from_unit = conv.get("from_unit", "")
                to_unit = conv.get("to_unit", "")
                factor = conv.get("factor")
                if factor is None:
                    factor = self.UNIT_CONVERSIONS.get((from_unit, to_unit), 1.0)
                try:
                    numeric_val = self._extract_number(str(result[field]))
                    result[field] = round(numeric_val * factor, 6)
                except (ValueError, TypeError):
                    pass

        for field, default_val in defaults.items():
            if field not in result or result[field] is None:
                result[field] = default_val

        return result

    def _resolve_path(self, path: str) -> str:
        """Resolve a CSS field path to a record key."""
        parts = path.strip("/").split("/")
        return parts[-1] if parts else path

    def _apply_normalization(self, value: Any, op: str, params: Dict) -> Any:
        """Apply a normalization operation to a value."""
        if value is None:
            return None

        val_str = str(value).strip()

        if op == "date_to_iso":
            return self._normalize_date(val_str, params)
        elif op == "currency_to_number":
            return self._normalize_currency(val_str)
        elif op == "strip_whitespace":
            return val_str
        elif op == "to_lowercase":
            return val_str.lower()
        elif op == "fullwidth_to_halfwidth":
            return self._fullwidth_to_halfwidth(val_str)
        else:
            return value

    def _normalize_date(self, value: str, params: Dict) -> str:
        """Normalize a date string to ISO format (YYYY-MM-DD)."""
        source_format = params.get("source_format", "")
        target_format = params.get("target_format", "YYYY-MM-DD")

        roc_match = re.match(r"民国(\d+)年(\d+)月(\d+)日", value)
        if roc_match:
            year = int(roc_match.group(1)) + 1911
            month = int(roc_match.group(2))
            day = int(roc_match.group(3))
            return f"{year:04d}-{month:02d}-{day:02d}"

        roc_slash = re.match(r"(\d{2,3})/(\d{1,2})/(\d{1,2})", value)
        if roc_slash and source_format.endswith("_roc"):
            year = int(roc_slash.group(1)) + 1911
            month = int(roc_slash.group(2))
            day = int(roc_slash.group(3))
            return f"{year:04d}-{month:02d}-{day:02d}"

        if source_format in self.DATE_FORMATS:
            try:
                dt = datetime.strptime(value, self.DATE_FORMATS[source_format])
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                pass

        for fmt_name, fmt_str in self.DATE_FORMATS.items():
            try:
                dt = datetime.strptime(value, fmt_str)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue

        month_names = {
            "jan": 1, "feb": 2, "mar": 3, "apr": 4,
            "may": 5, "jun": 6, "jul": 7, "aug": 8,
            "sep": 9, "oct": 10, "nov": 11, "dec": 12,
        }
        text_match = re.match(r"(\d{1,2})\s+(\w{3})\s+(\d{4})", value)
        if text_match:
            day = int(text_match.group(1))
            mon = month_names.get(text_match.group(2).lower(), 0)
            year = int(text_match.group(3))
            if mon:
                return f"{year:04d}-{mon:02d}-{day:02d}"

        text_match2 = re.match(r"(\w{3})\s+(\d{1,2}),?\s+(\d{4})", value)
        if text_match2:
            mon = month_names.get(text_match2.group(1).lower(), 0)
            day = int(text_match2.group(2))
            year = int(text_match2.group(3))
            if mon:
                return f"{year:04d}-{mon:02d}-{day:02d}"

        return value

    def _normalize_currency(self, value: str) -> float:
        """Extract numeric value from currency string."""
        return self._extract_number(value)

    def _extract_number(self, value: str) -> float:
        """Extract a number from a string, handling various formats."""
        cleaned = value.strip()
        for sym in self.CURRENCY_SYMBOLS:
            cleaned = cleaned.replace(sym, "")
        cleaned = re.sub(r"[A-Za-z]+", "", cleaned)
        cleaned = cleaned.replace(",", "").replace(" ", "").strip()

        cleaned = self._fullwidth_to_halfwidth(cleaned)

        match = re.search(r"-?[\d.]+", cleaned)
        if match:
            return float(match.group())
        raise ValueError(f"Cannot extract number from: {value}")

    def _fullwidth_to_halfwidth(self, text: str) -> str:
        """Convert fullwidth characters to halfwidth."""
        result = []
        for char in text:
            code = ord(char)
            if 0xFF01 <= code <= 0xFF5E:
                result.append(chr(code - 0xFEE0))
            elif code == 0x3000:
                result.append(" ")
            else:
                result.append(char)
        return "".join(result)
