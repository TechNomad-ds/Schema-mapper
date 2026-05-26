"""
Constrained JSON Decoding

Ensures LM outputs are always valid JSON transformation plans by:
1. Extracting JSON from raw text (handling markdown blocks, etc.)
2. Validating action names against allowed action space
3. Ensuring field names come from target schema or source CSS
4. Post-processing invalid outputs with repair heuristics
"""

import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set


ALLOWED_ACTIONS = {
    "MAP_FIELD", "DROP_FIELD", "INFER_TYPE", "NORMALIZE_VALUE",
    "CONVERT_UNIT", "ENUM_MAP", "SPLIT_FIELD", "MERGE_FIELDS",
    "FLATTEN_PATH", "JOIN_SOURCES", "FILL_DEFAULT", "ABSTAIN",
    "REJECT_AUTO_EXPORT",
}

ALLOWED_DECISIONS = {"export", "reject"}

NORMALIZE_OPS = {
    "date_to_iso", "currency_to_number", "strip_whitespace",
    "to_lowercase", "fullwidth_to_halfwidth",
}

ABSTAIN_REASONS = {
    "ambiguous_date_format", "currency_ambiguous", "ambiguous_enum_code",
    "missing_required_field", "conflicting_high_risk_values",
    "insufficient_evidence", "unknown_unit", "unparseable_value",
    "multi_source_conflict",
}


class ConstrainedDecoder:
    """Post-hoc constrained decoding and repair for LM plan outputs."""

    def __init__(self, target_schema: Dict, source_fields: Optional[List[str]] = None):
        self.target_schema = target_schema
        self.target_field_names = {f["name"] for f in target_schema.get("fields", [])}
        self.source_fields = set(source_fields) if source_fields else set()

    def decode_and_validate(self, raw_output: str) -> Dict:
        """Parse and validate raw LM output into a valid plan."""
        plan = self._extract_json(raw_output)
        if plan is None:
            return self._fallback_plan()
        plan = self._validate_structure(plan)
        plan = self._validate_actions(plan)
        plan = self._validate_fields(plan)
        return plan

    def _extract_json(self, raw: str) -> Optional[Dict]:
        raw = raw.strip()
        code_block = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
        if code_block:
            raw = code_block.group(1).strip()
        for start in range(len(raw)):
            if raw[start] == "{":
                depth = 0
                for end in range(start, len(raw)):
                    if raw[end] == "{":
                        depth += 1
                    elif raw[end] == "}":
                        depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(raw[start:end + 1])
                        except json.JSONDecodeError:
                            break
                break
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        return self._repair_json(raw)

    def _repair_json(self, raw: str) -> Optional[Dict]:
        raw = raw.strip()
        if not raw.startswith("{"):
            raw = "{" + raw
        if not raw.endswith("}"):
            raw = raw + "}"
        raw = re.sub(r",\s*}", "}", raw)
        raw = re.sub(r",\s*]", "]", raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _validate_structure(self, plan: Dict) -> Dict:
        if "decision" not in plan:
            plan["decision"] = "export"
        if plan["decision"] not in ALLOWED_DECISIONS:
            plan["decision"] = "export"
        if "actions" not in plan or not isinstance(plan["actions"], list):
            plan["actions"] = []
        if "abstentions" not in plan:
            plan["abstentions"] = []
        if "reject" not in plan:
            plan["reject"] = None
        if plan["decision"] == "reject" and plan["reject"] is None:
            plan["reject"] = {"reason": "required_high_risk_field_unresolved", "fields": []}
        return plan

    def _validate_actions(self, plan: Dict) -> Dict:
        valid_actions = []
        for action in plan["actions"]:
            if not isinstance(action, dict):
                continue
            act_type = action.get("action", "")
            if act_type not in ALLOWED_ACTIONS:
                continue
            if act_type == "NORMALIZE_VALUE":
                op = action.get("op", "")
                if op and op not in NORMALIZE_OPS:
                    action["op"] = "strip_whitespace"
            if act_type == "ABSTAIN":
                reason = action.get("reason", "")
                if reason not in ABSTAIN_REASONS:
                    action["reason"] = "insufficient_evidence"
            if "confidence" in action:
                try:
                    action["confidence"] = max(0.0, min(1.0, float(action["confidence"])))
                except (ValueError, TypeError):
                    action["confidence"] = 0.5
            valid_actions.append(action)
        plan["actions"] = valid_actions
        return plan

    def _validate_fields(self, plan: Dict) -> Dict:
        for action in plan["actions"]:
            target = action.get("target", "")
            if target and target not in self.target_field_names:
                closest = self._find_closest(target, self.target_field_names)
                if closest:
                    action["target"] = closest
            if action.get("action") in ("NORMALIZE_VALUE", "ENUM_MAP", "CONVERT_UNIT"):
                field = action.get("field", "")
                if field and field not in self.target_field_names:
                    closest = self._find_closest(field, self.target_field_names)
                    if closest:
                        action["field"] = closest
        return plan

    def _find_closest(self, name: str, candidates: Set[str]) -> Optional[str]:
        if not candidates:
            return None
        best_match = None
        best_score = 0.0
        for c in candidates:
            score = SequenceMatcher(None, name.lower(), c.lower()).ratio()
            if score > best_score:
                best_score = score
                best_match = c
        return best_match if best_score > 0.6 else None

    def _fallback_plan(self) -> Dict:
        return {
            "decision": "reject",
            "actions": [],
            "abstentions": [],
            "reject": {"reason": "unparseable_plan_output", "fields": []},
        }

    @staticmethod
    def batch_decode(raw_outputs: List[str], target_schema: Dict,
                     source_fields_list: Optional[List[List[str]]] = None) -> List[Dict]:
        results = []
        for i, raw in enumerate(raw_outputs):
            src_fields = source_fields_list[i] if source_fields_list else None
            decoder = ConstrainedDecoder(target_schema, src_fields)
            results.append(decoder.decode_and_validate(raw))
        return results
