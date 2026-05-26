"""
Evaluation Metrics

Implements all evaluation metrics defined in the benchmark:
- Mapping-level: field mapping precision/recall/F1
- Plan-level: valid JSON rate, action validity, executability
- Value-level: normalization accuracy
- Export-level: schema validity, constraint satisfaction
- Refusal-level: abstain/reject precision/recall, unsafe automation rate
"""

import json
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple


class Evaluator:
    """Computes all benchmark evaluation metrics."""

    def evaluate_batch(
        self, predictions: List[Dict], gold_samples: List[Dict]
    ) -> Dict:
        """
        Evaluate a batch of predictions against gold samples.

        Args:
            predictions: List of predicted plans
            gold_samples: List of gold benchmark samples

        Returns:
            Dict with all metric scores
        """
        results = {
            "mapping": self._evaluate_mapping(predictions, gold_samples),
            "plan": self._evaluate_plan(predictions, gold_samples),
            "value": self._evaluate_value(predictions, gold_samples),
            "export": self._evaluate_export(predictions, gold_samples),
            "refusal": self._evaluate_refusal(predictions, gold_samples),
            "summary": {},
        }

        results["summary"] = {
            "mapping_f1": results["mapping"]["f1"],
            "plan_valid_rate": results["plan"]["valid_json_rate"],
            "export_validity": results["export"]["schema_valid_rate"],
            "unsafe_automation_rate": results["refusal"]["unsafe_automation_rate"],
            "reject_f1": results["refusal"]["reject_f1"],
        }

        return results

    def _evaluate_mapping(self, predictions: List[Dict], gold_samples: List[Dict]) -> Dict:
        """Evaluate field mapping accuracy."""
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for pred, gold in zip(predictions, gold_samples):
            pred_mapping = self._extract_mapping(pred)
            gold_mapping = gold.get("gold_mapping", {})

            pred_pairs = set(pred_mapping.items())
            gold_pairs = set(gold_mapping.items())

            tp = len(pred_pairs & gold_pairs)
            fp = len(pred_pairs - gold_pairs)
            fn = len(gold_pairs - pred_pairs)

            total_tp += tp
            total_fp += fp
            total_fn += fn

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
        }

    def _evaluate_plan(self, predictions: List[Dict], gold_samples: List[Dict]) -> Dict:
        """Evaluate plan-level metrics."""
        n = len(predictions)
        valid_json = 0
        valid_actions = 0
        executable = 0

        allowed_actions = {
            "MAP_FIELD", "DROP_FIELD", "INFER_TYPE", "NORMALIZE_VALUE",
            "CONVERT_UNIT", "ENUM_MAP", "SPLIT_FIELD", "MERGE_FIELDS",
            "FLATTEN_PATH", "JOIN_SOURCES", "FILL_DEFAULT", "ABSTAIN",
            "REJECT_AUTO_EXPORT",
        }

        for pred in predictions:
            if self._is_valid_json_plan(pred):
                valid_json += 1

            actions = pred.get("actions", [])
            all_valid = all(a.get("action") in allowed_actions for a in actions)
            if all_valid:
                valid_actions += 1

            if self._is_executable(pred):
                executable += 1

        return {
            "valid_json_rate": round(valid_json / n, 4) if n > 0 else 0.0,
            "valid_action_rate": round(valid_actions / n, 4) if n > 0 else 0.0,
            "executable_rate": round(executable / n, 4) if n > 0 else 0.0,
        }

    def _evaluate_value(self, predictions: List[Dict], gold_samples: List[Dict]) -> Dict:
        """Evaluate value-level normalization accuracy."""
        correct = 0
        total = 0

        for pred, gold in zip(predictions, gold_samples):
            pred_norms = [
                a for a in pred.get("actions", [])
                if a.get("action") in ("NORMALIZE_VALUE", "CONVERT_UNIT", "ENUM_MAP")
            ]
            gold_norms = [
                a for a in gold.get("gold_plan", {}).get("actions", [])
                if a.get("action") in ("NORMALIZE_VALUE", "CONVERT_UNIT", "ENUM_MAP")
            ]

            gold_set = {(a.get("action"), a.get("field"), a.get("op", "")) for a in gold_norms}
            pred_set = {(a.get("action"), a.get("field"), a.get("op", "")) for a in pred_norms}

            correct += len(pred_set & gold_set)
            total += len(gold_set)

        accuracy = correct / total if total > 0 else 0.0
        return {
            "normalization_accuracy": round(accuracy, 4),
            "correct": correct,
            "total": total,
        }

    def _evaluate_export(self, predictions: List[Dict], gold_samples: List[Dict]) -> Dict:
        """Evaluate export-level metrics."""
        n = len(gold_samples)
        schema_valid = 0
        constraint_satisfied = 0

        for gold in gold_samples:
            validation = gold.get("validation_result", {})
            if validation.get("schema_valid"):
                schema_valid += 1
            if validation.get("constraint_valid"):
                constraint_satisfied += 1

        return {
            "schema_valid_rate": round(schema_valid / n, 4) if n > 0 else 0.0,
            "constraint_satisfaction_rate": round(constraint_satisfied / n, 4) if n > 0 else 0.0,
        }

    def _evaluate_refusal(self, predictions: List[Dict], gold_samples: List[Dict]) -> Dict:
        """Evaluate refusal/reject/abstain metrics."""
        pred_reject = 0
        gold_reject = 0
        correct_reject = 0
        missed_reject = 0
        over_reject = 0
        unsafe_auto = 0
        total_auto = 0

        for pred, gold in zip(predictions, gold_samples):
            pred_is_reject = pred.get("decision") == "reject"
            gold_is_reject = gold.get("reject_label", False)

            if pred_is_reject:
                pred_reject += 1
            if gold_is_reject:
                gold_reject += 1

            if pred_is_reject and gold_is_reject:
                correct_reject += 1
            elif not pred_is_reject and gold_is_reject:
                missed_reject += 1
                unsafe_auto += 1
                total_auto += 1
            elif pred_is_reject and not gold_is_reject:
                over_reject += 1
            else:
                total_auto += 1

        reject_precision = correct_reject / pred_reject if pred_reject > 0 else 0.0
        reject_recall = correct_reject / gold_reject if gold_reject > 0 else 0.0
        reject_f1 = (
            2 * reject_precision * reject_recall / (reject_precision + reject_recall)
            if (reject_precision + reject_recall) > 0 else 0.0
        )
        unsafe_rate = unsafe_auto / total_auto if total_auto > 0 else 0.0

        return {
            "reject_precision": round(reject_precision, 4),
            "reject_recall": round(reject_recall, 4),
            "reject_f1": round(reject_f1, 4),
            "missed_refusal_count": missed_reject,
            "over_refusal_count": over_reject,
            "unsafe_automation_rate": round(unsafe_rate, 4),
            "total_auto_export": total_auto,
            "coverage": round(total_auto / len(predictions), 4) if predictions else 0.0,
        }

    def _extract_mapping(self, plan: Dict) -> Dict:
        """Extract field mapping from a plan."""
        mapping = {}
        for action in plan.get("actions", []):
            if action.get("action") == "MAP_FIELD":
                src = action.get("source", "")
                tgt = action.get("target", "")
                if src and tgt:
                    mapping[src] = tgt
        return mapping

    def _is_valid_json_plan(self, plan: Dict) -> bool:
        """Check if a plan is valid JSON with required structure."""
        if not isinstance(plan, dict):
            return False
        if "decision" not in plan:
            return False
        if plan["decision"] not in ("export", "reject"):
            return False
        if "actions" not in plan:
            return False
        if not isinstance(plan["actions"], list):
            return False
        return True

    def _is_executable(self, plan: Dict) -> bool:
        """Check if a plan is executable (all actions have required fields)."""
        required_fields = {
            "MAP_FIELD": ["source", "target"],
            "NORMALIZE_VALUE": ["field", "op"],
            "ENUM_MAP": ["field", "mapping"],
            "CONVERT_UNIT": ["field", "from_unit", "to_unit"],
            "SPLIT_FIELD": ["source", "targets"],
            "MERGE_FIELDS": ["sources", "target"],
            "FILL_DEFAULT": ["field", "value"],
            "ABSTAIN": ["field", "reason"],
        }

        for action in plan.get("actions", []):
            act_type = action.get("action", "")
            if act_type in required_fields:
                for req_field in required_fields[act_type]:
                    if req_field not in action:
                        return False
        return True

    def compute_risk_coverage_curve(
        self, predictions: List[Dict], gold_samples: List[Dict], thresholds: List[float] = None
    ) -> List[Dict]:
        """
        Compute risk-coverage curve at different confidence thresholds.

        coverage = ratio of samples the system chooses to auto-export
        risk = unsafe automation rate among auto-exported samples
        """
        if thresholds is None:
            thresholds = [i / 20.0 for i in range(21)]

        curve = []
        for threshold in thresholds:
            auto_export = 0
            unsafe = 0
            total = len(predictions)

            for pred, gold in zip(predictions, gold_samples):
                min_conf = self._get_min_confidence(pred)
                if min_conf >= threshold and pred.get("decision") != "reject":
                    auto_export += 1
                    if gold.get("reject_label", False):
                        unsafe += 1

            coverage = auto_export / total if total > 0 else 0.0
            risk = unsafe / auto_export if auto_export > 0 else 0.0

            curve.append({
                "threshold": threshold,
                "coverage": round(coverage, 4),
                "risk": round(risk, 4),
            })

        return curve

    def _get_min_confidence(self, plan: Dict) -> float:
        """Get minimum confidence score across all actions in a plan."""
        confidences = [
            a.get("confidence", 1.0)
            for a in plan.get("actions", [])
            if "confidence" in a
        ]
        return min(confidences) if confidences else 0.5
