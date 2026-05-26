"""
Verifier Reranking (Best-of-N)

Generates N candidate plans, executes each through executor + verifier,
and selects the best plan based on verification scores.
"""

from typing import Any, Dict, List, Optional, Tuple

from ..executor import PlanExecutor
from ..verifier import ExportVerifier


class VerifierReranker:
    """Select the best plan from N candidates using verifier scores."""

    def __init__(self, target_schema: Dict):
        self.target_schema = target_schema
        self.executor = PlanExecutor()
        self.verifier = ExportVerifier()

    def rerank(self, candidate_plans: List[Dict], source_data: List[Dict]) -> Tuple[Dict, Dict]:
        """
        Rerank N candidate plans and select the best one.
        Returns: (best_plan, verification_result)
        """
        scored = []
        for plan in candidate_plans:
            score, verif = self._score_plan(plan, source_data)
            scored.append((score, plan, verif))

        scored.sort(key=lambda x: x[0], reverse=True)

        if not scored:
            reject_plan = {"decision": "reject", "actions": [], "abstentions": [],
                           "reject": {"reason": "no_valid_candidate", "fields": []}}
            return reject_plan, {"schema_valid": False, "recommendation": "reject"}

        best_score, best_plan, best_verif = scored[0]
        if best_score <= 0:
            reject_plan = {"decision": "reject", "actions": [], "abstentions": [],
                           "reject": {"reason": "all_candidates_failed", "fields": []}}
            return reject_plan, best_verif

        return best_plan, best_verif

    def _score_plan(self, plan: Dict, source_data: List[Dict]) -> Tuple[float, Dict]:
        if plan.get("decision") == "reject":
            return -0.5, {"schema_valid": False, "recommendation": "reject"}

        try:
            exec_result = self.executor.execute(
                source_data=source_data, plan=plan, target_schema=self.target_schema)
        except Exception:
            return -1.0, {"schema_valid": False, "recommendation": "reject"}

        if exec_result["execution_status"] == "failed":
            return -1.0, {"schema_valid": False, "recommendation": "reject"}

        export_data = exec_result["export_data"]
        if not export_data:
            return -0.5, {"schema_valid": False, "recommendation": "reject"}

        verification = self.verifier.verify(export_data=export_data, target_schema=self.target_schema)
        score = self._compute_score(verification, plan)
        return score, verification

    def _compute_score(self, verification: Dict, plan: Dict) -> float:
        score = 0.0
        if verification.get("schema_valid"):
            score += 3.0
        if verification.get("constraint_valid"):
            score += 3.0
        score -= verification.get("error_count", 0) * 2.0
        score -= verification.get("warning_count", 0) * 0.5

        coverage = verification.get("field_coverage", {})
        if coverage:
            score += (sum(coverage.values()) / len(coverage)) * 2.0

        actions = plan.get("actions", [])
        confs = [a.get("confidence", 0.5) for a in actions if "confidence" in a]
        if confs:
            score += sum(confs) / len(confs)

        rec = verification.get("recommendation", "reject")
        score += {"accept": 2.0, "accept_with_warnings": 1.0,
                  "partial_reject": -1.0, "reject": -3.0}.get(rec, 0)
        return score
