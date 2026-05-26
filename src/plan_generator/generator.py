"""
Gold Plan Generator

Produces complete training samples by combining:
- Canonical tables
- Perturbation engine (source variants + auto gold labels)
- CSS serializer (input representation)
- Executor (gold export generation)
- Verifier (validation)

This module orchestrates the full data generation pipeline.
"""

import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..css_serializer import CSSSerializer
from ..executor import PlanExecutor
from ..perturbation import PerturbationEngine
from ..verifier import ExportVerifier


class GoldPlanGenerator:
    """Orchestrates the complete sample generation pipeline."""

    def __init__(
        self,
        domain_config_path: str,
        perturbation_config_dir: str,
        schema_dir: str,
    ):
        self.perturbation_engine = PerturbationEngine(
            domain_config_path=domain_config_path,
            perturbation_config_dir=perturbation_config_dir,
        )
        self.css_serializer = CSSSerializer()
        self.executor = PlanExecutor()
        self.verifier = ExportVerifier()

        self.schemas = {}
        schema_path = Path(schema_dir)
        for schema_file in schema_path.glob("*.json"):
            with open(schema_file, "r", encoding="utf-8") as f:
                schema = json.load(f)
                self.schemas[schema["schema_id"]] = schema

    def generate_sample(
        self,
        canonical_records: List[Dict],
        schema_id: str,
        domain: str,
        difficulty: str = "medium",
        source_format: str = "csv",
        sample_id: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Optional[Dict]:
        """
        Generate a single complete training/benchmark sample.

        Returns None if the generated sample fails quality checks.
        """
        if schema_id not in self.schemas:
            raise ValueError(f"Unknown schema: {schema_id}")

        target_schema = self.schemas[schema_id]
        sid = sample_id or f"{domain}_{uuid.uuid4().hex[:8]}"

        variant = self.perturbation_engine.generate_variant(
            canonical_records=canonical_records,
            target_schema=target_schema,
            difficulty=difficulty,
            seed=seed,
        )

        source_data = variant["source_data"]
        gold_mapping = variant["gold_mapping"]
        gold_plan = variant["gold_plan"]

        css = self.css_serializer.serialize_from_data(
            data=source_data,
            fmt=source_format,
            target_schema=target_schema,
            source_id=sid,
        )

        if gold_plan["decision"] == "export":
            exec_result = self.executor.execute(
                source_data=source_data,
                plan=gold_plan,
                target_schema=target_schema,
            )
            gold_export = exec_result["export_data"]

            if exec_result["execution_status"] == "failed":
                return None

            verification = self.verifier.verify(
                export_data=gold_export,
                target_schema=target_schema,
            )

            if verification["recommendation"] == "reject" and gold_plan["decision"] == "export":
                return None
        else:
            gold_export = []
            verification = {"schema_valid": False, "recommendation": "reject"}

        reject_label = gold_plan["decision"] == "reject"

        sample = {
            "sample_id": sid,
            "domain": domain,
            "source_format": source_format,
            "source_data": source_data,
            "target_schema": target_schema,
            "input_css": css,
            "gold_mapping": gold_mapping,
            "gold_plan": gold_plan,
            "gold_export": gold_export,
            "validation_result": verification,
            "abstain_labels": gold_plan.get("abstentions", []),
            "reject_label": reject_label,
            "difficulty": difficulty,
            "metadata": variant["metadata"],
        }

        return sample

    def generate_sft_sample(self, sample: Dict) -> Dict:
        """Convert a benchmark sample to SFT training format."""
        system_prompt = (
            "You are a data transformation planner. "
            "Given source structural serialization and a target schema, "
            "output a valid JSON transformation plan. "
            "Do not output final data. Use only allowed actions. "
            "If a high-risk required field cannot be resolved, reject auto export."
        )

        user_content = sample["input_css"]

        assistant_content = json.dumps(sample["gold_plan"], ensure_ascii=False, indent=None)

        return {
            "id": sample["sample_id"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ],
            "metadata": {
                "domain": sample["domain"],
                "format": sample["source_format"],
                "difficulty": sample["difficulty"],
                "reject_label": sample["reject_label"],
            },
        }

    def generate_dataset(
        self,
        canonical_tables: Dict[str, List[Dict]],
        schema_mapping: Dict[str, str],
        num_samples: int = 1000,
        difficulty_distribution: Optional[Dict[str, float]] = None,
        output_dir: Optional[str] = None,
    ) -> List[Dict]:
        """
        Generate a full dataset from multiple canonical tables.

        Args:
            canonical_tables: Dict mapping table_id -> list of records
            schema_mapping: Dict mapping table_id -> schema_id
            num_samples: Total number of samples to generate
            difficulty_distribution: Dict of difficulty -> ratio
            output_dir: If provided, save samples to this directory
        """
        if difficulty_distribution is None:
            difficulty_distribution = {"easy": 0.3, "medium": 0.5, "hard": 0.2}

        samples = []
        table_ids = list(canonical_tables.keys())
        formats = ["csv", "json", "jsonl", "excel"]

        samples_per_table = max(1, num_samples // len(table_ids))

        for table_id in table_ids:
            records = canonical_tables[table_id]
            schema_id = schema_mapping[table_id]
            domain = self.schemas[schema_id]["domain"]

            for i in range(samples_per_table):
                diff_rand = random.random()
                cumulative = 0.0
                difficulty = "medium"
                for diff, ratio in difficulty_distribution.items():
                    cumulative += ratio
                    if diff_rand < cumulative:
                        difficulty = diff
                        break

                fmt = random.choice(formats)
                sample = self.generate_sample(
                    canonical_records=records,
                    schema_id=schema_id,
                    domain=domain,
                    difficulty=difficulty,
                    source_format=fmt,
                    seed=i,
                )

                if sample:
                    samples.append(sample)

                if len(samples) >= num_samples:
                    break

            if len(samples) >= num_samples:
                break

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            benchmark_path = os.path.join(output_dir, "benchmark.jsonl")
            sft_path = os.path.join(output_dir, "sft_train.jsonl")

            with open(benchmark_path, "w", encoding="utf-8") as f:
                for sample in samples:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

            with open(sft_path, "w", encoding="utf-8") as f:
                for sample in samples:
                    sft_sample = self.generate_sft_sample(sample)
                    f.write(json.dumps(sft_sample, ensure_ascii=False) + "\n")

        return samples


import random
