#!/usr/bin/env python3
"""
Dataset Generation Script

Generates the full CanonExportBench dataset by:
1. Loading canonical tables
2. Applying perturbation engine to generate variants
3. Producing CSS + gold plan + gold export for each variant
4. Splitting into train/dev/test sets
5. Saving as JSONL files
"""

import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.css_serializer import CSSSerializer
from src.executor import PlanExecutor
from src.perturbation import PerturbationEngine
from src.verifier import ExportVerifier


DOMAIN_SCHEMA_MAP = {
    "ecommerce": "ecommerce_order_v1",
    "finance": "finance_transaction_v1",
    "logistics": "logistics_shipment_v1",
    "gov_stats": "gov_indicator_v1",
}


def load_canonical_tables(canonical_dir: str) -> dict:
    """Load all canonical tables organized by domain."""
    tables = {}
    base = Path(canonical_dir)

    for domain_dir in base.iterdir():
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name
        tables[domain] = []

        for json_file in sorted(domain_dir.glob("*[!_meta].json")):
            with open(json_file, "r", encoding="utf-8") as f:
                records = json.load(f)
            tables[domain].append({
                "table_id": json_file.stem,
                "records": records,
            })

    return tables


def load_schema(schema_id: str, schema_dir: str) -> dict:
    """Load a target schema by ID."""
    path = Path(schema_dir) / f"{schema_id}.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_samples_for_domain(
    domain: str,
    tables: list,
    schema: dict,
    engine: PerturbationEngine,
    css_serializer: CSSSerializer,
    executor: PlanExecutor,
    verifier: ExportVerifier,
    num_samples: int,
    difficulty_dist: dict,
) -> list:
    """Generate samples for a single domain."""
    samples = []
    formats = ["csv", "json", "jsonl"]

    for i in range(num_samples):
        table = random.choice(tables)
        records = table["records"]

        subset_size = min(len(records), random.randint(5, 30))
        subset = random.sample(records, subset_size)

        diff_rand = random.random()
        cumulative = 0.0
        difficulty = "medium"
        for diff, ratio in difficulty_dist.items():
            cumulative += ratio
            if diff_rand < cumulative:
                difficulty = diff
                break

        fmt = random.choice(formats)

        variant = engine.generate_variant(
            canonical_records=subset,
            target_schema=schema,
            difficulty=difficulty,
            seed=i * 7 + hash(domain) % 1000,
        )

        css = css_serializer.serialize_from_data(
            data=variant["source_data"],
            fmt=fmt,
            target_schema=schema,
            source_id=f"{domain}_{i:06d}",
        )

        gold_plan = variant["gold_plan"]
        gold_export = []
        validation = {}

        if gold_plan["decision"] == "export":
            exec_result = executor.execute(
                source_data=variant["source_data"],
                plan=gold_plan,
                target_schema=schema,
            )
            gold_export = exec_result["export_data"]

            if exec_result["execution_status"] != "failed":
                validation = verifier.verify(
                    export_data=gold_export,
                    target_schema=schema,
                )
            else:
                continue

            if validation.get("recommendation") == "reject" and gold_plan["decision"] == "export":
                continue

        sample = {
            "sample_id": f"{domain}_{i:06d}",
            "domain": domain,
            "source_format": fmt,
            "source_data": variant["source_data"],
            "target_schema": schema,
            "input_css": css,
            "gold_mapping": variant["gold_mapping"],
            "gold_plan": gold_plan,
            "gold_export": gold_export,
            "validation_result": validation,
            "abstain_labels": gold_plan.get("abstentions", []),
            "reject_label": gold_plan["decision"] == "reject",
            "difficulty": difficulty,
        }

        samples.append(sample)

    return samples


def split_dataset(samples: list, ratios: dict) -> dict:
    """Split samples into train/dev/test sets."""
    random.shuffle(samples)
    n = len(samples)

    splits = {}
    offset = 0
    for split_name, ratio in ratios.items():
        count = int(n * ratio)
        splits[split_name] = samples[offset:offset + count]
        offset += count

    if offset < n:
        splits["train"].extend(samples[offset:])

    return splits


def save_split(samples: list, output_path: str):
    """Save a dataset split as JSONL."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"  Saved {len(samples)} samples -> {output_path}")


def generate_sft_format(samples: list, output_path: str):
    """Convert benchmark samples to SFT training format."""
    system_prompt = (
        "You are a data transformation planner. "
        "Given source structural serialization and a target schema, "
        "output a valid JSON transformation plan. "
        "Do not output final data. Use only allowed actions. "
        "If a high-risk required field cannot be resolved, reject auto export."
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            sft = {
                "id": sample["sample_id"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": sample["input_css"]},
                    {"role": "assistant", "content": json.dumps(sample["gold_plan"], ensure_ascii=False)},
                ],
                "metadata": {
                    "domain": sample["domain"],
                    "format": sample["source_format"],
                    "difficulty": sample["difficulty"],
                    "reject_label": sample["reject_label"],
                },
            }
            f.write(json.dumps(sft, ensure_ascii=False) + "\n")

    print(f"  Saved SFT format: {len(samples)} samples -> {output_path}")


def main():
    print("=" * 60)
    print("  CanonExportBench Dataset Generation")
    print("=" * 60)

    random.seed(2024)

    config_dir = str(PROJECT_ROOT / "configs")
    schema_dir = os.path.join(config_dir, "schemas")
    canonical_dir = str(PROJECT_ROOT / "canonical_tables")
    output_dir = str(PROJECT_ROOT / "generated")

    samples_per_domain = int(sys.argv[1]) if len(sys.argv) > 1 else 200

    print(f"\n  Config: {samples_per_domain} samples per domain")
    print(f"  Total target: ~{samples_per_domain * 4} samples")

    tables = load_canonical_tables(canonical_dir)
    if not tables:
        print("\n  ERROR: No canonical tables found. Run generate_canonical_tables.py first!")
        return 1

    css_serializer = CSSSerializer()
    executor = PlanExecutor()
    verifier = ExportVerifier()

    difficulty_dist = {"easy": 0.3, "medium": 0.5, "hard": 0.2}
    all_samples = []

    for domain, schema_id in DOMAIN_SCHEMA_MAP.items():
        print(f"\n[Generating: {domain}]")

        if domain not in tables or not tables[domain]:
            print(f"  WARNING: No canonical tables for {domain}, skipping")
            continue

        schema = load_schema(schema_id, schema_dir)
        domain_config_path = os.path.join(config_dir, "domains", f"{domain}.yaml")

        engine = PerturbationEngine(
            domain_config_path=domain_config_path,
            perturbation_config_dir=os.path.join(config_dir, "perturbation"),
        )

        domain_samples = generate_samples_for_domain(
            domain=domain,
            tables=tables[domain],
            schema=schema,
            engine=engine,
            css_serializer=css_serializer,
            executor=executor,
            verifier=verifier,
            num_samples=samples_per_domain,
            difficulty_dist=difficulty_dist,
        )

        print(f"  Generated {len(domain_samples)} valid samples for {domain}")
        all_samples.extend(domain_samples)

    print(f"\n  Total samples generated: {len(all_samples)}")

    # Split dataset
    print("\n[Splitting dataset]")
    splits = split_dataset(all_samples, {
        "train": 0.7,
        "dev": 0.1,
        "test_random": 0.2,
    })

    for split_name, split_samples in splits.items():
        save_split(split_samples, os.path.join(output_dir, split_name, "benchmark.jsonl"))

    # Generate SFT format for train
    print("\n[Generating SFT training format]")
    generate_sft_format(
        splits["train"],
        os.path.join(output_dir, "train", "sft_train.jsonl"),
    )

    # Summary
    print("\n" + "=" * 60)
    print("  Dataset Generation Summary")
    print("=" * 60)
    for split_name, split_samples in splits.items():
        difficulties = {}
        domains = {}
        for s in split_samples:
            difficulties[s["difficulty"]] = difficulties.get(s["difficulty"], 0) + 1
            domains[s["domain"]] = domains.get(s["domain"], 0) + 1
        print(f"\n  {split_name}: {len(split_samples)} samples")
        print(f"    Difficulties: {difficulties}")
        print(f"    Domains: {domains}")

    print("\n  Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
