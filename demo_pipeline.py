#!/usr/bin/env python3
"""
End-to-End Demo Pipeline

Demonstrates the full CanonExportBench pipeline:
1. Create a canonical table
2. Generate perturbed variants with gold labels
3. Serialize to CSS
4. Execute the gold plan
5. Verify the export
6. Evaluate metrics
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.css_serializer import CSSSerializer
from src.executor import PlanExecutor
from src.verifier import ExportVerifier
from src.perturbation import PerturbationEngine
from src.evaluation import Evaluator


def create_sample_canonical_table():
    """Create a sample canonical table for e-commerce orders."""
    return [
        {
            "order_id": "O001",
            "customer_name": "张三",
            "customer_phone": "13800000001",
            "order_date": "2024-01-03",
            "item_name": "机械键盘",
            "quantity": 2,
            "amount": 399.00,
            "currency": "CNY",
            "status": "paid",
        },
        {
            "order_id": "O002",
            "customer_name": "李四",
            "customer_phone": "13900000002",
            "order_date": "2024-01-04",
            "item_name": "无线鼠标",
            "quantity": 1,
            "amount": 129.00,
            "currency": "CNY",
            "status": "shipped",
        },
        {
            "order_id": "O003",
            "customer_name": "王五",
            "customer_phone": "13700000003",
            "order_date": "2024-01-05",
            "item_name": "显示器",
            "quantity": 1,
            "amount": 2499.00,
            "currency": "CNY",
            "status": "pending",
        },
        {
            "order_id": "O004",
            "customer_name": "赵六",
            "customer_phone": "13600000004",
            "order_date": "2024-01-06",
            "item_name": "USB集线器",
            "quantity": 3,
            "amount": 88.50,
            "currency": "CNY",
            "status": "cancelled",
        },
        {
            "order_id": "O005",
            "customer_name": "孙七",
            "customer_phone": "13500000005",
            "order_date": "2024-01-07",
            "item_name": "笔记本支架",
            "quantity": 1,
            "amount": 159.00,
            "currency": "CNY",
            "status": "refunded",
        },
    ]


def load_target_schema():
    """Load the e-commerce order target schema."""
    schema_path = os.path.join(
        os.path.dirname(__file__), "configs", "schemas", "ecommerce_order_v1.json"
    )
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 70)
    print("  CanonExportBench - End-to-End Pipeline Demo")
    print("=" * 70)

    # Step 1: Load canonical table and schema
    print("\n[Step 1] Loading canonical table and target schema...")
    canonical_records = create_sample_canonical_table()
    target_schema = load_target_schema()
    print(f"  Canonical records: {len(canonical_records)}")
    print(f"  Target schema: {target_schema['schema_id']} ({len(target_schema['fields'])} fields)")

    # Step 2: Generate perturbed variant
    print("\n[Step 2] Generating perturbed source variant...")
    config_dir = os.path.join(os.path.dirname(__file__), "configs")
    engine = PerturbationEngine(
        domain_config_path=os.path.join(config_dir, "domains", "ecommerce.yaml"),
        perturbation_config_dir=os.path.join(config_dir, "perturbation"),
    )

    variant = engine.generate_variant(
        canonical_records=canonical_records,
        target_schema=target_schema,
        difficulty="medium",
        seed=42,
    )

    print(f"  Perturbations applied: {variant['metadata']['perturbations_applied']}")
    print(f"  Gold mapping entries: {len(variant['gold_mapping'])}")
    print(f"  Gold plan actions: {len(variant['gold_plan']['actions'])}")
    print(f"  Decision: {variant['gold_plan']['decision']}")

    # Step 3: Serialize to CSS
    print("\n[Step 3] Generating CSS intermediate representation...")
    css_serializer = CSSSerializer()
    css = css_serializer.serialize_from_data(
        data=variant["source_data"],
        fmt="csv",
        target_schema=target_schema,
        source_id="demo_001",
    )
    print(f"  CSS length: {len(css)} chars")
    print("  --- CSS Preview (first 500 chars) ---")
    print(css[:500])
    print("  ...")

    # Step 4: Execute the gold plan
    print("\n[Step 4] Executing transformation plan...")
    executor = PlanExecutor()
    exec_result = executor.execute(
        source_data=variant["source_data"],
        plan=variant["gold_plan"],
        target_schema=target_schema,
    )
    print(f"  Execution status: {exec_result['execution_status']}")
    print(f"  Exported records: {len(exec_result['export_data'])}")
    print(f"  Errors: {len(exec_result['execution_errors'])}")

    if exec_result["export_data"]:
        print("  --- First exported record ---")
        print(f"  {json.dumps(exec_result['export_data'][0], ensure_ascii=False, indent=2)}")

    # Step 5: Verify the export
    print("\n[Step 5] Verifying export against target schema...")
    verifier = ExportVerifier()
    verification = verifier.verify(
        export_data=exec_result["export_data"],
        target_schema=target_schema,
    )
    print(f"  Schema valid: {verification['schema_valid']}")
    print(f"  Constraint valid: {verification['constraint_valid']}")
    print(f"  Recommendation: {verification['recommendation']}")
    print(f"  Errors: {verification['error_count']}, Warnings: {verification['warning_count']}")
    if verification["errors"]:
        print(f"  First error: {verification['errors'][0]}")

    # Step 6: Evaluate metrics (simulating predictions = gold)
    print("\n[Step 6] Computing evaluation metrics (gold vs gold as sanity check)...")
    evaluator = Evaluator()
    predictions = [variant["gold_plan"]]
    gold_samples = [{
        "gold_mapping": variant["gold_mapping"],
        "gold_plan": variant["gold_plan"],
        "validation_result": verification,
        "reject_label": variant["gold_plan"]["decision"] == "reject",
    }]

    metrics = evaluator.evaluate_batch(predictions, gold_samples)
    print(f"  Mapping F1: {metrics['mapping']['f1']}")
    print(f"  Plan valid rate: {metrics['plan']['valid_json_rate']}")
    print(f"  Export validity: {metrics['export']['schema_valid_rate']}")

    # Step 7: Generate SFT training sample
    print("\n[Step 7] Generating SFT training sample format...")
    sample = {
        "sample_id": "ecommerce_demo_001",
        "domain": "ecommerce",
        "source_format": "csv",
        "input_css": css,
        "gold_plan": variant["gold_plan"],
        "reject_label": variant["gold_plan"]["decision"] == "reject",
        "difficulty": "medium",
    }

    system_prompt = (
        "You are a data transformation planner. "
        "Given source structural serialization and a target schema, "
        "output a valid JSON transformation plan."
    )

    sft_sample = {
        "id": sample["sample_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": css},
            {"role": "assistant", "content": json.dumps(variant["gold_plan"], ensure_ascii=False)},
        ],
    }
    print(f"  SFT sample ID: {sft_sample['id']}")
    print(f"  Messages: {len(sft_sample['messages'])}")
    print(f"  User message length: {len(sft_sample['messages'][1]['content'])} chars")
    print(f"  Assistant message length: {len(sft_sample['messages'][2]['content'])} chars")

    print("\n" + "=" * 70)
    print("  Pipeline demo completed successfully!")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
