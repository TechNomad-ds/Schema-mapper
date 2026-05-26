# CanonExportBench - Verified Auto-Export of Weakly Structured Data

> 面向弱结构化数据的拒绝感知可验证自动导出

## Project Overview

Given weakly-structured source data and a target schema, a small language model generates an executable transformation plan. A deterministic executor performs the conversion, a verifier checks export results, and the system refuses to auto-export in high-risk or uncertain scenarios.

## Architecture

```
Source Data → CSS Serializer → Small LM (Plan) → Executor → Verifier → Export/Reject
```

## Directory Structure

```
configs/          - Domain configs, schemas, perturbation rules
raw_data/         - Downloaded public datasets
canonical_tables/ - Clean base tables per domain
generated/        - Generated train/dev/test splits
src/              - Core source code
  css_serializer/ - Compact Structural Serialization generator
  executor/       - Deterministic plan executor
  verifier/       - Export validation against schema
  perturbation/   - Source data variant generator
  plan_generator/ - Gold plan & dataset generation pipeline
  evaluation/     - Benchmark evaluation metrics
models/           - Trained model checkpoints
experiments/      - Experiment results and ablations
reports/          - Data cards, benchmark cards, results
```

## Quick Start

```bash
pip install -r requirements.txt
python demo_pipeline.py
```

## Domains (Phase 1)

| Domain | Schema | Description |
|--------|--------|-------------|
| ecommerce | ecommerce_order_v1 | E-commerce order export |
| finance | finance_transaction_v1 | Financial transactions |
| logistics | logistics_shipment_v1 | Logistics shipments |
| gov_stats | gov_indicator_v1 | Government statistics |

## Key Metrics

- Field Mapping F1
- Export Validity Rate
- Unsafe Automation Rate
- Risk-Coverage Curve
- Reject Precision/Recall
