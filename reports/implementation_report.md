# CanonExportBench 实施报告

**日期**: 2026-05-19  
**阶段**: 第一期基础架构搭建 + 初版数据集生成

---

## 1. 方案评估结论

GPT 生成的方案整体**合理且全面**，技术路线清晰，以下是关键判断：

| 维度 | 评价 | 说明 |
|------|------|------|
| 架构设计 | ✅ 合理 | plan-then-execute + verifier 三段式可审计 |
| 数据构造思路 | ✅ 精妙 | 扰动自动保存 gold label，避免大量人工标注 |
| 评测设计 | ✅ 全面 | 多种 holdout 策略真正测试泛化能力 |
| 风险控制 | ✅ 到位 | abstain/reject + risk-coverage 有真实工程价值 |
| 范围控制 | ✅ 合理 | 明确了第一期/第二期边界 |
| 时间线 | ⚠️ 偏乐观 | 18周对小团队偏紧，建议先2个domain跑通闭环 |
| 模型选择 | ⚠️ 需验证 | 1.5B+50k SFT效果存疑，建议3B起步 |

---

## 2. 已完成工作清单

### 2.1 项目结构搭建

按照方案第5节完整创建了目录结构：

```
Schema-mapper/
├── configs/
│   ├── domains/          # 4 个域配置 (ecommerce, finance, logistics, gov_stats)
│   ├── schemas/          # 4 个 canonical schema JSON
│   └── perturbation/     # 3 个扰动配置 (schema_noise, value_noise, source_noise)
├── raw_data/             # 8 个数据源目录 (gittables, sotab, wdc_smb, etc.)
├── canonical_tables/     # 4 个域的 canonical table
│   ├── ecommerce/        # 5 张表, 786 条记录
│   ├── finance/          # 5 张表, 588 条记录
│   ├── logistics/        # 5 张表, 677 条记录
│   └── gov_stats/        # 5 张表, 619 条记录
├── generated/            # 生成的数据集
│   ├── train/            # 1341 条训练样本
│   ├── dev/              # 191 条开发样本
│   └── test_random/      # 383 条测试样本
├── src/                  # 核心源代码
│   ├── css_serializer/   # CSS 中间表示生成器
│   ├── executor/         # 确定性 Plan 执行器
│   ├── verifier/         # 导出数据验证器
│   ├── perturbation/     # 扰动生成引擎
│   ├── plan_generator/   # Gold Plan 生成器
│   └── evaluation/       # 评测指标计算
├── scripts/              # 脚本
│   ├── generate_canonical_tables.py
│   └── generate_dataset.py
├── demo_pipeline.py      # 端到端演示
├── requirements.txt
└── README.md
```

### 2.2 核心模块实现

| 模块 | 文件 | 功能 | 状态 |
|------|------|------|------|
| CSS Serializer | `src/css_serializer/serializer.py` | 读取 CSV/Excel/JSON/JSONL 生成紧凑结构化表示 | ✅ 完成 |
| Plan Executor | `src/executor/executor.py` | 确定性执行 transformation plan | ✅ 完成 |
| Export Verifier | `src/verifier/verifier.py` | 校验导出结果是否满足 schema 约束 | ✅ 完成 |
| Perturbation Engine | `src/perturbation/engine.py` | 生成多种扰动变体并自动记录 gold label | ✅ 完成 |
| Gold Plan Generator | `src/plan_generator/generator.py` | 编排完整数据生成 pipeline | ✅ 完成 |
| Evaluator | `src/evaluation/metrics.py` | 计算所有 benchmark 评测指标 | ✅ 完成 |

### 2.3 Canonical Schema 定义

共定义 4 个 domain 的标准 schema：

| Schema ID | Domain | Fields | 核心约束 |
|-----------|--------|--------|----------|
| ecommerce_order_v1 | ecommerce | 9 | order_id unique, amount>=0, status enum |
| finance_transaction_v1 | finance | 9 | txn_id unique, amount>=0, category enum |
| logistics_shipment_v1 | logistics | 9 | shipment_id unique, status enum |
| gov_indicator_v1 | gov_stats | 7 | year range, indicator_value required |

### 2.4 域配置 (field_aliases + enum_aliases)

每个域配置了完整的字段别名词典：
- 支持 zh_cn / zh_tw / en 三种语言
- 每个字段平均 5-8 个别名变体
- 枚举字段有完整的中英文映射

### 2.5 扰动配置

| 配置文件 | 覆盖的扰动类型 |
|----------|---------------|
| schema_noise.yaml | 字段别名、表头缺失、字段顺序打乱、字段缺失、字段合并/拆分 |
| value_noise.yaml | 日期格式变化、金额格式变化、枚举映射、单位换算、字符噪声 |
| source_noise.yaml | 格式变换、多源拆分、冲突注入、语义漂移 |

### 2.6 初版数据集生成

**数据集统计**:

| Split | 样本数 | Easy | Medium | Hard |
|-------|--------|------|--------|------|
| train | 1341 | 418 (31%) | 707 (53%) | 216 (16%) |
| dev | 191 | 62 (32%) | 81 (43%) | 48 (25%) |
| test_random | 383 | 114 (30%) | 216 (56%) | 53 (14%) |

**域分布 (train)**:
- ecommerce: 334 (25%)
- finance: 333 (25%)
- logistics: 332 (25%)
- gov_stats: 342 (25%)

---

## 3. Pipeline 验证结果

端到端 demo 验证结果：

```
[Step 1] Canonical table + schema 加载 ✅
[Step 2] 扰动变体生成 ✅ (12 种扰动自动应用)
[Step 3] CSS 序列化 ✅ (1987 chars)
[Step 4] Plan 执行 ✅ (5 条记录, 0 错误)
[Step 5] Verifier 校验 ✅ (schema_valid=True, constraint_valid=True)
[Step 6] 评测指标 ✅ (mapping F1=1.0, plan_valid=1.0)
[Step 7] SFT 格式转换 ✅
```

---

## 4. Action Space (v1)

实现了以下 12 种 transformation actions：

```
MAP_FIELD          - 字段映射
DROP_FIELD         - 丢弃字段
INFER_TYPE         - 类型推断
NORMALIZE_VALUE    - 值规范化 (日期、金额等)
CONVERT_UNIT       - 单位换算
ENUM_MAP           - 枚举映射
SPLIT_FIELD        - 字段拆分
MERGE_FIELDS       - 字段合并
FLATTEN_PATH       - JSON 路径展平
JOIN_SOURCES       - 多源 join
FILL_DEFAULT       - 填充默认值
ABSTAIN            - 拒绝处理 (歧义字段)
REJECT_AUTO_EXPORT - 拒绝自动导出 (整体)
```

---

## 5. 评测指标实现

| 层级 | 指标 |
|------|------|
| Mapping-level | precision, recall, F1 |
| Plan-level | valid_json_rate, valid_action_rate, executable_rate |
| Value-level | normalization_accuracy |
| Export-level | schema_valid_rate, constraint_satisfaction_rate |
| Refusal-level | reject_precision/recall/F1, unsafe_automation_rate |
| 综合 | risk-coverage curve |

---

## 6. 下一步建议

### 短期 (1-2 周)

1. **下载真实数据** - GitTables, WDC SMB, 政府开放数据样本
2. **构造真实 canonical table** - 基于真实数据的人工/强模型辅助映射
3. **增加 Excel 多 sheet 和 JSON 嵌套** 的扰动支持
4. **增加 test_schema_holdout / test_domain_holdout** 划分

### 中期 (3-4 周)

5. **Rule-based baseline** - 字符串相似度匹配 + 规则推断
6. **Frontier LLM baseline** - GPT-4/Claude 直接生成 plan
7. **SFT 训练** - Qwen2.5-3B LoRA 微调

### 长期 (5+ 周)

8. **Verifier reranking** - N 个 plan 选最优
9. **DPO/RL refusal training** - 偏好数据构造与训练
10. **Demo 系统** - 简单 web UI 展示

---

## 7. 项目运行方式

```bash
# 安装依赖
pip install -r requirements.txt

# 运行端到端 demo
python demo_pipeline.py

# 生成 canonical tables
python scripts/generate_canonical_tables.py

# 生成数据集 (参数: 每个 domain 的样本数)
python scripts/generate_dataset.py 500

# 生成更大的数据集
python scripts/generate_dataset.py 5000
```

---

## 8. 文件大小统计

```
generated/train/benchmark.jsonl    - 训练集 (benchmark 格式)
generated/train/sft_train.jsonl    - 训练集 (SFT 格式)
generated/dev/benchmark.jsonl      - 开发集
generated/test_random/benchmark.jsonl - 随机测试集
```

---

*报告完成时间: 2026-05-19 13:30*
