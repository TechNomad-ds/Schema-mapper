#!/usr/bin/env python3
"""
Generate Canonical Tables

Creates synthetic canonical base tables for all 4 domains using faker-style generation.
These serve as the ground truth source for perturbation-based data generation.
"""

import csv
import json
import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


CHINESE_NAMES = [
    "张三", "李四", "王五", "赵六", "孙七", "周八", "吴九", "郑十",
    "陈明", "林伟", "黄芳", "刘强", "杨洋", "徐丽", "朱军", "何雪",
    "马云飞", "胡小明", "郭静怡", "高志远", "罗建华", "梁思远",
    "宋美华", "唐丽萍", "许大志", "韩晓春", "冯立国", "曹雅琴",
]

CITIES = [
    "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京",
    "西安", "重庆", "天津", "苏州", "长沙", "青岛", "大连", "厦门",
]

PRODUCTS = [
    "机械键盘", "无线鼠标", "显示器", "笔记本支架", "USB集线器",
    "蓝牙耳机", "移动硬盘", "手机壳", "充电宝", "数据线",
    "平板电脑", "智能手表", "运动手环", "无线充电器", "摄像头",
    "路由器", "固态硬盘", "内存条", "散热器", "电源适配器",
]

INDICATORS = [
    "GDP总量", "人均可支配收入", "城镇化率", "失业率",
    "进出口总额", "固定资产投资", "社会消费品零售总额",
    "工业增加值", "财政收入", "常住人口",
    "人均GDP", "CPI同比增长", "PPI同比增长",
]

REGIONS = [
    "北京市", "上海市", "广东省", "浙江省", "江苏省",
    "山东省", "四川省", "湖北省", "福建省", "河南省",
    "湖南省", "安徽省", "河北省", "辽宁省", "陕西省",
]


def generate_phone():
    prefix = random.choice(["138", "139", "137", "136", "135", "150", "151", "152", "188", "189"])
    return prefix + "".join([str(random.randint(0, 9)) for _ in range(8)])


def generate_ecommerce_orders(num_records: int = 100) -> list:
    """Generate canonical e-commerce order records."""
    records = []
    statuses = ["pending", "paid", "shipped", "cancelled", "refunded"]
    status_weights = [0.15, 0.35, 0.30, 0.10, 0.10]

    base_date = datetime(2024, 1, 1)

    for i in range(num_records):
        order_date = base_date + timedelta(days=random.randint(0, 180))
        records.append({
            "order_id": f"O{i+1:05d}",
            "customer_name": random.choice(CHINESE_NAMES),
            "customer_phone": generate_phone(),
            "order_date": order_date.strftime("%Y-%m-%d"),
            "item_name": random.choice(PRODUCTS),
            "quantity": random.randint(1, 10),
            "amount": round(random.uniform(10, 5000), 2),
            "currency": "CNY",
            "status": random.choices(statuses, weights=status_weights)[0],
        })

    return records


def generate_finance_transactions(num_records: int = 100) -> list:
    """Generate canonical financial transaction records."""
    records = []
    categories = ["travel", "meal", "office", "salary", "refund", "other"]
    cat_weights = [0.2, 0.25, 0.15, 0.2, 0.05, 0.15]
    methods = ["cash", "card", "bank_transfer", "wechat", "alipay", "other"]
    method_weights = [0.05, 0.2, 0.3, 0.25, 0.15, 0.05]

    base_date = datetime(2024, 1, 1)

    for i in range(num_records):
        txn_date = base_date + timedelta(days=random.randint(0, 180))
        category = random.choices(categories, weights=cat_weights)[0]

        amount_ranges = {
            "travel": (200, 8000),
            "meal": (20, 500),
            "office": (50, 2000),
            "salary": (5000, 30000),
            "refund": (10, 5000),
            "other": (10, 3000),
        }
        lo, hi = amount_ranges[category]

        records.append({
            "transaction_id": f"T{i+1:06d}",
            "transaction_date": txn_date.strftime("%Y-%m-%d"),
            "payer": random.choice(CHINESE_NAMES),
            "payee": random.choice(CHINESE_NAMES + ["公司账户", "报销系统", "供应商A", "供应商B"]),
            "amount": round(random.uniform(lo, hi), 2),
            "currency": random.choices(["CNY", "USD", "EUR"], weights=[0.85, 0.10, 0.05])[0],
            "tax_amount": round(random.uniform(0, 500), 2) if random.random() > 0.3 else 0,
            "category": category,
            "payment_method": random.choices(methods, weights=method_weights)[0],
        })

    return records


def generate_logistics_shipments(num_records: int = 100) -> list:
    """Generate canonical logistics shipment records."""
    records = []
    statuses = ["created", "in_transit", "delivered", "returned", "cancelled"]
    status_weights = [0.1, 0.25, 0.45, 0.10, 0.10]

    base_date = datetime(2024, 1, 1)

    for i in range(num_records):
        ship_date = base_date + timedelta(days=random.randint(0, 180))
        status = random.choices(statuses, weights=status_weights)[0]

        delivery_days = random.randint(1, 7)
        delivery_date = ship_date + timedelta(days=delivery_days) if status == "delivered" else None

        origin = random.choice(CITIES)
        dest = random.choice([c for c in CITIES if c != origin])

        records.append({
            "shipment_id": f"SF{i+1:08d}",
            "sender": random.choice(CHINESE_NAMES),
            "receiver": random.choice(CHINESE_NAMES),
            "origin_city": origin,
            "destination_city": dest,
            "ship_date": ship_date.strftime("%Y-%m-%d"),
            "delivery_date": delivery_date.strftime("%Y-%m-%d") if delivery_date else None,
            "weight_kg": round(random.uniform(0.1, 50), 2),
            "status": status,
        })

    return records


def generate_gov_indicators(num_records: int = 100) -> list:
    """Generate canonical government statistical indicator records."""
    records = []
    units = ["亿元", "万人", "%", "元/人", "万亿元", "亿美元"]

    for i in range(num_records):
        region = random.choice(REGIONS)
        year = random.randint(2018, 2024)
        indicator = random.choice(INDICATORS)

        unit_map = {
            "GDP总量": "亿元",
            "人均可支配收入": "元/人",
            "城镇化率": "%",
            "失业率": "%",
            "进出口总额": "亿美元",
            "固定资产投资": "亿元",
            "社会消费品零售总额": "亿元",
            "工业增加值": "亿元",
            "财政收入": "亿元",
            "常住人口": "万人",
            "人均GDP": "元/人",
            "CPI同比增长": "%",
            "PPI同比增长": "%",
        }

        value_ranges = {
            "亿元": (100, 100000),
            "万人": (500, 12000),
            "%": (1, 80),
            "元/人": (20000, 80000),
            "万亿元": (1, 120),
            "亿美元": (100, 50000),
        }

        unit = unit_map.get(indicator, random.choice(units))
        lo, hi = value_ranges.get(unit, (1, 10000))

        records.append({
            "region": region,
            "year": year,
            "indicator_name": indicator,
            "indicator_value": round(random.uniform(lo, hi), 2),
            "unit": unit,
            "source": random.choice(["国家统计局", "地方统计局", "发改委", "财政部"]),
            "update_time": f"{year + 1}-03-{random.randint(1, 28):02d}",
        })

    return records


def save_canonical_table(records: list, domain: str, name: str, output_dir: str):
    """Save canonical table as both CSV and JSON."""
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"{name}.csv")
    if records:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)

    json_path = os.path.join(output_dir, f"{name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    meta_path = os.path.join(output_dir, f"{name}_meta.json")
    meta = {
        "table_id": name,
        "domain": domain,
        "num_records": len(records),
        "fields": list(records[0].keys()) if records else [],
        "source": "synthetic",
        "generation_method": "program_synthesis",
        "language": "zh_cn",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"  Saved {name}: {len(records)} records -> {csv_path}")


def main():
    print("=" * 60)
    print("  Generating Canonical Tables")
    print("=" * 60)

    random.seed(2024)
    base_dir = str(PROJECT_ROOT / "canonical_tables")

    # E-commerce
    print("\n[Domain: ecommerce]")
    for i in range(5):
        records = generate_ecommerce_orders(num_records=random.randint(50, 200))
        save_canonical_table(
            records, "ecommerce", f"ecommerce_orders_{i+1:02d}",
            os.path.join(base_dir, "ecommerce"),
        )

    # Finance
    print("\n[Domain: finance]")
    for i in range(5):
        records = generate_finance_transactions(num_records=random.randint(50, 200))
        save_canonical_table(
            records, "finance", f"finance_transactions_{i+1:02d}",
            os.path.join(base_dir, "finance"),
        )

    # Logistics
    print("\n[Domain: logistics]")
    for i in range(5):
        records = generate_logistics_shipments(num_records=random.randint(50, 200))
        save_canonical_table(
            records, "logistics", f"logistics_shipments_{i+1:02d}",
            os.path.join(base_dir, "logistics"),
        )

    # Government Statistics
    print("\n[Domain: gov_stats]")
    for i in range(5):
        records = generate_gov_indicators(num_records=random.randint(50, 200))
        save_canonical_table(
            records, "gov_stats", f"gov_indicators_{i+1:02d}",
            os.path.join(base_dir, "gov_stats"),
        )

    print("\n" + "=" * 60)
    print("  Canonical table generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
