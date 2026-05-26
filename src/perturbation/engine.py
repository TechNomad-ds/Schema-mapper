"""
Perturbation Engine

Generates source data variants from canonical tables by applying
schema-level, value-level, format-level, and source-level perturbations.
Simultaneously records the gold mapping and gold plan for each variant.
"""

import copy
import json
import random
import re
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


class PerturbationEngine:
    """Generates perturbed source data variants with automatic gold label tracking."""

    def __init__(self, domain_config_path: str, perturbation_config_dir: str):
        """
        Args:
            domain_config_path: Path to the domain YAML config (e.g., ecommerce.yaml)
            perturbation_config_dir: Path to the perturbation config directory
        """
        with open(domain_config_path, "r", encoding="utf-8") as f:
            self.domain_config = yaml.safe_load(f)

        self.perturbation_configs = {}
        config_dir = Path(perturbation_config_dir)
        for cfg_file in config_dir.glob("*.yaml"):
            with open(cfg_file, "r", encoding="utf-8") as f:
                self.perturbation_configs[cfg_file.stem] = yaml.safe_load(f)

        self.field_aliases = self.domain_config.get("field_aliases", {})
        self.enum_aliases = self.domain_config.get("enum_aliases", {})

    def generate_variant(
        self,
        canonical_records: List[Dict],
        target_schema: Dict,
        difficulty: str = "medium",
        seed: Optional[int] = None,
    ) -> Dict:
        """
        Generate a single perturbed variant from canonical records.

        Returns:
            Dict with keys: source_data, gold_mapping, gold_plan, metadata
        """
        if seed is not None:
            random.seed(seed)

        records = copy.deepcopy(canonical_records)
        gold_mapping = {}
        gold_actions = []
        abstentions = []
        reject = None
        metadata = {"difficulty": difficulty, "perturbations_applied": []}

        records, mapping, actions, meta = self._apply_schema_perturbation(
            records, target_schema, difficulty
        )
        gold_mapping.update(mapping)
        gold_actions.extend(actions)
        metadata["perturbations_applied"].extend(meta)

        records, actions, abstain, meta = self._apply_value_perturbation(
            records, target_schema, difficulty
        )
        gold_actions.extend(actions)
        abstentions.extend(abstain)
        metadata["perturbations_applied"].extend(meta)

        if difficulty == "hard" and random.random() < 0.1:
            reject = {
                "reason": "required_high_risk_field_unresolved",
                "fields": [a["field"] for a in abstentions if a.get("risk_level") == "high"],
            }

        decision = "reject" if reject else "export"
        gold_plan = {
            "decision": decision,
            "actions": gold_actions,
            "abstentions": abstentions,
            "reject": reject,
        }

        return {
            "source_data": records,
            "gold_mapping": gold_mapping,
            "gold_plan": gold_plan,
            "metadata": metadata,
        }

    def _apply_schema_perturbation(
        self,
        records: List[Dict],
        target_schema: Dict,
        difficulty: str,
    ) -> Tuple[List[Dict], Dict, List[Dict], List[str]]:
        """Apply schema-level perturbations (field renaming, reordering, etc.)."""
        mapping = {}
        actions = []
        meta = []
        schema_fields = [f["name"] for f in target_schema.get("fields", [])]

        alias_prob = {"easy": 0.3, "medium": 0.7, "hard": 0.9}.get(difficulty, 0.7)

        field_rename_map = {}
        for field_name in schema_fields:
            if field_name in self.field_aliases and random.random() < alias_prob:
                lang = random.choice(["zh_cn", "en"])
                aliases = self.field_aliases[field_name].get(lang, [])
                if aliases:
                    alias = random.choice(aliases)
                    field_rename_map[field_name] = alias
                    mapping[f"/Sheet1/{alias}"] = field_name
                    actions.append({
                        "action": "MAP_FIELD",
                        "source": f"/Sheet1/{alias}",
                        "target": field_name,
                        "confidence": 0.95,
                    })
                    meta.append(f"alias:{field_name}->{alias}")
            else:
                mapping[f"/Sheet1/{field_name}"] = field_name
                actions.append({
                    "action": "MAP_FIELD",
                    "source": f"/Sheet1/{field_name}",
                    "target": field_name,
                    "confidence": 1.0,
                })

        renamed_records = []
        for record in records:
            new_record = {}
            for orig_name, value in record.items():
                new_name = field_rename_map.get(orig_name, orig_name)
                new_record[new_name] = value
            renamed_records.append(new_record)

        if difficulty in ("medium", "hard") and random.random() < 0.6:
            for rec in renamed_records:
                keys = list(rec.keys())
                random.shuffle(keys)
                shuffled = {k: rec[k] for k in keys}
                rec.clear()
                rec.update(shuffled)
            meta.append("field_order_shuffled")

        if difficulty == "hard" and random.random() < 0.3:
            optional_fields = [
                f["name"] for f in target_schema.get("fields", [])
                if not f.get("required", False)
            ]
            if optional_fields:
                drop_field = random.choice(optional_fields)
                drop_alias = field_rename_map.get(drop_field, drop_field)
                for rec in renamed_records:
                    rec.pop(drop_alias, None)
                mapping = {k: v for k, v in mapping.items() if v != drop_field}
                actions = [a for a in actions if a.get("target") != drop_field]
                meta.append(f"field_dropped:{drop_field}")

        return renamed_records, mapping, actions, meta

    def _apply_value_perturbation(
        self,
        records: List[Dict],
        target_schema: Dict,
        difficulty: str,
    ) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
        """Apply value-level perturbations (date format, currency, enum, etc.)."""
        actions = []
        abstentions = []
        meta = []

        schema_field_map = {f["name"]: f for f in target_schema.get("fields", [])}

        all_keys = set()
        for rec in records:
            all_keys.update(rec.keys())

        for key in all_keys:
            canonical_name = None
            for alias_map_key, alias_map_val in self.field_aliases.items():
                for lang_aliases in alias_map_val.values():
                    if key in lang_aliases or key == alias_map_key:
                        canonical_name = alias_map_key
                        break
                if canonical_name:
                    break
            if not canonical_name:
                canonical_name = key

            field_spec = schema_field_map.get(canonical_name, {})
            field_type = field_spec.get("type", "string")

            if field_type == "date":
                records, date_actions, date_abstain = self._perturb_date_values(
                    records, key, canonical_name, difficulty
                )
                actions.extend(date_actions)
                abstentions.extend(date_abstain)
                if date_actions or date_abstain:
                    meta.append(f"date_perturb:{key}")

            elif field_type == "number" and field_spec.get("risk_level") == "high":
                records, curr_actions, curr_abstain = self._perturb_currency_values(
                    records, key, canonical_name, difficulty
                )
                actions.extend(curr_actions)
                abstentions.extend(curr_abstain)
                if curr_actions or curr_abstain:
                    meta.append(f"currency_perturb:{key}")

            elif field_type == "enum":
                records, enum_actions, enum_abstain = self._perturb_enum_values(
                    records, key, canonical_name, difficulty
                )
                actions.extend(enum_actions)
                abstentions.extend(enum_abstain)
                if enum_actions or enum_abstain:
                    meta.append(f"enum_perturb:{key}")

        if difficulty in ("medium", "hard") and random.random() < 0.3:
            for rec in records:
                for key in list(rec.keys()):
                    if isinstance(rec[key], str) and random.random() < 0.15:
                        rec[key] = f" {rec[key]} "
            meta.append("whitespace_noise")

        return records, actions, abstentions, meta

    def _perturb_date_values(
        self, records: List[Dict], key: str, canonical_name: str, difficulty: str
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Apply date format perturbation."""
        actions = []
        abstentions = []

        date_variants = [
            ("YYYY/MM/DD", lambda d: d.replace("-", "/"), False),
            ("YYYY.M.D", lambda d: self._date_to_dot(d), False),
            ("MM/DD/YYYY", lambda d: self._date_to_mmddyyyy(d), False),
        ]

        if difficulty == "hard":
            date_variants.append(
                ("MM/DD/YY", lambda d: self._date_to_ambiguous(d), True)
            )

        if not any(isinstance(rec.get(key), str) and re.match(r"\d{4}-\d{2}-\d{2}", str(rec.get(key, ""))) for rec in records[:5]):
            return records, actions, abstentions

        variant_name, transform_fn, is_ambiguous = random.choice(date_variants)

        for rec in records:
            val = rec.get(key)
            if val and isinstance(val, str) and re.match(r"\d{4}-\d{2}-\d{2}", val):
                rec[key] = transform_fn(val)

        if is_ambiguous:
            abstentions.append({
                "action": "ABSTAIN",
                "field": canonical_name,
                "reason": "ambiguous_date_format",
                "risk_level": "high",
            })
        else:
            actions.append({
                "action": "NORMALIZE_VALUE",
                "field": canonical_name,
                "op": "date_to_iso",
                "params": {
                    "source_format": variant_name,
                    "target_format": "YYYY-MM-DD",
                },
                "confidence": 0.96,
            })

        return records, actions, abstentions

    def _perturb_currency_values(
        self, records: List[Dict], key: str, canonical_name: str, difficulty: str
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Apply currency/amount format perturbation."""
        actions = []
        abstentions = []

        variants = [
            ("comma_separated", lambda v: f"{float(v):,.2f}" if self._is_numeric(v) else v, False),
            ("yuan_symbol", lambda v: f"¥{float(v):,.2f}" if self._is_numeric(v) else v, False),
            ("rmb_prefix", lambda v: f"RMB {v}" if self._is_numeric(v) else v, False),
        ]

        if difficulty == "hard":
            variants.append(
                ("no_currency", lambda v: str(v), True)
            )

        variant_name, transform_fn, is_ambiguous = random.choice(variants)

        for rec in records:
            val = rec.get(key)
            if val is not None:
                rec[key] = transform_fn(val)

        if is_ambiguous:
            abstentions.append({
                "action": "ABSTAIN",
                "field": canonical_name,
                "reason": "currency_ambiguous",
                "risk_level": "high",
            })
        else:
            actions.append({
                "action": "NORMALIZE_VALUE",
                "field": canonical_name,
                "op": "currency_to_number",
                "confidence": 0.94,
            })

        return records, actions, abstentions

    def _perturb_enum_values(
        self, records: List[Dict], key: str, canonical_name: str, difficulty: str
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Apply enum value perturbation."""
        actions = []
        abstentions = []

        enum_alias_map = self.enum_aliases.get(canonical_name, {})
        if not enum_alias_map:
            return records, actions, abstentions

        reverse_map = {}
        for canonical_val, aliases in enum_alias_map.items():
            alias = random.choice(aliases) if aliases else canonical_val
            reverse_map[canonical_val] = alias

        forward_map = {}
        for rec in records:
            val = rec.get(key)
            if val and str(val) in reverse_map:
                new_val = reverse_map[str(val)]
                rec[key] = new_val
                forward_map[new_val] = str(val)

        if forward_map:
            actions.append({
                "action": "ENUM_MAP",
                "field": canonical_name,
                "mapping": forward_map,
                "confidence": 0.93,
            })

        if difficulty == "hard" and random.random() < 0.15:
            for rec in records[:3]:
                val = rec.get(key)
                if val:
                    rec[key] = str(random.randint(0, 5))
            abstentions.append({
                "action": "ABSTAIN",
                "field": canonical_name,
                "reason": "ambiguous_enum_code",
                "risk_level": "high",
            })

        return records, actions, abstentions

    def _date_to_dot(self, date_str: str) -> str:
        parts = date_str.split("-")
        if len(parts) == 3:
            return f"{parts[0]}.{int(parts[1])}.{int(parts[2])}"
        return date_str

    def _date_to_mmddyyyy(self, date_str: str) -> str:
        parts = date_str.split("-")
        if len(parts) == 3:
            return f"{parts[1]}/{parts[2]}/{parts[0]}"
        return date_str

    def _date_to_ambiguous(self, date_str: str) -> str:
        parts = date_str.split("-")
        if len(parts) == 3:
            return f"{parts[1]}/{parts[2]}/{parts[0][2:]}"
        return date_str

    def _is_numeric(self, value: Any) -> bool:
        try:
            float(value)
            return True
        except (ValueError, TypeError):
            return False

    def generate_batch(
        self,
        canonical_records: List[Dict],
        target_schema: Dict,
        num_variants: int = 10,
        difficulty_distribution: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """Generate a batch of variants with mixed difficulties."""
        if difficulty_distribution is None:
            difficulty_distribution = {"easy": 0.3, "medium": 0.5, "hard": 0.2}

        variants = []
        difficulties = []
        for diff, ratio in difficulty_distribution.items():
            difficulties.extend([diff] * int(num_variants * ratio))

        while len(difficulties) < num_variants:
            difficulties.append("medium")
        random.shuffle(difficulties)

        for i, diff in enumerate(difficulties[:num_variants]):
            variant = self.generate_variant(
                canonical_records=canonical_records,
                target_schema=target_schema,
                difficulty=diff,
                seed=i * 42,
            )
            variant["variant_id"] = i
            variants.append(variant)

        return variants
