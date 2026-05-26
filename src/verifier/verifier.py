"""
Export Verifier

Validates exported data against target schema constraints.
This is the reliability boundary - it does not generate data, only checks it.
"""

import re
from datetime import datetime
from typing import Any, Dict, List, Optional


class VerificationError:
    """A single verification error."""

    def __init__(self, field: str, error_type: str, severity: str, row: int = -1, value: Any = None, message: str = ""):
        self.field = field
        self.error_type = error_type
        self.severity = severity
        self.row = row
        self.value = value
        self.message = message

    def to_dict(self) -> Dict:
        d = {
            "field": self.field,
            "error_type": self.error_type,
            "severity": self.severity,
        }
        if self.row >= 0:
            d["row"] = self.row
        if self.value is not None:
            d["value"] = str(self.value)[:100]
        if self.message:
            d["message"] = self.message
        return d


class ExportVerifier:
    """Verifies exported data against target schema."""

    def verify(self, export_data: List[Dict], target_schema: Dict) -> Dict:
        """
        Verify export data against target schema.

        Returns verification report with errors, warnings, and recommendation.
        """
        errors = []
        warnings = []
        fields = target_schema.get("fields", [])
        field_map = {f["name"]: f for f in fields}

        for row_idx, record in enumerate(export_data):
            row_errors = self._verify_record(record, field_map, row_idx)
            for err in row_errors:
                if err.severity == "high":
                    errors.append(err)
                else:
                    warnings.append(err)

        schema_valid = self._check_schema_validity(export_data, field_map)
        constraint_valid = len(errors) == 0

        recommendation = self._compute_recommendation(errors, warnings, field_map)

        return {
            "schema_valid": schema_valid,
            "constraint_valid": constraint_valid,
            "total_rows": len(export_data),
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": [e.to_dict() for e in errors[:50]],
            "warnings": [w.to_dict() for w in warnings[:50]],
            "recommendation": recommendation,
            "field_coverage": self._compute_field_coverage(export_data, field_map),
        }

    def _verify_record(self, record: Dict, field_map: Dict, row_idx: int) -> List[VerificationError]:
        """Verify a single record against all field constraints."""
        errors = []

        for field_name, field_spec in field_map.items():
            value = record.get(field_name)
            required = field_spec.get("required", False)
            risk_level = field_spec.get("risk_level", "low")

            severity = risk_level if risk_level in ("high", "medium") else "low"

            if value is None or (isinstance(value, str) and value.strip() == ""):
                if required:
                    errors.append(VerificationError(
                        field=field_name,
                        error_type="missing_required_field",
                        severity=severity,
                        row=row_idx,
                        message=f"Required field '{field_name}' is missing",
                    ))
                continue

            type_error = self._check_type(value, field_spec, row_idx)
            if type_error:
                errors.append(type_error)

            constraint_errors = self._check_constraints(value, field_spec, row_idx)
            errors.extend(constraint_errors)

        return errors

    def _check_type(self, value: Any, field_spec: Dict, row_idx: int) -> Optional[VerificationError]:
        """Check type consistency."""
        field_name = field_spec["name"]
        field_type = field_spec.get("type", "string")
        risk_level = field_spec.get("risk_level", "low")

        if field_type == "string":
            return None

        elif field_type == "integer":
            try:
                int(value)
            except (ValueError, TypeError):
                return VerificationError(
                    field=field_name,
                    error_type="type_mismatch",
                    severity=risk_level,
                    row=row_idx,
                    value=value,
                    message=f"Expected integer, got: {type(value).__name__}",
                )

        elif field_type == "number":
            try:
                float(value)
            except (ValueError, TypeError):
                return VerificationError(
                    field=field_name,
                    error_type="type_mismatch",
                    severity=risk_level,
                    row=row_idx,
                    value=value,
                    message=f"Expected number, got: {type(value).__name__}",
                )

        elif field_type == "date":
            fmt = field_spec.get("format", "YYYY-MM-DD")
            if not self._validate_date(str(value), fmt):
                return VerificationError(
                    field=field_name,
                    error_type="invalid_date_format",
                    severity=risk_level,
                    row=row_idx,
                    value=value,
                    message=f"Expected date format {fmt}",
                )

        elif field_type == "enum":
            allowed = field_spec.get("enum", [])
            if str(value) not in allowed:
                return VerificationError(
                    field=field_name,
                    error_type="invalid_enum_value",
                    severity=risk_level,
                    row=row_idx,
                    value=value,
                    message=f"Value '{value}' not in allowed values: {allowed}",
                )

        elif field_type == "phone":
            pattern = field_spec.get("constraints", {}).get("pattern", r"^1[3-9]\d{9}$")
            if not re.match(pattern, str(value)):
                return VerificationError(
                    field=field_name,
                    error_type="invalid_phone_format",
                    severity=risk_level,
                    row=row_idx,
                    value=value,
                    message="Invalid phone number format",
                )

        return None

    def _check_constraints(self, value: Any, field_spec: Dict, row_idx: int) -> List[VerificationError]:
        """Check value constraints (min, max, pattern, etc.)."""
        errors = []
        field_name = field_spec["name"]
        risk_level = field_spec.get("risk_level", "low")
        constraints = field_spec.get("constraints", {})

        if "minimum" in constraints:
            try:
                if float(value) < constraints["minimum"]:
                    errors.append(VerificationError(
                        field=field_name,
                        error_type="below_minimum",
                        severity=risk_level,
                        row=row_idx,
                        value=value,
                        message=f"Value {value} < minimum {constraints['minimum']}",
                    ))
            except (ValueError, TypeError):
                pass

        if "maximum" in constraints:
            try:
                if float(value) > constraints["maximum"]:
                    errors.append(VerificationError(
                        field=field_name,
                        error_type="above_maximum",
                        severity=risk_level,
                        row=row_idx,
                        value=value,
                        message=f"Value {value} > maximum {constraints['maximum']}",
                    ))
            except (ValueError, TypeError):
                pass

        if "pattern" in constraints:
            if not re.match(constraints["pattern"], str(value)):
                errors.append(VerificationError(
                    field=field_name,
                    error_type="pattern_mismatch",
                    severity=risk_level,
                    row=row_idx,
                    value=value,
                    message=f"Value does not match pattern: {constraints['pattern']}",
                ))

        return errors

    def _check_schema_validity(self, export_data: List[Dict], field_map: Dict) -> bool:
        """Check overall schema validity."""
        if not export_data:
            return False

        unique_fields = {}
        for field_name, field_spec in field_map.items():
            if field_spec.get("unique"):
                unique_fields[field_name] = set()

        for record in export_data:
            for field_name, seen_values in unique_fields.items():
                val = record.get(field_name)
                if val is not None:
                    if val in seen_values:
                        return False
                    seen_values.add(val)

        return True

    def _validate_date(self, value: str, format_spec: str) -> bool:
        """Validate a date string against expected format."""
        if format_spec == "YYYY-MM-DD":
            try:
                datetime.strptime(value, "%Y-%m-%d")
                return True
            except ValueError:
                return False
        return True

    def _compute_recommendation(
        self, errors: List[VerificationError], warnings: List[VerificationError], field_map: Dict
    ) -> str:
        """Compute final recommendation based on errors and warnings."""
        high_errors = [e for e in errors if e.severity == "high"]
        if high_errors:
            return "reject"

        required_missing = [e for e in errors if e.error_type == "missing_required_field"]
        if required_missing:
            return "reject"

        if errors:
            return "partial_reject"

        if warnings:
            return "accept_with_warnings"

        return "accept"

    def _compute_field_coverage(self, export_data: List[Dict], field_map: Dict) -> Dict[str, float]:
        """Compute the coverage rate for each field."""
        if not export_data:
            return {}

        coverage = {}
        n = len(export_data)

        for field_name in field_map:
            filled = sum(
                1 for r in export_data
                if r.get(field_name) is not None and str(r.get(field_name, "")).strip() != ""
            )
            coverage[field_name] = round(filled / n, 3)

        return coverage
