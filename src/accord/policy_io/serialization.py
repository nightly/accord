"""Strict direct-formula policy schema serialization."""

from __future__ import annotations

from collections.abc import Mapping

from ..logic import format_formula, parse_formula
from ..policies import DiagnosticLayer, OperationalRole, RuleScope
from .types import PolicyCandidate, PolicyRule


def candidate_to_dict(candidate: PolicyCandidate) -> dict[str, object]:
    return {
        "schema_version": candidate.schema_version,
        "rules": [
            {
                "rule_id": rule.rule_id,
                "formula": format_formula(rule.formula),
                "layer": rule.layer.value,
                "severity": rule.severity,
                "category": rule.category,
                "within_layer_severity": rule.within_layer_severity,
                "message": rule.message,
                "remediation": rule.remediation,
                "scope": rule.scope.value,
                "roles": sorted(role.value for role in rule.roles),
            }
            for rule in candidate.rules
        ],
    }


def candidate_from_dict(payload: Mapping[str, object]) -> PolicyCandidate:
    _exact_keys(payload, {"schema_version", "rules"}, "policy")
    if payload.get("schema_version") not in {4, 5}:
        raise ValueError("only policy schemas v4 and v5 are supported")
    rows = payload.get("rules")
    if not isinstance(rows, list):
        raise TypeError("rules must be a list")
    rules = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("each rule must be an object")
        _exact_keys(
            row,
            {
                "rule_id",
                "formula",
                "layer",
                "severity",
                "category",
                "within_layer_severity",
                "message",
                "remediation",
                "scope",
                "roles",
            },
            "policy rule",
        )
        _require_keys(row, {"rule_id", "formula", "layer", "scope", "roles"}, "policy rule")
        for key in (
            "rule_id",
            "formula",
            "layer",
            "severity",
            "category",
            "message",
            "remediation",
            "scope",
        ):
            if key in row and not isinstance(row[key], str):
                raise TypeError(f"policy rule field {key!r} must be a string")
        severity = row.get("within_layer_severity", 1.0)
        if not isinstance(severity, (int, float)) or isinstance(severity, bool):
            raise TypeError("policy rule within_layer_severity must be a number")
        rules.append(
            PolicyRule(
                rule_id=row["rule_id"],
                formula=parse_formula(row["formula"]),
                layer=DiagnosticLayer(row["layer"]),
                severity=row.get("severity", "error"),
                category=row.get("category", "general"),
                within_layer_severity=float(severity),
                message=row.get("message", ""),
                remediation=row.get("remediation", ""),
                scope=RuleScope(row["scope"]),
                roles=frozenset(OperationalRole(role) for role in _roles(row["roles"])),
            )
        )
    return PolicyCandidate(tuple(rules), schema_version=payload["schema_version"])


def _roles(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("policy rule roles must be a list")
    if any(not isinstance(item, str) for item in value):
        raise TypeError("policy rule roles must contain strings")
    return value


def _exact_keys(payload: Mapping[str, object], allowed: set[str], label: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")


def _require_keys(payload: Mapping[str, object], required: set[str], label: str) -> None:
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing {label} fields: {', '.join(sorted(missing))}")
