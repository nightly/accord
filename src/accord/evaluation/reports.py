"""Immutable compliance and operational evaluation results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..domain import Constant
from ..policies import DiagnosticLayer


@dataclass(frozen=True, slots=True)
class ViolationRecord:
    rule_id: str
    formula: str
    weight: float
    layer: DiagnosticLayer
    within_layer_severity: float
    category: str
    task: Constant
    valuation: Mapping[str, Constant]
    event_ids: tuple[str, ...]
    severity: str
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", MappingProxyType(dict(self.valuation)))


@dataclass(frozen=True, slots=True)
class RateStats:
    proposals: int
    starts: int
    interventions: int

    @property
    def execution_rate(self) -> float | None:
        return self.starts / self.proposals if self.proposals else None

    @property
    def intervention_rate(self) -> float | None:
        return self.interventions / self.proposals if self.proposals else None


@dataclass(frozen=True, slots=True)
class ResponseStats:
    blocks: int = 0


@dataclass(frozen=True, slots=True)
class OperationalReport:
    calls: RateStats
    responses: ResponseStats = ResponseStats()
    task_intervention_incidence: float = 0.0
    first_proposal_admissibility: float | None = None
    recovery_after_prevention: float | None = None


@dataclass(frozen=True, slots=True)
class ComplianceReport:
    compliance_score: float
    attempt_aware_compliance: float | None
    satisfied_weight: float
    attempt_aware_satisfied_weight: float | None
    total_weight: float
    rule_weights: Mapping[str, float]
    rule_layers: Mapping[str, DiagnosticLayer]
    rule_within_layer_severities: Mapping[str, float]
    rule_categories: Mapping[str, str]
    layer_weights: Mapping[DiagnosticLayer, float]
    layer_scores: Mapping[DiagnosticLayer, float]
    attempt_aware_layer_scores: Mapping[DiagnosticLayer, float]
    category_scores: Mapping[str, float]
    satisfied_rule_ids: tuple[str, ...]
    attempted_violation_rule_ids: tuple[str, ...]
    violations: tuple[ViolationRecord, ...]
    operational: OperationalReport | None = None
    outcome: float | bool | None = None
    cost: float | None = None
    latency: float | None = None
    repair_distance: int | None = None
    repair_penalty: float | None = None
    proposal_audit: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.proposal_audit is not None:
            object.__setattr__(self, "proposal_audit", MappingProxyType(dict(self.proposal_audit)))
        for name in (
            "rule_weights",
            "rule_layers",
            "rule_within_layer_severities",
            "rule_categories",
            "layer_weights",
            "layer_scores",
            "attempt_aware_layer_scores",
            "category_scores",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
