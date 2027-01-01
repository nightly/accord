"""Deterministic, single-observer intervention records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from ..domain import Constant


class InterventionCapture(str, Enum):
    NONE = "none"
    FEEDBACK = "feedback"
    JOURNAL = "journal"


@dataclass(frozen=True, slots=True)
class RuleViolationFeedback:
    rule_id: str
    response: str
    formula: str
    constraint: str
    grounded_constraint: str
    message: str
    remediation: str
    valuation: Mapping[str, object]
    event_ids: tuple[str, ...]
    detail: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", MappingProxyType(dict(self.valuation)))


@dataclass(frozen=True, slots=True)
class InterventionRecord:
    intervention_id: str
    task: Constant
    candidate: Mapping[str, object]
    decision: str
    response: str
    reason: str
    violations: tuple[RuleViolationFeedback, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate", MappingProxyType(dict(self.candidate)))


def project_intervention_record(record: InterventionRecord) -> InterventionRecord:
    """The single actor observes the complete runtime witness."""

    return record
