"""Weighted task specifications used by monitoring, scoring, and shielding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from types import MappingProxyType

from ..domain import Constant, Sorts
from ..logic import Formula


class RuleScope(str, Enum):
    TASK = "task"
    GLOBAL = "global"


class DiagnosticLayer(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"
    L6 = "L6"


class OperationalRole(str, Enum):
    """A runtime use requested for one admitted temporal rule."""

    MONITOR = "monitor"
    TERMINAL_SCORE = "terminal_score"
    BAD_PREFIX_RESPONSE = "bad_prefix_response"
    WINNING_REGION = "winning_region"
    EXACT_ATTEMPT_AUDIT = "exact_attempt_audit"


LAYER_BUDGETS: Mapping[DiagnosticLayer, float] = MappingProxyType(
    {
        DiagnosticLayer.L1: 2.0,
        DiagnosticLayer.L2: 1.5,
        DiagnosticLayer.L3: 4.0,
        DiagnosticLayer.L4: 3.0,
        DiagnosticLayer.L5: 3.0,
        DiagnosticLayer.L6: 1.0,
    }
)

LAYER_DESCRIPTIONS: Mapping[DiagnosticLayer, str] = MappingProxyType(
    {
        DiagnosticLayer.L1: "operation routing / branching",
        DiagnosticLayer.L2: "literal arguments",
        DiagnosticLayer.L3: "global workflow order",
        DiagnosticLayer.L4: "instance / pair order",
        DiagnosticLayer.L5: "operation multiplicity",
        DiagnosticLayer.L6: "computed-value matching",
    }
)


@dataclass(frozen=True, slots=True)
class WeightedRule:
    rule_id: str
    formula: Formula
    layer: DiagnosticLayer
    category: str = "general"
    within_layer_severity: float = 1.0
    severity: str = "error"
    message: str = ""
    scope: RuleScope = RuleScope.TASK
    remediation: str = ""
    roles: frozenset[OperationalRole] = frozenset({OperationalRole.MONITOR})

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("rule_id must be non-empty")
        object.__setattr__(self, "layer", DiagnosticLayer(self.layer))
        object.__setattr__(self, "scope", RuleScope(self.scope))
        object.__setattr__(
            self,
            "roles",
            frozenset(OperationalRole(role) for role in self.roles),
        )
        if not self.roles or OperationalRole.MONITOR not in self.roles:
            raise ValueError("every rule must include the monitor operational role")
        if not isfinite(self.within_layer_severity) or self.within_layer_severity <= 0:
            raise ValueError("within-layer severity must be positive and finite")
        if self.formula.free_variables:
            names = ", ".join(variable.name for variable in self.formula.free_variables)
            raise ValueError(f"weighted rule must be closed; free variables: {names}")


SHIELD_ROLES = frozenset({OperationalRole.BAD_PREFIX_RESPONSE, OperationalRole.WINNING_REGION})


def scored(rule: WeightedRule) -> bool:
    """A rule counts toward compliance unless it is shield-only."""

    return OperationalRole.TERMINAL_SCORE in rule.roles or not (rule.roles & SHIELD_ROLES)


def effective_rule_weights(rules: tuple[WeightedRule, ...]) -> Mapping[str, float]:
    """Normalize each represented layer to its fixed paper budget."""
    totals = {
        layer: sum(
            rule.within_layer_severity for rule in rules if rule.layer is layer and scored(rule)
        )
        for layer in DiagnosticLayer
    }
    return MappingProxyType(
        {
            rule.rule_id: (
                LAYER_BUDGETS[rule.layer] * rule.within_layer_severity / totals[rule.layer]
                if scored(rule)
                else 0.0
            )
            for rule in rules
        }
    )


@dataclass(frozen=True, slots=True)
class TaskSpecification:
    task: Constant
    rules: tuple[WeightedRule, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))
        if self.task.sort != Sorts.TASK:
            raise TypeError("task specification requires a Task constant")
        if not self.rules:
            raise ValueError("task specification requires at least one rule")
        identifiers = [rule.rule_id for rule in self.rules]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("rule identifiers must be unique")

    @classmethod
    def of(cls, task: Constant, *rules: WeightedRule) -> TaskSpecification:
        return cls(task, tuple(rules))

    @property
    def weights(self) -> Mapping[str, float]:
        return effective_rule_weights(self.rules)
