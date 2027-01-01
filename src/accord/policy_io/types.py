"""Typed representation of stored policies and their task context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..domain import Constant, Signature, Sorts
from ..logic import Formula
from ..policies import DiagnosticLayer, OperationalRole, RuleScope


@dataclass(frozen=True, slots=True)
class OperationTemplate:
    name: str
    argument_sorts: Mapping[str, str] = field(default_factory=dict)
    result_sorts: Mapping[str, str] = field(default_factory=dict)
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("operation name must be non-empty")
        if not isinstance(self.description, str):
            raise TypeError("operation description must be a string")
        object.__setattr__(self, "argument_sorts", MappingProxyType(dict(self.argument_sorts)))
        object.__setattr__(self, "result_sorts", MappingProxyType(dict(self.result_sorts)))


@dataclass(frozen=True, slots=True)
class PolicyContext:
    task: Constant
    operations: tuple[OperationTemplate, ...]
    resources: tuple[Constant, ...]
    signature: Signature
    configured_constants: tuple[Constant, ...] = ()

    def __post_init__(self) -> None:
        if self.task.sort != Sorts.TASK:
            raise TypeError("policy context task must have Task sort")
        if any(resource.sort != Sorts.RESOURCE for resource in self.resources):
            raise TypeError("policy context resources must have Resource sort")
        names = [operation.name for operation in self.operations]
        if len(names) != len(set(names)):
            raise ValueError("operation names must be unique")

    @property
    def operation_names(self) -> frozenset[str]:
        return frozenset(operation.name for operation in self.operations)


@dataclass(frozen=True, slots=True)
class PolicyRule:
    rule_id: str
    formula: Formula
    layer: DiagnosticLayer
    severity: str = "error"
    category: str = "general"
    within_layer_severity: float = 1.0
    message: str = ""
    remediation: str = ""
    scope: RuleScope = RuleScope.TASK
    roles: frozenset[OperationalRole] = frozenset({OperationalRole.MONITOR})

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("rule identifier must be non-empty")
        object.__setattr__(self, "layer", DiagnosticLayer(self.layer))
        object.__setattr__(self, "scope", RuleScope(self.scope))
        object.__setattr__(self, "roles", frozenset(OperationalRole(role) for role in self.roles))
        if not self.roles or OperationalRole.MONITOR not in self.roles:
            raise ValueError("every policy rule must include the monitor role")
        if self.formula.free_variables:
            raise ValueError("policy formulas must be closed")


@dataclass(frozen=True, slots=True)
class PolicyCandidate:
    rules: tuple[PolicyRule, ...]
    schema_version: int = 5

    def __post_init__(self) -> None:
        if self.schema_version not in {4, 5}:
            raise ValueError("only policy schemas v4 and v5 are supported")
        if self.schema_version == 4 and any(
            OperationalRole.WINNING_REGION in r.roles for r in self.rules
        ):
            raise ValueError("winning_region requires policy schema v5")
        if not self.rules:
            raise ValueError("policy candidate requires at least one rule")
        identifiers = [rule.rule_id for rule in self.rules]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("rule identifiers must be unique")
