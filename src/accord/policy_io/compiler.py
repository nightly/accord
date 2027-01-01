"""Compile closed, well-typed task rules."""

from __future__ import annotations

from ..domain import Constant, Sorts
from ..logic import (
    require_valid_formula,
)
from ..policies import (
    TaskSpecification,
    WeightedRule,
)
from .types import PolicyCandidate, PolicyContext


class PolicyCompileError(ValueError):
    pass


def compile_candidate(candidate: PolicyCandidate, context: PolicyContext) -> TaskSpecification:
    rows = []
    for rule in candidate.rules:
        require_valid_formula(
            rule.formula,
            context.signature,
            declared_constants=_declared_constants(context),
            reject_trivial=True,
        )
        rows.append(
            WeightedRule(
                rule.rule_id,
                rule.formula,
                rule.layer,
                category=rule.category,
                within_layer_severity=rule.within_layer_severity,
                severity=rule.severity,
                message=rule.message,
                scope=rule.scope,
                remediation=rule.remediation,
                roles=rule.roles,
            )
        )
    return TaskSpecification(context.task, tuple(rows))


def _declared_constants(context: PolicyContext) -> frozenset[Constant]:
    constants = {
        context.task,
        *context.resources,
        *context.configured_constants,
        *(Constant(Sorts.OPERATION, operation.name) for operation in context.operations),
    }
    for operation in context.operations:
        constants.update(Constant(Sorts.KEY, key) for key in operation.argument_sorts)
        constants.update(Constant(Sorts.KEY, key) for key in operation.result_sorts)
    return frozenset(constants)
