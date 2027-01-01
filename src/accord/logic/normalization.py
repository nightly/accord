"""Boolean recognition form, never a source AST or temporal-semantics rewrite."""

from dataclasses import fields, replace
from functools import lru_cache

from .syntax import And, Formula, Implies, Not, Or, Truth


@lru_cache(maxsize=8192)
def analysis_normal_form(formula: Formula) -> Formula:
    """Eliminate implication, double negation and Boolean De Morgan wrappers.

    Recurse through temporal/quantifier nodes without moving negation or binders
    across them. In particular, !Y p is not rewritten to Y !p at the initial
    position. The caller retains the original AST for derivatives and diagnostics.
    """
    return _analysis_normal_form(formula)


def _analysis_normal_form(formula: Formula) -> Formula:
    # Cache requested roots only. Recursively hashing every deep subtree costs
    # more than its normalization on large quantified cardinality formulas.
    if isinstance(formula, Implies):
        return _analysis_normal_form(Or((Not(formula.premise), formula.consequence)))
    if isinstance(formula, Not):
        child = _analysis_normal_form(formula.operand)
        if isinstance(child, Not):
            return _analysis_normal_form(child.operand)
        if isinstance(child, Truth):
            return Truth(not child.value)
        if isinstance(child, (And, Or)):
            op = Or if isinstance(child, And) else And
            return _analysis_normal_form(op(tuple(Not(x) for x in child.operands)))
        return Not(child)
    if isinstance(formula, (And, Or)):
        operands = []
        for operand in formula.operands:
            child = _analysis_normal_form(operand)
            operands.extend(child.operands if isinstance(child, type(formula)) else (child,))
        return type(formula)(tuple(operands))
    updates = {}
    for field in fields(formula):
        value = getattr(formula, field.name)
        if isinstance(value, Formula):
            updates[field.name] = _analysis_normal_form(value)
        elif isinstance(value, tuple) and all(isinstance(x, Formula) for x in value):
            updates[field.name] = tuple(_analysis_normal_form(x) for x in value)
    return replace(formula, **updates) if updates else formula
