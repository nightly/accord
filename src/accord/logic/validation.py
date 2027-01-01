"""Structural validation for executable FO-LTL formulas."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..domain.model import Constant, Signature, Variable
from .syntax import (
    Always,
    And,
    Atom,
    BoundedAlways,
    BoundedEventually,
    BoundedOnce,
    BoundedUntil,
    Equals,
    Eventually,
    Exists,
    ForAll,
    Formula,
    Historically,
    Implies,
    Next,
    Not,
    Once,
    Or,
    Release,
    Since,
    Triggered,
    Truth,
    Until,
    WeakNext,
    WeakUntil,
    WeakYesterday,
    Yesterday,
)


@dataclass(frozen=True, slots=True)
class FormulaValidationIssue:
    """One deterministic structural problem in a formula."""

    code: str
    path: str
    message: str


def validate_formula(
    formula: Formula,
    signature: Signature,
    *,
    declared_constants: Iterable[Constant] | None = None,
    require_closed: bool = True,
    reject_trivial: bool = False,
) -> tuple[FormulaValidationIssue, ...]:
    """Return every structural issue found without evaluating a trace.

    ``declared_constants`` is an optional closed-world boundary. When supplied,
    constants occurring in the formula must have been declared by the caller.
    """

    declared = frozenset(declared_constants) if declared_constants is not None else None
    known_sorts = {
        sort for predicate in signature.predicates.values() for sort in predicate.argument_sorts
    }
    issues: list[FormulaValidationIssue] = []

    if reject_trivial and isinstance(formula, Truth):
        issues.append(
            FormulaValidationIssue(
                "formula.trivial",
                "$",
                "top-level truth constants are not executable coordination rules",
            )
        )

    def term_issues(term, path: str, bound: frozenset[Variable]) -> None:
        if isinstance(term, Variable):
            if term.sort not in known_sorts:
                issues.append(
                    FormulaValidationIssue(
                        "formula.unknown_sort", path, f"unknown variable sort {term.sort!r}"
                    )
                )
            if term not in bound:
                issues.append(
                    FormulaValidationIssue(
                        "formula.unbound_variable",
                        path,
                        f"variable {term.name}:{term.sort} is not bound",
                    )
                )
            return
        if not isinstance(term, Constant):
            issues.append(
                FormulaValidationIssue(
                    "formula.invalid_term", path, f"unsupported term {type(term).__name__}"
                )
            )
            return
        if term.sort not in known_sorts:
            issues.append(
                FormulaValidationIssue(
                    "formula.unknown_sort", path, f"unknown constant sort {term.sort!r}"
                )
            )
        if declared is not None and term not in declared:
            issues.append(
                FormulaValidationIssue(
                    "formula.undeclared_constant",
                    path,
                    f"constant {term.value!r}:{term.sort} is not declared",
                )
            )

    def visit(node: Formula, path: str, bound: frozenset[Variable]) -> None:
        if isinstance(node, Truth):
            return
        if isinstance(node, Atom):
            try:
                signature.validate_terms(node.predicate, node.terms)
            except KeyError:
                issues.append(
                    FormulaValidationIssue(
                        "formula.unknown_predicate", path, f"unknown predicate {node.predicate!r}"
                    )
                )
            except TypeError as exc:
                code = (
                    "formula.arity_mismatch"
                    if "arguments, got" in str(exc)
                    else "formula.sort_mismatch"
                )
                issues.append(FormulaValidationIssue(code, path, str(exc)))
            for index, term in enumerate(node.terms):
                term_issues(term, f"{path}.terms[{index}]", bound)
            return
        if isinstance(node, Equals):
            term_issues(node.left, f"{path}.left", bound)
            term_issues(node.right, f"{path}.right", bound)
            return
        if isinstance(node, Not):
            visit(node.operand, f"{path}.operand", bound)
            return
        if isinstance(node, (And, Or)):
            for index, operand in enumerate(node.operands):
                visit(operand, f"{path}.operands[{index}]", bound)
            return
        if isinstance(node, Implies):
            visit(node.premise, f"{path}.premise", bound)
            visit(node.consequence, f"{path}.consequence", bound)
            return
        if isinstance(
            node,
            (
                Next,
                WeakNext,
                Eventually,
                Always,
                Yesterday,
                Once,
                Historically,
                WeakYesterday,
                BoundedEventually,
                BoundedAlways,
                BoundedOnce,
            ),
        ):
            visit(node.operand, f"{path}.operand", bound)
            return
        if isinstance(node, (Until, Release, Since, WeakUntil, Triggered, BoundedUntil)):
            visit(node.left, f"{path}.left", bound)
            visit(node.right, f"{path}.right", bound)
            return
        if isinstance(node, (ForAll, Exists)):
            if node.variable.sort not in known_sorts:
                issues.append(
                    FormulaValidationIssue(
                        "formula.unknown_sort",
                        f"{path}.variable",
                        f"unknown quantified sort {node.variable.sort!r}",
                    )
                )
            visit(node.body, f"{path}.body", bound | {node.variable})
            return
        issues.append(
            FormulaValidationIssue(
                "formula.unsupported_node", path, f"unsupported node {type(node).__name__}"
            )
        )

    visit(formula, "$", frozenset())
    if require_closed:
        known_unbound = {
            issue.message for issue in issues if issue.code == "formula.unbound_variable"
        }
        for variable in formula.free_variables:
            message = f"variable {variable.name}:{variable.sort} is not bound"
            if message not in known_unbound:
                issues.append(FormulaValidationIssue("formula.free_variable", "$", message))
    return tuple(issues)


def require_valid_formula(
    formula: Formula,
    signature: Signature,
    **kwargs: object,
) -> None:
    """Raise one stable error containing all structural diagnostics."""

    issues = validate_formula(formula, signature, **kwargs)
    if issues:
        detail = "; ".join(f"{item.code} at {item.path}: {item.message}" for item in issues)
        raise ValueError(detail)
