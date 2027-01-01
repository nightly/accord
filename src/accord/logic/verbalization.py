"""Deterministic controlled-English rendering for FO-LTLf+P formulas."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from ..domain.model import Constant, Sorts, Term, Variable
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
    children,
)

TermRenderer = Callable[[Term], str]
AtomRenderer = Callable[[Atom, TermRenderer], str]


class FormulaVerbalizer:
    """Render formulas without using a model or changing their semantics.

    The language deliberately spells out finite-trace and inclusive temporal
    behavior. Deployments can override atom wording while every logical
    connective remains controlled by this class.
    """

    def __init__(self, atom_renderers: Mapping[str, AtomRenderer] | None = None) -> None:
        self.atom_renderers = dict(atom_renderers or {})
        self._cache: dict[Formula, str] = {}

    def verbalize(
        self,
        formula: Formula,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> str:
        """Return a generic or witness-grounded controlled-English constraint."""

        if valuation is None:
            cached = self._cache.get(formula)
            if cached is not None:
                return cached
            rendered = self._formula(formula, _scope(formula, {}))
            self._cache[formula] = rendered
            return rendered
        return self._formula(formula, _scope(formula, valuation))

    def _formula(
        self,
        formula: Formula,
        scope: Mapping[Variable, Constant | str],
    ) -> str:
        if isinstance(formula, Truth):
            return "true" if formula.value else "false"
        if isinstance(formula, Atom):
            return self._atom(formula, scope)
        if isinstance(formula, Equals):
            return f"{self._term(formula.left, scope)} equals {self._term(formula.right, scope)}"
        if isinstance(formula, Not):
            return f"it is not the case that {self._formula(formula.operand, scope)}"
        if isinstance(formula, And):
            return self._join(
                "all of the following hold: ",
                " and ",
                (self._formula(item, scope) for item in formula.operands),
            )
        if isinstance(formula, Or):
            return self._join(
                "at least one of the following holds: ",
                " or ",
                (self._formula(item, scope) for item in formula.operands),
            )
        if isinstance(formula, Implies):
            return (
                f"if {self._formula(formula.premise, scope)}, then "
                f"{self._formula(formula.consequence, scope)}"
            )
        if isinstance(formula, Next):
            return (
                "there is a next trace position and at that next position "
                f"{self._formula(formula.operand, scope)}"
            )
        if isinstance(formula, WeakNext):
            return (
                "either this is the final trace position, or at the next position "
                f"{self._formula(formula.operand, scope)}"
            )
        if isinstance(formula, Eventually):
            return f"at this or some later position {self._formula(formula.operand, scope)}"
        if isinstance(formula, Always):
            return (
                "at every position from now through the end of the finite trace, "
                f"{self._formula(formula.operand, scope)}"
            )
        if isinstance(
            formula,
            (
                WeakUntil,
                WeakYesterday,
                Triggered,
                BoundedEventually,
                BoundedAlways,
                BoundedUntil,
                BoundedOnce,
            ),
        ):
            from .parser import format_formula

            return format_formula(formula)
        if isinstance(formula, Until):
            return (
                "there is a position at or after now where "
                f"({self._formula(formula.right, scope)}); at every earlier position from "
                f"now to just before it, ({self._formula(formula.left, scope)})"
            )
        if isinstance(formula, Release):
            return (
                "either at every position from now through the end "
                f"({self._formula(formula.right, scope)}), or there is a position at or "
                f"after now where ({self._formula(formula.left, scope)}) and at every "
                f"position from now through it ({self._formula(formula.right, scope)})"
            )
        if isinstance(formula, Yesterday):
            return (
                "there is a preceding trace position and at that preceding position "
                f"{self._formula(formula.operand, scope)}"
            )
        if isinstance(formula, Once):
            return f"at this or some earlier position {self._formula(formula.operand, scope)}"
        if isinstance(formula, Historically):
            return (
                "at every position from the beginning through now, "
                f"{self._formula(formula.operand, scope)}"
            )
        if isinstance(formula, Since):
            return (
                "there is a position at or before now where "
                f"({self._formula(formula.right, scope)}); at every later position through "
                f"now, ({self._formula(formula.left, scope)})"
            )
        if isinstance(formula, ForAll):
            label = scope[formula.variable]
            if isinstance(label, Constant):
                return self._formula(formula.body, scope)
            return (
                f"for every active {formula.variable.sort} value "
                f"{label}, {self._formula(formula.body, scope)}"
            )
        if isinstance(formula, Exists):
            label = scope[formula.variable]
            if isinstance(label, Constant):
                return self._formula(formula.body, scope)
            return (
                f"there exists an active {formula.variable.sort} value "
                f"{label} such that "
                f"{self._formula(formula.body, scope)}"
            )
        raise TypeError(f"unsupported formula type {type(formula).__name__}")

    def _atom(
        self,
        atom: Atom,
        scope: Mapping[Variable, Constant | str],
    ) -> str:
        def term(item: Term) -> str:
            return self._term(item, scope)

        custom = self.atom_renderers.get(atom.predicate)
        if custom is not None:
            return custom(atom, term)
        values = tuple(term(item) for item in atom.terms)
        predicate = atom.predicate

        if predicate in {"BeginTask", "EndTask"} and len(values) == 1:
            verb = "begins" if predicate == "BeginTask" else "ends"
            return f"task {values[0]} {verb}"
        if predicate == "Start" and len(values) == 4:
            return (
                f"agent {values[0]} starts operation {values[2]} as call {values[1]} "
                f"for task {values[3]}"
            )
        if predicate in {"Return", "Fail"} and len(values) == 1:
            verbs = {
                "Return": "returns successfully",
                "Fail": "fails",
            }
            return f"call {values[0]} {verbs[predicate]}"
        if predicate == "Authorized" and len(values) == 3:
            return (
                f"agent {values[0]} is authorized to use operation {values[1]} for task {values[2]}"
            )
        if predicate == "Sensitive" and len(values) == 1:
            return f"value {values[0]} is classified as sensitive"
        if predicate.startswith("Arg_") and len(values) == 3:
            sort = predicate.removeprefix("Arg_")
            return f"call {values[0]} has argument {values[1]} with {sort} value {values[2]}"
        if predicate.startswith("Result_") and len(values) == 3:
            sort = predicate.removeprefix("Result_")
            return f"call {values[0]} returned result {values[1]} with {sort} value {values[2]}"
        rendered = ", ".join(values)
        return f"predicate {predicate} holds" + (f" for {rendered}" if rendered else "")

    @staticmethod
    def _join(prefix: str, separator: str, items) -> str:
        values = tuple(items)
        if not values:
            return prefix.rstrip()
        return prefix + separator.join(f"({value})" for value in values)

    def _term(
        self,
        term: Term,
        scope: Mapping[Variable, Constant | str],
    ) -> str:
        if isinstance(term, Variable):
            value = scope[term]
            return self._constant(value) if isinstance(value, Constant) else value
        return self._constant(term)

    @staticmethod
    def _constant(constant: Constant) -> str:
        label = repr(constant.value)
        if constant.sort in {Sorts.VALUE, Sorts.KEY}:
            return label
        return f"{label} ({constant.sort})"


def _scope(
    formula: Formula, valuation: Mapping[Variable, Constant]
) -> dict[Variable, Constant | str]:
    """Each variable's value where the valuation grounds it, else its label.

    A label is the variable's name. Variables of the formula that share a name are numbered in
    the order they were created (`name#1`, `name#2`), not by their process-wide uid, so a formula
    reads the same in every process (a resumed training run included).
    """
    variables: set[Variable] = set()

    def visit(node: Formula) -> None:
        if isinstance(node, (ForAll, Exists)):
            variables.add(node.variable)
        terms = (
            node.terms
            if isinstance(node, Atom)
            else (node.left, node.right)
            if isinstance(node, Equals)
            else ()
        )
        variables.update(t for t in terms if isinstance(t, Variable))
        for child in children(node):
            visit(child)

    visit(formula)
    named: dict[str, list[Variable]] = {}
    for variable in sorted(variables, key=lambda v: v.uid):
        named.setdefault(variable.name, []).append(variable)
    labels = {
        v: name if len(group) == 1 else f"{name}#{i}"
        for name, group in named.items()
        for i, v in enumerate(group, 1)
    }
    return {**labels, **valuation}


_DEFAULT_VERBALIZER = FormulaVerbalizer()


def verbalize_formula(formula: Formula) -> str:
    """Render a formula with the default controlled-English vocabulary."""

    return _DEFAULT_VERBALIZER.verbalize(formula)


def verbalize_grounded(
    formula: Formula,
    valuation: Mapping[Variable, Constant],
) -> str:
    """Render the failed quantified instance selected by the monitor."""

    return _DEFAULT_VERBALIZER.verbalize(formula, valuation)
