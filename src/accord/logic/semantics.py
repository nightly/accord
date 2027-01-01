"""Observed-prefix evaluation and paper-level three-valued runtime verdicts."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from ..domain.model import (
    Constant,
    GroundFact,
    Interpretation,
    PredicateKind,
    Term,
    Trace,
    Variable,
)
from .explanation import Explanation
from .guards import GuardedBindings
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
from .verdict import EvaluationResult


class Evaluator(GuardedBindings, Explanation):
    """Evaluate many-sorted future/past finite-trace formulas."""

    def __init__(
        self,
        trace: Trace,
        interpretation: Interpretation | None = None,
        *,
        guarded_expansion: bool = True,
    ) -> None:
        if len(trace) == 0:
            raise ValueError("temporal formulas require a non-empty finite trace")
        self.guarded_expansion = guarded_expansion
        self.trace = trace
        self.interpretation = interpretation or Interpretation()
        self.interpretation.validate(trace.signature)
        self._cache: dict[tuple[Formula, int, tuple[tuple[int, Constant], ...]], bool] = {}
        self._active_domains: dict[tuple[str, int], tuple[Constant, ...]] = {}
        self._event_facts: dict[str, tuple[tuple[int, GroundFact], ...]] = {}

    def check(
        self,
        formula: Formula,
        position: int = 0,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> bool:
        self.trace._check_position(position)
        env = dict(valuation or {})
        self._validate_valuation(env)
        return self._eval(formula, position, env)

    def check_at_end(
        self,
        formula: Formula,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> bool:
        return self.check(formula, len(self.trace) - 1, valuation)

    def explain(
        self,
        formula: Formula,
        position: int = 0,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> EvaluationResult:
        self.trace._check_position(position)
        env = dict(valuation or {})
        self._validate_valuation(env)
        satisfied = self._eval(formula, position, env)
        if satisfied:
            return self._explain_true(formula, position, env)
        return self._explain_false(formula, position, env)

    def explain_at_end(
        self,
        formula: Formula,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> EvaluationResult:
        return self.explain(formula, len(self.trace) - 1, valuation)

    def guarded_bindings(
        self,
        formula: ForAll,
        position: int = 0,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> tuple[Mapping[Variable, Constant], ...]:
        """Return the deterministic guarded join used by a universal rule."""

        self.trace._check_position(position)
        env = dict(valuation or {})
        self._validate_valuation(env)
        guarded = self._guarded_quantifier_assignments(formula, position, env)
        if guarded is None:
            raise ValueError("formula has no guarded universal binding plan")
        _body, assignments = guarded
        return tuple(MappingProxyType(dict(assignment)) for assignment in assignments)

    def guarded_quantifier_expansion(
        self,
        formula: ForAll | Exists,
        position: int = 0,
        valuation: Mapping[Variable, Constant] | None = None,
    ) -> tuple[Formula, tuple[Mapping[Variable, Constant], ...]] | None:
        """Expose the exact range-restricted expansion used by finite backends."""

        self.trace._check_position(position)
        env = dict(valuation or {})
        self._validate_valuation(env)
        expanded = self._guarded_quantifier_assignments(formula, position, env)
        if expanded is None:
            return None
        body, assignments = expanded
        return body, tuple(MappingProxyType(dict(item)) for item in assignments)

    def _validate_valuation(self, valuation: Mapping[Variable, Constant]) -> None:
        for variable, value in valuation.items():
            if variable.sort != value.sort:
                raise TypeError(
                    f"valuation for {variable.name} expects {variable.sort}, got {value.sort}"
                )

    def _valuation_key(
        self, valuation: Mapping[Variable, Constant]
    ) -> tuple[tuple[int, Constant], ...]:
        return tuple(sorted(((variable.uid, value) for variable, value in valuation.items())))

    def _resolve(self, term: Term, valuation: Mapping[Variable, Constant]) -> Constant:
        if isinstance(term, Constant):
            return term
        try:
            value = valuation[term]
        except KeyError as exc:
            raise ValueError(f"unbound variable {term.name}:{term.sort}") from exc
        if value.sort != term.sort:  # pragma: no cover - validated at public boundary
            raise TypeError(f"valuation sort mismatch for {term}")
        return value

    def _active_domain(self, sort: str, position: int) -> tuple[Constant, ...]:
        key = (sort, position)
        cached = self._active_domains.get(key)
        if cached is None:
            cached = self.trace.active_domain(
                sort,
                position,
                self.interpretation.constants,
            )
            self._active_domains[key] = cached
        return cached

    def _eval(
        self,
        formula: Formula,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> bool:
        key = (formula, position, self._valuation_key(valuation))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        result: bool
        if isinstance(formula, Truth):
            result = formula.value
        elif isinstance(formula, Atom):
            result = self._eval_atom(formula, position, valuation)
        elif isinstance(formula, Equals):
            result = self._resolve(formula.left, valuation) == self._resolve(
                formula.right, valuation
            )
        elif isinstance(formula, Not):
            result = not self._eval(formula.operand, position, valuation)
        elif isinstance(formula, And):
            result = all(self._eval(item, position, valuation) for item in formula.operands)
        elif isinstance(formula, Or):
            result = any(self._eval(item, position, valuation) for item in formula.operands)
        elif isinstance(formula, Implies):
            result = (not self._eval(formula.premise, position, valuation)) or self._eval(
                formula.consequence, position, valuation
            )
        elif isinstance(formula, WeakYesterday):
            result = position == 0 or self._eval(formula.operand, position - 1, valuation)
        elif isinstance(formula, Triggered):
            result = not self._eval(
                Since(Not(formula.left), Not(formula.right)), position, valuation
            )
        elif isinstance(formula, WeakUntil):
            result = self._eval(
                Until(formula.left, formula.right), position, valuation
            ) or self._eval(Always(formula.left), position, valuation)
        elif isinstance(formula, (BoundedEventually, BoundedAlways)):
            op = any if isinstance(formula, BoundedEventually) else all
            result = op(
                self._eval(formula.operand, i, valuation)
                for i in range(position, min(len(self.trace), position + formula.bound + 1))
            )
        elif isinstance(formula, BoundedOnce):
            result = any(
                self._eval(formula.operand, i, valuation)
                for i in range(max(0, position - formula.bound), position + 1)
            )
        elif isinstance(formula, BoundedUntil):
            result = any(
                self._eval(formula.right, j, valuation)
                and all(self._eval(formula.left, i, valuation) for i in range(position, j))
                for j in range(position, min(len(self.trace), position + formula.bound + 1))
            )
        elif isinstance(formula, Next):
            result = position + 1 < len(self.trace) and self._eval(
                formula.operand, position + 1, valuation
            )
        elif isinstance(formula, WeakNext):
            result = position + 1 >= len(self.trace) or self._eval(
                formula.operand, position + 1, valuation
            )
        elif isinstance(formula, Eventually):
            result = any(
                self._eval(formula.operand, future, valuation)
                for future in range(position, len(self.trace))
            )
        elif isinstance(formula, Always):
            result = all(
                self._eval(formula.operand, future, valuation)
                for future in range(position, len(self.trace))
            )
        elif isinstance(formula, Until):
            result = self._eval_until(formula, position, valuation)
        elif isinstance(formula, Release):
            # Standard dual over finite traces.
            result = not self._eval_until(
                Until(Not(formula.left), Not(formula.right)), position, valuation
            )
        elif isinstance(formula, Yesterday):
            result = position > 0 and self._eval(formula.operand, position - 1, valuation)
        elif isinstance(formula, Once):
            result = any(
                self._eval(formula.operand, past, valuation) for past in range(position + 1)
            )
        elif isinstance(formula, Historically):
            result = all(
                self._eval(formula.operand, past, valuation) for past in range(position + 1)
            )
        elif isinstance(formula, Since):
            result = self._eval_since(formula, position, valuation)
        elif isinstance(formula, ForAll):
            guarded = self._guarded_quantifier_assignments(
                formula,
                position,
                valuation,
            )
            if guarded is None:
                result = all(
                    self._eval(
                        formula.body,
                        position,
                        {**valuation, formula.variable: value},
                    )
                    for value in self._quantified_domain(formula, position, valuation)
                )
            else:
                body, assignments = guarded
                result = all(self._eval(body, position, assignment) for assignment in assignments)
        elif isinstance(formula, Exists):
            guarded = self._guarded_quantifier_assignments(
                formula,
                position,
                valuation,
            )
            if guarded is None:
                result = any(
                    self._eval(
                        formula.body,
                        position,
                        {**valuation, formula.variable: value},
                    )
                    for value in self._quantified_domain(formula, position, valuation)
                )
            else:
                body, assignments = guarded
                result = any(self._eval(body, position, assignment) for assignment in assignments)
        else:  # pragma: no cover - exhaustive over the library AST
            raise TypeError(f"unsupported formula type {type(formula).__name__}")

        self._cache[key] = result
        return result

    def _eval_atom(
        self,
        formula: Atom,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> bool:
        resolved = tuple(self._resolve(term, valuation) for term in formula.terms)
        self.trace.signature.validate_terms(formula.predicate, resolved)
        fact = GroundFact(formula.predicate, resolved)
        kind = self.trace.signature.get(formula.predicate).kind
        if kind is PredicateKind.EVENT:
            return fact in self.trace.event(position).facts
        if kind is PredicateKind.RIGID:
            return self.interpretation.holds(fact)
        raise AssertionError(f"unknown predicate kind {kind}")  # pragma: no cover

    def _eval_until(
        self,
        formula: Until,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> bool:
        for endpoint in range(position, len(self.trace)):
            if not self._eval(formula.right, endpoint, valuation):
                continue
            if all(
                self._eval(formula.left, middle, valuation) for middle in range(position, endpoint)
            ):
                return True
        return False

    def _eval_since(
        self,
        formula: Since,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> bool:
        for start in range(position, -1, -1):
            if not self._eval(formula.right, start, valuation):
                continue
            if all(
                self._eval(formula.left, middle, valuation)
                for middle in range(start + 1, position + 1)
            ):
                return True
        return False
