"""Many-sorted future/past FO-LTL+P formula AST and Python DSL."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property

from ..domain.model import Term, Variable


class Formula:
    """Base class for immutable formulas."""

    def __and__(self, other: Formula) -> Formula:
        return and_(self, other)

    def __or__(self, other: Formula) -> Formula:
        return or_(self, other)

    def __invert__(self) -> Formula:
        return negate(self)

    def implies(self, other: Formula) -> Formula:
        return Implies(self, other)

    def __rshift__(self, other: Formula) -> Formula:
        """Convenient implication operator: ``premise >> consequence``."""

        return Implies(self, other)

    def __bool__(self) -> bool:  # pragma: no cover - protects users from mistakes
        raise TypeError("logical formulas cannot be used as Python booleans")

    @property
    def free_variables(self) -> frozenset[Variable]:
        return free_variables(self)

    @cached_property
    def _is_past_formula(self) -> bool:
        # AST nodes are immutable. Keep this structural fact on the node rather
        # than in a global cache that hashes and retains whole formula trees.
        return not isinstance(self, FUTURE) and all(is_past_formula(c) for c in children(self))


def _cache_structural_hash(cls):
    """Memoize the generated hash on immutable nodes without changing equality.

    Frozen slotted dataclasses serialize only their fields, so this process-local
    cache is discarded by pickle/deepcopy and never crosses hash-seed boundaries.
    """
    structural_hash = cls.__hash__

    def cached_hash(self):
        value = self.__dict__.get("_structural_hash")
        if value is None:
            value = structural_hash(self)
            self.__dict__["_structural_hash"] = value
        return value

    cls.__hash__ = cached_hash
    return cls


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Truth(Formula):
    value: bool

    def __str__(self) -> str:
        return "⊤" if self.value else "⊥"


TOP = Truth(True)
BOTTOM = Truth(False)


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Atom(Formula):
    predicate: str
    terms: tuple[Term, ...] = ()

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(map(str, self.terms))})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Equals(Formula):
    left: Term
    right: Term

    def __post_init__(self) -> None:
        if self.left.sort != self.right.sort:
            raise TypeError(
                f"cannot compare terms of different sorts: {self.left.sort} and {self.right.sort}"
            )

    def __str__(self) -> str:
        return f"({self.left} = {self.right})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Not(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"¬{parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class And(Formula):
    operands: tuple[Formula, ...]

    def __str__(self) -> str:
        return "(" + " ∧ ".join(map(str, self.operands)) + ")"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Or(Formula):
    operands: tuple[Formula, ...]

    def __str__(self) -> str:
        return "(" + " ∨ ".join(map(str, self.operands)) + ")"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Implies(Formula):
    premise: Formula
    consequence: Formula

    def __str__(self) -> str:
        return f"({self.premise} → {self.consequence})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Next(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"X {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class WeakNext(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"X̃ {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Eventually(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"F {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Always(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"G {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Until(Formula):
    left: Formula
    right: Formula

    def __str__(self) -> str:
        return f"({self.left} U {self.right})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Release(Formula):
    left: Formula
    right: Formula

    def __str__(self) -> str:
        return f"({self.left} R {self.right})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Yesterday(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"Y {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Once(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"O {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Historically(Formula):
    operand: Formula

    def __str__(self) -> str:
        return f"H {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Since(Formula):
    left: Formula
    right: Formula

    def __str__(self) -> str:
        return f"({self.left} S {self.right})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class ForAll(Formula):
    variable: Variable
    body: Formula

    def __str__(self) -> str:
        return f"∀{self.variable.name}:{self.variable.sort}. {self.body}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Exists(Formula):
    variable: Variable
    body: Formula

    def __str__(self) -> str:
        return f"∃{self.variable.name}:{self.variable.sort}. {self.body}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class WeakUntil(Formula):
    left: Formula
    right: Formula

    def __str__(self):
        return f"({self.left} W {self.right})"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class WeakYesterday(Formula):
    operand: Formula

    def __str__(self):
        return f"Z {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class Triggered(Formula):
    left: Formula
    right: Formula

    def __str__(self):
        return f"({self.left} T {self.right})"


def _check_bound(bound):
    if type(bound) is not int or bound < 0:
        raise ValueError("temporal bound must be a nonnegative integer")


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class BoundedEventually(Formula):
    operand: Formula
    bound: int

    def __post_init__(self):
        _check_bound(self.bound)

    def __str__(self):
        return f"F<={self.bound} {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class BoundedAlways(Formula):
    operand: Formula
    bound: int

    def __post_init__(self):
        _check_bound(self.bound)

    def __str__(self):
        return f"G<={self.bound} {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class BoundedOnce(Formula):
    operand: Formula
    bound: int

    def __post_init__(self):
        _check_bound(self.bound)

    def __str__(self):
        return f"O<={self.bound} {parenthesize(self.operand)}"


@_cache_structural_hash
@dataclass(frozen=True, slots=True)
class BoundedUntil(Formula):
    left: Formula
    right: Formula
    bound: int

    def __post_init__(self):
        _check_bound(self.bound)

    def __str__(self):
        return f"({self.left} U<={self.bound} {self.right})"


FUTURE = (
    Next,
    WeakNext,
    Eventually,
    Always,
    Until,
    Release,
    WeakUntil,
    BoundedEventually,
    BoundedAlways,
    BoundedUntil,
)
PAST = (Yesterday, WeakYesterday, Once, Historically, Since, Triggered, BoundedOnce)
BOUNDED = (BoundedEventually, BoundedAlways, BoundedUntil, BoundedOnce)


@cache
def _field_names(cls: type) -> tuple[str, ...]:
    """A node class's dataclass field names."""
    from dataclasses import fields

    return tuple(field.name for field in fields(cls))


def children(formula: Formula) -> tuple[Formula, ...]:
    """Structural children in source order, excluding terms and operator parameters."""
    result = []
    for name in _field_names(type(formula)):
        value = getattr(formula, name)
        if isinstance(value, Formula):
            result.append(value)
        elif isinstance(value, tuple):
            result.extend(x for x in value if isinstance(x, Formula))
    return tuple(result)


def rebuild(formula: Formula, operands: Iterable[Formula]) -> Formula:
    from dataclasses import replace

    operands = iter(operands)
    updates = {}
    for name in _field_names(type(formula)):
        value = getattr(formula, name)
        if isinstance(value, Formula):
            updates[name] = next(operands)
        elif isinstance(value, tuple) and value and all(isinstance(x, Formula) for x in value):
            updates[name] = tuple(next(operands) for _ in value)
    if next(operands, None) is not None:
        raise ValueError("too many formula children")
    return replace(formula, **updates)


def fold(formula, algebra):
    return algebra(formula, tuple(fold(child, algebra) for child in children(formula)))


def atom(predicate: str, *terms: Term) -> Atom:
    return Atom(predicate, tuple(terms))


def eq(left: Term, right: Term) -> Equals:
    return Equals(left, right)


def neq(left: Term, right: Term) -> Formula:
    return Not(Equals(left, right))


def negate(formula: Formula) -> Formula:
    if isinstance(formula, Truth):
        return TOP if not formula.value else BOTTOM
    if isinstance(formula, Not):
        return formula.operand
    return Not(formula)


def and_(*formulas: Formula) -> Formula:
    flattened: list[Formula] = []
    for formula in formulas:
        if formula == BOTTOM:
            return BOTTOM
        if formula == TOP:
            continue
        if isinstance(formula, And):
            flattened.extend(formula.operands)
        else:
            flattened.append(formula)
    if not flattened:
        return TOP
    if len(flattened) == 1:
        return flattened[0]
    return And(tuple(flattened))


def or_(*formulas: Formula) -> Formula:
    flattened: list[Formula] = []
    for formula in formulas:
        if formula == TOP:
            return TOP
        if formula == BOTTOM:
            continue
        if isinstance(formula, Or):
            flattened.extend(formula.operands)
        else:
            flattened.append(formula)
    if not flattened:
        return BOTTOM
    if len(flattened) == 1:
        return flattened[0]
    return Or(tuple(flattened))


def implies(premise: Formula, consequence: Formula) -> Formula:
    return Implies(premise, consequence)


def forall(variables: Variable | Iterable[Variable], body: Formula) -> Formula:
    if isinstance(variables, Variable):
        return ForAll(variables, body)
    result = body
    for variable in reversed(tuple(variables)):
        result = ForAll(variable, result)
    return result


def exists(variables: Variable | Iterable[Variable], body: Formula) -> Formula:
    if isinstance(variables, Variable):
        return Exists(variables, body)
    result = body
    for variable in reversed(tuple(variables)):
        result = Exists(variable, result)
    return result


def last() -> Formula:
    """The finite-trace ``last`` abbreviation: weak-next false."""

    return WeakNext(BOTTOM)


def parenthesize(formula: Formula) -> str:
    if isinstance(formula, (Atom, Truth, Equals)):
        return str(formula)
    return f"({formula})"


def free_variables(formula: Formula) -> frozenset[Variable]:
    if isinstance(formula, Atom):
        return frozenset(t for t in formula.terms if isinstance(t, Variable))
    if isinstance(formula, Equals):
        return frozenset(t for t in (formula.left, formula.right) if isinstance(t, Variable))
    result = frozenset().union(*(free_variables(c) for c in children(formula)))
    return result - {formula.variable} if isinstance(formula, (ForAll, Exists)) else result


def substitute(formula: Formula, valuation: Mapping[Variable, Term]) -> Formula:
    """Capture-avoiding substitution of free variables by typed terms."""

    def term(value: Term) -> Term:
        replacement = valuation.get(value) if isinstance(value, Variable) else None
        if replacement is None:
            return value
        if replacement.sort != value.sort:
            raise TypeError(
                f"substitution for {value.name} expects {value.sort}, got {replacement.sort}"
            )
        return replacement

    if isinstance(formula, Truth):
        return formula
    if isinstance(formula, Atom):
        return Atom(formula.predicate, tuple(term(item) for item in formula.terms))
    if isinstance(formula, Equals):
        return Equals(term(formula.left), term(formula.right))
    if isinstance(formula, (ForAll, Exists)):
        nested = {key: value for key, value in valuation.items() if key != formula.variable}
        return type(formula)(formula.variable, substitute(formula.body, nested))
    return rebuild(formula, (substitute(c, valuation) for c in children(formula)))


def is_past_formula(formula: Formula) -> bool:
    """Whether the formula is history-evaluable at an observed position."""
    return formula._is_past_formula


def formula_size(formula: Formula) -> int:
    return 1 + sum(formula_size(c) for c in children(formula))
