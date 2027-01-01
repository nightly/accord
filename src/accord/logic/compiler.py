"""Source-independent identity, conservative profiles, and plan-owned node sharing."""

import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

from ..domain import Variable
from .syntax import (
    BOUNDED,
    FUTURE,
    PAST,
    Always,
    And,
    Atom,
    Equals,
    Eventually,
    Exists,
    ForAll,
    Formula,
    Implies,
    Next,
    Not,
    Or,
    Release,
    Truth,
    Until,
    WeakUntil,
    children,
    rebuild,
)

COMPILER_VERSION = "temporal_compiler_v2"


def value_key(value):
    """Typed constant identity."""
    if isinstance(value, tuple):
        return ("tuple", tuple(value_key(v) for v in value))
    if isinstance(value, frozenset):
        return ("frozenset", tuple(sorted(value_key(v) for v in value)))
    if value is None or isinstance(value, (str, int, float, bool)):
        return (type(value).__name__, repr(value))
    raise TypeError(
        f"compiled constant requires a stable scalar/tuple value: {type(value).__name__}"
    )


@lru_cache(maxsize=32768)
def formula_key(formula: Formula, bound: tuple[Variable, ...] = ()) -> tuple:
    return _formula_key(formula, bound)


def _formula_key(formula: Formula, bound: tuple[Variable, ...]) -> tuple:
    # Cache only the requested root. Hashing every descendant with its changing
    # binder stack repeatedly traverses large quantified bodies on cache lookup.
    def term(t):
        if isinstance(t, Variable):
            for i, v in enumerate(reversed(bound)):
                if t == v:
                    return ("bound", t.sort, i)
            return ("free", t.sort, t.uid)
        return ("constant", t.sort, value_key(t.value))

    name = type(formula).__name__
    if isinstance(formula, Truth):
        return (name, formula.value)
    if isinstance(formula, Atom):
        return (name, formula.predicate, tuple(term(t) for t in formula.terms))
    if isinstance(formula, Equals):
        return (name, term(formula.left), term(formula.right))
    if isinstance(formula, (ForAll, Exists)):
        return (
            name,
            formula.variable.sort,
            _formula_key(formula.body, bound + (formula.variable,)),
        )
    keys = tuple(_formula_key(c, bound) for c in children(formula))
    if isinstance(formula, (And, Or)):
        keys = tuple(sorted(set(keys)))
    return (name, (formula.bound,) if isinstance(formula, BOUNDED) else (), keys)


def fingerprint(formula):
    return sha256(json.dumps(formula_key(formula), separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Certificate:
    kind: str
    evidence: tuple[str, ...]
    assumptions: tuple[str, ...] = ()
    formula_fingerprint: str = ""
    signature_digest: str = ""
    scope: tuple = ()
    implementation: str = ""
    guarantees: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FormulaProfile:
    key: tuple
    history_evaluable: bool
    future_under_past: bool
    temporal_depth: int
    quantifier_depth: int
    classes: frozenset[str]
    finite_horizon: int | None
    guarded: bool
    range_restricted: bool
    certificates: tuple[Certificate, ...] = ()


@lru_cache(maxsize=8192)
def analyze(formula: Formula) -> FormulaProfile:
    parts = tuple(analyze(c) for c in children(formula))
    past = not isinstance(formula, FUTURE) and all(p.history_evaluable for p in parts)
    underneath = any(p.future_under_past for p in parts) or (isinstance(formula, PAST) and not past)
    classes = set()
    if past:
        classes.update(("history", "safety", "cosafety"))
    elif isinstance(formula, Not):
        if "obligation" in parts[0].classes:
            classes.add("obligation")
        if "safety" in parts[0].classes:
            classes.add("cosafety")
        if "cosafety" in parts[0].classes:
            classes.add("safety")
        for a, b in (("persistence", "recurrence"), ("recurrence", "persistence")):
            if a in parts[0].classes:
                classes.add(b)
    elif isinstance(formula, Implies):
        classes.update(analyze(Or((Not(formula.premise), formula.consequence))).classes)
    else:
        if isinstance(formula, (And, Or, Next, ForAll, Exists, Always, Release, WeakUntil)) and all(
            "safety" in p.classes for p in parts
        ):
            classes.add("safety")
        if isinstance(formula, (And, Or, Next, ForAll, Exists, Eventually, Until)) and all(
            "cosafety" in p.classes for p in parts
        ):
            classes.add("cosafety")
        if isinstance(formula, BOUNDED):
            for cls in ("safety", "cosafety"):
                if all(cls in p.classes for p in parts):
                    classes.add(cls)
        if isinstance(formula, (And, Or, Next)) and all("obligation" in p.classes for p in parts):
            classes.add("obligation")
        if isinstance(formula, Eventually) and "safety" in parts[0].classes:
            classes.add("persistence")
        if isinstance(formula, Always) and "cosafety" in parts[0].classes:
            classes.add("recurrence")
    if classes & {"safety", "cosafety"}:
        classes.add("obligation")
    if "obligation" in classes:
        classes.update(("persistence", "recurrence"))
    horizon = 0 if past else None
    if isinstance(formula, (And, Or, Not, Next, ForAll, Exists, *BOUNDED)) and all(
        p.finite_horizon is not None for p in parts
    ):
        horizon = max((p.finite_horizon for p in parts), default=0)
        horizon += (
            formula.bound
            if isinstance(formula, BOUNDED) and not past
            else int(isinstance(formula, Next))
        )
    # Guard recognition is deliberately a necessary-current-positive-fact test.
    guarded = all(p.guarded for p in parts)
    restricted = all(p.range_restricted for p in parts)
    if isinstance(formula, (ForAll, Exists)):
        body = formula.body
        guard = body.premise if isinstance(body, Implies) and isinstance(formula, ForAll) else body

        def atoms(f):
            if isinstance(f, Atom):
                return (f,)
            return tuple(a for c in f.operands for a in atoms(c)) if isinstance(f, And) else ()

        positive = atoms(guard)
        guarded = bool(positive)
        restricted = any(formula.variable in a.terms for a in positive)
    return FormulaProfile(
        formula_key(formula),
        past,
        underneath,
        int(isinstance(formula, FUTURE + PAST)) + max((p.temporal_depth for p in parts), default=0),
        int(isinstance(formula, (ForAll, Exists)))
        + max((p.quantifier_depth for p in parts), default=0),
        frozenset(classes or {"unknown"}),
        horizon,
        guarded,
        restricted,
    )


class NodePool:
    """Hash-consed DAG scoped to a compilation, not a process-global growing cache."""

    def __init__(self):
        self.nodes = []
        self._ids = {}
        self.edges = []

    def intern(self, formula):
        key = formula_key(formula)
        if key in self._ids:
            return self._ids[key]
        edges = tuple(self.intern(c) for c in children(formula))
        formula = rebuild(formula, (self.nodes[i] for i in edges))
        index = len(self.nodes)
        self._ids[key] = index
        self.nodes.append(formula)
        self.edges.append(edges)
        return index
