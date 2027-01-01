"""Bounded class-directed compilation and cached DAG derivatives.

Class labels select representations. Only alphabet/certificate evidence permits
exact settlement. Exhausted compilation leaves the existing solver path intact.
"""

from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import product
from time import monotonic

from .compiler import formula_key
from .progression import canonicalize_progression
from .syntax import (
    BOTTOM,
    TOP,
    Always,
    And,
    BoundedAlways,
    BoundedEventually,
    BoundedUntil,
    Eventually,
    Exists,
    ForAll,
    Implies,
    Next,
    Not,
    Or,
    Release,
    Until,
    WeakUntil,
    children,
    is_past_formula,
)
from .tableau import SolverUnavailable, TemporalSolver


@dataclass(frozen=True)
class PlanCost:
    control_nodes: int
    history_dependencies: int
    indexed_generators: int
    scanning_generators: int
    solver_queries: int

    @property
    def estimate(self):
        return (
            self.control_nodes
            + 2 * self.history_dependencies
            + self.indexed_generators
            + 32 * self.scanning_generators
            + 64 * self.solver_queries
        )


class DagExecutor:
    def __init__(self, pool, max_entries=8192):
        self.pool = pool
        self.cache = OrderedDict()
        self.max_entries = max_entries
        self.leaves = {}

    def dependencies(self, node):
        if node not in self.leaves:
            formula = self.pool.nodes[node]
            if is_past_formula(formula):
                result = (formula,)
            elif isinstance(formula, (ForAll, Exists)):
                raise ValueError("future quantifiers use the reference derivative")
            else:
                result = tuple(
                    dict.fromkeys(
                        f for child in self.pool.edges[node] for f in self.dependencies(child)
                    )
                )
            self.leaves[node] = result
        return self.leaves[node]

    def step(self, node, evaluate):
        leaves = self.dependencies(node)
        values = tuple(bool(evaluate(f)) for f in leaves)
        key = (node, values)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        valuation = dict(zip(leaves, values, strict=True))
        memo = {}

        def intern(f):
            return self.pool.intern(canonicalize_progression(f))

        def combine(op, *nodes):
            return intern(op(tuple(self.pool.nodes[n] for n in nodes)))

        def delta(n):
            if n in memo:
                return memo[n]
            f = self.pool.nodes[n]
            edges = self.pool.edges[n]
            if is_past_formula(f):
                result = intern(TOP if valuation[f] else BOTTOM)
            elif isinstance(f, Next):
                result = edges[0]
            elif isinstance(f, Not):
                result = intern(Not(self.pool.nodes[delta(edges[0])]))
            elif isinstance(f, (And, Or)):
                result = combine(type(f), *(delta(c) for c in edges))
            elif isinstance(f, Implies):
                left, right = (delta(c) for c in edges)
                result = combine(Or, intern(Not(self.pool.nodes[left])), right)
            elif isinstance(f, (BoundedEventually, BoundedAlways, BoundedUntil)):
                right = delta(edges[-1])
                if f.bound == 0:
                    result = right
                else:
                    later = intern(replace(f, bound=f.bound - 1))
                    result = (
                        combine(And, right, later)
                        if isinstance(f, BoundedAlways)
                        else combine(Or, right, combine(And, delta(edges[0]), later))
                        if isinstance(f, BoundedUntil)
                        else combine(Or, right, later)
                    )
            elif isinstance(f, (Eventually, Always)):
                result = combine(Or if isinstance(f, Eventually) else And, delta(edges[0]), n)
            elif isinstance(f, (Until, WeakUntil, Release)):
                left, right = (delta(c) for c in edges)
                inner, outer = (Or, And) if isinstance(f, Release) else (And, Or)
                result = combine(outer, right, combine(inner, left, n))
            else:
                raise TypeError(type(f).__name__)
            memo[n] = result
            return result

        result = delta(node)
        self.cache[key] = result
        if len(self.cache) > self.max_entries:
            self.cache.popitem(last=False)
        return result


@dataclass(frozen=True)
class DerivativeAutomaton:
    verdicts: dict
    transitions: dict
    atoms: tuple

    def step(self, control, evaluator, position):
        observation = tuple(evaluator.check(a, position) for a in self.atoms)
        return self.transitions[control, observation]


def compile_automaton(root, executor, solver):
    """Enumerate a small reachable derivative automaton, or return no candidate."""
    from .syntax import Atom, Truth

    def atomic(f):
        if isinstance(f, Atom):
            return (f,)
        return tuple(a for c in children(f) for a in atomic(c))

    atoms = tuple(sorted(set(atomic(executor.pool.nodes[root])), key=formula_key))
    if len(atoms) > 8:
        return None
    start = monotonic()
    seconds = min(1.0, solver.limits.timeout_seconds / 4)
    budget = min(2048, solver.limits.max_states)
    transitions, verdicts, pending = {}, {}, [root]
    work = 0
    try:
        while pending:
            node = pending.pop()
            if node in verdicts:
                continue
            remaining = seconds - (monotonic() - start)
            if remaining <= 0 or work >= budget:
                return None
            bounded_solver = TemporalSolver(
                replace(solver.limits, timeout_seconds=remaining, max_states=max(1, budget - work))
            )
            verdict = bounded_solver.settle(executor.pool.nodes[node])
            if "unavailable" in verdict.reason:
                return None
            verdicts[node] = verdict
            solver.cache.update(bounded_solver.cache)
            for bits in product((False, True), repeat=len(atoms)):
                work += 1
                if work > budget or monotonic() - start > seconds:
                    return None
                valuation = dict(zip(atoms, bits, strict=True))

                def evaluate(f, valuation=valuation):
                    if isinstance(f, Truth):
                        return f.value
                    if isinstance(f, Atom):
                        return valuation[f]
                    if isinstance(f, Not):
                        return not evaluate(f.operand)
                    if isinstance(f, And):
                        return all(evaluate(c) for c in f.operands)
                    if isinstance(f, Or):
                        return any(evaluate(c) for c in f.operands)
                    if isinstance(f, Implies):
                        return not evaluate(f.premise) or evaluate(f.consequence)
                    raise ValueError("not a propositional valuation")

                target = executor.step(node, evaluate)
                transitions[node, bits] = target
                if target not in verdicts:
                    pending.append(target)
        return DerivativeAutomaton(verdicts, transitions, atoms)
    except (SolverUnavailable, ValueError, KeyError, RecursionError):
        return None


def strategy_name(profile, relational, automaton):
    if relational:
        return "relational"
    if profile.history_evaluable:
        return "history"
    if profile.finite_horizon is not None:
        return "finite_horizon"
    if automaton:
        for name in ("safety", "cosafety", "obligation"):
            if name in profile.classes:
                return name
    return "general"
