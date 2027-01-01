"""Finite safety games and exact sort-preserving relational quotients.

This module solves games, not arbitrary FO-LTL synthesis. Profile compilers
are responsible for supplying a complete, total transition relation.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import permutations, product
from math import isfinite
from types import MappingProxyType

from ..domain import Constant, GroundFact


class SynthesisError(ValueError):
    """A profile cannot be admitted or completely solved."""


class ProfileInvariantError(RuntimeError):
    """Observed execution is outside its admitted environment model."""


class Owner(str, Enum):
    AGENT = "agent"
    ENVIRONMENT = "environment"


@dataclass(frozen=True)
class RelationalState:
    control: str
    owner: Owner
    facts: frozenset[GroundFact] = frozenset()
    registers: tuple[tuple[str, Constant], ...] = ()
    unsafe: bool = False

    def __post_init__(self):
        object.__setattr__(self, "owner", Owner(self.owner))
        object.__setattr__(self, "facts", frozenset(self.facts))
        object.__setattr__(self, "registers", tuple(self.registers))
        if len(dict(self.registers)) != len(self.registers):
            raise SynthesisError("register names must be unique")

    @property
    def objects(self) -> frozenset[Constant]:
        return frozenset(
            [c for fact in self.facts for c in fact.arguments] + [c for _, c in self.registers]
        )


def constant_key(constant: Constant) -> tuple:
    """Stable, equality-consistent names for distinguished scalar constants."""
    value = constant.value
    if value is None:
        token = ("none", "")
    elif isinstance(value, (bool, int)):
        token = ("number", str(int(value)), "1")
    elif isinstance(value, float) and isfinite(value):
        numerator, denominator = value.as_integer_ratio()
        token = ("number", str(numerator), str(denominator))
    elif isinstance(value, str):
        token = ("string", value)
    else:
        raise SynthesisError("distinguished constants must have finite scalar values")
    return (constant.sort, *token)


def canonical_key(state: RelationalState, distinguished: frozenset[Constant]) -> tuple:
    """Exact canonical labelling."""
    fixed = {c: constant_key(c) for c in distinguished}
    objects = state.objects - distinguished
    sorts = sorted({c.sort for c in objects})
    groups = [tuple(c for c in objects if c.sort == sort) for sort in sorts]
    best = None
    for ordering in product(*(permutations(group) for group in groups)):
        names = {
            obj: (obj.sort, "object", index)
            for group in ordering
            for index, obj in enumerate(group)
        }

        def name(c, names=names):
            return names[c] if c in names else (c.sort, "constant", fixed[c])

        key = (
            state.control,
            state.owner.value,
            state.unsafe,
            tuple(sorted((f.predicate, tuple(name(c) for c in f.arguments)) for f in state.facts)),
            tuple(sorted((slot, name(c)) for slot, c in state.registers)),
        )
        if best is None or key < best:
            best = key
    assert best is not None
    return best


@dataclass(frozen=True)
class SafetyGame:
    owners: Mapping[Hashable, Owner]
    successors: Mapping[Hashable, frozenset[Hashable]]
    unsafe: frozenset[Hashable]
    initial: Hashable

    def __post_init__(self):
        object.__setattr__(self, "unsafe", frozenset(self.unsafe))
        owners = {key: Owner(value) for key, value in self.owners.items()}
        successors = {key: frozenset(value) for key, value in self.successors.items()}
        states = set(owners)
        if self.initial not in states or not self.unsafe <= states or set(successors) != states:
            raise SynthesisError("game state sets are inconsistent")
        if any(not targets or not targets <= states for targets in successors.values()):
            raise SynthesisError("certified games must be total and contain every successor")
        object.__setattr__(self, "owners", MappingProxyType(owners))
        object.__setattr__(self, "successors", MappingProxyType(successors))


@dataclass(frozen=True)
class Solution:
    winning: frozenset[Hashable]
    losing_rank: Mapping[Hashable, int]

    def allows(self, game: SafetyGame, state: Hashable, successor: Hashable) -> bool:
        if game.owners[state] is not Owner.AGENT or state not in self.winning:
            raise SynthesisError("admission requires a winning agent state")
        if successor not in game.successors[state]:
            raise ProfileInvariantError("candidate has no modelled transition")
        return successor in self.winning


def solve(game: SafetyGame) -> Solution:
    """Linear-time losing attractor, dual to nu Z.(Safe intersect CPre(Z))."""
    parents = {state: set() for state in game.owners}
    remaining = {state: len(targets) for state, targets in game.successors.items()}
    for state, targets in game.successors.items():
        for target in targets:
            parents[target].add(state)
    rank = dict.fromkeys(game.unsafe, 0)
    queue = deque(game.unsafe)
    while queue:
        target = queue.popleft()
        for state in parents[target]:
            if state in rank:
                continue
            remaining[state] -= 1
            if game.owners[state] is Owner.ENVIRONMENT or remaining[state] == 0:
                rank[state] = 1 + max(rank.get(child, 0) for child in game.successors[state])
                queue.append(state)
    return Solution(frozenset(set(game.owners) - rank.keys()), MappingProxyType(rank))
