"""Declarative bounded-register games with no hidden state or Python guards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from types import MappingProxyType

from ..domain import Constant
from ..logic import Formula
from .game import (
    Owner,
    RelationalState,
    SafetyGame,
    Solution,
    SynthesisError,
    canonical_key,
    constant_key,
    solve,
)
from .slot_policy import admit_slot_formula, holds_slot_formula


@dataclass(frozen=True)
class Parameter:
    name: str
    sort: str
    fresh: bool = False


@dataclass(frozen=True)
class Equality:
    left: str | Constant
    right: str | Constant
    equal: bool = True


@dataclass(frozen=True)
class TransitionSchema:
    name: str
    source: str
    target: str
    parameters: tuple[Parameter, ...] = ()
    guards: tuple[Equality, ...] = ()
    # None empties a slot. Strings refer to slots or parameters in the old state.
    assignments: tuple[tuple[str, str | Constant | None], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "guards", tuple(self.guards))
        object.__setattr__(self, "assignments", tuple(self.assignments))


@dataclass(frozen=True)
class RegisterProfile:
    slots: Mapping[str, str]
    locations: Mapping[str, Owner]
    initial: RelationalState
    transitions: tuple[TransitionSchema, ...]
    distinguished: frozenset[Constant] = frozenset()
    unsafe_locations: frozenset[str] = frozenset()
    invariants: tuple[Formula, ...] = ()
    _compiled: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "distinguished", frozenset(self.distinguished))
        object.__setattr__(self, "unsafe_locations", frozenset(self.unsafe_locations))
        object.__setattr__(self, "transitions", tuple(self.transitions))
        object.__setattr__(self, "invariants", tuple(self.invariants))
        for constant in self.distinguished:
            constant_key(constant)
        object.__setattr__(
            self,
            "_compiled",
            tuple(admit_slot_formula(f, self.slots, self.distinguished) for f in self.invariants),
        )
        object.__setattr__(self, "slots", MappingProxyType(dict(self.slots)))
        object.__setattr__(
            self, "locations", MappingProxyType({k: Owner(v) for k, v in self.locations.items()})
        )
        if self.initial.facts:
            raise SynthesisError("register profiles store data only in declared slots")
        if (
            self.initial.control not in self.locations
            or not self.unsafe_locations <= self.locations.keys()
        ):
            raise SynthesisError("unknown control location")
        if self.initial.owner != self.locations[self.initial.control]:
            raise SynthesisError("initial ownership disagrees with location")
        if self.initial.unsafe != (self.initial.control in self.unsafe_locations):
            raise SynthesisError("initial unsafe label disagrees with location")
        if len(dict(self.initial.registers)) != len(self.initial.registers):
            raise SynthesisError("duplicate initial slot")
        for slot, value in self.initial.registers:
            if self.slots.get(slot) != value.sort:
                raise SynthesisError("initial slot has an undeclared name or wrong sort")
        if len({t.name for t in self.transitions}) != len(self.transitions):
            raise SynthesisError("transition names must be unique")
        for t in self.transitions:
            if t.source not in self.locations or t.target not in self.locations:
                raise SynthesisError("transition has an unknown location")
            params = {p.name: p.sort for p in t.parameters}
            if len(params) != len(t.parameters) or params.keys() & self.slots.keys():
                raise SynthesisError("parameters must be unique and distinct from slots")
            scope = dict(self.slots) | params

            def sort(term, scope=scope):
                if isinstance(term, Constant):
                    if term not in self.distinguished:
                        raise SynthesisError("schema constants must be distinguished")
                    return term.sort
                if term not in scope:
                    raise SynthesisError(f"unbound schema reference {term!r}")
                return scope[term]

            if len(dict(t.assignments)) != len(t.assignments):
                raise SynthesisError("duplicate assignment")
            for slot, term in t.assignments:
                if slot not in self.slots or (term is not None and sort(term) != self.slots[slot]):
                    raise SynthesisError("assignment has an undeclared slot or wrong sort")
            for guard in t.guards:
                if sort(guard.left) != sort(guard.right):
                    raise SynthesisError("equality compares different sorts")

    def classify(self, state):
        if (
            state.facts
            or state.control not in self.locations
            or state.owner != self.locations[state.control]
            or any(self.slots.get(slot) != value.sort for slot, value in state.registers)
        ):
            raise SynthesisError("state is outside the declared register vocabulary")
        return replace(
            state,
            unsafe=(
                state.control in self.unsafe_locations
                or any(
                    not holds_slot_formula(f, dict(state.registers), self.distinguished)
                    for f in self._compiled
                )
            ),
        )

    @property
    def bound(self):
        return len(self.slots)

    def successors(self, state: RelationalState):
        """Enumerate all equality types, including fresh aliases across parameters."""
        self.classify(state)
        for schema in self.transitions:
            if schema.source != state.control:
                continue
            pools = {}
            for p in schema.parameters:
                if p.sort not in pools:
                    existing = sorted(
                        (c for c in state.objects | self.distinguished if c.sort == p.sort),
                        key=lambda c: repr(c.value),
                    )
                    fresh = []
                    for i in range(sum(q.sort == p.sort for q in schema.parameters)):
                        c = Constant(p.sort, ("fresh", i))
                        while c in state.objects | self.distinguished:
                            c = Constant(p.sort, ("fresh", c.value))
                        fresh.append(c)
                    pools[p.sort] = (existing, fresh)
            choices = [
                pools[p.sort][1] if p.fresh else [*pools[p.sort][0], *pools[p.sort][1]]
                for p in schema.parameters
            ]
            for values in product(*choices):
                binding = dict(zip((p.name for p in schema.parameters), values, strict=True))
                after = self._apply(state, schema, binding)
                if after is not None:
                    yield schema.name, after

    def apply(
        self, state: RelationalState, name: str, binding: Mapping[str, Constant]
    ) -> RelationalState:
        """Lift a concrete labelled transition, including arbitrary fresh identities."""
        self.classify(state)
        schema = next(
            (t for t in self.transitions if t.name == name and t.source == state.control), None
        )
        if schema is None or set(binding) != {p.name for p in schema.parameters}:
            raise SynthesisError("transition or parameter binding is outside the profile")
        for p in schema.parameters:
            c = binding[p.name]
            if not isinstance(c, Constant) or c.sort != p.sort:
                raise SynthesisError("transition parameter has the wrong sort")
            if p.fresh and c in state.objects | self.distinguished:
                raise SynthesisError("fresh parameter aliases an active or distinguished object")
        after = self._apply(state, schema, binding)
        if after is None:
            raise SynthesisError("transition is not enabled")
        return self.classify(after)

    def _apply(self, state, schema, binding):
        old = dict(state.registers)
        env = old | dict(binding)

        def value(term):
            return term if isinstance(term, Constant) else env.get(term)

        if any(
            value(g.left) is None
            or value(g.right) is None
            or ((value(g.left) == value(g.right)) != g.equal)
            for g in schema.guards
        ):
            return None
        if any(term is not None and value(term) is None for _, term in schema.assignments):
            return None
        updated = dict(old)
        for slot, term in schema.assignments:
            if term is None:
                updated.pop(slot, None)
            else:
                updated[slot] = value(term)
        return RelationalState(
            schema.target,
            self.locations[schema.target],
            registers=tuple(sorted(updated.items())),
            unsafe=schema.target in self.unsafe_locations,
        )


def compile_register_game(
    profile: RegisterProfile, *, max_states: int = 100_000
) -> tuple[SafetyGame, Solution]:
    """Construct the complete reachable quotient."""
    classified = profile.classify(profile.initial)
    initial = canonical_key(classified, profile.distinguished)
    representatives = {initial: classified}
    pending = [initial]
    owners, successors, unsafe = {}, {}, set()
    while pending:
        key = pending.pop()
        state = representatives[key]
        owners[key] = state.owner
        if state.unsafe:
            unsafe.add(key)
        targets = set()
        for _, after in profile.successors(state):
            after = profile.classify(after)
            target = canonical_key(after, profile.distinguished)
            targets.add(target)
            if target not in representatives:
                if len(representatives) >= max_states:
                    raise SynthesisError(
                        "register quotient state limit exceeded; no certificate produced"
                    )
                representatives[target] = after
                pending.append(target)
        if not targets:
            raise SynthesisError(
                f"non-total register profile at {state.control!r}; declare terminal loops"
            )
        successors[key] = frozenset(targets)
    game = SafetyGame(owners, successors, frozenset(unsafe), initial)
    return game, solve(game)
