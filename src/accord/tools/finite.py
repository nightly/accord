"""Finite, deterministic tool effects shared by execution and model checking.

Cases match the complete argument tuple and a partial world-state guard.
Unmatched calls fail without effects. Guards must be disjoint: case order is
never an implicit priority rule. Values are literal strings, so the declared
tables define a finite domain without executing arbitrary Python callbacks.
"""

from collections.abc import Mapping
from dataclasses import dataclass


class FiniteToolRejection(RuntimeError):
    """A declared finite tool rejected arguments or a world-state precondition."""


def _fields(values):
    pairs = tuple(sorted(values))
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in pairs):
        raise ValueError("finite tool fields require string keys and values")
    if len(dict(pairs)) != len(pairs):
        raise ValueError("finite tool fields must be unique")
    return pairs


@dataclass(frozen=True)
class Transition:
    arguments: tuple[tuple[str, str], ...] = ()
    requires: tuple[tuple[str, str], ...] = ()
    assigns: tuple[tuple[str, str], ...] = ()
    result: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        for name in ("arguments", "requires", "assigns", "result"):
            object.__setattr__(self, name, _fields(getattr(self, name)))


@dataclass(frozen=True)
class FiniteTool:
    transitions: tuple[Transition, ...]

    def __post_init__(self):
        object.__setattr__(self, "transitions", tuple(self.transitions))
        for index, case in enumerate(self.transitions):
            for other in self.transitions[:index]:
                if case.arguments != other.arguments:
                    continue
                guard = dict(other.requires)
                if all(key not in guard or guard[key] == value for key, value in case.requires):
                    raise ValueError("finite tool guards overlap for the same arguments")

    def apply(self, state: Mapping[str, str], arguments: Mapping[str, str]):
        """Return a new state and output, or None output for an effect-free failure."""
        args = tuple(sorted(arguments.items()))
        for case in self.transitions:
            if case.arguments == args and all(state.get(k) == v for k, v in case.requires):
                return {**state, **dict(case.assigns)}, dict(case.result)
        return dict(state), None
