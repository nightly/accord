"""Withhold positive credit from intervened turns and charge the refusal penalty."""

from collections.abc import Mapping, Sequence

INTERVENED = frozenset({"blocked", "repaired", "replaced"})


def intervened_turns(calls: Sequence[Mapping[str, object]]) -> set[int]:
    """The turns holding at least one intervened call (`INTERVENED`)."""
    return {call["turn"] for call in calls if call["decision"] in INTERVENED}


def refusal_credit(
    advantage: float, turns: int, flagged: set[int], *, coefficient: float
) -> list[float]:
    """Per-turn advantages: min(A, 0) - coefficient on flagged turns, A on the others."""
    return [min(advantage, 0.0) - coefficient if t in flagged else advantage for t in range(turns)]
