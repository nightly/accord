"""Observed-prefix evaluation and paper-level three-valued runtime verdicts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from ..domain.model import (
    Constant,
    Variable,
)


class Verdict(str, Enum):
    """Irrevocable truth of a history under all compatible continuations."""

    TRUE = "true"
    FALSE = "false"
    PENDING = "pending"


@dataclass(frozen=True, slots=True)
class VerdictResult:
    """A three-valued prefix verdict with an optional deterministic witness."""

    verdict: Verdict
    witness: EvaluationResult | None = None
    reason: str = ""

    @property
    def bad(self) -> bool:
        return self.verdict is Verdict.FALSE

    @property
    def decided(self) -> bool:
        return self.verdict is not Verdict.PENDING


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """A Boolean verdict with a deterministic supporting witness."""

    satisfied: bool
    position: int
    valuation: Mapping[Variable, Constant] = field(default_factory=dict)
    event_ids: tuple[str, ...] = ()
    message: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", MappingProxyType(dict(self.valuation)))

    @property
    def public_valuation(self) -> dict[str, Constant]:
        grouped: dict[str, list[tuple[Variable, Constant]]] = {}
        for variable, value in self.valuation.items():
            grouped.setdefault(variable.name, []).append((variable, value))
        result: dict[str, Constant] = {}
        for name, entries in grouped.items():
            if len(entries) == 1:
                result[name] = entries[0][1]
            else:
                # Numbered in creation order, not by process-wide uid, so keys read the same in every process.
                entries.sort(key=lambda entry: entry[0].uid)
                for i, (_variable, value) in enumerate(entries, 1):
                    result[f"{name}#{i}"] = value
        return result
