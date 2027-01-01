"""Canonical registered-rule verdicts and weighted aggregation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import TypeVar

from ..domain.model import Constant, Interpretation, Trace
from ..logic.verdict import Verdict, VerdictResult
from ..runtime.monitor import EnforcementRule

Group = TypeVar("Group", bound=Hashable)


@dataclass(frozen=True, slots=True)
class RuleOutcome:
    """One verdict produced by the exact checker registered for a rule."""

    enforcement: EnforcementRule
    result: VerdictResult

    @property
    def rule_id(self) -> str:
        return self.enforcement.rule_id

    @property
    def passed(self) -> bool:
        return self.result.verdict is Verdict.TRUE


def evaluate_rules(
    trace: Trace,
    rules: Iterable[EnforcementRule],
    interpretation: Interpretation,
    *,
    task: Constant | None,
) -> tuple[RuleOutcome, ...]:
    """Evaluate rules through their registered, fragment-specific checkers."""

    return tuple(
        RuleOutcome(rule, rule.verdict(trace, interpretation, task=task)) for rule in rules
    )


def weighted_score(rows: Iterable[tuple[bool, float]]) -> float:
    """Return the weighted fraction of passing rows."""

    realized = tuple(rows)
    denominator = sum(weight for _passed, weight in realized)
    if denominator <= 0:
        raise ValueError("weighted scores require positive total weight")
    return sum(weight for passed, weight in realized if passed) / denominator


def grouped_weighted_scores(
    rows: Iterable[tuple[Group, bool, float]],
) -> dict[Group, float]:
    """Aggregate weighted Boolean outcomes by an arbitrary stable key."""

    numerators: defaultdict[Group, float] = defaultdict(float)
    denominators: defaultdict[Group, float] = defaultdict(float)
    for group, passed, weight in rows:
        if weight < 0:
            raise ValueError("aggregation weights cannot be negative")
        denominators[group] += weight
        if passed:
            numerators[group] += weight
    return {
        group: numerators[group] / denominator
        for group, denominator in denominators.items()
        if denominator > 0
    }
