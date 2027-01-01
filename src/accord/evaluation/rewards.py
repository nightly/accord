"""Terminal reward shared by Accord and the gold-reference baseline."""

from math import isfinite


def learning_reward(
    *,
    outcome_reward: float,
    attempt_aware_compliance: float,
    task_cost: float,
    cost_normaliser: float,
) -> float:
    """Gold uses edit similarity in place of attempt-aware compliance."""
    if not isfinite(outcome_reward):
        raise ValueError("Outcome reward must be finite")
    if not 0 <= attempt_aware_compliance <= 1:
        raise ValueError("Compliance must lie in [0, 1]")
    if (
        not isfinite(task_cost)
        or task_cost < 0
        or not isfinite(cost_normaliser)
        or cost_normaliser <= 0
    ):
        raise ValueError("Invalid task cost or budget")
    return (
        3 * outcome_reward
        + 2 * attempt_aware_compliance
        - 0.25 * min(task_cost / cost_normaliser, 1.0)
    )
