"""Deployment feedback and bounded recovery, separate from gateway admission."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


def rejection_feedback(mode: str, *, feedback=(), reason: str = "") -> dict[str, object]:
    return {"status": mode, "executed": False, "feedback": feedback, "reason": reason}


# Additional assistant turns after an unrepaired rejection.
RETRIES = {"inform": 3}


@dataclass
class RecoveryBudget:
    mode: str | None = None
    remaining: int | None = None
    stop_reason: str | None = None
    retries: int | None = None
    """This budget's retries after a rejection."""

    def __post_init__(self) -> None:
        if self.mode not in {None, "no_shield", "inform", "repair"}:
            raise ValueError("unknown shield mode")

    def observe(self, observations: Sequence[Mapping[str, object]]) -> None:
        """Consume one recovery turn."""
        if self.mode not in {"inform", "repair"} or self.stop_reason is not None:
            return
        rejected = any(o.get("status") == "prevent" for o in observations)
        recovered = bool(observations) and all(
            o.get("executed") is True
            or o.get("closed") is True
            or o.get("status") in ("prepared", "replaced")
            for o in observations
        )
        if recovered:
            self.remaining = None
        elif self.remaining is not None:
            self.remaining -= 1
            if self.remaining == 0:
                self.stop_reason = f"shield retry budget exhausted ({self.mode})"
        elif rejected:
            # An unrepaired rejection under Repair falls back to Inform and its budget.
            self.remaining = (
                self.retries
                if self.retries is not None
                else RETRIES["inform" if self.mode == "repair" else self.mode]
            )
