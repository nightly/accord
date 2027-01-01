"""benchmark.constraints.block_and_warn_config — severity mapping for block-and-warn variant."""

from __future__ import annotations

from .vendor import CalledNTimes, Constraint
from .vendor.enforcement import ConstraintSeverity


def get_block_and_warn_severities(
    constraints: list[Constraint],
) -> dict[str, ConstraintSeverity]:
    """Return constraint-name → ConstraintSeverity mapping for block-and-warn mode."""
    severities: dict[str, ConstraintSeverity] = {}
    for c in constraints:
        name = c.name
        if name.startswith(("L1_", "L2_", "L3_", "L4_")):
            severities[name] = ConstraintSeverity.BLOCK_AND_WARN
        elif name.startswith("L5_"):
            if isinstance(c.formula, CalledNTimes) and c.formula.n == 0:
                severities[name] = ConstraintSeverity.BLOCK_AND_WARN
            else:
                severities[name] = ConstraintSeverity.TOLERATE
        else:
            severities[name] = ConstraintSeverity.TOLERATE
    return severities
