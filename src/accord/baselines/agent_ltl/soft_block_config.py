"""benchmark.constraints.soft_block_config — severity mapping for soft-block variant."""

from __future__ import annotations

from .vendor import CalledNTimes, Constraint
from .vendor.enforcement import ConstraintSeverity


def get_constraint_severities(
    constraints: list[Constraint],
) -> dict[str, ConstraintSeverity]:
    """Return constraint-name → ConstraintSeverity mapping for soft-block mode."""
    severities: dict[str, ConstraintSeverity] = {}
    for c in constraints:
        name = c.name
        if name.startswith(("L1_", "L2_", "L3_", "L4_")):
            severities[name] = ConstraintSeverity.SOFT_BLOCK
        elif name.startswith("L5_"):
            # Only soft-block forbidden-tool constraints (n==0).
            # Count constraints (n>0) fire on the first valid call and break normal execution.
            if isinstance(c.formula, CalledNTimes) and c.formula.n == 0:
                severities[name] = ConstraintSeverity.SOFT_BLOCK
            else:
                severities[name] = ConstraintSeverity.TOLERATE
        else:
            severities[name] = ConstraintSeverity.TOLERATE
    return severities
