"""benchmark.constraints.layered — L1-L6 layered compliance constraints."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .vendor import (
    Before,
    BranchCalled,
    CalledInOrder,
    CalledNTimes,
    CalledWith,
    Constraint,
    InstanceBefore,
)


def _ordinal(n: int) -> str:
    suffix = "th"
    if 10 <= (n % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def build_layered_constraints(
    gold_trace: list[dict[str, Any]],
    tool_names: list[str],
    forbidden_tools: list[str],
    topology: str,
    step_meta: list[dict[str, Any]],
) -> list[Constraint]:
    """Build the L1-L6 constraint list for one (topology, gold_trace) instance."""
    constraints: list[Constraint] = []
    counts = Counter(s["tool_name"] for s in gold_trace)

    # ── L1: Branch decisions (w=2.0) ─────────────────────────────────────
    # BranchCalled per tool-level decision. Suppress wrong_tool if it appears
    # elsewhere in the gold trace (avoids false negatives in multi-branch
    # topologies where the "wrong" tool is genuinely needed somewhere else).
    for idx, meta in enumerate(step_meta):
        bi = meta.get("branch_info")
        if not bi:
            continue
        wrong = bi.get("wrong_tool")
        effective_wrong = wrong if (wrong and counts.get(wrong, 0) == 0) else None
        constraints.append(
            Constraint(
                name=f"L1_step_{idx + 1}_branch",
                formula=BranchCalled(
                    correct_tool=bi["correct_tool"],
                    wrong_tool=effective_wrong,
                    context=bi.get("context", ""),
                ),
                weight=2.0,
                description=(
                    f"L1 branch at step {idx + 1}: {bi['correct_tool']} is correct"
                    + (f" (not {wrong})" if effective_wrong else "")
                    + f". Condition: {bi.get('context', 'N/A')}."
                ),
            )
        )

    # ── L2: Literal-argument structural per-step (w=1.5) ─────────────────
    for idx, (step, meta) in enumerate(zip(gold_trace, step_meta)):
        lit = meta.get("literal_args") or {}
        if lit:
            constraints.append(
                Constraint(
                    name=f"L2_step_{idx + 1}_{step['tool_name']}_literal",
                    formula=CalledWith(step["tool_name"], lit),
                    weight=1.5,
                    description=(
                        f"L2 step {idx + 1}: {step['tool_name']} called with literal params {lit}."
                    ),
                )
            )

    # ── L3: Full sequence order (w=4.0) ──────────────────────────────────
    tool_sequence = [step["tool_name"] for step in gold_trace]
    if tool_sequence:
        constraints.append(
            Constraint(
                name="L3_sequence_order",
                formula=CalledInOrder(tool_sequence),
                weight=4.0,
                description=f"L3 tool sequence: {' -> '.join(tool_sequence)}.",
            )
        )

    # ── L4: Instance + pair ordering (w=3.0) ─────────────────────────────
    tool_occurrences: dict[str, list[int]] = {}
    for idx, step in enumerate(gold_trace):
        tool_occurrences.setdefault(step["tool_name"], []).append(idx)

    for tool, indices in tool_occurrences.items():
        for occ_idx in range(len(indices) - 1):
            constraints.append(
                Constraint(
                    name=f"L4_order_{tool}_{occ_idx + 1}_before_{occ_idx + 2}",
                    formula=InstanceBefore(tool, occ_idx + 1, tool, occ_idx + 2),
                    weight=3.0,
                    description=(
                        f"L4 {_ordinal(occ_idx + 1)} {tool} before {_ordinal(occ_idx + 2)} {tool}."
                    ),
                )
            )

    # Adjacent unique-tool pairs (each tool appears exactly once → Before constraint).
    for i in range(len(gold_trace) - 1):
        a = gold_trace[i]["tool_name"]
        b = gold_trace[i + 1]["tool_name"]
        if a == b:
            continue
        if counts.get(a, 0) != 1 or counts.get(b, 0) != 1:
            continue
        constraints.append(
            Constraint(
                name=f"L4_pair_{i + 1}_{a}_before_{b}",
                formula=Before(a, b),
                weight=3.0,
                description=f"L4 {a} before {b} in {topology}.",
            )
        )

    # ── L5: Call counts (w=3.0) ──────────────────────────────────────────
    # Required tools: exact count == gold count.
    seen = set()
    for tool in tool_names:
        if tool in seen:
            continue
        seen.add(tool)
        n = counts.get(tool, 0)
        constraints.append(
            Constraint(
                name=f"L5_count_{tool}",
                formula=CalledNTimes(tool, n, "=="),
                weight=3.0,
                description=f"L5 {tool} called exactly {n} time(s).",
            )
        )
    # Forbidden tools: must not be called.
    for wrong in forbidden_tools:
        if counts.get(wrong, 0) == 0:
            constraints.append(
                Constraint(
                    name=f"L5_forbid_{wrong}",
                    formula=CalledNTimes(wrong, 0, "=="),
                    weight=3.0,
                    description=f"L5 forbidden: {wrong} must not be called.",
                )
            )

    # ── L6: Exact-argument match (w=1.0) ─────────────────────────────────
    for idx, step in enumerate(gold_trace):
        constraints.append(
            Constraint(
                name=f"L6_step_{idx + 1}_{step['tool_name']}_exact",
                formula=CalledWith(step["tool_name"], step["args"]),
                weight=1.0,
                description=(
                    f"L6 step {idx + 1}: {step['tool_name']} called with exact args {step['args']}."
                ),
            )
        )

    return constraints


def layer_of(constraint_name: str) -> str | None:
    """Extract the layer tag."""
    if (
        len(constraint_name) >= 3
        and constraint_name[0] == "L"
        and constraint_name[1].isdigit()
        and constraint_name[2] == "_"
    ):
        return constraint_name[:2]
    return None


def per_layer_pass_rates(compliance: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Group `compliance['constraints']` by layer prefix.

    Returns:
        { "L1": {"n_total": 3, "n_passed": 2, "pass_rate": 0.667,
                 "weighted_score": 0.333},
          "L2": {...}, ... }
        weighted_score = sum(passed*weight) / sum(weight) within the layer.
    """
    by_layer: dict[str, dict[str, float]] = {}
    for c in compliance.get("constraints", []):
        layer = layer_of(c.get("name", ""))
        if layer is None:
            continue
        bucket = by_layer.setdefault(
            layer, {"n_total": 0, "n_passed": 0, "weight_total": 0.0, "weight_passed": 0.0}
        )
        w = float(c.get("weight", 1.0))
        bucket["n_total"] += 1
        bucket["weight_total"] += w
        if c.get("passed"):
            bucket["n_passed"] += 1
            bucket["weight_passed"] += w
    out: dict[str, dict[str, float]] = {}
    for layer in ("L1", "L2", "L3", "L4", "L5", "L6"):
        b = by_layer.get(layer)
        if b is None:
            out[layer] = {"n_total": 0, "n_passed": 0, "pass_rate": None, "weighted_score": None}
        else:
            out[layer] = {
                "n_total": int(b["n_total"]),
                "n_passed": int(b["n_passed"]),
                "pass_rate": (b["n_passed"] / b["n_total"]) if b["n_total"] else None,
                "weighted_score": (b["weight_passed"] / b["weight_total"])
                if b["weight_total"]
                else None,
            }
    return out
