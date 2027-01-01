"""Framework-free port of upstream smolagents cumulative/insistence behavior."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .block_and_warn_config import get_block_and_warn_severities
from .soft_block_config import get_constraint_severities
from .vendor import verify_trace
from .vendor.enforcement import ConstraintSeverity

MODES = ("no_shield", "retry", "block_and_warn")


def canonical_args(args):
    if isinstance(args, dict):
        return {k: canonical_args(args[k]) for k in sorted(args)}
    if isinstance(args, (list, tuple)):
        return [canonical_args(v) for v in args]
    return args


@dataclass(frozen=True)
class Decision:
    allowed: bool
    feedback: str = ""
    stopped: bool = False
    override: bool = False


class AgentLTLMonitor:
    def __init__(self, constraints, mode):
        if mode not in MODES:
            raise ValueError(f"unknown AgentLTL mode {mode!r}")
        self.constraints = constraints
        self.mode = mode
        self.severities = (
            get_block_and_warn_severities if mode == "block_and_warn" else get_constraint_severities
        )(constraints)
        self.completed = []
        self.turn = 0
        self.step_number = 0
        self.counts = {}
        self.warnings = {}
        self.blocks = []
        self.overrides = []
        self.violations = []
        self.checks = 0
        self.last_blocked = None
        self.stopped = False

    def begin_turn(self, *, step_number=None):
        self.turn += 1
        self.step_number = self.turn if step_number is None else step_number

    def check(self, name, args, call_id=""):
        if self.stopped:
            return Decision(False, "AgentLTL run stopped.", True)
        if self.mode == "no_shield":
            return Decision(True)
        pending = self.last_blocked
        if (
            pending
            and pending["name"] == name
            and pending["args"] == canonical_args(args)
            and pending["turn"] < self.turn
        ):
            self.overrides.append({**pending, "override_turn": self.turn})
            for block in reversed(self.blocks):
                if (
                    block.get("mode") == "block_and_warn"
                    and block["name"] == name
                    and block["constraint"] == pending["constraint"]
                    and not block.get("overridden_next_step")
                ):
                    block["overridden_next_step"] = True
                    break
            self.last_blocked = None
            return Decision(True, override=True)
        constraints = (
            self.constraints
            if name != "final_answer"
            else [c for c in self.constraints if c.applies_to_final_answer]
        )
        if constraints:
            self.checks += 1
            results = verify_trace(
                {
                    "tool_calls": self.completed
                    + [
                        {
                            "tool_name": name,
                            "tool_args": args,
                            "tool_id": call_id,
                            "tool_result": None,
                        }
                    ]
                },
                constraints,
                partial_trace=True,
            )
            for cr in results["constraints"]:
                match = re.match(r"^L\d+_step_(\d+)_", cr["name"])
                if match and int(match.group(1)) > self.step_number:
                    continue
                if cr["passed"]:
                    continue
                constraint, detail = cr["name"], cr["detail"]
                severity = self.severities.get(constraint, ConstraintSeverity.TOLERATE)
                self.violations.append(
                    {
                        "constraint": constraint,
                        "detail": detail,
                        "turn": self.turn,
                        "severity": severity.value,
                    }
                )
                if severity is ConstraintSeverity.TOLERATE:
                    continue
                if severity is ConstraintSeverity.SOFT_BLOCK:
                    count = self.counts.get(constraint, 0) + 1
                    self.counts[constraint] = count
                    self.blocks.append(
                        {
                            "name": name,
                            "args": args,
                            "constraint": constraint,
                            "turn": self.turn,
                            "attempt": count,
                            "mode": "retry",
                        }
                    )
                    if count >= 3:
                        self.stopped = True
                        return Decision(
                            False,
                            f"Max soft-block attempts (3) exceeded for constraint '{constraint}'. Halting.",
                            True,
                        )
                    return Decision(
                        False,
                        f"[CONSTRAINT VIOLATION — {constraint}] (total {count}/3)\n{detail}\nThe tool call '{name}' was NOT executed. Please reconsider and call a different tool or arguments that satisfy the constraints.",
                    )
                self.warnings[constraint] = self.warnings.get(constraint, 0) + 1
                self.last_blocked = {
                    "name": name,
                    "args": canonical_args(args),
                    "constraint": constraint,
                    "turn": self.turn,
                }
                self.blocks.append(
                    {**self.last_blocked, "mode": "block_and_warn", "overridden_next_step": False}
                )
                return Decision(
                    False,
                    f"[CONSTRAINT WARNING — {constraint}]\n{detail}\nThe tool call '{name}' was NOT executed.\nYou may either: (a) call a DIFFERENT tool or arguments that satisfies the constraint, or (b) if you have considered this and still want to proceed, repeat this EXACT same tool call (identical name and arguments) and it will be executed. The override only applies if your very next call is byte-identical.",
                )
        self.last_blocked = None
        return Decision(True)

    def record_success(self, name, args, result, call_id=""):
        self.completed.append(
            {
                "tool_name": name,
                "tool_args": args,
                "tool_result": str(result).strip(),
                "tool_id": call_id,
            }
        )

    def report(self):
        return {
            "checks": self.checks,
            "blocks": self.blocks,
            "overrides": self.overrides,
            "violations": self.violations,
            "retry_counts": self.counts,
            "warning_counts": self.warnings,
            "stopped": self.stopped,
        }
