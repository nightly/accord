"""Executing certified repairs for the Repair deployment mode.

The planner (`accord.synthesis.repair`) finds the shortest admitted insertion
before a rejected proposal. This host runs it: each inserted call is admitted
by the gateway again and executed through the tool registry, tagged as a
repair attempt, so attempt-aware scoring still sees only the agent's own
proposals. The proposal itself is then re-admitted and executed by the caller.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..domain import CallProposal, Constant, Sorts
from ..logic.verbalization import verbalize_formula
from ..runtime import witness
from ..synthesis.environment import constants
from ..synthesis.repair import plan_repair, trace_values
from ..tools import ToolRegistry

REPAIR_ORIGIN = "repair"

# The same search budget and ordering apply in training and evaluation.
SETTINGS = {
    "rebind": True,
    "replace": True,
    "next_closest": True,
    "futility": True,
    "shallow_rebind": True,
    "related_hop": True,
    "max_checks": 200,
    "max_steps": 5,
    "guided": True,
}


def call_view(proposal: CallProposal) -> dict[str, object]:
    return {
        "tool": proposal.operation.value,
        "arguments": {key.value: value.value for key, value in proposal.arguments},
    }


def repair_notice(
    rules, rejection, proposal, corrected, rebound=None, witnessed=None
) -> dict[str, object]:
    """What the agent sees after a repair."""
    if witnessed is not None:
        return witness_notice(rules, rejection, proposal, corrected, rebound, witnessed)
    decision = rejection.decision
    broken = [
        {
            "rule_id": f["rule_id"],
            "requirement": f["message"],
            "constraint": f["grounded_constraint"],
        }
        for f in decision.feedback
    ]
    inserted = {c["tool"] for c in corrected[:-1]}
    if broken:
        explanation = "The call breaks the policy rules below."
        named = broken
    elif inserted:
        explanation = (
            "Run as proposed, the call would leave no way to finish the task within the "
            "policy. The rules below need the calls the shield ran first."
        )
        tool = Constant(Sorts.OPERATION, proposal.operation.value)
        named = [
            {"rule_id": r.rule_id, "requirement": r.rule.message}
            for r in rules
            if tool in constants(r.rule.formula)
            and inserted & {c.value for c in constants(r.rule.formula) if c.sort == Sorts.OPERATION}
        ]
    elif rebound:
        explanation = "One argument did not match the observed value the policy requires."
        named = []
    else:
        explanation = "The call could not run while your other calls were still running; it ran once they finished."
        named = []
    changed = ", with one argument changed" if rebound else ""
    if inserted:
        note = (
            f"Your call has run{changed}, after the shield first ran the other corrected calls below. "
            "Their effects are done: do not repeat them."
        )
    elif rebound:
        note = f"Your call has run{changed}."
    else:
        note = "Your call has run, once your other calls had finished."
    notice = {
        "note": note,
        "rejected_call": call_view(proposal),
        "why": {"explanation": explanation, "rules": named, "reason": decision.reason},
        "corrected_calls": corrected,
    }
    if rebound:
        notice["changed_argument"] = rebound
    return {"shield_repair": notice}


def _rule_row(row) -> dict[str, object]:
    """A shield feedback row in words: the authored requirement and the rule's broken instance,
    the deterministic translation grounded at the witness."""
    return {
        "rule_id": row["rule_id"],
        "requirement": row["message"],
        "broken_instance": row["grounded_constraint"],
    }


def witness_notice(rules, rejection, proposal, corrected, rebound, witnessed) -> dict[str, object]:

    decision = rejection.decision
    inserted = {c["tool"] for c in corrected[:-1]}
    # For a bad prefix the witness rows are the shield's rules, grounded at their instances.
    rows = witnessed["rows"] or decision.feedback
    compress = (
        "compressed" in witnessed
    )  # runtime/witness.py `compressed`: each rule once, its instance by its calls

    def word(found):
        if compress:
            return witnessed["compressed"] or witness.compressed(decision.feedback, None, rules)
        return [_rule_row(r) for r in found]

    if decision.feedback:
        explanation = "Your call broke the policy rules below."
        named = word(rows)
    elif rows:
        explanation = (
            "Run as proposed, your call would have broken the policy rules below once it "
            "completed. The shield ran the calls before it so that it complies."
        )
        named = word(rows)
    elif inserted:
        explanation = (
            "Run as proposed, your call would have left no way to finish the task within the "
            "policy. The rules below need the calls the shield ran first."
        )
        tool = Constant(Sorts.OPERATION, proposal.operation.value)
        linked = [
            r
            for r in rules
            if tool in constants(r.rule.formula)
            and inserted & {c.value for c in constants(r.rule.formula) if c.sort == Sorts.OPERATION}
        ]
        if compress:
            named = [
                {
                    "rule_id": r.rule_id,
                    "constraint": verbalize_formula(r.rule.formula),
                    "message": r.rule.message,
                }
                for r in linked
            ]
        else:
            named = [
                {
                    "rule_id": r.rule_id,
                    "requirement": r.rule.message,
                    "rule": verbalize_formula(r.rule.formula),
                }
                for r in linked
            ]
    elif rebound:
        explanation = "One argument did not match the observed value the policy requires."
        named = []
    else:
        explanation = "Your call could not run while your other calls were still running; it ran once they finished."
        named = []
    changed = ", with one argument changed" if rebound else ""
    if inserted:
        note = (
            f"Your call has run{changed}, after the shield first ran the other corrected calls below. "
            "Their effects are done: do not repeat them."
        )
    elif rebound:
        note = f"Your call has run{changed}."
    else:
        note = "Your call has run, once your other calls had finished."
    again = set(witnessed["again"])
    calls = [
        {**c, "if_run_again": "fails: it has already run"} if c.get("call_id") in again else c
        for c in corrected
    ]
    notice = {
        "note": note,
        "rejected_call": call_view(proposal),
        "why": {"explanation": explanation, "rules": named},
        "corrected_calls": calls,
    }
    if rebound:
        notice["changed_argument"] = rebound
    return {"shield_repair": notice}


def replacement_notice(
    rules, rejection, proposal, replacement, witnessed, futile=None, *, guided=False, skipped=None
) -> dict[str, object]:
    """Call x overridden to y."""
    decision = rejection.decision
    rows = (witnessed or {}).get("rows") or decision.feedback
    if witnessed and "compressed" in witnessed:
        named = witnessed["compressed"] or witness.compressed(decision.feedback, None, rules)
    else:
        named = [_rule_row(r) for r in rows]
    if decision.feedback:
        explanation = "Your call broke the policy rules below."
    elif rows:
        explanation = (
            "Run as proposed, your call would have broken the policy rules below once it completed."
        )
    else:
        explanation = "Run as proposed, your call would have left no way to finish the task within the policy."
    alike = (
        "the most values in common with the rules below, then with your arguments, and your tool if possible"
        if guided and named
        else "the most values in common with your arguments, and your tool if possible"
    )
    note = (
        f"{NEVER if futile else NOT_FOUND} The shield ran the call below in its place: of the allowed calls it "
        f"found, the one most like yours ({alike})"
    )
    note += (
        f", passing over calls that would {IDLE}, such as the skipped call below."
        if skipped
        else "."
    )
    notice = {
        "note": note,
        "rejected_call": call_view(proposal),
        "why": {"explanation": explanation, "rules": named},
        "replacement_call": replacement,
    }
    if skipped:
        notice["skipped_call"] = skipped
    return {"shield_repair": notice}


NOT_FOUND = (
    "Your call did not run: the shield looked for calls to run before it that would make it comply, and "
    "found none within its search limit."
)
NEVER = (
    "Your call did not run: with these arguments it breaks a policy rule whatever calls run before it, so it "
    "can never comply from here on."
)
IDLE = "only repeat a call already made, with no effect"
FALLBACK_NOTES = {
    "never_admitted": NOT_FOUND,
    "check_budget_exhausted": NOT_FOUND,
    "state_budget_exhausted": NOT_FOUND,
    "no_repair_within_bound": NOT_FOUND,
    "replacement_idle": f"{NOT_FOUND} The allowed call most like yours would {IDLE}, so the shield ran no call in "
    "its place.",
    "replacement_repeated": f"{NOT_FOUND} The shield already ran its replacement for this same call once, so it ran "
    "no call in its place this time.",
}
# replacement_idle with `next_closest`: every candidate was idle, not only the most alike.
ALL_IDLE = (
    f"{NOT_FOUND} Every allowed call the shield found would {IDLE}, so it ran no call in its place."
)


def fallback_notice(
    observation: dict[str, object], record: dict[str, object], next_closest=False
) -> dict[str, object]:
    """Inform's observation of a refusal Repair did not correct, with a note when its search found nothing."""
    note = (
        ALL_IDLE
        if next_closest and record["status"] == "replacement_idle"
        else FALLBACK_NOTES.get(record["status"])
    )
    if note is not None and record.get("futile"):
        note = NEVER + note.removeprefix(NOT_FOUND)
    if note is not None:
        observation["repair_note"] = (
            note  # not "shield_repair": that key marks a corrected call's notice
        )
    return observation


def text_visible_values(text: str, values: Iterable[str]) -> frozenset[Constant]:
    """Values the agent can read in the task prompt or tool descriptions."""
    return frozenset(
        Constant(Sorts.VALUE, value)
        for value in values
        if value and re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-])", text)
    )


@dataclass
class Repairer:
    gateway: object
    registry: ToolRegistry
    visible: frozenset[Constant]
    max_steps: int = 5
    max_checks: int = 200
    related_only: bool = True
    rebind: bool = False
    """Also allow one argument to be rebound to an observed value a rule requires it to equal."""
    replace: bool = False

    next_closest: bool = False
    """When the closest allowed call would change nothing (`changes_nothing`), run the next closest that would instead of falling back to Inform."""
    guided: bool = False
    """Try first, and prefer as the replacement, calls carrying the values of the instances the call breaks."""
    witness_rows: str | None = None

    check: Callable[[str, BaseException], None] | None = None
    """Called with each failure of a call the shield runs."""
    futility: bool = False

    shallow_rebind: bool = False
    """With `futility`, try a futile call's rebound forms at the history only (`synthesis.repair.plan_repair`)."""
    related_hop: bool = False
    """When the search would fall back, search again also inserting operations one shared rule further from the
    rejected call's (`synthesis.repair.plan_repair`)."""
    repairs: int = field(default=0, init=False)
    _replaced: set = field(default_factory=set, init=False)

    async def insert(self, proposal: CallProposal) -> tuple[list[dict] | None, dict, CallProposal]:
        """Run the inserted calls that make `proposal`, or its rebound form, admissible.

        Returns the executed calls (None when no repair was found or a step was
        refused, in which case the caller falls back to Inform), a record of the
        search for the transcript, and the call to run: `proposal` itself unless
        an argument was rebound.
        """
        program = self.gateway.shield.winning_program
        self.repairs += 1
        trace = self.gateway.history.snapshot()
        rows, reached = (
            witness.completion(self.gateway.shield, trace, proposal)
            if self.witness_rows or self.guided
            else ((), None)
        )
        result = plan_repair(
            program,
            trace,
            proposal,
            visible=self.visible | trace_values(trace),
            call_prefix=f"repair-{self.repairs}",
            max_steps=self.max_steps,
            max_checks=self.max_checks,
            related_only=self.related_only,
            rebind=self.rebind,
            replace=self.replace,
            next_closest=self.next_closest,
            hints=frozenset(str(v) for row in rows for v in row["valuation"].values())
            if self.guided
            else frozenset(),
            futility=self.futility,
            shallow_rebind=self.shallow_rebind,
            related_hop=self.related_hop,
        )
        record = {
            "type": "repair",
            "tool": proposal.operation.value,
            "call_id": proposal.call.value,
            "status": result.status,
            "inserted": len(result.steps) if result.found else None,
            "depth_searched": result.depth,
            "related_only": self.related_only,
            "rebind": self.rebind,
            "winning_checks": result.checks,
            "seconds": result.seconds,
        }
        if self.replace:
            record["replace"] = True
        if self.guided:
            record["guided"] = True
        if self.related_hop:
            record["related_hop"] = True
        if result.futile:
            record["futile"] = result.futile
        if self.witness_rows:
            record["witness"] = {"rows": list(rows), "again": []}
            if self.witness_rows == "compressed":
                record["witness"]["compressed"] = witness.compressed(
                    rows, reached, self.gateway.shield.rules
                )
        if not result.found:
            if self.replace and result.idle is not None:
                record["idle_replacement"] = call_view(result.idle)
                if result.replacement is None:
                    record["status"] = "replacement_idle"
            if self.replace and result.replacement is not None:
                key = (_call_key(proposal), _call_key(result.replacement))
                if key in self._replaced:
                    record["status"] = "replacement_repeated"
                else:
                    self._replaced.add(key)
                    row = await self._run(result.replacement)
                    if row is not None:
                        record["status"] = "replaced"
                        record["replacement"] = row
            return None, record, proposal
        if result.executed != proposal:
            before, after = dict(proposal.arguments), dict(result.executed.arguments)
            key = next(k for k in before if before[k] != after[k])
            record["rebound"] = {
                "argument": key.value,
                "from": before[key].value,
                "to": after[key].value,
            }
        executed = []
        for step in result.steps:
            row = await self._run(step)
            if row is None:
                record["status"] = "step_refused"
                record["executed_before_refusal"] = executed
                return None, record, proposal
            executed.append(row)
        record["executed"] = executed
        if self.witness_rows:
            after = self.gateway.history.snapshot()
            record["witness"]["again"] = [
                step.call.value
                for step in result.steps
                if witness.repeat_fails(self.gateway.shield, after, step)
            ]
        return executed, record, result.executed

    def checked(self, operation: str, error: BaseException) -> None:
        if self.check is not None:
            self.check(operation, error)

    async def _run(self, step: CallProposal) -> dict[str, object] | None:
        """Admit and execute one shield call."""
        arguments = {key.value: value.value for key, value in step.arguments}
        resolved = self.registry.resolve_call(
            step.operation.value, arguments, call=step.call, task=step.task
        )
        if not self.gateway.admit(resolved.proposal, origin=REPAIR_ORIGIN).decision.allowed:
            return None
        outcome = await self.registry.execute_admitted_async(resolved, gateway=self.gateway)
        row = {"tool": step.operation.value, "arguments": arguments, "call_id": step.call.value}
        if outcome.error is not None:
            self.checked(step.operation.value, outcome.error)
            row["error"] = str(outcome.error)
        else:
            row["result"] = outcome.output
        return row


def _call_key(proposal: CallProposal) -> tuple:
    return proposal.operation.value, tuple(
        sorted((k.value, repr(v.value)) for k, v in proposal.arguments)
    )
