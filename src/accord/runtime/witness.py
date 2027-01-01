"""Ground rule failures for Inform and compress repeated Repair explanations."""

from __future__ import annotations

from dataclasses import replace

from ..domain import Constant, Sorts
from ..logic import Atom, Evaluator, Verdict
from ..logic.syntax import children
from .shield import RuleFailure, ShieldDecision, ShieldDecisionKind

FINISH = "finish_task"

# What feedback says instead of the shield's internal reason for a winning-region rejection.
BROKEN = "This call breaks the policy rule below."
REASON = "Run now, this call leads to breaking the policy rule below."
NO_WITNESS = (
    "Run now, this call would leave no way to finish the task within the policy, "
    "although no rule is broken yet."
)


def broken(shield, trace) -> tuple[dict[str, object], ...]:
    """Feedback rows for the rules false on `trace`, as the shield words a bad prefix."""
    task = shield.winning_program.task
    failures = []
    for rule in shield.rules:
        result = rule.verdict(trace, shield.interpretation, task)
        if result.verdict is not Verdict.FALSE:
            continue
        if result.witness is None or not result.witness.valuation:
            explained = Evaluator(trace, shield.interpretation).explain(rule.rule.formula)
            if not explained.satisfied:
                result = replace(result, witness=explained)
        failures.append(RuleFailure(rule, result))
    return ShieldDecision(ShieldDecisionKind.PREVENT, tuple(failures)).feedback


def completion(shield, history, proposal):
    """The rule instances that `proposal`'s own completion first breaks, or (), and the trace it
    reaches (None when the proposal cannot start)."""
    program = shield.winning_program
    if program is None:
        return (), None
    if proposal.operation.value == FINISH:
        trace = program.finish(history, proposal)
        return broken(shield, trace), trace
    if not program.validate_start(history, proposal):
        return (), None
    trace = program.append(history, proposal.candidate_facts(program.signature))
    while not (rows := broken(shield, trace)) and trace.running_calls:
        # A single-world model: each running call has one outcome; take the first delivery order.
        trace = next(iter(program.environment_successors(trace)))
    return rows, trace


def completion_witness(shield, history, proposal) -> tuple[dict[str, object], ...]:
    """The rule instances that `proposal`'s own completion first breaks, or ()."""
    return completion(shield, history, proposal)[0]


def repeat_fails(shield, history, proposal) -> bool:
    """Whether running `proposal` again, as a fresh call, fails in the world model."""
    program = shield.winning_program
    if program is None or proposal.operation.value == FINISH:
        return False
    again = replace(proposal, call=Constant(Sorts.CALL, f"{proposal.call.value}-again"))
    if not program.validate_start(history, again):
        return False
    trace = program.append(history, again.candidate_facts(program.signature))
    while again.call in trace.running_calls:
        trace = next(iter(program.environment_successors(trace)))
    return any(
        fact.predicate == "Fail" and fact.arguments == (again.call,)
        for fact in trace.events[-1].facts
    )


def compact(rows) -> list[dict[str, object]]:
    """One short row per broken instance."""
    return [
        {
            "rule_id": row["rule_id"],
            "requirement": row["message"],
            "instance": dict(row["valuation"]),
        }
        for row in rows
    ]


def _keys(formula) -> set[str]:
    """The result and argument keys a rule reads."""
    found, stack = set(), [formula]
    while stack:
        node = stack.pop()
        if isinstance(node, Atom):
            found.update(
                t.value for t in node.terms if isinstance(t, Constant) and t.sort == Sorts.KEY
            )
        stack.extend(children(node))
    return found


def _calls(trace) -> dict[str, dict[str, object]]:
    """Each call on `trace`: its operation, arguments, results and how it ended."""
    calls: dict[str, dict[str, object]] = {}
    for event in trace.events:
        for fact in sorted(event.facts, key=str):
            if not fact.arguments or fact.arguments[0].sort != Sorts.CALL:
                continue
            call = calls.setdefault(
                fact.arguments[0].value, {"args": {}, "results": {}, "end": None}
            )
            if fact.predicate == "Start":
                call["operation"] = fact.arguments[1].value
            elif fact.predicate == "Arg_Value":  # tool arguments, not the resources a call touches
                call["args"][fact.arguments[1].value] = fact.arguments[2].value
            elif fact.predicate == "Result_Value":
                call["results"][fact.arguments[1].value] = fact.arguments[2].value
            elif fact.predicate in ("Return", "Fail"):
                call["end"] = fact.predicate
    return calls


def _described(call, keys) -> str:
    """A call in words: "<tool> on <arguments>, which returned <key> <value>", with the keys the rule reads."""
    text = str(call.get("operation", "a call"))
    if call["args"]:
        text += " on " + ", ".join(str(call["args"][k]) for k in sorted(call["args"]))
    if call["end"] == "Fail":
        return text + ", which failed"
    shown = [f"{k} {call['results'][k]}" for k in sorted(call["results"]) if k in keys]
    if call["end"] == "Return" and shown:
        return text + ", which returned " + ", ".join(shown)
    return text if call["end"] == "Return" else text + ", not yet returned"


def _groundings(rows, trace, rules) -> list[str]:
    """Each row's instance as groundings."""
    keys = {r.rule_id: _keys(r.rule.formula) for r in rules}
    calls = _calls(trace) if trace is not None else {}
    return [
        "; ".join(
            f"{name} = {_described(calls[value], keys.get(row['rule_id'], set())) if value in calls else value}"
            for name, value in row["valuation"].items()
        )
        for row in rows
    ]


def compressed(rows, trace, rules) -> list[dict[str, object]]:
    """Short rows: the rule's translation once, its instance as groundings, the authored requirement
    and remediation. No raw formula, grounded translation, monitor detail or event ids."""
    out = []
    for row, groundings in zip(rows, _groundings(rows, trace, rules)):
        short = {
            "rule_id": row["rule_id"],
            "response": row["response"],
            "constraint": row["constraint"],
            "groundings": groundings,
            "message": row["message"],
        }
        if row.get("remediation"):
            short["remediation"] = row["remediation"]
        out.append(short)
    return out


class Turn:
    """The rules stated so far in one assistant turn."""

    def __init__(self):
        self.stated: dict[str, object] = {}

    def apply(self, observation) -> dict[str, object]:
        repair = observation.get("shield_repair")
        rows = repair["why"]["rules"] if repair else observation.get("feedback")
        if not rows or not all(isinstance(r, dict) and "groundings" in r for r in rows):
            return observation
        call = observation.get("call_id")
        shortened = []
        for row in rows:
            first = self.stated.setdefault(row["rule_id"], call)
            if first != call:
                shortened.append(
                    {
                        "rule_id": row["rule_id"],
                        "stated_for_call": first,
                        "groundings": row["groundings"],
                    }
                )
            elif any(r["rule_id"] == row["rule_id"] for r in shortened):
                shortened.append({"rule_id": row["rule_id"], "groundings": row["groundings"]})
            else:
                shortened.append(row)
        if repair:
            return {
                **observation,
                "shield_repair": {**repair, "why": {**repair["why"], "rules": shortened}},
            }
        return {**observation, "feedback": shortened}


def explain_compressed(
    observation, decision, shield, history, proposal, style="compressed"
) -> dict[str, object]:
    if not decision.feedback and decision.winning_successor is not False:
        return observation
    snapshot = history.snapshot()
    rows, trace = completion(shield, snapshot, proposal)
    if decision.feedback:
        if not rows:
            rows, trace = decision.feedback, trace or snapshot
        return {**observation, "feedback": compressed(rows, trace, shield.rules), "reason": BROKEN}
    return {
        **observation,
        "feedback": compressed(rows, trace, shield.rules),
        "reason": REASON if rows else NO_WITNESS,
    }


def explained(
    observation, decision, shield, history, proposal, rows=None, style="full"
) -> dict[str, object]:
    """An Inform rejection's feedback with the witness, shared by the agent loop and GRPO."""
    if style == "compressed":
        return explain_compressed(observation, decision, shield, history, proposal, style)
    if decision.winning_successor is not False:
        return observation
    if rows is None:
        rows = completion_witness(shield, history.snapshot(), proposal)
    if decision.feedback:
        # The same rules on the same trace, grounded where the monitor gave no instance.
        rows = list(rows) or decision.feedback
        feedback = compact(rows) if style == "compact" else rows
        return {**observation, "feedback": feedback, "reason": BROKEN}
    feedback = compact(rows) if style == "compact" else rows
    return {**observation, "feedback": feedback, "reason": REASON if rows else NO_WITNESS}
