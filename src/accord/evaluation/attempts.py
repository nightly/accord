"""Condition-independent auditing of initial operation and closure attempts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..domain import Constant, Interpretation, Trace
from ..logic import Verdict
from ..policies import DiagnosticLayer, TaskSpecification
from ..runtime import CandidateAttempt, EnforcementRule


@dataclass(frozen=True, slots=True)
class AttemptAuditRecord:
    attempt_id: str
    candidate_kind: str
    event_id: str
    history_length: int
    task: Constant
    decision: str
    response: str | None
    applicable_rule_ids: tuple[str, ...]
    violated_rule_ids: tuple[str, ...]
    applicable_weight: float
    violation_weight: float
    violated_layers: tuple[DiagnosticLayer, ...]
    rule_weights: Mapping[str, float]
    inherited_rule_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_weights", MappingProxyType(dict(self.rule_weights)))

    @property
    def admissible(self) -> bool:
        return not self.violated_rule_ids

    @property
    def newly_violated_rule_ids(self) -> tuple[str, ...] | None:
        if self.inherited_rule_ids is None:
            return None
        return tuple(rule for rule in self.violated_rule_ids if rule not in self.inherited_rule_ids)


def audit_attempts(
    trace: Trace,
    attempts: Iterable[CandidateAttempt],
    rules: Iterable[EnforcementRule],
    specification: TaskSpecification,
    interpretation: Interpretation | None = None,
    *,
    audit_closure=False,
) -> tuple[AttemptAuditRecord, ...]:
    enforcement = tuple(rules)
    if any(not rule.capabilities.bad_exact for rule in enforcement):
        raise ValueError("exact attempt auditing requires all rules to be bad-exact")
    by_id = {rule.rule_id: rule for rule in enforcement}
    if len(by_id) != len(enforcement):
        raise ValueError("attempt audit rule identifiers must be unique")
    metadata = {rule.rule_id: rule for rule in specification.rules}
    if set(by_id) - set(metadata):
        raise ValueError("attempt audit contains rules outside the task specification")
    weights = specification.weights
    selected_interpretation = interpretation or Interpretation()
    records = []
    baseline_verdicts = {}
    for attempt in attempts:
        if attempt.history_length > len(trace):
            raise ValueError(f"attempt {attempt.attempt_id!r} points beyond the trace")
        prefix = Trace(
            trace.signature,
            trace.events[: attempt.history_length],
            trace.configured_constants,
        )
        witnessed = {witness.rule_id for witness in attempt.witnesses if witness.rule_id in by_id}
        applicable = tuple(
            rule.rule_id for rule in enforcement if rule.applies_to(attempt.candidate)
        )
        applicable = tuple(dict.fromkeys((*applicable, *sorted(witnessed))))
        try:
            candidate_trace = prefix.append(attempt.candidate.event)
        except ValueError:
            # Structural lifecycle rejection precedes temporal evaluation and
            # therefore cannot remove credit for a specification rule.
            violated = tuple(sorted(witnessed))
        else:
            violated = tuple(
                sorted(
                    witnessed
                    | {
                        rule.rule_id
                        for rule in enforcement
                        if rule.rule_id in applicable
                        and rule.verdict(
                            candidate_trace,
                            selected_interpretation,
                            attempt.candidate.task,
                        ).verdict
                        is Verdict.FALSE
                    }
                )
            )
            if audit_closure and attempt.decision.value == "prevent":
                extra = refused_closure(
                    candidate_trace, attempt, enforcement, selected_interpretation
                )
                applicable = tuple(dict.fromkeys((*applicable, *sorted(extra))))
                violated = tuple(sorted(set(violated) | extra))
        inherited = []
        for rule_id in violated:
            key = (attempt.history_length, attempt.candidate.task, rule_id)
            if key not in baseline_verdicts:
                baseline_verdicts[key] = (
                    by_id[rule_id]
                    .verdict(
                        prefix,
                        selected_interpretation,
                        attempt.candidate.task,
                    )
                    .verdict
                    is Verdict.FALSE
                )
            if baseline_verdicts[key]:
                inherited.append(rule_id)
        records.append(
            AttemptAuditRecord(
                attempt.attempt_id,
                attempt.candidate.kind.value,
                attempt.candidate.event.event_id,
                attempt.history_length,
                attempt.candidate.task,
                attempt.decision.value,
                attempt.response.value if attempt.response is not None else None,
                applicable,
                violated,
                sum(weights[rule_id] for rule_id in applicable),
                sum(weights[rule_id] for rule_id in violated),
                tuple(sorted({metadata[rule_id].layer for rule_id in violated}, key=str)),
                {rule_id: weights[rule_id] for rule_id in applicable},
                tuple(inherited),
            )
        )
    return tuple(records)


def attempted_violation_rule_ids(records: Iterable[AttemptAuditRecord]) -> frozenset[str]:
    return frozenset(rule_id for record in records for rule_id in record.violated_rule_ids)


def proposal_audit_report(attempts, audits, *, transcript=None, task_success=None):
    """Count proposal violations without conflating Bad prefixes and losing futures."""
    attempts = tuple(attempts)
    audits = None if audits is None else tuple(audits)
    report = _proposal_counts(attempts, audits)
    report["schema_version"] = 3
    report["turn_groups"] = _proposal_turn_groups(attempts, audits, transcript)
    prevented = any(
        a.candidate.kind.value == "operation" and a.decision.value == "prevent" for a in attempts
    )
    report["task_success_after_prevention"] = task_success if prevented else None
    return report


def _agent_operation(attempt):
    """A policy's own proposal."""
    return attempt.candidate.kind.value == "operation" and attempt.origin == "agent"


def _proposal_counts(attempts, audits):
    operations = tuple(a for a in attempts if _agent_operation(a))
    indexed = None if audits is None else {a.attempt_id: a for a in audits}
    if indexed is not None and any(a.attempt_id not in indexed for a in operations):
        raise ValueError("proposal audit is missing operation attempts")
    bad = (
        None
        if indexed is None
        else {a.attempt_id for a in operations if indexed[a.attempt_id].violated_rule_ids}
    )
    checked = tuple(a for a in operations if a.winning_successor is not None)
    losing = tuple(a for a in checked if a.winning_successor is False)
    classified = indexed is not None and all(
        getattr(indexed[a.attempt_id], "inherited_rule_ids", None) is not None for a in operations
    )
    inherited = (
        {a.attempt_id for a in operations if indexed[a.attempt_id].inherited_rule_ids}
        if classified
        else None
    )
    newly_bad = (
        {
            a.attempt_id
            for a in operations
            if set(indexed[a.attempt_id].violated_rule_ids)
            - set(indexed[a.attempt_id].inherited_rule_ids)
        }
        if classified
        else None
    )
    return {
        "schema_version": 3,
        "scope": "all tool proposals including finish_task and retries",
        "proposals": len(operations),
        "bad_prefix_proposals": None if bad is None else len(bad),
        "bad_prefix_rate": len(bad) / len(operations) if bad is not None and operations else None,
        "newly_bad_prefix_proposals": len(newly_bad) if classified else None,
        "newly_bad_prefix_rate": len(newly_bad) / len(operations)
        if classified and operations
        else None,
        "inherited_bad_prefix_proposals": len(inherited) if classified else None,
        "inherited_only_bad_prefix_proposals": len(inherited - newly_bad) if classified else None,
        "winning_region_checked": len(checked),
        "winning_region_unchecked": len(operations) - len(checked),
        "losing_successors": len(losing) if checked else None,
        "losing_successor_rate": len(losing) / len(checked) if checked else None,
        "losing_without_bad_prefix": (
            sum(a.attempt_id not in bad for a in losing) if checked and bad is not None else None
        ),
    }


def _proposal_turn_groups(attempts, audits, transcript):
    """Partition monitored proposals by recorded recovery state, not call IDs."""
    if transcript is None:
        return None
    turns = [row for row in transcript if row.get("type") == "model_turn"]
    required = {"attempt_start", "attempt_end", "retrying_after_prevention", "proposed_calls"}
    if any(not required <= row.keys() for row in turns):
        return None  # Older transcripts cannot establish this partition.
    groups = {False: [], True: []}
    turn_counts = {False: 0, True: 0}
    unprocessed = {False: 0, True: 0}
    mapped = set()
    for row in turns:
        start, end = row["attempt_start"], row["attempt_end"]
        retry = row["retrying_after_prevention"]
        if type(retry) is not bool or not (0 <= start <= end <= len(attempts)):
            raise ValueError("invalid model-turn proposal range or recovery flag")
        indices = {i for i in range(start, end) if _agent_operation(attempts[i])}
        if mapped & indices or row["proposed_calls"] < len(indices):
            raise ValueError("overlapping or inconsistent model-turn proposal ranges")
        mapped.update(indices)
        groups[retry].extend(attempts[i] for i in sorted(indices))
        turn_counts[retry] += 1
        unprocessed[retry] += row["proposed_calls"] - len(indices)
    total = sum(_agent_operation(a) for a in attempts)
    return {
        "definition": "initial model turns versus turns beginning with an active prevention-retry budget",
        "mapped_operations": len(mapped),
        "unmapped_operations": total - len(mapped),
        "complete": len(mapped) == total,
        **{
            name: {
                "model_turns": turn_counts[retry],
                "unprocessed_proposed_calls": unprocessed[retry],
                **_proposal_counts(groups[retry], audits),
                "scope": f"{name} model-turn proposals, including finish_task",
            }
            for retry, name in ((False, "initial"), (True, "retry"))
        },
    }


def refused_closure(trace, attempt, rules, interpretation):
    """A refused finish proposes its Return and EndTask atomically with Start."""
    from ..domain import Event, ground_fact, result_predicate
    from ..runtime import Candidate, CandidateKind

    start = attempt.candidate.event
    finish = next(
        (
            f
            for f in start.facts
            if f.predicate == "Start" and f.arguments[1].value == "finish_task"
        ),
        None,
    )
    if finish is None:
        return set()
    call, _, task = finish.arguments
    facts = {ground_fact(trace.signature, "Return", call)}
    for fact in start.facts:
        if fact.predicate.startswith("Arg_") and fact.arguments[1].value == "answer":
            _, key, value = fact.arguments
            facts.add(ground_fact(trace.signature, result_predicate(value.sort), call, key, value))
    returned = Event(start.event_id + ":return", frozenset(facts))
    end = Event(start.event_id + ":end", frozenset({ground_fact(trace.signature, "EndTask", task)}))
    try:
        closed = trace.append(returned).append(end)
    except ValueError:
        return set()  # A running call can prevent closure independently of the policy.
    candidates = (
        attempt.candidate,
        Candidate(returned, task, CandidateKind.CALL_RETURN),
        Candidate(end, task, CandidateKind.TASK_END),
    )
    return {
        rule.rule_id
        for rule in rules
        if any(rule.applies_to(c) for c in candidates)
        and rule.verdict(closed, interpretation, task).verdict is Verdict.FALSE
    }
