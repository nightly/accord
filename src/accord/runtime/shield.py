"""Check joint winning-region membership before executing a proposed call."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..domain import (
    Interpretation,
    Trace,
)
from ..logic import Verdict, VerdictResult
from ..logic.verbalization import verbalize_formula, verbalize_grounded
from ..policies import OperationalRole
from .monitor import Candidate, CandidateKind, EnforcementRule, ResponsePolicy, ShieldDecisionKind


@dataclass(frozen=True, slots=True)
class RuleFailure:
    enforcement: EnforcementRule
    result: VerdictResult


@dataclass(frozen=True, slots=True)
class ShieldDecision:
    kind: ShieldDecisionKind
    failures: tuple[RuleFailure, ...] = ()
    response: ResponsePolicy | None = None
    reason: str = ""
    winning_successor: bool | None = None

    @property
    def allowed(self) -> bool:
        return self.kind is ShieldDecisionKind.ALLOW

    @property
    def feedback(self) -> tuple[dict[str, object], ...]:
        rows = []
        for failure in self.failures:
            rule = failure.enforcement.rule
            witness = failure.result.witness
            rows.append(
                {
                    "rule_id": rule.rule_id,
                    "response": failure.enforcement.response.value,
                    "formula": str(rule.formula),
                    "constraint": verbalize_formula(rule.formula),
                    "grounded_constraint": (
                        verbalize_grounded(rule.formula, witness.valuation)
                        if witness is not None
                        else verbalize_formula(rule.formula)
                    ),
                    "message": rule.message,
                    "remediation": rule.remediation,
                    "valuation": (
                        {
                            name: constant.value
                            for name, constant in witness.public_valuation.items()
                        }
                        if witness is not None
                        else {}
                    ),
                    "event_ids": witness.event_ids if witness is not None else (),
                    "detail": failure.result.reason,
                }
            )
        return tuple(rows)


class Shield:
    def __init__(
        self,
        rules: Iterable[EnforcementRule],
        interpretation: Interpretation | None = None,
        *,
        winning_program=None,
    ) -> None:
        self.winning_program = winning_program
        self.rules = tuple(rules)
        if winning_program is None and any(
            OperationalRole.WINNING_REGION in r.rule.roles for r in self.rules
        ):
            raise ValueError("winning_region requires joint synthesis admission")
        self.interpretation = interpretation or (
            winning_program.interpretation if winning_program is not None else Interpretation()
        )
        if winning_program is not None and (
            self.interpretation.has_handlers
            or self.interpretation.facts != winning_program.interpretation.facts
        ):
            raise ValueError("shield interpretation differs from the admitted synthesis profile")
        identifiers = [rule.rule_id for rule in self.rules]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("enforcement rule identifiers must be unique")

    def install(
        self,
        rules: Iterable[EnforcementRule],
        interpretation: Interpretation,
    ) -> None:
        if self.winning_program is not None:
            raise ValueError("installing rules requires recompiling the joint synthesis profile")
        proposed = tuple(rules)
        if len({rule.rule_id for rule in proposed}) != len(proposed):
            raise ValueError("enforcement rule identifiers must be unique")
        self.rules = proposed
        self.interpretation = interpretation

    def candidate_trace(self, history: Trace, candidate: Candidate) -> Trace:
        return history.append(candidate.event)

    def decide(
        self,
        history: Trace,
        candidate: Candidate,
        *,
        verdict_overrides: Mapping[str, VerdictResult] | None = None,
    ) -> ShieldDecision:
        proposed = self.candidate_trace(history, candidate)
        if self.winning_program is not None:
            from ..synthesis import ProfileInvariantError

            program = self.winning_program
            if program.halted:
                raise ProfileInvariantError(
                    "synthesis profile halted after an outcome-model violation"
                )
            if candidate.kind is CandidateKind.OPERATION:
                if not program.validate_start(history, candidate.proposal):
                    return ShieldDecision(
                        ShieldDecisionKind.PREVENT,
                        response=ResponsePolicy.BLOCK,
                        reason="ordinary-call budget exhausted",
                    )
            elif candidate.kind is CandidateKind.TASK_BEGIN:
                if candidate.task != program.task or history.events:
                    raise ProfileInvariantError("unexpected task begin")
            elif candidate.kind is CandidateKind.TASK_END:
                return ShieldDecision(
                    ShieldDecisionKind.PREVENT,
                    response=ResponsePolicy.BLOCK,
                    reason="winning-region profile requires atomic finish_task closure",
                )
            else:
                raise ProfileInvariantError("uncontrollable observations must use the commit path")
            return self.winning_decision(proposed)
        overrides = verdict_overrides or {}
        failures = []
        for rule in self.rules:
            if not rule.applies_to(candidate):
                continue
            result = overrides.get(rule.rule_id)
            if result is None:
                result = rule.verdict(proposed, self.interpretation, candidate.task)
            if result.verdict is Verdict.FALSE:
                failures.append(RuleFailure(rule, result))
        if not failures:
            return ShieldDecision(ShieldDecisionKind.ALLOW)
        response = ResponsePolicy.BLOCK
        return ShieldDecision(
            ShieldDecisionKind.PREVENT,
            tuple(failures),
            response,
            "candidate creates a bad prefix",
        )

    def winning_decision(self, proposed: Trace) -> ShieldDecision:
        if self.winning_program.winning(proposed):
            return ShieldDecision(
                ShieldDecisionKind.ALLOW,
                reason="successor remains in joint winning region",
                winning_successor=True,
            )
        failures = []
        for rule in self.rules:
            result = rule.verdict(proposed, self.interpretation, self.winning_program.task)
            if result.verdict is Verdict.FALSE:
                failures.append(RuleFailure(rule, result))
        response = ResponsePolicy.BLOCK
        remaining = self.winning_program.call_bound - self.winning_program.starts_used(proposed)
        explanation = (
            "at least one possible tool completion or controller observation leads to a losing continuation"
            if proposed.running_calls
            else "no available continuation guarantees safe task closure"
        )
        return ShieldDecision(
            ShieldDecisionKind.PREVENT,
            tuple(failures),
            response=response,
            reason=f"successor leaves joint winning region: {explanation} with {remaining} ordinary calls remaining",
            winning_successor=False,
        )
