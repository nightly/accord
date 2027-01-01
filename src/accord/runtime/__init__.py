"""Admission, lifecycle and monitoring interfaces."""

from .feedback import InterventionCapture, InterventionRecord, RuleViolationFeedback
from .gateway import ExecutionGateway, GatewayResult, OperationOutput
from .monitor import (
    Candidate,
    CandidateAttempt,
    CandidateKind,
    CheckerKind,
    EnforcementRule,
    MonitorCapabilities,
    MonitorInvariantError,
    ResponsePolicy,
    ShieldDecisionKind,
    admit_rule,
)
from .shield import RuleFailure, Shield, ShieldDecision
