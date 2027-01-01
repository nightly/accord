"""Mapping benchmark conditions to runtime enforcement."""

from __future__ import annotations

from dataclasses import replace

from ..policies import OperationalRole
from ..runtime import EnforcementRule, ResponsePolicy
from .types import InterventionMode


def response_for_mode(mode: InterventionMode) -> ResponsePolicy | None:
    mode = InterventionMode(mode)
    return {
        InterventionMode.NO_SHIELD: None,
        InterventionMode.INFORM: ResponsePolicy.BLOCK,
        # Repair admits exactly as Inform does; the agent loop then repairs rejections.
        InterventionMode.REPAIR: ResponsePolicy.BLOCK,
    }[mode]


def deploy_rules(
    rules: tuple[EnforcementRule, ...], mode: InterventionMode
) -> tuple[EnforcementRule, ...]:
    response = response_for_mode(mode)
    if response is None:
        return ()
    return tuple(
        replace(rule, response=response)
        for rule in rules
        if rule.rule.roles & {OperationalRole.BAD_PREFIX_RESPONSE, OperationalRole.WINNING_REGION}
    )
