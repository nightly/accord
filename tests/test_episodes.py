"""A two-change release with a missing sign-off and a premature finish."""

import asyncio
import json
from pathlib import Path

import pytest

from accord.agent.recovery import RecoveryBudget
from accord.benchmark import load_task
from accord.evaluation.deployment import evaluate, score
from accord.training.environment import Environment
from accord.training.projection import GuidedModel, gold_episode
from accord.training.rollout import tools_for_turn


@pytest.fixture(scope="module")
def task():
    return load_task(
        Path("data/train/content_release/training-v3-content-release-two_mixed-5000.json")
    )


def play(task, mode, steps):
    async def run():
        env = Environment(task, mode)
        observations = []
        for step in steps:
            call = {"function": {"name": step.operation, "arguments": dict(step.arguments)}}
            turn = await tools_for_turn(env, [call], {step.operation})
            observations.append(json.loads(turn[0]["content"]))
        return env, observations

    return asyncio.run(run())


@pytest.mark.parametrize("mode", ["inform", "repair"])
def test_missing_signoff_is_charged_even_after_recovery(task, mode):
    steps = [s for s in task.gold.admissible_traces[0].steps if s.kind == "start"]
    signoff, publish = steps[3:5]
    # Submit before requesting sign-off. Inform needs an explicit retry.
    prefix = [*steps[:3], publish]
    follow = steps[3:] if mode == "inform" else steps[5:]
    env, obs = play(task, mode, prefix + follow)
    if mode == "inform":
        assert obs[3]["status"] == "prevent" and not obs[3]["executed"]
        assert "fresh_signoff" in str(obs[3]["feedback"])
    else:
        assert obs[3]["executed"]
        corrected = obs[3]["shield_repair"]["corrected_calls"]
        assert [item["tool"] for item in corrected] == [signoff.operation, publish.operation]
    result = score(env._prepared, task)
    assert result["S_exec"] == 1 and result["S_att"] == 0
    assert result["C_att"] == pytest.approx(0.9)
    assert result["cost"] == 11


def test_evaluation_audits_refused_finish_through_end_task(task):
    steps = [s for s in task.gold.admissible_traces[0].steps if s.kind == "start"]
    env, obs = play(task, "inform", [steps[-1], *steps])
    assert obs[0]["status"] == "prevent"
    _, metrics = env.score()
    assert metrics["compliance"] == 1
    result = score(env._prepared, task)
    assert result["C_att"] == 0.5 and result["S_exec"] == 1


def test_retries_are_per_turn_and_reset_on_clean_admission():
    budget = RecoveryBudget("inform")
    refusal = {"status": "prevent", "executed": False}
    budget.observe([refusal, refusal])
    budget.observe([{"status": "invalid"}])
    assert budget.remaining == 2
    budget.observe([{"executed": True}])
    assert budget.remaining is None
    for _ in range(3):
        budget.observe([refusal])
        assert budget.stop_reason is None
    budget.observe([])
    assert budget.stop_reason


def test_gate_uses_same_execution_oracle(task):
    demo = gold_episode(task)
    turns = [m for m in demo.messages if m["role"] == "assistant"]
    unshielded, gate = [
        asyncio.run(
            evaluate(
                task, GuidedModel(None, replay=turns), mode, 101, check_coverage=mode == "no_shield"
            )
        )
        for mode in ("no_shield", "agentltl")
    ]
    assert gate["S_exec"] == unshielded["S_exec"] == 1
    assert gate["cost"] == unshielded["cost"] == 11
    assert unshielded["coverage"] == {"original": "accepted", "corrupted": "outside_model"}
