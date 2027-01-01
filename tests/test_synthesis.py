from dataclasses import replace
from itertools import product

import pytest

from accord.domain import (
    CallProposal,
    Constant,
    Event,
    GroundFact,
    History,
    Interpretation,
    Sorts,
    core_signature,
)
from accord.logic import parse_formula
from accord.policies import DiagnosticLayer, TaskSpecification, WeightedRule
from accord.runtime import ExecutionGateway, Shield, admit_rule
from accord.synthesis import (
    BoundedProgram,
    Owner,
    Parameter,
    RegisterProfile,
    RelationalState,
    SafetyGame,
    SynthesisError,
    ToolModel,
    TransitionSchema,
    canonical_key,
    compile_register_game,
    solve,
)


def test_solver_matches_independent_fixpoint_for_all_two_state_games():
    targets = [frozenset({0}), frozenset({1}), frozenset({0, 1})]
    for ownership, edges, bad in product(
        product(Owner, repeat=2), product(targets, repeat=2), targets + [frozenset()]
    ):
        game = SafetyGame(dict(enumerate(ownership)), dict(enumerate(edges)), bad, 0)
        expected = {0, 1} - bad
        while True:
            next_set = {
                s
                for s in expected
                if (
                    bool(edges[s] & expected)
                    if ownership[s] is Owner.AGENT
                    else edges[s] <= expected
                )
            }
            if next_set == expected:
                break
            expected = next_set
        solution = solve(game)
        assert solution.winning == expected
        for s in expected:
            if ownership[s] is Owner.AGENT:
                for target in edges[s]:
                    assert solution.allows(game, s, target) == (target in expected)


def test_canonical_relations_preserve_aliases_sorts_rigid_facts_and_constants():
    a, b, fixed = (Constant("Value", v) for v in ("a", "b", "fixed"))
    x, y = (Constant("Value", v) for v in ("x", "y"))
    state = RelationalState(
        "live",
        Owner.AGENT,
        frozenset({GroundFact("Rigid", (a, fixed)), GroundFact("Edge", (a, b))}),
    )
    renamed = replace(
        state, facts=frozenset({GroundFact("Rigid", (x, fixed)), GroundFact("Edge", (x, y))})
    )
    assert canonical_key(state, frozenset({fixed})) == canonical_key(renamed, frozenset({fixed}))
    for different in (
        replace(state, owner=Owner.ENVIRONMENT),
        replace(
            state, facts=frozenset({GroundFact("Rigid", (a, fixed)), GroundFact("Edge", (a, a))})
        ),
        replace(
            state, facts=frozenset({GroundFact("Rigid", (a, b)), GroundFact("Edge", (a, fixed))})
        ),
    ):
        assert canonical_key(state, frozenset({fixed})) != canonical_key(
            different, frozenset({fixed})
        )


def test_register_profile_forgets_unlimited_identities_in_finite_quotient():
    profile = RegisterProfile(
        {"item": "Value"},
        {"empty": Owner.AGENT, "pending": Owner.ENVIRONMENT},
        RelationalState("empty", Owner.AGENT),
        (
            TransitionSchema(
                "produce",
                "empty",
                "pending",
                (Parameter("new", "Value", fresh=True),),
                assignments=(("item", "new"),),
            ),
            TransitionSchema("check", "pending", "empty", assignments=(("item", None),)),
        ),
    )
    game, solution = compile_register_game(profile)
    assert profile.bound == 1
    assert len(game.owners) == len(solution.winning) == 2
    state = profile.initial
    for i in range(1000):
        after = profile.apply(state, "produce", {"new": Constant("Value", f"new-{i}")})
        assert solution.allows(
            game,
            canonical_key(state, profile.distinguished),
            canonical_key(after, profile.distinguished),
        )
        state = profile.apply(after, "check", {})
        assert state == profile.initial
    with pytest.raises(SynthesisError, match="limit"):
        compile_register_game(profile, max_states=1)


def runtime(*, bound=1, fail=False):
    signature = core_signature()
    task = Constant(Sorts.TASK, "task")
    formula = parse_formula(
        'G (EndTask(Task("task")) -> O (exists c:Call. (Return(c) & O Start(c, Operation("good"), Task("task")))))'
    )
    rule = WeightedRule("closure", formula, DiagnosticLayer.L3)
    monitor = admit_rule(rule, task, signature)
    configured = (task, Constant(Sorts.OPERATION, "good"), Constant(Sorts.OPERATION, "waste"))
    program = BoundedProgram(
        signature=signature,
        task=task,
        configured=configured,
        interpretation=Interpretation(),
        rules=(monitor,),
        tools=(ToolModel("good", fail=fail), ToolModel("waste")),
        call_bound=bound,
    )
    program.admit()
    gateway = ExecutionGateway(
        History(signature, configured),
        Shield((monitor,), winning_program=program),
        task_specification=TaskSpecification(task, (rule,)),
        call_bound=bound,
    )
    gateway.begin_task(task)
    return gateway, program, task


def proposal(task, op, call="call", **args):
    return CallProposal(
        Constant(Sorts.CALL, call),
        Constant(Sorts.OPERATION, op),
        task,
        tuple((Constant(Sorts.KEY, k), Constant(Sorts.VALUE, v)) for k, v in args.items()),
    )


def test_atomic_finish_accepts_fresh_generated_content():
    gateway, program, task = runtime()
    good = proposal(task, "good")
    assert gateway.admit(good).decision.allowed
    gateway.complete(good, output={})
    before = gateway.history.snapshot()
    answer = "owner_a=147;owner_b=293"
    assert Constant(Sorts.VALUE, answer) not in program._values(before, Sorts.VALUE)
    # The finite abstraction already represents unseen values; the submitted
    # answer itself must also pass the actual atomic finish path.
    assert any(
        isinstance(c.value, tuple) and c.value[0] == "synthesis-value"
        for c in program._values(before, Sorts.VALUE)
    )
    final = proposal(task, "finish_task", "computed-finish", answer=answer)
    assert gateway.finish_task(final, output={"answer": answer}).decision.allowed
    assert task in gateway.history.snapshot().closed_tasks


def test_prospectively_prevents_safe_but_losing_start_and_preserves_state():
    gateway, program, task = runtime()
    before = gateway.history.snapshot()
    p = proposal(task, "waste")
    assert program._safe(before.append(Event("preview", p.candidate_facts(before.signature))))
    result = gateway.admit(p)
    assert not result.decision.allowed
    assert not result.decision.failures  # No fictitious Bad-prefix witness.
    assert result.decision.winning_successor is False
    assert gateway.attempts[-1].winning_successor is False
    assert "winning region" in result.decision.reason
    assert gateway.history.snapshot() == before
    assert program.starts_used(before) == 0


def test_unavoidable_failure_rejects_initial_profile():

    with pytest.raises(SynthesisError, match="initial state"):
        runtime(fail=True)


def program_for(formulas, tools, bound=3):
    sig = core_signature()
    task = Constant(Sorts.TASK, "task")
    rules = tuple(
        WeightedRule(f"r{i}", parse_formula(f), DiagnosticLayer.L3) for i, f in enumerate(formulas)
    )
    monitors = tuple(admit_rule(r, task, sig) for r in rules)
    configured = (task, *(Constant(Sorts.OPERATION, t.name) for t in tools))
    p = BoundedProgram(
        signature=sig,
        task=task,
        configured=configured,
        interpretation=Interpretation(),
        rules=monitors,
        tools=tools,
        call_bound=bound,
    )
    return p, monitors, rules


def test_joint_game_detects_conflict_not_visible_in_individual_winning_regions():
    needs_a = (
        'G (EndTask(Task("task")) -> O (exists c:Call. Start(c, Operation("a"), Task("task"))))'
    )
    forbids_a = 'G (forall c:Call. (Start(c, Operation("a"), Task("task")) -> !Start(c, Operation("a"), Task("task"))))'
    tools = (ToolModel("a"),)
    for formulas in ((needs_a,), (forbids_a,)):
        program_for(formulas, tools, 1)[0].admit()
    with pytest.raises(SynthesisError, match="joint"):
        program_for((needs_a, forbids_a), tools, 1)[0].admit()
