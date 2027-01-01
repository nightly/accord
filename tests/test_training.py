import pytest

from accord.training.decision_shaping import intervened_turns, refusal_credit
from accord.training.gold_reference import gold_similarity


def test_refusal_penalty_applies_once_to_the_whole_turn():
    calls = [
        {"turn": 0, "decision": "executed"},
        {"turn": 1, "decision": "replaced"},
        {"turn": 1, "decision": "blocked"},
        {"turn": 2, "decision": "repaired"},
    ]
    turns = intervened_turns(calls)
    assert refusal_credit(1.0, 3, turns, coefficient=0.5) == [1.0, -0.5, -0.5]
    assert refusal_credit(-1.0, 3, turns, coefficient=0.5) == [-1.0, -1.5, -1.5]


def test_redundant_read_is_an_edit():
    gold = ("read", "publish", "finish")
    assert gold_similarity(("read", *gold), gold) == (1, 0.75)


def test_masked_token_has_no_policy_or_kl_gradient():
    torch = pytest.importorskip("torch")
    from accord.training.grpo import objective

    lp = torch.tensor([-1.0, -4.0], requires_grad=True)
    loss, count, _ = objective(
        lp, torch.tensor([-2.0, -1.0]), torch.tensor([-1.0, -1.0]), torch.ones(2), 2.0, True
    )
    loss.backward()
    assert count == 1
    assert lp.grad[0] != 0 and lp.grad[1] == 0
