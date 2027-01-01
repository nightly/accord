"""Full CPU replay. Opt in with pytest -m slow on a compute host."""

from collections import Counter

import pytest

from accord.benchmark.dataset import tasks
from accord.evaluation.diagnostics import monitor
from accord.evaluation.replay import measure


@pytest.mark.slow
def test_every_labelled_history():
    decisions = Counter()
    scored = violated = 0
    for item in tasks("main"):
        task = item.load()
        for pair in monitor(task):
            if pair["scored"]:
                scored += 1
                violated += pair["bad"] is not None
        result = measure(task)
        assert "error" not in result, result
        for name, row in result["fixtures"].items():
            assert "error" not in row, (task.task_id, name, row)
            assert row["failed"] == row["violates"]
            assert (row["label"] == "accepted") == (not row["violates"])
            decisions[row["label"]] += 1
    assert (scored, violated) == (87179, 7021)
    assert decisions == {
        "accepted": 7162,
        "bad_prefix_prevention": 5671,
        "prospective_prevention": 475,
    }
