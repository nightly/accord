from accord.evaluation.analysis import aggregate, paired


def trials(successes):
    # Two tasks in workflow A and one in B. Each workflow has half the weight.
    return {
        (601, task, trial): {
            "learner": 601,
            "task": task,
            "trial": trial,
            "split": "core",
            "workflow": task[0],
            "family": task[0],
            "S_att": int(trial - 101 < count),
            "S_exec": 1,
            "timeout": False,
        }
        for task, count in zip(("A1", "A2", "B1"), successes, strict=True)
        for trial in range(101, 106)
    }


def test_five_trial_indicators_precede_workflow_averaging():
    runs = trials([5, 0, 1])
    means = aggregate(runs)["means"]
    assert means["pass1"] == 0.35
    assert means["pass_at_5"] == 0.75
    assert means["pass_all_5"] == 0.25
    contrast = paired(runs, trials([0, 0, 5]), "pass_at_5", repeats=100)
    assert contrast["difference"] == 0.25
    assert contrast["interval"] == [0, 0.5]
