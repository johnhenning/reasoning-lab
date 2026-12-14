from typing import Any

import pytest

from reasoning_lab.methods import methods


def test_recovery_choices() -> None:
    direct, wait, patient, agent = trials = [m.run(17, {}) for m in methods()]
    durations = direct["blockage_ticks"]
    for m, trial in zip(methods(), trials, strict=True):
        assert trial == m.run(17, {})
        assert trial["blockage_ticks"] == durations
        assert trial["metrics"]["success"] == 1
    assert len(agent["trace"]) == len(agent["actions"])
    assert {event["action"] for event in agent["trace"]} == {"follow", "hold", "replan", "complete"}
    assert agent["actions"] == patient["actions"]
    base = 2 * len(durations)
    assert direct["metrics"]["elapsed_ticks"] == base + 5 * sum(d > 0 for d in durations)
    assert wait["metrics"]["elapsed_ticks"] == base + sum(durations)
    assert patient["metrics"]["elapsed_ticks"] == base + sum(d if d <= 2 else 7 for d in durations)


def test_abort() -> None:
    _, wait, _, _ = methods()
    trial = wait.run(17, {"budget": 1})
    assert trial["metrics"]["success"] == 0
    assert trial["actions"][-1] == "abort"


@pytest.mark.parametrize(
    "config", [{"patience": True}, {"budget": 0}, {"detour_ticks": 5.5}, {"typo": 2}]
)
def test_bad_options(config: dict[str, Any]) -> None:
    for m in methods():
        with pytest.raises(ValueError):
            m.run(1, config)
