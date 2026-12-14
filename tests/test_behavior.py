from itertools import product

import pytest

from reasoning_lab import NavigationTask, decide
from reasoning_lab.behavior import Facts, Result, condition, request, selector, sequence


def test_reactive_priority_matches_baseline() -> None:
    task = NavigationTask(["dock"])
    for t, (localized, blocked) in enumerate(product([True, False], [True, False, None])):
        event = task.tick(t, localized=localized, blocked=blocked)
        assert event.action == decide(localized=localized, blocked=blocked)
        assert event.status == "running"
        assert event.next_target == event.target == "dock"


def test_sequencing_and_completion() -> None:
    task = NavigationTask(["pick", "drop"])
    first = task.tick(0, localized=False, blocked=None, reached="pick")
    assert first.previous_action is None and first.action == "relocalize"
    nxt = task.tick(1, localized=True, blocked=True, reached="pick")
    assert nxt.previous_action == first.action
    assert nxt.action == "advance" and nxt.target == "pick" and nxt.next_target == "drop"
    with pytest.raises(ValueError):
        task.tick(2, localized=True, blocked=False, reached="pick")
    end = task.tick(2, localized=True, blocked=False, reached="drop")
    assert end.status == "success" and end.action == "complete"
    assert end.next_target is task.target is None
    with pytest.raises(RuntimeError):
        task.tick(3, localized=True, blocked=False)
    task.reset()
    stop = task.tick(0, localized=True, blocked=False, cancel=True)
    assert stop.action == "cancel" and stop.status == "failure" and task.target is None


def test_budget_counts_consecutive_recovery_ticks() -> None:
    task = NavigationTask(["dock"], max_recovery_ticks=2)
    assert task.tick(0, localized=True, blocked=True).recovery_ticks == 1
    assert task.tick(1, localized=True, blocked=False).recovery_ticks == 0
    assert task.tick(2, localized=False, blocked=None).recovery_ticks == 1
    assert task.tick(3, localized=True, blocked=None).recovery_ticks == 2
    stop = task.tick(4, localized=True, blocked=True)
    assert (stop.status, stop.action, stop.recovery_ticks) == ("failure", "abort", 2)


def test_short_circuit_and_injection() -> None:
    def unexpected(_: Facts) -> Result:
        raise AssertionError("visited inactive node")

    tree = selector(
        sequence(condition(lambda f: f.localized), unexpected), request("wait"), unexpected
    )
    task = NavigationTask(["dock"], tree=tree)
    assert task.tick(0, localized=False, blocked=False).action == "wait"
    with pytest.raises(ValueError):
        task.tick(0, localized=True, blocked=False)


def test_invalid_configuration() -> None:
    for goals in ([], ["a", "a"], [" "], "dock"):
        with pytest.raises(ValueError):
            NavigationTask(goals)
    with pytest.raises(ValueError):
        NavigationTask(["a"], max_recovery_ticks=-1)
    with pytest.raises(ValueError):
        selector()
