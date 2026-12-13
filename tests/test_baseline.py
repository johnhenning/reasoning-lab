from reasoning_lab import decide


def test_priorities() -> None:
    assert decide(localized=False, blocked=False) == "relocalize"
    assert [decide(localized=True, blocked=b) for b in (None, True, False)] == [
        "observe",
        "replan",
        "continue",
    ]
