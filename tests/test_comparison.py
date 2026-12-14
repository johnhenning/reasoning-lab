import json
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest

from reasoning_lab.agent import Record
from reasoning_lab.comparison import cases, compare


class Fake:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def __call__(self, evidence: Record, options: tuple[str, ...]) -> str:
        self.calls += 1
        assert self.calls <= 4
        assert "lookahead" not in evidence
        assert options == ("hold", "replan")
        if self.fail:
            raise RuntimeError("private")
        return "hold"

    def snapshot(self) -> dict[str, Any]:
        return dict(
            provider="fixture", name="always-hold", probabilities={"hold": 1.0, "replan": 0.0}
        )


def test_cases_are_reproducible_and_have_two_actions() -> None:
    def grid(seed: int) -> list[Record]:
        return [{k: v for k, v in row.items() if k != "lookahead_ns"} for row in cases(seed)]

    assert grid(41) == grid(41) != grid(42)
    assert Counter(r["lookahead"] for r in grid(41)) == {"hold": 79, "replan": 55}
    for row in grid(41):
        costs = row["evidence"]["costs"]
        assert row["lookahead"] == ("hold" if costs["hold"] < costs["replan"] else "replan")


def test_constant_choice_and_probability_scores() -> None:
    @contextmanager
    def create() -> Generator[Fake]:
        yield Fake()

    report = compare(create)
    assert report["complete"] and len(report["rows"]) == 134
    assert report["metrics"]["matches"] == 79
    assert report["metrics"]["brier_vs_lookahead"] == pytest.approx(55 / 134)
    assert report["metrics"]["mean_excess_expected_ticks"] > 0
    json.dumps(report, allow_nan=False)


def test_failures_do_not_get_lookahead_credit() -> None:
    calls = 0

    @contextmanager
    def create() -> Generator[Fake]:
        nonlocal calls
        calls += 1
        yield Fake(fail=calls > 1)

    report = compare(create)
    assert not report["complete"] and calls == 2
    assert report["metrics"]["failures"] == 1 and report["metrics"]["matches"] == 0
    assert report["metrics"]["probability_count"] == 0
    assert "private" not in json.dumps(report)
    with pytest.raises(RuntimeError, match="warmup"):
        compare(create)


def test_invalid_custom_policy_cannot_change_reference() -> None:
    class Invalid(Fake):
        def __call__(self, evidence: Record, options: tuple[str, ...]) -> str:
            evidence.clear()
            self.calls += 1
            return "replan" if self.calls == 1 else "drive"

    @contextmanager
    def create() -> Generator[Fake]:
        yield Invalid()

    report = compare(create)
    assert not report["complete"]
    assert report["rows"][1]["choice"] is None
    assert "costs" in report["rows"][0]["evidence"]
    assert report["metrics"]["probability_count"] == 1
