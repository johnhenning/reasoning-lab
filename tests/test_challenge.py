from pathlib import Path
from runpy import run_path
from typing import Any

import pytest

challenge = run_path(str(Path(__file__).parents[1] / "examples" / "challenge.py"))
evaluate = challenge["evaluate"]


def test_paired_and_blinded() -> None:
    observations = []

    def policy(e: dict[str, Any], options: tuple[str, ...]) -> str:
        assert options == ("hold", "replan")
        assert set(e) == {
            "waited_ticks",
            "wait_remaining",
            "detour_ticks",
            "deadline_remaining",
            "missed_penalty",
            "prior_remaining",
            "observed_remaining",
            "sensor_sigma",
        }
        assert e["wait_remaining"] > 0
        observations.append(e["observed_remaining"])
        e["prior_remaining"].clear()
        e["wait_remaining"] = 0
        return "hold"

    result = evaluate(policy)
    assert len(observations) == 56
    assert result["summaries"]["hold"] == result["summaries"]["policy"]
    reference = evaluate()
    assert reference == evaluate()
    assert reference != evaluate(seed=503)
    for row, other in zip(result["rows"], reference["rows"], strict=True):
        assert row["evidence"] == other["evidence"]
        assert row["realized_remaining"] == other["realized_remaining"]
        for key in ("actions", "costs", "misses"):
            assert row[key]["policy"] == row[key]["hold"]
        if row["evidence"]["wait_remaining"] == 0:
            assert set(row["actions"].values()) == {"replan"}


def test_shift_and_regret() -> None:
    result = evaluate(challenge["posterior"])
    summaries = result["summaries"]
    assert summaries["posterior"] == summaries["policy"]
    assert 16 <= summaries["posterior"]["holds"] <= 40
    assert 0 < summaries["posterior"]["mean_regret"] < summaries["lookahead"]["mean_regret"]
    for i, row in enumerate(result["rows"]):
        assert row["shift"] == (i >= 32)
        assert row["evidence"]["sensor_sigma"] == (3 if i >= 32 else 1.5)
        assert row["best_cost"] == min(row["costs"].values())
        assert row["realized_remaining"] in row["evidence"]["prior_remaining"]


def test_clearance_and_deadline_boundaries() -> None:
    e = dict(detour_ticks=4, wait_remaining=3, deadline_remaining=3, missed_penalty=10)
    score = challenge["_score"]
    assert score(e, "hold", 3) == (3, False)
    assert score(e, "hold", 4) == (17, True)
    assert score(e, "replan", 1) == (14, True)


def test_penalty_changes_posterior_choice() -> None:
    e = dict(
        detour_ticks=4,
        wait_remaining=3,
        deadline_remaining=4,
        missed_penalty=2,
        prior_remaining=[1, 7],
        observed_remaining=3.5,
        sensor_sigma=1.5,
    )
    posterior = challenge["posterior"]
    assert posterior(e, ("hold", "replan")) == "hold"
    e["missed_penalty"] = 20
    assert posterior(e, ("hold", "replan")) == "replan"


def test_reject_invalid_choice_and_count() -> None:
    with pytest.raises(ValueError, match="hold or replan"):
        evaluate(lambda *_: "follow")
    for count in (0, True, 4097):
        with pytest.raises(ValueError):
            evaluate(count=count)
