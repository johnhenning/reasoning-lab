import json
import subprocess
from unittest.mock import patch

import pytest

from reasoning_lab.apple import ApplePolicy

EVIDENCE = dict(
    route="detour",
    costs={"hold": 2.0, "replan": 5.0},
    waited_ticks=1,
    distance_m=3.2,
    private="hidden",
)
OPTIONS = ("hold", "replan")


def test_call_allowlist_and_budget() -> None:
    with patch("reasoning_lab.apple._run", side_effect=["available", *["hold"] * 4]) as model:
        policy = ApplePolicy()
        with pytest.raises(ValueError):
            policy(EVIDENCE, ("hold", "follow"))
        for _ in range(4):
            assert policy(EVIDENCE, OPTIONS) == "hold"
        assert json.loads(model.call_args.args[0]) == {
            "costs": EVIDENCE["costs"],
            "waited_ticks": 1,
            "remaining_distance_m": 3.2,
        }
        with pytest.raises(RuntimeError, match="budget"):
            policy(EVIDENCE, OPTIONS)
        assert model.call_count == 5


def test_invalid_output_disables_model() -> None:
    with patch("reasoning_lab.apple._run", side_effect=["available", "drive"]) as model:
        policy = ApplePolicy()
        for _ in range(2):
            with pytest.raises(ValueError):
                policy(EVIDENCE, OPTIONS)
        assert model.call_count == 2 and policy.failed


def test_timeout() -> None:
    with (
        patch("reasoning_lab.apple.sys.platform", "darwin"),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired("swift", 20)),
        pytest.raises(RuntimeError, match="unavailable"),
    ):
        ApplePolicy()
