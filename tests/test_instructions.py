import json
import subprocess
from unittest.mock import patch

import pytest

from reasoning_lab import instructions as api


@pytest.mark.parametrize(
    ("domain", "text", "actions"),
    [
        ("cart", "Wait 2 seconds, then go to the goal", "wait go"),
        ("car", "Drive 20 meters and stop", "advance stop"),
        ("cart", "Go to the north goal", "go"),
        ("cart", "Go to the goal slowly", "go"),
        ("car", "Stay in this lane and drive at 15 m/s", "go"),
        ("car", "Wait for the light to turn green, then drive to the finish", "green go"),
        ("car", "Wait for pedestrians to clear, then continue", "clear go"),
        ("cart", "Move forward 2 meters then stop", "advance stop"),
        ("car", "Stop", "stop"),
        ("car", "Drive at 10 m/s", "go"),
        ("grasp", "Put the red block in the left bin", "pick place"),
        ("grasp", "Pick up the blue cube and put it on the right", "pick place"),
        (
            "grasp",
            "Move the green block to the left then put the red block on the right",
            "pick place pick place",
        ),
        ("grasp", "Pick up the green block", "pick"),
        ("grasp", "Return home", "home"),
        ("grasp", "Grasp the red cube, place it in the right bin then go home.", "pick place home"),
        (
            "car",
            "Wait 0.1 s, drive 1 m then wait 12 seconds, advance 250 meters, stop",
            "wait advance wait advance stop",
        ),
    ],
)
def test_requests(domain: str, text: str, actions: str) -> None:
    result = api.plan(text, domain)
    assert [s["action"] for s in result] == actions.split()
    for step in result:
        assert set(step) == {"action", "value", "speed", "lane", "color", "destination", "label"}
        assert step["label"]


def test_parameters() -> None:
    wait, goal = api.plan("Please wait two seconds and go to the north goal slowly.", "cart")
    assert wait["value"] == 2 and goal["lane"] == "north" and goal["speed"] == 0.5
    (move,) = api.plan("Stay in this lane and drive at 15 m/s", "car")
    assert move["speed"] == 15 and move["lane"] == "keep" and move["value"] == 0
    (move,) = api.plan("Drive 0.2 m at 1.45 m/s", "cart")
    assert move["speed"] == 1.45 and move["value"] == 0.2
    (move,) = api.plan("Drive 20 m at 5 m/s", "car")
    assert move["action"] == "advance" and move["value"] == 20 and move["speed"] == 5
    pick, place = api.plan("Put the red block in the left bin", "grasp")
    assert pick["color"] == "red" and not pick["destination"]
    assert place["destination"] == "left" and not place["color"]


@pytest.mark.parametrize(
    ("domain", "text"),
    [
        ("cart", "wait 2 seconds then drive to the airport"),
        ("car", "do not drive"),
        ("cart", "don't move forward 2 m"),
        ("car", "never stop"),
        ("car", "go to north goal"),
        ("car", "go to the south goal"),
        ("cart", "wait for green"),
        ("car", "drive 251 m"),
        ("car", "drive 0.5 m"),
        ("cart", "drive 11 m"),
        ("cart", "drive 0.19 m"),
        ("cart", "go at 1.46 m/s"),
        ("car", "go at 26 m/s"),
        ("car", "drive at 0 m/s"),
        ("cart", "wait 13 seconds"),
        ("cart", "wait 0 seconds"),
        ("cart", "go then stop"),
        ("car", "stop then go"),
        ("car", "drive 2 m unless blocked"),
        ("grasp", "put the pink cube in the left bin"),
        ("grasp", "drop it on the floor"),
        ("grasp", "go to the goal"),
        ("grasp", "put red in left and put green in right then put blue in left"),
        ("other", "stop"),
        ("cart", ""),
        ("cart", "x" * 501),
    ],
)
def test_invalid(domain: str, text: str) -> None:
    with pytest.raises(ValueError):
        api.plan(text, domain)


def test_apple_agreement() -> None:
    text = "Wait 2 seconds, then go to the goal"
    with patch.object(api, "_apple", return_value='{"step0":"wait","step1":"go"}') as call:
        assert api.plan(text, "cart", "apple") == api.plan(text, "cart")
        assert json.loads(call.call_args.args[1]) == ["wait 2 seconds", "go to the goal"]
    with patch.object(api, "_apple", return_value='{"step0":"go"}'), pytest.raises(ValueError):
        api.plan(text, "cart", "apple")


def test_unavailable() -> None:
    with (
        patch.object(api.sys, "platform", "darwin"),
        patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("swift", 30)),
    ):
        assert not api.apple_available()
        with pytest.raises(RuntimeError, match="unavailable"):
            api.plan("Stop", "cart", "apple")
