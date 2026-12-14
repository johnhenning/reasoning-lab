"""Interpret English requests for simulated tasks. A plan is a preview, never a command."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

type Step = dict[str, Any]

_SCRIPT = Path(__file__).with_name("Instructions.swift")
_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_WORDS = {
    word: str(i)
    for i, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
_WORDS.update(fifteen="15", twenty="20", half="0.5")
_COLORS = "red|blue|green"
_BLOCK = rf"(?:the |a )?({_COLORS})(?: (?:block|cube|box|object))?"
_BIN = r"(?:in|into|on|to|at) (?:the )?(left|right)(?: (?:bin|box|tray|side))?"
_MOVE = r"(?:go|drive|move|advance|travel|roll|proceed|continue|head|navigate)"
_KEEP = r"(?:stay|keep|remain) in (?:this|the|my|your|the current|the same) lane"


def _apple(domain: str, text: str = "") -> str:
    if sys.platform != "darwin":
        raise RuntimeError("Apple instructions require macOS and Apple Intelligence")
    try:
        result = subprocess.run(
            ["/usr/bin/swift", str(_SCRIPT), domain],
            input=text + "\n",
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("On-device instruction model unavailable") from exc
    return result.stdout.strip()


def apple_available() -> bool:
    """Check the on-device model and Swift support without starting inference."""
    try:
        return _apple("--check") == "available"
    except RuntimeError:
        return False


def _step(
    action: str,
    value: float = 0.0,
    speed: float = 0.0,
    lane: str = "auto",
    color: str = "",
    destination: str = "",
) -> Step:
    return dict(
        action=action, value=value, speed=speed, lane=lane, color=color, destination=destination
    )


def _grasp(part: str) -> list[Step]:
    if re.fullmatch(
        r"(?:(?:return|go|move|come)(?: back)? (?:to )?)?home|reset (?:the )?arm", part
    ):
        return [_step("home")]
    if m := re.fullmatch(rf"(?:pick(?: up)?|grab|grasp|lift|take) {_BLOCK}(?: up)?", part):
        return [_step("pick", color=m[1])]
    if m := re.fullmatch(rf"(?:put|move|place|drop|transfer|carry|set|sort) {_BLOCK} {_BIN}", part):
        return [_step("pick", color=m[1]), _step("place", destination=m[2])]
    if m := re.fullmatch(
        rf"(?:put|place|move|drop|release|set)(?: it| the (?:block|cube))? {_BIN}", part
    ):
        return [_step("place", destination=m[1])]
    raise ValueError("Specify a colored block, a left or right bin, or home")


def _motion(part: str, domain: str) -> Step:
    if re.fullmatch(
        r"wait (?:for|until) (?:the )?(?:traffic )?(?:light|signal) (?:to turn |turns |is |to go )?green|wait for (?:the )?green(?: light)?",
        part,
    ):
        return _step("green")
    if re.fullmatch(
        r"wait (?:for|until) (?:the )?(?:pedestrians|people|walkers) (?:to )?(?:clear|pass|cross)(?: the (?:road|street|crossing|crosswalk))?|wait until (?:the )?(?:crosswalk|crossing|road) is clear",
        part,
    ):
        return _step("clear")
    lane = "auto"
    if m := re.match(rf"{_KEEP} (?:and )?", part):
        lane, part = "keep", part[m.end() :]
    speed = 0.0
    if m := re.search(
        rf" (?:at |at a speed of |with a speed of )?({_NUMBER}) (?:m/s|mps|met(?:er|re)s? per second)$",
        part,
    ):
        speed, part = float(m[1]), part[: m.start()]
        if speed == 0:
            raise ValueError("Specify a positive speed")
    elif part.endswith(" slowly") or part.startswith("slowly "):
        speed = 5.0 if domain == "car" else 0.5
        part = part.removesuffix(" slowly").removeprefix("slowly ")
    if m := re.fullmatch(
        rf"{_MOVE}(?: forward| ahead)?(?: for)? ({_NUMBER}) ?(?:m|met(?:er|re)s?)(?: forward| ahead)?",
        part,
    ):
        return _step("advance", float(m[1]), speed, lane)
    if m := re.fullmatch(
        rf"{_MOVE}(?: (?:to|toward|towards|until) (?:the )?(?:(north|south|center|centre) )?(?:goal|target|finish(?: line)?|destination|end))?|(?:complete|finish|follow) (?:the )?route",
        part,
    ):
        if m[1] and lane != "auto":
            raise ValueError("Conflicting lane instructions")
        return _step("go", speed=speed, lane="center" if m[1] == "centre" else m[1] or lane)
    raise ValueError("Specify a supported distance, wait, stop or route goal")


def _parse(text: str, domain: str, engine: str) -> list[Step]:
    text = re.sub(rf"({_KEEP})(?:,)? and ", r"\1 ", text)
    parts = re.split(r"(?:[,;]|(?<!\d)\.)\s*(?:(?:and )?then |and )?| (?:and then|then|and) ", text)
    steps = []
    intents = {}
    if not 1 <= len(parts) <= 5:
        raise ValueError("Specify between one and five instructions")
    for clause in parts:
        part = clause.strip().removeprefix("please ")
        if m := re.fullmatch(
            rf"(?:wait|pause|hold|stop)(?: for)? ({_NUMBER}) ?(?:s|secs?|seconds?)", part
        ):
            steps.append(_step("wait", float(m[1])))
        elif re.fullmatch(r"(?:stop|halt|brake)(?: now| and hold)?", part):
            steps.append(_step("stop"))
        elif domain == "grasp":
            steps.extend(_grasp(part))
        else:
            steps.append(_motion(part, domain))
        # Placing a named block expands to pick + place, still one user intent.
        intents[f"step{len(intents)}"] = steps[-1]["action"]
    if engine == "apple":
        # Both interpreters must agree on every complete clause. The model cannot
        # introduce a distance, duration, object or destination absent from the request.
        chosen = json.loads(_apple(domain, json.dumps(parts)))
        if chosen != intents:
            raise ValueError("The on-device model could not confirm the full instruction")
    return steps


def _label(step: Step, domain: str) -> str:
    action, value, speed, lane, color, dest = (
        step[key] for key in ("action", "value", "speed", "lane", "color", "destination")
    )
    if not all(isinstance(x, str) for x in (action, lane, color, dest)) or not all(
        type(x) in (int, float) and -1000 <= x <= 1000 and math.isfinite(x) for x in (value, speed)
    ):
        raise ValueError("Invalid instruction fields")
    car = domain == "car"
    motion = domain != "grasp" and action in ("advance", "go")
    if speed and not (motion and ((1 <= speed <= 25) if car else (0.1 <= speed <= 1.45))):
        raise ValueError("Speed is outside the range for this step")
    if lane != "auto" and not (
        motion
        and (
            (car and lane == "keep")
            or (not car and action == "go" and lane in ("north", "center", "south"))
        )
    ):
        raise ValueError("Unsupported lane or destination")
    if (
        (color and action != "pick")
        or (dest and action != "place")
        or (value and action not in ("wait", "advance"))
    ):
        raise ValueError("Unexpected step parameters")
    if action == "wait" and 0.1 <= value <= 12:
        return f"Wait {value:g} s"
    if action == "stop":
        return "Stop and hold"
    if domain == "grasp":
        if action == "home":
            return "Return home"
        if action == "pick" and color in ("red", "green", "blue"):
            return f"Pick up {color} block"
        if action == "place" and dest in ("left", "right"):
            return f"Place in {dest} bin"
    if car and action == "green":
        return "Wait for green"
    if car and action == "clear":
        return "Wait for pedestrians to clear"
    if motion:
        if action == "advance":
            if not ((1 <= value <= 250) if car else (0.2 <= value <= 10)):
                raise ValueError("Distance is outside the range for this vehicle")
            label = f"Advance {value:g} m"
        else:
            label = "Finish route" if lane in ("auto", "keep") else f"Go to {lane} goal"
        if speed:
            label += f" at up to {speed:g} m/s"
        if lane == "keep":
            label += ", keep lane"
        return label
    raise ValueError("Unsupported action or duration for this simulation")


def plan(text: str, domain: str, engine: str = "local") -> list[dict[str, Any]]:
    """Interpret one to five simulated steps. Reject partial or ambiguous requests."""
    if domain not in ("car", "cart", "grasp") or engine not in ("local", "apple"):
        raise ValueError("Unknown simulation domain or instruction engine")
    if not isinstance(text, str) or not text.strip() or len(text) > 500:
        raise ValueError("Provide an instruction of up to 500 characters")
    text = " ".join(text.lower().split()).rstrip(".!")
    if re.search(r"\b(?:no|not|never|without|avoid|except|dont|cannot)\b|n['’]t\b", text):
        raise ValueError("Use affirmative instructions")
    text = re.sub(r"\b[a-z]+\b", lambda m: _WORDS.get(m[0], m[0]), text)
    steps = _parse(text, domain, engine)
    if not 1 <= len(steps) <= 5 or any(s["action"] in ("go", "stop") for s in steps[:-1]):
        raise ValueError("Use 1–5 steps with finish or stop only at the end")
    for step in steps:
        step["label"] = _label(step, domain)
    return steps
