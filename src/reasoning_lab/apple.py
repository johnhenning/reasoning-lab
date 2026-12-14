"""Optional, offline high-level decisions from the Mac's on-device language model."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .agent import PolicyBudgetExhausted

_SCRIPT = Path(__file__).with_name("Decision.swift")
_ACTIONS = ("hold", "replan")


def _run(payload: str | None) -> str:
    if sys.platform != "darwin":
        raise RuntimeError("Apple decisions require a Mac with the on-device model enabled")
    try:
        reply = subprocess.run(
            ["/usr/bin/swift", str(_SCRIPT), *([] if payload else ["--check"])],
            input=(payload or "") + "\n",
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return reply.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "On-device decision unavailable. Check Swift and Apple Intelligence"
        ) from exc


class ApplePolicy:
    """One bounded decision budget per offline episode, no network or actuator API."""

    def __init__(self) -> None:
        if _run(None) != "available":
            raise RuntimeError("On-device language model unavailable")
        self.calls = 0
        self.failed = False

    def __call__(self, evidence: dict[str, Any], options: tuple[str, ...]) -> str:
        if self.failed or options != _ACTIONS or evidence.get("route") != "detour":
            raise ValueError("Expected an open detour choice")
        if self.calls >= 4:
            raise PolicyBudgetExhausted("Model call budget exhausted")
        # The model never sees free-form instructions, run IDs or simulator truth.
        payload = json.dumps(
            {
                "costs": {key: float(evidence["costs"][key]) for key in _ACTIONS},
                "waited_ticks": int(evidence["waited_ticks"]),
                "remaining_distance_m": float(evidence["distance_m"]),
            },
            allow_nan=False,
        )
        self.calls += 1
        self.failed = True
        answer = _run(payload)
        if answer not in _ACTIONS:
            raise ValueError("Unexpected model response")
        self.failed = False
        return answer
