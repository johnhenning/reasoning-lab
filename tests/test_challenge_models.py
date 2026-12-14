import json
from importlib import import_module
from pathlib import Path
from typing import Any

import httpx2
import pytest

OPTIONS = ("hold", "replan")
OBS = dict(
    waited_ticks=0,
    wait_remaining=3,
    detour_ticks=5,
    deadline_remaining=7,
    missed_penalty=10,
    observed_remaining=-0.5,
    sensor_sigma=1.5,
    prior_remaining=[1, 2, 3, 5],
    costs={"hold": 999},
    realized_remaining=5,
    label="private",
    future="hidden",
)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    monkeypatch.setenv("SYSTEM_ONE_API_KEY", "ignored")
    monkeypatch.setenv("HTTP_PROXY", "http://unused.invalid")
    calls = []
    init = httpx2.AsyncClient.__init__

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == "http://127.0.0.1:11462/v1/systemone"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        calls.append(body)
        answer = dict(
            type="choice",
            choice="hold" if len(calls) < 3 else "drive",
            confidence=0.8,
            probabilities=dict(hold=0.7, replan=0.3),
        )
        return httpx2.Response(
            200,
            json=dict(
                model=body["model"],
                answers=dict(action=answer),
                usage=dict(input_tokens=10, output_tokens=1),
            ),
        )

    def offline(
        self: httpx2.AsyncClient, *, trust_env: bool, follow_redirects: bool, timeout: float
    ) -> None:
        assert not trust_env and not follow_redirects
        init(self, transport=httpx2.MockTransport(respond), trust_env=False, timeout=timeout)

    monkeypatch.setattr(httpx2.AsyncClient, "__init__", offline)
    return calls


def test_criterion_order_and_leakage(wire: list[dict[str, Any]]) -> None:
    module = import_module("challenge_models")
    rows = []
    for reverse in (False, True):
        with module.LocalPolicy("tev1:0.8b", reverse=reverse, limit=1) as policy:
            assert policy(OBS, OPTIONS) == "hold"
            with pytest.raises(RuntimeError):
                policy(OBS, OPTIONS)
            rows.append(policy.rows)
            sample = policy.rows[0]
            assert sample["latency_ns"] > 0 and sample["probabilities"]["hold"] == 0.7
            body = wire[-1]
            assert tuple(body["questions"]["action"]["criteria"]) == (
                OPTIONS[::-1] if reverse else OPTIONS
            )
            assert "observed_remaining" in json.dumps(body)
            for key in ("costs", "realized_remaining", "private", "hidden"):
                assert key not in json.dumps(body)
    assert wire[0] == wire[1]  # Same content, independently checked criterion order.
    assert module.sensitivity(*rows)["flips"] == 0
    rows[1][0].update(action="replan", probabilities=dict(hold=0.2, replan=0.8))
    paired = module.sensitivity(*rows)
    assert paired["flips"] == 1 and paired["mean_absolute_hold_shift"] == pytest.approx(0.5)
    with module.LocalPolicy("tev1:4b-q4_K_M", reverse=False, limit=2) as policy:
        for _ in range(2):
            with pytest.raises(RuntimeError):
                policy(OBS, OPTIONS)
        assert not policy.rows
    assert len(wire) == 3


def test_invalid_inputs_never_sent(wire: list[dict[str, Any]]) -> None:
    policy = import_module("challenge_models").LocalPolicy
    with pytest.raises(ValueError):
        policy("tev1:4b-q4_K_M", reverse=False, limit=1, base_url="https://outside.invalid")
    with policy("tev1:4b-q4_K_M", reverse=False, limit=1) as local:
        for key, value in [
            ("wait_remaining", 0),
            ("detour_ticks", True),
            ("observed_remaining", float("nan")),
            ("sensor_sigma", 0),
            ("prior_remaining", [1, "private"]),
        ]:
            with pytest.raises(ValueError):
                local({**OBS, key: value}, OPTIONS)
        with pytest.raises(ValueError):
            local(OBS, ("hold", "drive"))
    assert not wire
