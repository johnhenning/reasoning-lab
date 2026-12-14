"""End-to-end SDK serialization on an offline transport only."""

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import httpx2
import pytest

from reasoning_lab.agent import PolicyBudgetExhausted
from reasoning_lab.decisions import metadata
from reasoning_lab.models import ModelPolicy

_OPTIONS = ("hold", "replan")
_OBS = dict(
    route="detour",
    costs={"hold": 2, "replan": 3},
    waited_ticks=1,
    distance_m=2.5,
    private="not-for-wire",
)
_LOCAL = "http://127.0.0.1:11434"
_ENDPOINTS = {
    "system-one": _LOCAL + "/v1/systemone",
    "typesafe": "https://api.typesafe.ai/v1/systemone",
    "openai-decisions": "https://api.openai.com/v1/decisions",
    "google-decisions": "https://generativelanguage.googleapis.com/v1beta/decisions",
}


def _reply(provider: str, name: str, action: str) -> dict[str, Any]:
    scores = {"hold": 0.7, "replan": 0.3}
    if action == "replan":
        scores = {"hold": 0.3, "replan": 0.7}
    answer: dict[str, Any] = dict(
        type="choice", choice=action, confidence=0.68, probabilities=scores
    )
    usage = dict(input_tokens=19, output_tokens=4)
    if provider == "google-decisions":
        return dict(
            answers={"q0": answer}, usage=dict(total_input_tokens=19, total_output_tokens=4)
        )
    if provider == "openai-decisions":
        answer.update(
            name="action", probabilities=[dict(value=k, probability=p) for k, p in scores.items()]
        )
        return dict(
            model=name,
            answers=[answer],
            usage=dict(
                **usage,
                total_tokens=23,
                input_tokens_details=dict(cache_write_tokens=0, cached_tokens=0),
                output_tokens_details=dict(reasoning_tokens=0),
            ),
        )
    return dict(model=name, answers=dict(action=answer), usage=usage)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[httpx2.Request]]:
    for key in ("TYPESAFE_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "SYSTEM_ONE_API_KEY"):
        monkeypatch.setenv(key, "fixture-only")
    monkeypatch.setenv("SYSTEM_ONE_BASE_URL", "https://ignore.invalid")
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://ignore.invalid")
    monkeypatch.setenv("HTTP_PROXY", "http://unused.invalid")
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    calls: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        provider = next(k for k, url in _ENDPOINTS.items() if url == str(request.url))
        body = json.loads(request.content)
        if body["model"] == "error":
            return httpx2.Response(503, json={"error": {"message": "fixture", "code": 503}})
        if body["model"] == "redirect":
            return httpx2.Response(307, headers={"Location": "https://outside.invalid/"})
        return httpx2.Response(
            200, json=_reply(provider, body["model"], ["hold", "replan", "drive"][len(calls) - 1])
        )

    # Preserve the production client's URL, headers and retry settings.
    real_init = httpx2.AsyncClient.__init__

    def offline(
        self: httpx2.AsyncClient, *, trust_env: bool, follow_redirects: bool, timeout: float
    ) -> None:
        assert not trust_env and not follow_redirects
        real_init(
            self,
            trust_env=trust_env,
            follow_redirects=follow_redirects,
            timeout=timeout,
            transport=httpx2.MockTransport(respond),
        )

    with patch.object(httpx2.AsyncClient, "__init__", offline):
        yield calls


@pytest.mark.parametrize("provider", list(_ENDPOINTS))
def test_choices_and_stale_results(provider: str, wire: list[httpx2.Request]) -> None:
    with ModelPolicy.decision(
        provider, base_url=_LOCAL + "/v1/" if provider == "system-one" else None
    ) as policy:
        assert "probabilities" not in policy.snapshot()
        for index, action in enumerate(_OPTIONS, start=1):
            assert policy(_OBS, _OPTIONS) == action
            result = policy.snapshot()
            assert result["call_index"] == index == result["calls"] == len(wire)
            assert result["probabilities"][action] == 0.7
            assert result["confidence"] == 0.68
            assert result["input_tokens"] == 19 * index and result["output_tokens"] == 4 * index
            result["probabilities"].clear()
            assert policy.snapshot()["probabilities"][action] == 0.7
        with pytest.raises(RuntimeError):
            policy(_OBS, _OPTIONS)
        assert policy.snapshot()["status"] == "failed"
        assert not {"probabilities", "confidence", "call_index"} & policy.snapshot().keys()
    assert len(wire) == 3
    request = wire[0]
    assert request.method == "POST" and str(request.url) == _ENDPOINTS[provider]
    body = json.loads(request.content)
    assert "not-for-wire" not in json.dumps(body)
    assert len(body["questions"]) == 1
    if provider == "system-one":
        assert "authorization" not in request.headers
        assert "fixture-only" not in str(request.headers.raw)
        assert set(body["questions"]["action"]["criteria"]) == set(_OPTIONS)
        assert body["questions"]["action"]["type"] == "choice"


@pytest.mark.parametrize("provider", list(_ENDPOINTS))
def test_no_retries(provider: str, wire: list[httpx2.Request]) -> None:
    with ModelPolicy.decision(
        provider, "error", base_url=_LOCAL if provider == "system-one" else None
    ) as policy:
        with pytest.raises(RuntimeError):
            policy(_OBS, _OPTIONS)
        assert len(wire) == 1


def test_no_redirect(wire: list[httpx2.Request]) -> None:
    with ModelPolicy.decision("system-one", "redirect", base_url=_LOCAL) as policy:
        with pytest.raises(RuntimeError):
            policy(_OBS, _OPTIONS)
    assert len(wire) == 1


def test_budget(wire: list[httpx2.Request]) -> None:
    with ModelPolicy.decision("system-one", base_url=_LOCAL, max_calls=1) as policy:
        policy(_OBS, _OPTIONS)
        with pytest.raises(PolicyBudgetExhausted):
            policy(_OBS, _OPTIONS)
        assert "probabilities" not in policy.snapshot()
        assert len(wire) == 1


@pytest.mark.parametrize(
    "url",
    [
        None,
        "http://server:1234",
        "http://127.0.0.1:1234@outside.invalid",
        "http://127.0.0.1:0",
        "http://[::1]:65536",
        "http://127.0.0.1:11434?foo=bar",
    ],
)
def test_local_address(url: str | None) -> None:
    with pytest.raises(ValueError):
        ModelPolicy.decision("system-one", base_url=url)


def test_invalid_metadata() -> None:
    for values in (
        {"hold": 0.5},
        {"hold": 0.8, "replan": 0.3},
        {"hold": True, "replan": 0},
        {"hold": float("nan"), "replan": 0},
    ):
        with pytest.raises(ValueError):
            metadata({"probabilities": {"action": values}}, 1)
    assert metadata({"confidence": {"action": 0.4}}, 2) == {"confidence": 0.4, "call_index": 2}


@pytest.mark.parametrize(
    ("provider", "key"),
    [
        ("openai-decisions", "OPENAI_API_KEY"),
        ("typesafe", "TYPESAFE_API_KEY"),
        ("google-decisions", "GOOGLE_API_KEY"),
    ],
)
def test_remote_configuration(provider: str, key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match=key):
        ModelPolicy.decision(provider)
    with pytest.raises(ValueError, match="base URL"):
        ModelPolicy.decision(provider, base_url=_LOCAL)
