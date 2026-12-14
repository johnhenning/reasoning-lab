"""Local model policy, limits and subscription-only authentication paths."""

from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from pydantic_ai.models.test import TestModel as FixtureModel
from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTCredentials

from reasoning_lab.agent import PolicyBudgetExhausted
from reasoning_lab.models import ModelPolicy

OPTIONS = ("hold", "replan")
OBS = dict(route="detour", costs={"hold": 2, "replan": 3}, waited_ticks=2, distance_m=4)


def test_snapshot_and_exhaustion() -> None:
    with ModelPolicy(FixtureModel(custom_output_args={"action": "hold"}), max_calls=1) as policy:
        initial = policy.snapshot()
        assert policy(OBS, OPTIONS) == "hold"
        assert initial["status"] == "ready" and initial["calls"] == 0
        with pytest.raises(PolicyBudgetExhausted):
            policy(OBS, OPTIONS)
        assert policy.snapshot()["calls"] == 1
        assert policy.snapshot()["status"] == "exhausted"
    with pytest.raises(RuntimeError):
        policy(OBS, OPTIONS)


def test_invalid_output_disables_further_requests() -> None:
    model = FixtureModel(custom_output_args={"action": "hold", "command": "forbidden"})
    with ModelPolicy(model) as policy:
        for _ in range(2):
            with pytest.raises(RuntimeError):
                policy(OBS, OPTIONS)
        assert policy.snapshot()["status"] == "failed"
        assert policy.snapshot()["calls"] == 1


def test_preflight() -> None:
    model = FixtureModel()
    for bad in (0, 5, True):
        with pytest.raises(ValueError):
            ModelPolicy(model, max_calls=bad)
    with ModelPolicy(model) as policy:
        for change in (dict(route="yield"), dict(waited_ticks=-1), dict(distance_m=float("nan"))):
            with pytest.raises(ValueError):
                policy(OBS | change, OPTIONS)
        assert policy.snapshot()["calls"] == 0


def test_missing_api_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        ModelPolicy.api("openai", "fixture")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        ModelPolicy.api("anthropic", "fixture")


def test_plan_uses_visible_models_and_never_api_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused-fake-key")
    credentials = OpenAIChatGPTCredentials(
        client_id="fixture",
        access_token="fixture-grant",
        refresh_token="fixture-refresh",
        scope="chatgpt.tokens.use.direct resource.invoke",
    )
    response = httpx2.Response(
        200,
        request=httpx2.Request("GET", "https://fixture.invalid"),
        json={
            "models": [
                {"slug": "hidden", "visibility": "hide"},
                {"slug": "gpt-6.1-sol", "visibility": "list"},
            ]
        },
    )
    with (
        patch("reasoning_lab.chatgpt.sign_in", AsyncMock(return_value=credentials)),
        patch.object(httpx2.AsyncClient, "get", AsyncMock(return_value=response)) as get,
    ):
        with ModelPolicy.chatgpt() as policy:
            assert policy.snapshot()["provider"] == "chatgpt"
            assert policy.snapshot()["name"] == "gpt-6.1-sol"
        get.assert_awaited_once_with(
            "https://api.openai.com/v1/models", headers={"Authorization": "Bearer fixture-grant"}
        )
        with pytest.raises(RuntimeError, match="No matching"):
            ModelPolicy.chatgpt("hidden")
        credentials.scope = "openid"
        with pytest.raises(RuntimeError, match="not granted"):
            ModelPolicy.chatgpt()
        assert get.await_count == 2
