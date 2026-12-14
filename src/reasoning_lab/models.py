"""Optional, offline-only Python model adapter for one supervised simulated episode."""

import asyncio
import json
import math
import os
import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Literal, Self

import httpx2
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, NativeOutput, ToolOutput
from pydantic_ai.models import Model
from pydantic_ai.models.decision import DecisionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits

from . import decisions
from .agent import PolicyBudgetExhausted

_OPTIONS = ("hold", "replan")
_INSTRUCTIONS = (
    "Choose one next task for a simulated warehouse cart. Hold means wait one observation. "
    "Replan means take a verified alternate waypoint. Prefer the lower expected total cost "
    "in ticks and break ties by choosing replan. Return just the structured action."
)


class Choice(BaseModel):
    """No free text, coordinates, or controller commands are accepted."""

    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["hold", "replan"]


def _payload(evidence: dict[str, Any]) -> str:
    # Explicitly select numbers. Never serialize mission context, truth or a user prompt.
    costs = {k: evidence["costs"][k] for k in _OPTIONS}
    distance = evidence["distance_m"]
    waited = evidence["waited_ticks"]
    if (
        type(waited) is not int
        or not 0 <= waited <= 60
        or any(
            type(v) not in (int, float) or not 0 <= v <= 1e6 for v in (*costs.values(), distance)
        )
    ):
        raise ValueError("Invalid detour evidence")
    return json.dumps(
        dict(costs=costs, waited_ticks=waited, remaining_distance_m=distance), allow_nan=False
    )


async def _plan_model(name: str | None) -> tuple[Model, str, Any]:
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTProvider

    from .chatgpt import sign_in

    credentials = await sign_in()
    if not credentials.plan_usage_granted:
        raise RuntimeError("ChatGPT plan usage was not granted")
    try:
        async with httpx2.AsyncClient(trust_env=False, timeout=10) as http:
            response = await http.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": "Bearer " + credentials.access_token},
            )
            response.raise_for_status()
            slugs = [m["slug"] for m in response.json()["models"] if m.get("visibility") == "list"]
    except Exception:
        raise RuntimeError("Cannot load the ChatGPT plan model catalog") from None
    if not slugs or (name is not None and name not in slugs):
        raise RuntimeError("No matching model available on this ChatGPT plan")
    selected = name or next((s for s in slugs if s.endswith("-sol")), slugs[0])
    provider = OpenAIChatGPTProvider(credentials)
    provider.client.max_retries = 0
    return OpenAIResponsesModel(selected, provider=provider), selected, provider.client


class ModelPolicy:
    """Adapt any Pydantic AI Model. Keep a single event loop and budget per episode."""

    def __init__(
        self,
        model: Model,
        *,
        provider: str = "injected",
        name: str = "custom",
        max_calls: int = 4,
        timeout_s: float = 20.0,
    ) -> None:
        if not isinstance(model, Model):
            raise TypeError("Pass an initialized Pydantic AI Model")
        if provider not in (
            "openai",
            "anthropic",
            "chatgpt",
            "injected",
            "test",
            *decisions.DEFAULTS,
        ):
            raise ValueError("Unsupported provider label")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,95}", name):
            raise ValueError("Expected a short model identifier")
        if type(max_calls) is not int or not 1 <= max_calls <= 4:
            raise ValueError("Use one to four decisions per episode")
        if (
            type(timeout_s) not in (int, float)
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 60
        ):
            raise ValueError("Use a timeout of at most 60 seconds")
        self.provider = provider
        self.name = name
        self._limit = max_calls
        self._timeout = timeout_s
        self._calls = self._input = self._output = 0
        self._status = "ready"
        self._runner = asyncio.Runner()
        self._client: Any = None
        self._closed = False
        self._http: httpx2.AsyncClient | None = None
        self._sync_close: Callable[[], None] | None = None
        self._details: dict[str, Any] = {}
        self._decisions = isinstance(model, DecisionModel)
        settings = (
            ModelSettings(max_retries=0) if self._decisions else ModelSettings(max_tokens=512)
        )
        # ChatGPT plan requests must stream and cannot set max_output_tokens.
        # Use native structured output there, without any function or hosted tools.
        self._agent = Agent[object, Choice](
            model,
            output_type=NativeOutput(Choice)
            if provider == "chatgpt"
            else ToolOutput(Choice, name="choose_route"),
            model_settings=None
            if provider == "chatgpt" or model.system == "system-one"
            else settings,
            instructions=_INSTRUCTIONS,
            retries=0,
        )

    @classmethod
    def decision(
        cls,
        provider: str,
        name: str | None = None,
        *,
        base_url: str | None = None,
        max_calls: int = 4,
    ) -> Self:
        """Select a local System One endpoint or an explicitly billed decision API."""
        if provider not in decisions.DEFAULTS:
            raise ValueError("Unknown decision provider")
        selected = decisions.DEFAULTS[provider] if name is None else name
        http = httpx2.AsyncClient(trust_env=False, follow_redirects=False, timeout=20)
        try:
            model = decisions.build(provider, selected, base_url, http)
            policy = cls(model, provider=provider, name=selected, max_calls=max_calls)
        except BaseException:
            asyncio.run(http.aclose())
            raise
        if provider == "google-decisions":
            from pydantic_ai.models.google_decisions import GoogleDecisionsModel

            assert isinstance(model, GoogleDecisionsModel)
            policy._sync_close = model.client.close
        policy._http = http
        return policy

    @classmethod
    def api(
        cls, provider: Literal["openai", "anthropic"], name: str, *, max_calls: int = 4
    ) -> Self:
        """Explicit opt-in to API billing. Never selected by the test or subscription paths."""
        if provider not in ("openai", "anthropic"):
            raise ValueError("Choose openai or anthropic")
        key_name = provider.upper() + "_API_KEY"
        key = os.environ.get(key_name)
        if not key:
            raise RuntimeError(f"Missing {key_name} for the selected API provider")
        client: Any
        model: Model
        if provider == "openai":
            from openai import AsyncOpenAI
            from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
            from pydantic_ai.providers.openai import OpenAIProvider

            client = AsyncOpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0)
            model = OpenAIResponsesModel(
                name,
                provider=OpenAIProvider(openai_client=client),
                settings=OpenAIResponsesModelSettings(openai_store=False),
            )
        else:
            from anthropic import AsyncAnthropic
            from pydantic_ai.models.anthropic import AnthropicModel
            from pydantic_ai.providers.anthropic import AnthropicProvider

            client = AsyncAnthropic(
                api_key=key, base_url="https://api.anthropic.com", max_retries=0
            )
            model = AnthropicModel(name, provider=AnthropicProvider(anthropic_client=client))
        policy = cls(model, provider=provider, name=name, max_calls=max_calls)
        policy._client = client
        return policy

    @classmethod
    def chatgpt(cls, name: str | None = None, *, max_calls: int = 4) -> Self:
        """Request a fresh ChatGPT plan grant in a local browser. No API-key fallback."""
        if type(max_calls) is not int or not 1 <= max_calls <= 4:
            raise ValueError("Use one to four decisions per episode")
        model, selected, client = asyncio.run(_plan_model(name))
        policy = cls(model, provider="chatgpt", name=selected, max_calls=max_calls)
        policy._client = client
        return policy

    def snapshot(self) -> dict[str, Any]:
        """Return a new recording-safe dictionary without messages, credentials or API errors."""
        return dict(
            provider=self.provider,
            name=self.name,
            calls=self._calls,
            limit=self._limit,
            status=self._status,
            input_tokens=self._input,
            output_tokens=self._output,
            **deepcopy(self._details),
        )

    def __call__(self, evidence: dict[str, Any], options: tuple[str, ...]) -> str:
        self._details = {}
        if self._closed or self._status == "failed":
            raise RuntimeError("Model is disabled for this episode")
        if options != _OPTIONS or evidence.get("route") != "detour":
            raise ValueError("Expected an open detour choice")
        if self._calls >= self._limit:
            self._status = "exhausted"
            raise PolicyBudgetExhausted("Model call budget exhausted")
        payload = _payload(evidence)
        self._calls += 1
        usage = RunUsage()
        self._status = "failed"
        try:
            result = self._runner.run(
                self._agent.run(
                    payload,
                    usage_limits=UsageLimits(request_limit=1),
                    usage=usage,
                    timeout=self._timeout,
                    infer_name=False,
                )
            )
            if self._decisions:
                self._details = decisions.metadata(result.response.provider_details, self._calls)
        except Exception:
            raise RuntimeError("Model failed to return one valid action") from None
        finally:
            self._input += usage.input_tokens
            self._output += usage.output_tokens
        self._status = "selected"
        return result.output.action

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Dispose of the event loop and any model client created by this policy."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._http is not None:
                self._runner.run(self._http.aclose())
            if self._client is not None:
                self._runner.run(self._client.close())
        finally:
            self._runner.close()
            if self._sync_close:
                self._sync_close()
