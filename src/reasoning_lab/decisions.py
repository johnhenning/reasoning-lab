"""Decision endpoint construction and validation for the optional model adapter."""

import math
import os
import re
from typing import Any

import httpx2
from pydantic_ai.models import Model
from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.system_one import SystemOneProvider

DEFAULTS = {
    "system-one": "clm-latest",
    "typesafe": "jev-latest",
    "openai-decisions": "gpt-6-luna",
    "google-decisions": "gemini-decision-1",
}
_KEYS = {
    "typesafe": "TYPESAFE_API_KEY",
    "openai-decisions": "OPENAI_API_KEY",
    "google-decisions": "GOOGLE_API_KEY",
}


class _Loopback(SystemOneProvider):
    @property
    def api_key(self) -> None:
        # SystemOneProvider otherwise falls back to SYSTEM_ONE_API_KEY even for api_key=None.
        return None


def build(provider: str, name: str, base_url: str | None, http: httpx2.AsyncClient) -> Model:
    if provider == "system-one":
        match = re.fullmatch(
            r"http://(?:127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})(?:/v1)?/?", base_url or ""
        )
        if not match or int(match[1]) > 65535:
            raise ValueError("Use an explicit loopback URL such as http://127.0.0.1:11434")
        return SystemOneModel(name, provider=_Loopback(base_url=base_url, http_client=http))

    if base_url is not None:
        raise ValueError("Only system-one accepts a base URL")
    key_name = _KEYS[provider]
    key = os.environ.get(key_name)
    if not key:
        raise RuntimeError(f"Missing {key_name} for the selected decision provider")
    if provider == "typesafe":
        from pydantic_ai.models.typesafe import TypeSafeModel
        from pydantic_ai.providers.typesafe import TypeSafeProvider

        source = TypeSafeProvider(api_key=key, base_url="https://api.typesafe.ai", http_client=http)
        return TypeSafeModel(name, provider=source)
    if provider == "openai-decisions":
        from openai import AsyncOpenAI

        sdk = AsyncOpenAI(
            api_key=key, base_url="https://api.openai.com/v1", http_client=http, max_retries=0
        )
        return OpenAIDecisionsModel(name, provider=OpenAIProvider(openai_client=sdk))
    from pydantic_ai.models.google_decisions import GoogleDecisionsModel
    from pydantic_ai.providers.google import GoogleProvider

    google = GoogleProvider(
        api_key=key, base_url="https://generativelanguage.googleapis.com", http_client=http
    )
    return GoogleDecisionsModel(name, provider=google)


def _unit(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError("Invalid decision probability")
    return float(value)


def metadata(details: dict[str, Any] | None, call_index: int) -> dict[str, Any]:
    """Retain only the distribution over the requested action, never raw provider data."""
    result: dict[str, Any] = {"call_index": call_index}
    if details is None:
        return result
    scores = details.get("probabilities", {}).get("action")
    if scores is not None:
        if not isinstance(scores, dict) or scores.keys() != {"hold", "replan"}:
            raise ValueError("Unexpected decision labels")
        probabilities = {key: _unit(value) for key, value in scores.items()}
        if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6):
            raise ValueError("Decision probabilities must sum to one")
        result["probabilities"] = probabilities
    confidence = details.get("confidence", {}).get("action")
    if confidence is not None:
        result["confidence"] = _unit(confidence)
    return result
