"""Exercise Pydantic AI through both vendor SDKs, with no outbound transport."""

import asyncio
import json
import os
from typing import Any

import httpx2 as http
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTCredentials, OpenAIChatGPTProvider

from reasoning_lab.models import ModelPolicy

_EVIDENCE = {
    "route": "detour",
    "costs": {"hold": 2.5, "replan": 5.0, "other": 34567},
    "waited_ticks": 2,
    "distance_m": 1.75,
    "position": [76543, 87654],
    "private": "never-transmit-this",
}
_OPTIONS = ("hold", "replan")


def _reply(provider: str, name: str, action: str) -> dict[str, Any]:
    usage = {"input_tokens": 31, "output_tokens": 7}
    if provider == "openai":
        return dict(
            id="resp_fixture",
            object="response",
            created_at=1700000000,
            model=name,
            status="completed",
            parallel_tool_calls=False,
            tool_choice="required",
            tools=[],
            output=[
                dict(
                    type="function_call",
                    id="fc_fixture",
                    call_id="call_fixture",
                    name="choose_route",
                    arguments=json.dumps({"action": action}),
                    status="completed",
                )
            ],
            usage=dict(
                **usage,
                total_tokens=38,
                input_tokens_details={"cached_tokens": 0},
                output_tokens_details={"reasoning_tokens": 0},
            ),
        )
    return dict(
        id="msg_fixture",
        type="message",
        role="assistant",
        model=name,
        stop_reason="tool_use",
        stop_sequence=None,
        content=[
            dict(type="tool_use", id="toolu_fixture", name="choose_route", input={"action": action})
        ],
        usage=usage,
    )


def _model(provider: str, name: str, client: http.AsyncClient) -> Model:
    if provider == "openai":
        sdk = AsyncOpenAI(
            api_key="offline-fixture",
            base_url="https://fixture.invalid/v1/",
            max_retries=0,
            http_client=client,
        )
        return OpenAIResponsesModel(
            name,
            provider=OpenAIProvider(openai_client=sdk),
            settings=OpenAIResponsesModelSettings(openai_store=False),
        )
    other = AsyncAnthropic(
        api_key="offline-fixture",
        base_url="https://fixture.invalid/",
        max_retries=0,
        http_client=client,
    )
    return AnthropicModel(name, provider=AnthropicProvider(anthropic_client=other))


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in tuple(os.environ):
        if key.startswith(("OPENAI_", "ANTHROPIC_")):
            monkeypatch.delenv(key)


@pytest.mark.parametrize(
    ("provider", "name"), [("openai", "gpt-4.1-mini"), ("anthropic", "claude-sonnet-5-5")]
)
@pytest.mark.parametrize("action", ["hold", "replan", "drive"])
def test_wire(provider: str, name: str, action: str) -> None:
    requests: list[http.Request] = []

    def respond(request: http.Request) -> http.Response:
        requests.append(request)
        return http.Response(200, json=_reply(provider, name, action))

    client = http.AsyncClient(transport=http.MockTransport(respond), trust_env=False)
    try:
        with ModelPolicy(_model(provider, name, client), provider=provider, name=name) as policy:
            if action == "drive":
                with pytest.raises(RuntimeError):
                    policy(_EVIDENCE, _OPTIONS)
                assert policy.snapshot()["status"] == "failed"
                with pytest.raises(RuntimeError, match="disabled"):
                    policy(_EVIDENCE, _OPTIONS)
            else:
                assert policy(_EVIDENCE, _OPTIONS) == action
                assert policy.snapshot() == dict(
                    provider=provider,
                    name=name,
                    calls=1,
                    limit=4,
                    status="selected",
                    input_tokens=31,
                    output_tokens=7,
                )
    finally:
        asyncio.run(client.aclose())
    (request,) = requests
    assert request.url.host == "fixture.invalid"
    assert request.method == "POST"
    body = json.loads(request.content)
    assert body["model"] == name
    (tool,) = body["tools"]
    assert tool["name"] == "choose_route"
    if provider == "openai":
        assert request.url.path == "/v1/responses"
        assert tool["type"] == "function"
        assert body["store"] is False
        assert body["max_output_tokens"] == 512
        schema = tool["parameters"]
        messages = body["input"]
    else:
        assert request.url.path == "/v1/messages"
        assert body["max_tokens"] == 512
        schema = tool["input_schema"]
        messages = body["messages"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["action"]
    assert list(schema["properties"]) == ["action"]
    assert set(schema["properties"]["action"]["enum"]) == set(_OPTIONS)
    _assert_redaction(body, messages)


def _assert_redaction(body: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    assert all(
        marker not in json.dumps(body)
        for marker in ("never-transmit-this", "34567", "76543", "87654")
    )
    (message,) = [m for m in messages if m.get("role") == "user"]
    content = message["content"]
    if isinstance(content, list):
        (chunk,) = content
        content = chunk["text"]
    assert json.loads(content) == {
        "costs": {"hold": 2.5, "replan": 5.0},
        "waited_ticks": 2,
        "remaining_distance_m": 1.75,
    }


def _stream(name: str) -> str:
    text = json.dumps({"action": "hold"})
    content = dict(type="output_text", text=text, annotations=[])
    item = dict(
        id="msg_fixture", type="message", role="assistant", status="completed", content=[content]
    )
    response = _reply("openai", name, "hold")
    response.update(output=[item], tool_choice="auto", store=False)
    events = [
        dict(
            type="response.created",
            response=dict(response, status="in_progress", output=[], usage=None),
        ),
        dict(
            type="response.output_item.added",
            output_index=0,
            item=dict(item, status="in_progress", content=[]),
        ),
        dict(
            type="response.content_part.added",
            output_index=0,
            content_index=0,
            item_id=item["id"],
            part=dict(content, text=""),
        ),
        dict(
            type="response.output_text.delta",
            output_index=0,
            content_index=0,
            item_id=item["id"],
            delta=text,
            logprobs=[],
        ),
        dict(type="response.output_item.done", output_index=0, item=item),
        dict(type="response.completed", response=response),
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(dict(event, sequence_number=i))}\n\n"
        for i, event in enumerate(events)
    )


def test_plan_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused-fake-key")
    name = "gpt-6.1-sol"
    requests: list[http.Request] = []

    def respond(request: http.Request) -> http.Response:
        requests.append(request)
        return http.Response(200, headers={"Content-Type": "text/event-stream"}, text=_stream(name))

    client = http.AsyncClient(transport=http.MockTransport(respond), trust_env=False)
    credentials = OpenAIChatGPTCredentials(
        client_id="fixture",
        access_token="offline-grant",
        refresh_token="offline-refresh",
        scope="chatgpt.tokens.use.direct",
    )
    try:
        source = OpenAIChatGPTProvider(
            credentials, http_client=client, base_url="https://fixture.invalid/v1"
        )
        source.client.max_retries = 0
        model = OpenAIResponsesModel(name, provider=source)
        with ModelPolicy(model, provider="chatgpt", name=name) as policy:
            assert policy(_EVIDENCE, _OPTIONS) == "hold"
            assert policy.snapshot() == dict(
                provider="chatgpt",
                name=name,
                calls=1,
                limit=4,
                status="selected",
                input_tokens=31,
                output_tokens=7,
            )
    finally:
        asyncio.run(client.aclose())
    (request,) = requests
    assert request.method == "POST" and str(request.url) == "https://fixture.invalid/v1/responses"
    assert request.headers["Authorization"] == "Bearer offline-grant"
    assert "unused-fake-key" not in request.headers.values()
    body = json.loads(request.content)
    assert body["stream"] is True and body["store"] is False
    assert not body.get("tools")
    assert not body.keys() & {
        "max_output_tokens",
        "max_tokens",
        "temperature",
        "top_p",
        "service_tier",
    }
    assert all(m.get("role") != "system" for m in body["input"])
    output = body["text"]["format"]
    assert output["type"] == "json_schema" and output["strict"] is True
    schema = output["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["action"]["enum"]) == set(_OPTIONS)
    _assert_redaction(body, body["input"])
