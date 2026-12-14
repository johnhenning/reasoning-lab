"""Offline protocol checks using generated RSA keys and a real ephemeral loopback listener."""

import asyncio
import hashlib
import json
import socket
import time
from base64 import urlsafe_b64encode
from contextlib import closing
from http.client import HTTPConnection, RemoteDisconnected
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx2
import jwt
import jwt.algorithms
import pytest
from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key

from reasoning_lab import chatgpt

_ISSUED = "oaiapp_test"
_AUTH = "https://auth.openai.com"


class Login:
    def __init__(self, home: Path) -> None:
        self.file = home / ".config" / "robolab" / "chatgpt.json"
        self.authorizations: list[dict[str, str]] = []
        self.exchanges = 0
        self.problem = ""
        self.key = generate_private_key(public_exponent=65537, key_size=2048)

    def browser(self, url: str) -> bool:
        assert url.startswith(_AUTH + "/api/accounts/authorize?")
        params = dict(parse_qsl(urlsplit(url).query))
        self.authorizations.append(params)
        assert self.file.exists()
        location = urlsplit(params["redirect_uri"])
        assert location.hostname == "127.0.0.1" and location.path == "/auth/callback"
        if self.problem == "timeout":
            return True
        fields = {"state": params["state"], "code": "mock-code"}
        if params["client_id"] == "dynamic_agent_client" and self.problem != "missing":
            fields["client_id"] = _ISSUED
        if self.problem == "deny":
            fields["error"] = "access_denied"
        if self.problem == "changed":
            fields["client_id"] = "other"
        for query in (
            "state=unrelated&code=stray",
            "state=%FF&code=garbage",
            urlencode(fields) + "&code=duplicate",
            urlencode(fields),
        ):
            with closing(HTTPConnection("127.0.0.1", location.port, timeout=2)) as client:
                client.request("GET", location.path + "?" + query)
                try:
                    response = client.getresponse()
                except RemoteDisconnected:
                    continue
                assert query == urlencode(fields) and response.status == 200
                assert b"mock-code" not in response.read()
                return True
        return False

    async def exchange(
        self, url: str, *, data: dict[str, str], headers: dict[str, str]
    ) -> httpx2.Response:
        self.exchanges += 1
        params = self.authorizations[-1]
        assert url == _AUTH + "/api/accounts/oauth/token"
        assert data["code"] == "mock-code" and data["client_id"] == _ISSUED
        assert data["resource"] == params["resource"] == "https://api.openai.com/v1"
        assert data["redirect_uri"] == params["redirect_uri"]
        digest = hashlib.sha256(data["code_verifier"].encode()).digest()
        assert urlsafe_b64encode(digest).decode().rstrip("=") == params["code_challenge"]
        assert params["code_challenge_method"] == "S256"
        assert "id_token_hint" not in params
        if self.problem == "remote":
            return httpx2.Response(400, json={"error_description": "private-response"})
        claims: dict[str, Any] = dict(
            iss=_AUTH,
            sub="mock-user",
            aud=_ISSUED,
            exp=int(time.time()) + 300,
            nonce=params["nonce"],
        )
        if self.problem in claims:
            claims[self.problem] = 1 if self.problem == "exp" else "wrong"
        key = (
            generate_private_key(public_exponent=65537, key_size=2048)
            if self.problem == "signature"
            else self.key
        )
        token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "fixture"})
        return httpx2.Response(
            200,
            json=dict(
                id_token=token,
                access_token="mock-access",
                refresh_token="mock-refresh",
                scope="openid resource.invoke" if self.problem == "scope" else params["scope"],
            ),
        )

    def run(self) -> None:
        result = asyncio.run(chatgpt.sign_in())
        assert result.plan_usage_granted and result.access_token == "mock-access"
        assert "mock-access" not in repr(result)


@pytest.fixture
def login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Login:
    fixture = Login(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(chatgpt.webbrowser, "open", fixture.browser)
    monkeypatch.setattr(httpx2.AsyncClient, "post", fixture.exchange)
    key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(fixture.key.public_key()))
    monkeypatch.setattr(
        jwt.PyJWKClient,
        "fetch_data",
        lambda _: {"keys": [{**key, "kid": "fixture", "alg": "RS256", "use": "sig"}]},
    )
    return fixture


def test_roundtrip(login: Login) -> None:
    login.run()
    login.run()
    first, second = login.authorizations
    assert first["client_id"] == "dynamic_agent_client"
    assert first["agent_name_hint"] == "RoboLab" and "agent_name_hint" not in second
    assert second["client_id"] == _ISSUED
    assert second["prompt"] == "consent"
    for key in ("nonce", "state", "code_challenge"):
        assert first[key] != second[key]
    saved = json.loads(login.file.read_bytes())
    assert first["ext_agent_host_id"] == second["ext_agent_host_id"] == saved["host_id"]
    assert saved["host_id"].startswith("urn:uuid:")
    assert saved["client_id"] == _ISSUED
    assert set(saved) == {"host_id", "client_id", "subject_hash"}
    assert "mock-" not in login.file.read_text()
    assert login.file.stat().st_mode & 0o777 == 0o600
    assert login.file.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(
    "problem", ["deny", "missing", "signature", "nonce", "aud", "iss", "exp", "scope", "remote"]
)
def test_rejection(login: Login, problem: str, capsys: pytest.CaptureFixture[str]) -> None:
    login.problem = problem
    with pytest.raises(RuntimeError) as exc:
        login.run()
    assert login.exchanges == int(problem not in ("deny", "missing"))
    assert exc.value.__context__ is None and "private-response" not in str(exc.value)
    assert not any(capsys.readouterr())
    assert ("client_id" in json.loads(login.file.read_bytes())) == (problem == "scope")


@pytest.mark.parametrize("problem", ["sub", "changed"])
def test_account_binding(login: Login, problem: str) -> None:
    login.run()
    previous = login.file.read_bytes()
    login.problem = problem
    with pytest.raises(RuntimeError):
        login.run()
    assert login.file.read_bytes() == previous
    assert login.exchanges == (2 if problem == "sub" else 1)


def test_permissions(login: Login) -> None:
    login.run()
    login.file.chmod(0o644)
    with pytest.raises(RuntimeError):
        login.run()
    assert len(login.authorizations) == 1


def test_timeout_closes_listener(login: Login, monkeypatch: pytest.MonkeyPatch) -> None:
    login.problem = "timeout"
    monkeypatch.setattr(chatgpt, "_TIMEOUT", 0.25)
    with pytest.raises(RuntimeError):
        login.run()
    target = urlsplit(login.authorizations[0]["redirect_uri"])
    assert target.port
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", target.port), timeout=1)
