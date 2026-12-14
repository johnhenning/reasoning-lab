"""Interactive ChatGPT plan sign-in for one local experiment.

Requires the models extra. Only public registration data and an account fingerprint
survive the process. Never send the credentials to Studio, a log or a recording.
"""

import asyncio
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
import uuid
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs

import jwt
from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTCredentials, OpenAIChatGPTOAuthFlow

_ISSUER = "https://auth.openai.com"
_TIMEOUT = 180
_CLIENT = re.compile(r"[A-Za-z0-9._~-]{1,256}")


def _save(path: Path, record: dict[str, str]) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(record, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _registration(path: Path) -> dict[str, str]:
    try:
        info = path.lstat()
    except FileNotFoundError:
        record = {"host_id": uuid.uuid4().urn}
        _save(path, record)
        return record
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError
    record = json.loads(path.read_bytes())
    if set(record) not in ({"host_id"}, {"host_id", "client_id", "subject_hash"}):
        raise ValueError
    if uuid.UUID(record["host_id"]).urn != record["host_id"]:
        raise ValueError
    if "client_id" in record and (
        not _CLIENT.fullmatch(record["client_id"])
        or record["client_id"] == "dynamic_agent_client"
        or not re.fullmatch("[0-9a-f]{64}", record["subject_hash"])
    ):
        raise ValueError
    return record


def _verify(credentials: OpenAIChatGPTCredentials, nonce: str) -> str:
    """Verify the signature too. The SDK checks claims but relies on token endpoint TLS."""
    token = credentials.id_token
    if not token:
        raise ValueError
    jwks = jwt.PyJWKClient(_ISSUER + "/.well-known/jwks.json", timeout=5)
    key = jwks.get_signing_key_from_jwt(token)
    claims = jwt.decode(
        token,
        key.key,
        algorithms=["RS256"],
        issuer=_ISSUER,
        audience=credentials.client_id,
        options={"require": ["iss", "aud", "exp", "nonce", "sub"]},
    )
    if not secrets.compare_digest(claims["nonce"], nonce) or not claims["sub"]:
        raise ValueError
    return hashlib.sha256(claims["sub"].encode()).hexdigest()


async def _authorize(record: dict[str, str]) -> tuple[OpenAIChatGPTCredentials, str]:
    """Bind an ephemeral port before opening the browser. Consume one matching redirect."""
    result: asyncio.Future[dict[str, str]] = asyncio.get_running_loop().create_future()

    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(3):
                raw = await reader.readuntil(b"\r\n\r\n")
                request, *headers = raw.decode("ascii").split("\r\n")
                method, target, version = request.split(" ")
                path, _, query = target.partition("?")
                hosts = [h[5:].strip() for h in headers if h.lower().startswith("host:")]
                params = parse_qs(query, keep_blank_values=True, max_num_fields=16)
                state = params.get("state", [""])[0]
                if (
                    method != "GET"
                    or version != "HTTP/1.1"
                    or hosts != [host]
                    or path != "/auth/callback"
                    or result.done()
                    or not state.isascii()
                    or not secrets.compare_digest(state, flow.state)
                    or any(len(values) != 1 for values in params.values())
                ):
                    return
                result.set_result({name: values[0] for name, values in params.items()})
                writer.write(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nCache-Control: no-store\r\n"
                    b"Content-Type: text/plain\r\nReferrer-Policy: no-referrer\r\n\r\n"
                    b"Return to RoboLab to check sign-in. You can close this tab."
                )
                await writer.drain()
        except (
            OSError,
            ValueError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
        ):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(receive, "127.0.0.1", 0, limit=16384, start_serving=False)
    async with server:
        host = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
        flow = OpenAIChatGPTOAuthFlow(
            app_name="RoboLab",
            host_id=record["host_id"],
            client_id=record.get("client_id"),
            redirect_uri=f"http://{host}/auth/callback",
        )
        try:
            await server.start_serving()
            # Reauthorization otherwise skips the grant screen even after a declined scope.
            url = flow.authorization_url(
                extra_params={"prompt": "consent"} if flow.client_id else None
            )
            if not await asyncio.to_thread(webbrowser.open, url):
                raise RuntimeError
            params = await result
        finally:
            server.close()
            server.close_clients()
    if "error" in params or not params.get("code"):
        raise ValueError
    issued = params.get("client_id", record.get("client_id", ""))
    if not _CLIENT.fullmatch(issued) or issued == "dynamic_agent_client":
        raise ValueError
    credentials = await flow.exchange_code(params["code"], client_id=issued)
    subject = await asyncio.to_thread(_verify, credentials, flow.nonce)
    if record.get("subject_hash", subject) != subject:
        raise ValueError
    return credentials, subject


async def _session(root: Path) -> OpenAIChatGPTCredentials:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError
        # Concurrent registrations must not overwrite one another's host or account.
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "chatgpt.json"
        record = _registration(path)
        credentials, subject = await _authorize(record)
        _save(
            path,
            dict(host_id=record["host_id"], client_id=credentials.client_id, subject_hash=subject),
        )
        if not credentials.plan_usage_granted or "resource.invoke" not in credentials.scope.split():
            raise PermissionError
        return credentials
    finally:
        os.close(directory)


async def sign_in() -> OpenAIChatGPTCredentials:
    """Continue with ChatGPT in the system browser, keeping credentials in memory only."""
    try:
        async with asyncio.timeout(_TIMEOUT):
            return await _session(Path.home() / ".config" / "robolab")
    except Exception:
        # OAuth and JWT errors can include response bodies and input values.
        pass
    raise RuntimeError("ChatGPT sign-in failed. Check browser consent and plan permissions.")
