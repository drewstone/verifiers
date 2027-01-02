"""Tangle sandbox runtime plugin.

Load it as a custom runtime:

    [env.agent.runtime]
    type = "custom"
    import_path = "verifiers.v1.runtimes.backends.tangle.TangleBackend"

The backend talks to the documented Sandbox HTTP API at
https://sandbox.tangle.tools with `TANGLE_API_KEY`. It does not depend on the
`tangle-sandbox` package: `httpx` is already a verifiers dependency, and this
repository does not add optional extras to the top-level `pyproject.toml`.

Documented gaps are marked TODO in this module and listed in `docs/runtimes.md`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shlex
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import PurePosixPath
from typing import Any, ClassVar, Literal
from urllib.parse import quote, unquote, urlsplit

import httpx

from verifiers.v1.configs.runtime import CustomRuntimeConfig, NetworkPolicyConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
from verifiers.v1.runtimes.base import (
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
    parse_gpu,
)
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.network import parse_network_rule

logger = get_logger(__name__)

DEFAULT_BASE_URL = "https://sandbox.tangle.tools"
DEFAULT_WORKDIR = "/home/agent"
WORKSPACE_ROOT = "/home/agent"
_CREATE_WAIT_SECONDS = 600
_POLL_SECONDS = 2.0
_MULTIPART_LIMIT = 5 * 1024 * 1024
_UPLOAD_PART = 1024 * 1024
_RETRY_STATUSES = {429, 502, 503, 504}
_STARTING = {"pending", "provisioning"}
_DEAD = {"failed", "expired", "deleted"}


class TangleConfig(CustomRuntimeConfig, NetworkPolicyConfig):
    """Typed plugin config for `TangleBackend`."""

    image: str = "python:3.11-slim"
    """Container image passed as create `environment`. Firecracker needs a digest pin."""
    workdir: str | None = None
    """Working directory. None uses `/home/agent`, the sandbox default without git."""
    runtime: Literal["docker", "firecracker"] | None = "docker"
    """Isolation: `docker` or `firecracker`. None leaves the platform default."""
    cpu: float = 1.0
    """CPU cores (`resources.cpuCores`)."""
    memory: float = 2.0
    """Memory in GB, sent as `resources.memoryMB`."""
    disk: float = 5.0
    """Disk in GB (`resources.diskGB`)."""
    gpu: str | None = None
    """Accelerator spec: `KIND`, `KIND:N`, or a bare count. A bare count is refused."""
    idle_timeout: float | None = 3600
    """Seconds of inactivity before the sandbox stops (`idleTimeoutSeconds`)."""
    max_lifetime_seconds: float | None = None
    """Wall-clock limit (`maxLifetimeSeconds`). None leaves the platform default."""
    max_spend_usd: float | None = None
    """Spend cap for this sandbox (`maxSpendUsd`)."""
    privilege: Literal["user", "rootless", "root"] | None = None
    """Who commands run as. None leaves the account default."""
    base_url: str = DEFAULT_BASE_URL
    """Sandbox API origin."""
    api_key_env: str = "TANGLE_API_KEY"
    """Environment variable that holds the account API key."""


def encoded_path(path: str) -> str:
    """Encode a sandbox path one segment at a time, matching the Python SDK."""
    if not path or "\x00" in path:
        raise SandboxError(f"invalid sandbox path {path!r}")
    segments: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        decoded = part
        for _ in range(32):
            if decoded in (".", "..") or ".." in decoded.split("/"):
                raise SandboxError(f"invalid sandbox path {path!r}")
            nxt = unquote(decoded)
            if nxt == decoded:
                break
            decoded = nxt
        else:
            raise SandboxError(f"invalid sandbox path {path!r}")
        segments.append(quote(part, safe="!~*'()"))
    if not segments:
        raise SandboxError(f"invalid sandbox path {path!r}")
    prefix = "/" if path.startswith("/") else ""
    return prefix + "/".join(segments)


def tangle_allow_domains(rules: list[str]) -> list[str]:
    """Map verifiers allow rules onto Tangle `allowDomains` host patterns."""
    domains: list[str] = []
    for rule in rules:
        if rule == "*":
            continue
        parsed, host, port = parse_network_rule(rule)
        if parsed.scheme or port is not None or (parsed.path and parsed.path != "/"):
            raise SandboxError(
                "TODO: Tangle egress allowDomains are host patterns; "
                f"cannot enforce network rule {rule!r}"
            )
        if not host:
            raise SandboxError(f"cannot map network rule {rule!r} to a Tangle domain")
        domains.append(host)
    return list(dict.fromkeys(domains))


def egress_policy(
    config: NetworkPolicyConfig,
    routes: list[str] | None,
) -> dict[str, Any]:
    """Build a documented Tangle egressPolicy from a verifiers network policy."""
    if routes is None or not config.network_restricted:
        return {"mode": "open"}
    if config.block and "*" not in config.block:
        # TODO: Tangle documents open/strict/blocked and allowDomains. It does not
        # document a denylist. Refuse a blocklist rather than invent a mapping.
        raise SandboxError(
            "TODO: the Tangle sandbox API has no documented egress denylist; "
            "use an allowlist or an unrestricted policy"
        )
    hosts = [host for host in (urlsplit(route).hostname for route in routes) if host]
    if config.allow == ["*"] or not config.allow:
        allowed = hosts
    else:
        allowed = [*hosts, *tangle_allow_domains(config.allow)]
    allowed = list(dict.fromkeys(allowed))
    if not allowed:
        return {"mode": "blocked", "allowControlPlane": True}
    if len(allowed) > 100:
        raise SandboxError("Tangle egressPolicy.allowDomains holds at most 100 entries")
    return {
        "mode": "strict",
        "allowDomains": allowed,
        "allowControlPlane": True,
    }


class _SSEDecoder:
    """Decode SSE frames the same way the published Python SDK does."""

    def __init__(self) -> None:
        self._event_type = ""
        self._data_lines: list[str] = []
        self._event_id: str | None = None

    def feed(self, line: str) -> tuple[str, dict[str, Any], str | None] | None:
        line = line.removesuffix("\r")
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            self._event_type = value
        elif field == "data":
            self._data_lines.append(value)
        elif field == "id":
            self._event_id = value
        return None

    def finish(self) -> tuple[str, dict[str, Any], str | None] | None:
        return self._dispatch()

    def _dispatch(self) -> tuple[str, dict[str, Any], str | None] | None:
        if not self._data_lines:
            self._event_type = ""
            self._event_id = None
            return None
        raw = "\n".join(self._data_lines)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw": raw}
        event = (
            self._event_type or "message",
            data if isinstance(data, dict) else {"value": data},
            self._event_id,
        )
        self._event_type = ""
        self._data_lines = []
        self._event_id = None
        return event


class TangleClient:
    """Minimal HTTP client for the documented Sandbox API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise SandboxError("TANGLE_API_KEY is empty")
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool | None = None,
        accept: set[int] | None = None,
    ) -> httpx.Response:
        retryable = method in {"GET", "HEAD", "PUT", "DELETE", "OPTIONS"}
        if retry is not None:
            retryable = retry
        delay = 1.0
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = await self._http.request(
                    method,
                    path,
                    json=json_body,
                    params=params,
                    headers=headers,
                    content=content,
                    data=data,
                    files=files,
                    timeout=timeout,
                )
            except httpx.HTTPError as error:
                last_error = error
                if attempt == 3:
                    raise SandboxError(f"tangle request failed: {error}") from error
                await asyncio.sleep(delay)
                delay = min(delay * 2, 4)
                continue
            if retryable and response.status_code in _RETRY_STATUSES and attempt < 3:
                await asyncio.sleep(_retry_after(response, delay))
                delay = min(delay * 2, 4)
                continue
            if accept is not None and response.status_code in accept:
                return response
            if response.is_success:
                return response
            raise SandboxError(_error_message(method, path, response))
        raise SandboxError(f"tangle request failed: {last_error}")

    async def stream_sse(
        self, path: str
    ) -> AsyncIterator[tuple[str, dict[str, Any], str | None]]:
        decoder = _SSEDecoder()
        async with self._http.stream(
            "GET",
            path,
            headers={"Accept": "text/event-stream"},
            timeout=httpx.Timeout(30.0, read=300.0),
        ) as response:
            if not response.is_success:
                body = (await response.aread()).decode(errors="replace")
                raise SandboxError(
                    f"tangle GET {path} failed: HTTP {response.status_code}: {body[-500:]}"
                )
            async for line in response.aiter_lines():
                event = decoder.feed(line)
                if event is not None:
                    yield event
            trailing = decoder.finish()
            if trailing is not None:
                yield trailing


def _retry_after(response: httpx.Response, fallback: float) -> float:
    header = response.headers.get("Retry-After")
    if header:
        try:
            return max(float(header), 0.25)
        except ValueError:
            return fallback
    return fallback


def _error_message(method: str, path: str, response: httpx.Response) -> str:
    detail = response.text[-500:]
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("code"):
        detail = f"{body.get('code')}: {body.get('message') or body.get('nextStep') or detail}"
    return f"tangle {method} {path} failed: HTTP {response.status_code}: {detail}"


def _runtime_data(response: httpx.Response) -> Any:
    try:
        body = response.json()
    except ValueError as error:
        raise SandboxError("tangle runtime returned a non-JSON body") from error
    if isinstance(body, dict) and body.get("success") is False:
        raise SandboxError(f"tangle runtime error: {body}")
    if isinstance(body, dict) and "data" in body:
        return body["data"]
    return body


class TangleProcess(RuntimeProcess):
    def __init__(self, backend: TangleBackend, pid: int) -> None:
        self._backend = backend
        self._pid = pid
        self._stdout: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._stderr: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._exit: int | None = None
        self._done = asyncio.Event()
        self._pump = asyncio.create_task(self._read_logs())
        self.stdout = self._iterate(self._stdout)
        self.stderr = self._iterate(self._stderr)

    async def _iterate(
        self, queue: asyncio.Queue[bytes | None]
    ) -> AsyncIterator[bytes]:
        while True:
            chunk = await queue.get()
            if chunk is None:
                return
            yield chunk

    async def _read_logs(self) -> None:
        try:
            async for kind, data, _ in self._backend.client.stream_sse(
                f"/v1/sandboxes/{self._backend.info.id}/runtime/process/{self._pid}/logs"
            ):
                if kind == "stdout" and isinstance(data.get("data"), str):
                    await self._stdout.put(data["data"].encode())
                elif kind == "stderr" and isinstance(data.get("data"), str):
                    await self._stderr.put(data["data"].encode())
                elif kind == "gap":
                    missed = data.get("missedBytes")
                    logger.warning(
                        "tangle process %s dropped %s log bytes", self._pid, missed
                    )
                elif kind == "exit":
                    code = data.get("exitCode")
                    if type(code) is int:
                        self._exit = code
                    break
        except Exception as error:  # noqa: BLE001 - surface through wait/poll
            logger.warning("tangle process %s log stream failed: %s", self._pid, error)
        finally:
            await self._stdout.put(None)
            await self._stderr.put(None)
            if self._exit is None:
                with contextlib.suppress(Exception):
                    status = await self._backend.process_status(self._pid)
                    if status is not None and not status.get("running"):
                        code = status.get("exitCode")
                        if type(code) is int:
                            self._exit = code
            self._done.set()

    async def write(self, data: bytes) -> None:
        # TODO: POST /process/spawn accepts `stdin` text that is written and then
        # closed. Neither the REST reference nor the published Python SDK documents
        # a route that writes to a running process. ACP harnesses need live stdin.
        raise SandboxError(
            "TODO: Tangle does not document writing stdin to a running process; "
            "spawn `stdin` is closed after the initial write"
        )

    async def wait(self) -> int:
        await self._done.wait()
        if self._exit is None:
            status = await self._backend.process_status(self._pid)
            if status is None or status.get("running"):
                raise SandboxError(
                    f"tangle process {self._pid} ended without an exit code"
                )
            code = status.get("exitCode")
            if type(code) is not int:
                raise SandboxError(f"tangle process {self._pid} returned no exitCode")
            self._exit = code
        return self._exit

    async def poll(self) -> int | None:
        if self._exit is not None:
            return self._exit
        status = await self._backend.process_status(self._pid)
        if status is None:
            return self._exit
        if status.get("running"):
            return None
        code = status.get("exitCode")
        if type(code) is int:
            self._exit = code
            return code
        return None

    async def terminate(self) -> None:
        await self._backend.signal(self._pid, "SIGTERM")

    async def kill(self) -> None:
        await self._backend.signal(self._pid, "SIGKILL")


class TangleBackend(RuntimeBackend):
    """Remote Tangle sandbox backend, loaded as a custom runtime plugin."""

    config_class = TangleConfig
    is_local = False
    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_USER_SWITCHING: ClassVar[bool] = False
    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = True
    SUPPORTS_MEMORY_LIMIT: ClassVar[bool] = True
    SUPPORTS_DISK_LIMIT: ClassVar[bool] = True
    SUPPORTS_COMPOSE: ClassVar[bool] = False
    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = False
    scripts_dir: ClassVar[str] = "/home/agent/.vf-scripts"

    def __init__(
        self,
        config: TangleConfig,
        name: str | None = None,
        *,
        client: TangleClient | None = None,
    ) -> None:
        super().__init__(name)
        self.config = config.model_copy(
            update={"workdir": config.workdir or DEFAULT_WORKDIR}
        )
        self.info = CustomRuntimeInfo(**self.config.model_dump())
        self._client = client
        self._owns_client = client is None
        self._applied_egress: dict[str, Any] | None = None

    @property
    def client(self) -> TangleClient:
        if self._client is None:
            raise SandboxError("tangle runtime has no API client")
        return self._client

    def _api_key(self) -> str:
        key = os.environ.get(self.config.api_key_env, "")
        if not key:
            raise SandboxError(
                f"the tangle runtime needs {self.config.api_key_env} to create a sandbox"
            )
        return key

    def _abs(self, path: str) -> str:
        if path.startswith("/"):
            return path
        workdir = self.config.workdir or DEFAULT_WORKDIR
        return str(PurePosixPath(workdir) / path)

    def _workspace_path(self, path: str) -> bool:
        target = PurePosixPath(path)
        root = PurePosixPath(WORKSPACE_ROOT)
        return target == root or root in target.parents

    def _create_body(self) -> dict[str, Any]:
        gpu_type, gpu_count = parse_gpu(self.config.gpu)
        resources: dict[str, Any] = {
            "cpuCores": self.config.cpu,
            "memoryMB": int(self.config.memory * 1024),
            "diskGB": int(self.config.disk),
        }
        if gpu_count:
            if not gpu_type:
                # TODO: resources.accelerator requires `kind`. A bare GPU count
                # does not name a documented accelerator kind.
                raise SandboxError(
                    "TODO: Tangle resources.accelerator requires a kind; "
                    'pass gpu as "KIND" or "KIND:N"'
                )
            resources["accelerator"] = {"kind": gpu_type, "count": gpu_count}
        body: dict[str, Any] = {
            "name": self.name[:256],
            "agent": False,
            "environment": self.config.image,
            "resources": resources,
            "env": dict(self.env),
            "egressPolicy": {"mode": "open"},
        }
        if self.config.runtime is not None:
            body["runtime"] = self.config.runtime
        if self.config.idle_timeout is not None:
            body["idleTimeoutSeconds"] = int(self.config.idle_timeout)
        if self.config.max_lifetime_seconds is not None:
            body["maxLifetimeSeconds"] = self.config.max_lifetime_seconds
        if self.config.max_spend_usd is not None:
            body["maxSpendUsd"] = self.config.max_spend_usd
        if self.config.privilege is not None:
            body["privilege"] = self.config.privilege
        return body

    async def start(self) -> None:
        if self.config.runtime == "firecracker" and "@sha256:" not in self.config.image:
            raise SandboxError(
                "the tangle firecracker runtime needs an image pinned by "
                "repository@sha256"
            )
        workdir = self.config.workdir or DEFAULT_WORKDIR
        if not self._workspace_path(workdir):
            raise SandboxError(
                f"the tangle runtime workdir must be under {WORKSPACE_ROOT}, got {workdir!r}"
            )
        if self._client is None:
            self._client = TangleClient(self._api_key(), self.config.base_url)
        key = uuid.uuid4().hex
        started = time.monotonic()
        try:
            response = await self.client.request(
                "POST",
                "/v1/sandboxes",
                json_body=self._create_body(),
                headers={"Idempotency-Key": key},
                timeout=120.0,
                retry=True,
            )
            created = response.json()
            sandbox_id = created.get("id")
            if not isinstance(sandbox_id, str) or not sandbox_id:
                raise SandboxError(f"tangle create returned no id: {created}")
            self.info.id = sandbox_id
            await self._wait_running()
            await self._mkdir(self.config.workdir or DEFAULT_WORKDIR)
        except Exception as error:
            raise SandboxError(
                f"tangle sandbox provisioning failed: {error}"
            ) from error
        logger.debug(
            "Started tangle runtime %s in %.1fs image=%s",
            self.info.id,
            time.monotonic() - started,
            self.config.image,
        )

    async def _wait_running(self) -> None:
        deadline = time.monotonic() + _CREATE_WAIT_SECONDS
        while True:
            response = await self.client.request("GET", f"/v1/sandboxes/{self.info.id}")
            body = response.json()
            status = body.get("status")
            if status == "running":
                return
            if status in _DEAD:
                raise SandboxError(
                    f"tangle sandbox {self.info.id} entered {status}: {body.get('error')}"
                )
            if time.monotonic() > deadline:
                raise SandboxError(
                    f"tangle sandbox {self.info.id} did not reach running "
                    f"in {_CREATE_WAIT_SECONDS}s (status={status})"
                )
            if status not in _STARTING and status != "running":
                logger.debug(
                    "tangle sandbox %s status %s; waiting", self.info.id, status
                )
            await asyncio.sleep(_POLL_SECONDS)

    async def _mkdir(self, path: str) -> None:
        if self._workspace_path(path):
            await self.client.request(
                "POST",
                f"/v1/sandboxes/{self.info.id}/runtime/fs/mkdir/{encoded_path(path)}",
                params={"recursive": "true"},
            )
            return
        result = await self.run(self.bind(), ["mkdir", "-p", path], {})
        if result.exit_code:
            raise SandboxError(
                f"mkdir {path!r}: {result.stderr.strip() or result.stdout.strip()}"
            )

    def _spawn_body(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], *, blocking: bool
    ) -> dict[str, Any]:
        if not argv:
            raise SandboxError("tangle exec needs a non-empty argv")
        return {
            "executable": argv[0],
            "args": argv[1:],
            "cwd": self.config.workdir or DEFAULT_WORKDIR,
            "env": runtime.process_env(env),
            "blocking": blocking,
        }

    async def run(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> ProgramResult:
        # Close stdin: a blocking spawn with no `stdin` field is the documented
        # way to run a command to completion. Commands longer than the 10 minute
        # blocking ceiling use a background spawn and the log stream.
        body = self._spawn_body(
            runtime,
            ["sh", "-c", 'exec "$@" < /dev/null', "sh", *argv],
            env,
            blocking=False,
        )
        process = await self._spawn(body)
        stdout, stderr, exit_code = await asyncio.gather(
            _drain(process.stdout),
            _drain(process.stderr),
            process.wait(),
        )
        return ProgramResult(
            exit_code, stdout.decode(errors="replace"), stderr.decode(errors="replace")
        )

    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        return await self._spawn(self._spawn_body(runtime, argv, env, blocking=False))

    async def _spawn(self, body: dict[str, Any]) -> TangleProcess:
        response = await self.client.request(
            "POST",
            f"/v1/sandboxes/{self.info.id}/runtime/process/spawn",
            json_body=body,
        )
        data = _runtime_data(response)
        pid = data.get("pid") if isinstance(data, dict) else None
        if type(pid) is not int or pid <= 0:
            raise SandboxError(f"tangle spawn returned no pid: {data}")
        return TangleProcess(self, pid)

    async def process_status(self, pid: int) -> dict[str, Any] | None:
        response = await self.client.request(
            "GET",
            f"/v1/sandboxes/{self.info.id}/runtime/process/{pid}",
            accept={404},
        )
        if response.status_code == 404:
            return None
        data = _runtime_data(response)
        return data if isinstance(data, dict) else None

    async def signal(self, pid: int, signal: str) -> None:
        await self.client.request(
            "DELETE",
            f"/v1/sandboxes/{self.info.id}/runtime/process/{pid}",
            json_body={"signal": signal},
            accept={404},
        )

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        target = self._abs(log)
        parent = str(PurePosixPath(target).parent)
        await self._mkdir(parent)
        script = f'exec "$@" > {shlex.quote(target)} 2>&1 < /dev/null'
        await self._spawn(
            self._spawn_body(
                runtime, ["sh", "-c", script, "sh", *argv], env, blocking=False
            )
        )

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        target = self._abs(path)
        if not self._workspace_path(target):
            return await self._read_via_command(runtime, target, max_bytes)
        response = await self.client.request(
            "GET",
            f"/v1/sandboxes/{self.info.id}/runtime/fs/download/{encoded_path(target)}",
        )
        data = response.content
        if max_bytes is not None and len(data) > max_bytes:
            raise SandboxError(f"read {path!r}: over the {max_bytes} byte limit")
        return data

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        target = self._abs(path)
        if not self._workspace_path(target):
            await self._write_via_command(runtime, target, data)
            return
        parent = str(PurePosixPath(target).parent)
        if parent not in ("", "/"):
            await self._mkdir(parent)
        if len(data) <= _MULTIPART_LIMIT:
            await self.client.request(
                "POST",
                f"/v1/sandboxes/{self.info.id}/runtime/fs/upload",
                files={"file": (PurePosixPath(target).name, data)},
                data={"path": target},
            )
            return
        await self._upload_session(target, data)

    async def _read_via_command(
        self, runtime: Runtime, target: str, max_bytes: int | None
    ) -> bytes:
        staging = f"{WORKSPACE_ROOT}/.vf-xfer/{uuid.uuid4().hex}"
        reader = "cat" if max_bytes is None else f"head -c {max_bytes + 1}"
        result = await self.run(
            runtime,
            [
                "sh",
                "-c",
                (
                    f"mkdir -p {shlex.quote(WORKSPACE_ROOT + '/.vf-xfer')} && "
                    f"{reader} -- {shlex.quote(target)} > {shlex.quote(staging)}"
                ),
            ],
            {},
        )
        if result.exit_code:
            raise SandboxError(
                f"read {target!r}: {result.stderr.strip() or result.stdout.strip()}"
            )
        try:
            data = await self.read(runtime, staging, max_bytes=max_bytes)
        finally:
            with contextlib.suppress(Exception):
                await self.run(runtime, ["rm", "-f", staging], {})
        return data

    async def _write_via_command(
        self, runtime: Runtime, target: str, data: bytes
    ) -> None:
        staging = f"{WORKSPACE_ROOT}/.vf-xfer/{uuid.uuid4().hex}"
        await self.write(runtime, staging, data)
        parent = str(PurePosixPath(target).parent)
        try:
            result = await self.run(
                runtime,
                [
                    "sh",
                    "-c",
                    (
                        f"mkdir -p {shlex.quote(parent)} && "
                        f"mv -f {shlex.quote(staging)} {shlex.quote(target)}"
                    ),
                ],
                {},
            )
            if result.exit_code:
                raise SandboxError(
                    f"write {target!r}: {result.stderr.strip() or result.stdout.strip()}"
                )
        except Exception:
            with contextlib.suppress(Exception):
                await self.run(runtime, ["rm", "-f", staging], {})
            raise

    async def _upload_session(self, path: str, data: bytes) -> None:
        digest = hashlib.sha256(data).hexdigest()
        response = await self.client.request(
            "POST",
            f"/v1/sandboxes/{self.info.id}/runtime/fs/upload-session",
            json_body={"path": path, "totalBytes": len(data), "sha256": digest},
            retry=False,
        )
        session = _runtime_data(response)
        upload_id = session.get("uploadId") if isinstance(session, dict) else None
        if not isinstance(upload_id, str) or not upload_id:
            raise SandboxError(f"tangle upload session returned no uploadId: {session}")
        part_size = session.get("partSize")
        if type(part_size) is not int or part_size <= 0:
            part_size = _UPLOAD_PART
        base = f"/v1/sandboxes/{self.info.id}/runtime/fs/upload-session/{upload_id}"
        try:
            parts = 0
            for index, offset in enumerate(range(0, len(data), part_size)):
                await self.client.request(
                    "PUT",
                    f"{base}/parts/{index}",
                    content=data[offset : offset + part_size],
                    headers={"Content-Type": "application/octet-stream"},
                    retry=False,
                )
                parts = index + 1
            await self.client.request(
                "POST",
                f"{base}/commit",
                json_body={"totalParts": parts, "sha256": digest},
                retry=False,
            )
        except Exception:
            with contextlib.suppress(Exception):
                await self.client.request("DELETE", base, retry=False)
            raise

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        if not self.network_restricted:
            return
        policy = egress_policy(network or self.config, routes)
        if policy == self._applied_egress:
            return
        await self.client.request(
            "PATCH",
            f"/v1/sandboxes/{self.info.id}/egress",
            json_body=policy,
        )
        self._applied_egress = policy

    async def teardown(self) -> None:
        try:
            for process in self._background:
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(5):
                        await process.kill()
                        await process.wait()
            self._background.clear()
            await self._delete()
        finally:
            if self._owns_client and self._client is not None:
                with contextlib.suppress(Exception):
                    await self._client.aclose()
                self._client = None

    def cleanup(self) -> None:
        sandbox_id = self.info.id
        if not sandbox_id:
            return
        key = os.environ.get(self.config.api_key_env, "")
        if not key:
            return
        try:
            with httpx.Client(
                base_url=self.config.base_url.rstrip("/"),
                headers={"Authorization": f"Bearer {key}"},
                timeout=30.0,
            ) as client:
                client.delete(f"/v1/sandboxes/{sandbox_id}")
        except Exception as error:  # noqa: BLE001 - atexit cleanup is best-effort
            logger.warning("tangle cleanup failed for %s: %s", sandbox_id, error)

    async def _delete(self) -> None:
        sandbox_id = self.info.id
        if not sandbox_id or self._client is None:
            return
        try:
            await self.client.request(
                "DELETE",
                f"/v1/sandboxes/{sandbox_id}",
                accept={404},
            )
        except Exception as error:  # noqa: BLE001 - teardown is best-effort
            logger.warning("tangle delete failed for %s: %s", sandbox_id, error)

    async def verify_stopped(self) -> None:
        if not self.stopped or self.info.borrowed:
            raise SandboxError(
                "cannot confirm termination of a live or borrowed sandbox"
            )
        sandbox_id = self.info.id
        if not sandbox_id:
            return
        if self._client is None:
            self._client = TangleClient(self._api_key(), self.config.base_url)
            self._owns_client = True
        deadline = time.monotonic() + 60
        while True:
            response = await self.client.request(
                "GET",
                f"/v1/sandboxes/{sandbox_id}",
                accept={404},
            )
            if response.status_code == 404:
                return
            status = response.json().get("status")
            if status == "deleted":
                return
            if time.monotonic() > deadline:
                raise SandboxError(
                    f"tangle sandbox {sandbox_id} was not deleted (status={status})"
                )
            await asyncio.sleep(1)


async def _drain(stream: AsyncIterator[bytes]) -> bytes:
    return b"".join([chunk async for chunk in stream])
