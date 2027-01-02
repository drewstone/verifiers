"""Tangle sandbox plugin: mocked HTTP against the documented Sandbox API."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import RuntimeConfig, backend_cls, provision_runtime
from verifiers.v1.runtimes.backends.tangle import (
    TangleBackend,
    TangleClient,
    TangleConfig,
    egress_policy,
    encoded_path,
    tangle_allow_domains,
)

IMPORT_PATH = "verifiers.v1.runtimes.backends.tangle.TangleBackend"


def plugin(**fields: Any) -> RuntimeConfig:
    return TypeAdapter(RuntimeConfig).validate_python(
        {"type": "custom", "import_path": IMPORT_PATH, **fields}
    )


class FakeTangle:
    """In-memory stand-in for the documented sandbox routes."""

    def __init__(self) -> None:
        self.sandboxes: dict[str, dict[str, Any]] = {}
        self.files: dict[str, dict[str, bytes]] = {}
        self.processes: dict[str, dict[int, dict[str, Any]]] = {}
        self.requests: list[tuple[str, str]] = []
        self.next_pid = 100
        self.egress: dict[str, dict[str, Any]] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        path = request.url.path
        if path == "/v1/sandboxes" and request.method == "POST":
            body = json.loads(request.content)
            sandbox_id = f"sbx-{len(self.sandboxes) + 1}"
            self.sandboxes[sandbox_id] = {
                "id": sandbox_id,
                "status": "running",
                "create": body,
                "idempotency": request.headers.get("Idempotency-Key"),
            }
            self.files[sandbox_id] = {}
            self.processes[sandbox_id] = {}
            return httpx.Response(201, json=self.sandboxes[sandbox_id])
        parts = [part for part in path.split("/") if part]
        if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "sandboxes":
            sandbox_id = parts[2]
            if sandbox_id not in self.sandboxes:
                return httpx.Response(404, json={"code": "NOT_FOUND"})
            if len(parts) == 3 and request.method == "GET":
                return httpx.Response(200, json=self.sandboxes[sandbox_id])
            if len(parts) == 3 and request.method == "DELETE":
                self.sandboxes[sandbox_id]["status"] = "deleted"
                return httpx.Response(200, json={"outcome": "deleted"})
            if parts[3:] == ["egress"] and request.method == "PATCH":
                self.egress[sandbox_id] = json.loads(request.content)
                return httpx.Response(
                    200, json={"egressPolicy": self.egress[sandbox_id]}
                )
            if len(parts) >= 5 and parts[3] == "runtime":
                return self._runtime(sandbox_id, parts[4:], request)
        return httpx.Response(404, json={"code": "NOT_FOUND", "path": path})

    def _runtime(
        self, sandbox_id: str, parts: list[str], request: httpx.Request
    ) -> httpx.Response:
        if parts[:2] == ["fs", "mkdir"]:
            remote = "/" + "/".join(parts[2:])
            if not remote.startswith("/home/agent"):
                return httpx.Response(403, json={"code": "FORBIDDEN"})
            return httpx.Response(
                200, json={"success": True, "data": {"created": True}}
            )
        if parts[:2] == ["fs", "upload"] and request.method == "POST":
            # httpx encodes multipart; recover the path from the body text.
            body = request.content
            marker = b'name="path"\r\n\r\n'
            start = body.find(marker)
            if start < 0:
                return httpx.Response(400, json={"code": "VALIDATION_ERROR"})
            start += len(marker)
            end = body.find(b"\r\n", start)
            path = body[start:end].decode()
            if not path.startswith("/home/agent"):
                return httpx.Response(403, json={"code": "FORBIDDEN"})
            file_marker = b"\r\n\r\n"
            file_at = body.find(b'name="file"')
            content_at = body.find(file_marker, file_at) + len(file_marker)
            content_end = body.find(b"\r\n--", content_at)
            self.files[sandbox_id][path] = body[content_at:content_end]
            return httpx.Response(200, json={"success": True, "data": {"path": path}})
        if parts[:2] == ["fs", "download"]:
            remote = "/" + "/".join(parts[2:])
            if not remote.startswith("/home/agent"):
                return httpx.Response(403, json={"code": "FORBIDDEN"})
            data = self.files[sandbox_id].get(remote)
            if data is None:
                # encoded_path keeps a leading slash; download URLs may drop it.
                data = self.files[sandbox_id].get(remote.lstrip("/"))
            if data is None:
                for stored, value in self.files[sandbox_id].items():
                    if stored.rstrip("/") == remote or stored == remote.lstrip("/"):
                        data = value
                        break
            if data is None:
                return httpx.Response(404, json={"code": "NOT_FOUND"})
            return httpx.Response(200, content=data)
        if parts == ["process", "spawn"] and request.method == "POST":
            body = json.loads(request.content)
            pid = self.next_pid
            self.next_pid += 1
            stdout, stderr, code = _run_fake(body, self.files[sandbox_id])
            self.processes[sandbox_id][pid] = {
                "pid": pid,
                "running": False,
                "exitCode": code,
                "stdout": stdout,
                "stderr": stderr,
                "command": body.get("executable"),
            }
            return httpx.Response(
                201, json={"success": True, "data": {"pid": pid, "logsUrl": "logs"}}
            )
        if len(parts) == 2 and parts[0] == "process" and request.method == "GET":
            pid = int(parts[1])
            proc = self.processes[sandbox_id].get(pid)
            if proc is None:
                return httpx.Response(404, json={"code": "NOT_FOUND"})
            return httpx.Response(200, json={"success": True, "data": proc})
        if (
            len(parts) == 3
            and parts[0] == "process"
            and parts[2] == "logs"
            and request.method == "GET"
        ):
            pid = int(parts[1])
            proc = self.processes[sandbox_id][pid]
            frames = []
            if proc["stdout"]:
                frames.append(
                    "event: stdout\ndata: "
                    + json.dumps({"data": proc["stdout"], "timestamp": 1})
                    + "\n"
                )
            if proc["stderr"]:
                frames.append(
                    "event: stderr\ndata: "
                    + json.dumps({"data": proc["stderr"], "timestamp": 1})
                    + "\n"
                )
            frames.append(
                "event: exit\ndata: "
                + json.dumps({"exitCode": proc["exitCode"], "timestamp": 2})
                + "\n"
            )
            return httpx.Response(
                200,
                content="\n".join(frames) + "\n",
                headers={"content-type": "text/event-stream"},
            )
        if len(parts) == 2 and parts[0] == "process" and request.method == "DELETE":
            pid = int(parts[1])
            proc = self.processes[sandbox_id].get(pid)
            if proc is not None:
                proc["running"] = False
                proc["exitCode"] = 137
            return httpx.Response(200, json={"success": True, "data": {"killed": True}})
        return httpx.Response(404, json={"code": "NOT_FOUND", "parts": parts})


def _run_fake(body: dict[str, Any], files: dict[str, bytes]) -> tuple[str, str, int]:
    argv = [body["executable"], *body.get("args", [])]
    if argv[:2] == ["sh", "-c"] and len(argv) >= 3 and argv[2].startswith("exec"):
        script = argv[2]
        if ">" in script:
            log = script.split(">", 1)[1].split()[0].strip("'\"")
            files[log] = b"up\n"
            return "", "", 0
        argv = argv[4:] if len(argv) > 3 and argv[3] == "sh" else argv[3:]
    if argv[:1] == ["sh"] and "-c" in argv:
        script = argv[argv.index("-c") + 1]
        if "echo" in script and "diagnostic" in script:
            return "hi\n", "diagnostic\n", 3
        if "head -c" in script or script.startswith("cat --") or "cat --" in script:
            # head -c N -- SRC > DST
            parts = script.replace("&&", " ").split()
            src = parts[parts.index("--") + 1]
            dst = parts[-1]
            data = files.get(src, b"")
            if "head -c" in script:
                limit = int(parts[parts.index("-c") + 1])
                data = data[:limit]
            files[dst] = data
            return "", "", 0
        if "mv -f" in script:
            parts = script.split()
            src = parts[parts.index("-f") + 1]
            dst = parts[-1]
            files[dst] = files.pop(src, b"")
            return "", "", 0
        if script.startswith("mkdir -p") or "mkdir -p" in script:
            return "", "", 0
    if argv[:2] == ["mkdir", "-p"]:
        return "", "", 0
    if argv[:2] == ["rm", "-f"]:
        files.pop(argv[2], None)
        return "", "", 0
    if argv == ["true"] or argv[-1:] == ["true"]:
        return "", "", 0
    return " ".join(argv), "", 0


@pytest.fixture
def fake(monkeypatch) -> FakeTangle:
    api = FakeTangle()
    transport = httpx.MockTransport(api.handler)

    def factory(key: str, base_url: str = "https://sandbox.tangle.tools", **kwargs):
        return TangleClient(key, base_url, transport=transport)

    monkeypatch.setenv("TANGLE_API_KEY", "sk-tan-test")
    monkeypatch.setattr("verifiers.v1.runtimes.backends.tangle.TangleClient", factory)
    return api


def test_plugin_config_loads_as_tangle() -> None:
    config = plugin(image="python:3.12-slim", cpu=2)
    assert isinstance(config, TangleConfig)
    assert backend_cls(config) is TangleBackend
    assert config.image == "python:3.12-slim"
    assert config.cpu == 2


def test_plugin_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        plugin(regoin="us")


def test_encoded_path_rejects_parent_segments() -> None:
    with pytest.raises(SandboxError, match="invalid sandbox path"):
        encoded_path("/app/../etc/passwd")


def test_allow_domains_refuse_ported_rules() -> None:
    with pytest.raises(SandboxError, match="TODO"):
        tangle_allow_domains(["https://example.com:443"])


def test_blocklists_are_a_documented_gap() -> None:
    config = TangleConfig(
        import_path=IMPORT_PATH, allow=["*"], block=["huggingface.co"]
    )
    with pytest.raises(SandboxError, match="denylist"):
        egress_policy(config, ["https://tunnel.example/v1"])


def test_framework_routes_join_a_strict_policy() -> None:
    config = TangleConfig(import_path=IMPORT_PATH, allow=["pypi.org"])
    policy = egress_policy(config, ["https://tunnel.example/v1"])
    assert policy["mode"] == "strict"
    assert policy["allowDomains"] == ["tunnel.example", "pypi.org"]


async def test_missing_api_key_fails_before_create(monkeypatch) -> None:
    monkeypatch.delenv("TANGLE_API_KEY", raising=False)
    backend = TangleBackend(TangleConfig(import_path=IMPORT_PATH))
    with pytest.raises(SandboxError, match="TANGLE_API_KEY"):
        await backend.start()


async def test_start_run_files_and_teardown(fake: FakeTangle) -> None:
    config = plugin()
    async with provision_runtime(config) as view:
        created = fake.sandboxes[view.info.id]["create"]
        assert created["agent"] is False
        assert created["environment"] == "python:3.11-slim"
        assert created["runtime"] == "docker"
        assert created["resources"]["memoryMB"] == 2048
        assert fake.sandboxes[view.info.id]["idempotency"]
        result = await view.run(
            ["sh", "-c", 'echo "$GREETING"; echo diagnostic >&2; exit 3'],
            {"GREETING": "hi"},
        )
        assert result.exit_code == 3
        assert result.stdout.strip() == "hi"
        assert result.stderr.strip() == "diagnostic"
        payload = bytes(range(256)) * 8
        await view.write("vf-check/nested/data.bin", payload)
        assert await view.read("vf-check/nested/data.bin") == payload
        with pytest.raises(SandboxError, match="byte limit"):
            await view.read("vf-check/nested/data.bin", max_bytes=10)
        sandbox_id = view.info.id
    assert fake.sandboxes[sandbox_id]["status"] == "deleted"


async def test_exec_streams_and_live_stdin_is_a_gap(fake: FakeTangle) -> None:
    async with provision_runtime(plugin()) as view:
        process = await view.exec(["true"], {})
        stdout = b"".join([chunk async for chunk in process.stdout])
        stderr = b"".join([chunk async for chunk in process.stderr])
        assert stdout == b""
        assert stderr == b""
        assert await process.wait() == 0
        with pytest.raises(SandboxError, match="TODO"):
            await process.write(b"ping\n")


async def test_background_writes_the_log(fake: FakeTangle) -> None:
    async with provision_runtime(plugin()) as view:
        await view.run_background(["sh", "-c", "echo up"], {}, "/tmp/bg.log")
        assert fake.files[view.info.id]["/tmp/bg.log"] == b"up\n"


async def test_prepare_execution_patches_egress(fake: FakeTangle) -> None:
    config = plugin(allow=["pypi.org"])
    async with provision_runtime(config) as view:
        await view.backend.prepare_execution(["https://tunnel.example/v1"])
        policy = fake.egress[view.info.id]
        assert policy["mode"] == "strict"
        assert "pypi.org" in policy["allowDomains"]
        assert "tunnel.example" in policy["allowDomains"]


async def test_verify_stopped_after_delete(fake: FakeTangle) -> None:
    backend = TangleBackend(
        TangleConfig(import_path=IMPORT_PATH),
        client=TangleClient("sk-tan-test", transport=httpx.MockTransport(fake.handler)),
    )
    backend._owns_client = False
    await backend.start()
    await backend.stop()
    await backend.verify_stopped()
    assert backend._client is not None
    await backend._client.aclose()


def test_bare_gpu_count_is_refused() -> None:
    backend = TangleBackend(TangleConfig(import_path=IMPORT_PATH, gpu="2"))
    with pytest.raises(SandboxError, match="accelerator"):
        backend._create_body()


async def test_firecracker_refuses_an_unpinned_image(fake: FakeTangle) -> None:
    backend = TangleBackend(
        TangleConfig(
            import_path=IMPORT_PATH,
            runtime="firecracker",
            image="python:3.11-slim",
        )
    )
    with pytest.raises(SandboxError, match="sha256"):
        await backend.start()
    assert fake.sandboxes == {}


async def test_files_outside_home_agent_use_commands(fake: FakeTangle) -> None:
    async with provision_runtime(plugin()) as view:
        await view.write("/tmp/outside.txt", b"scratch\n")
        assert fake.files[view.info.id]["/tmp/outside.txt"] == b"scratch\n"
        assert await view.read("/tmp/outside.txt") == b"scratch\n"
        assert "/tmp/outside.txt" not in {
            path for path in fake.files[view.info.id] if path.startswith("/home/agent")
        }
