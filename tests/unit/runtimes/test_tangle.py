"""Tangle runtime backend against a mocked tangle-sandbox client."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from verifiers.v1.configs.runtime import NetworkPolicyConfig, TangleConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import backend_cls, make_backend
from verifiers.v1.runtimes.backends import tangle as tangle_mod
from verifiers.v1.runtimes.backends.tangle import TangleBackend, egress_policy


class FakeLog:
    def __init__(self, type: str, data: str = "", missed_bytes: int | None = None):
        self.type = type
        self.data = data
        self.missed_bytes = missed_bytes


class FakeProcess:
    def __init__(self, stdout: str = "", stderr: str = "", exit_code: int = 0):
        self._stdout = stdout
        self._stderr = stderr
        self._exit = exit_code
        self.killed: list[str] = []

    async def logs(self):
        if self._stdout:
            yield FakeLog("stdout", self._stdout)
        if self._stderr:
            yield FakeLog("stderr", self._stderr)

    async def wait(self) -> int:
        return self._exit

    async def status(self):
        return SimpleNamespace(running=False, exit_code=self._exit)

    async def kill(self, signal: str = "SIGTERM", *, tree: bool = False) -> None:
        self.killed.append(signal)


class FakeFs:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.dirs: list[str] = []

    async def mkdir(self, path: str, *, recursive: bool = False) -> None:
        self.dirs.append(path)

    async def upload_data(self, path: str, data: bytes) -> None:
        self.files[path] = bytes(data)

    async def download(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]


class FakeBox:
    def __init__(self, sandbox_id: str = "sbx_1") -> None:
        self.id = sandbox_id
        self.status = SimpleNamespace(value="running")
        self.fs = FakeFs()
        self.process = self
        self.deleted: list[str | None] = []
        self.policies: list[Any] = []
        self.spawns: list[dict[str, Any]] = []
        self.commands: list[str] = []

    async def spawn_exact(self, executable, args, **kwargs):
        self.spawns.append({"executable": executable, "args": list(args), **kwargs})
        if executable == "mkdir":
            return FakeProcess()
        if executable == "sh":
            return FakeProcess(stdout="hi\n", stderr="diagnostic\n", exit_code=3)
        return FakeProcess(stdout="ok\n")

    async def spawn(self, command: str, **kwargs):
        self.commands.append(command)
        return FakeProcess()

    async def egress_update(self, policy) -> None:
        self.policies.append(policy)

    async def delete(self, until: str | None = None) -> None:
        self.deleted.append(until)
        self.status = SimpleNamespace(value="deleted")


class FakeClient:
    def __init__(self, box: FakeBox) -> None:
        self.box = box
        self.created: list[Any] = []
        self.closed = False

    async def create(self, options):
        self.created.append(options)
        return self.box

    async def get(self, sandbox_id: str):
        if self.box.deleted:
            return None
        return self.box

    async def close(self) -> None:
        self.closed = True


class FakeOptions:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeResources:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeAccelerator:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeEgress:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def install_sdk(monkeypatch, box: FakeBox | None = None) -> tuple[FakeBox, FakeClient]:
    box = box or FakeBox()
    client = FakeClient(box)
    sdk = SimpleNamespace(
        AsyncSandbox=lambda **kwargs: client,
        Sandbox=lambda **kwargs: SimpleNamespace(
            get=lambda sandbox_id: None,
            close=lambda: None,
        ),
        CreateSandboxOptions=FakeOptions,
        SandboxResources=FakeResources,
        SandboxAccelerator=FakeAccelerator,
        EgressPolicy=FakeEgress,
    )
    monkeypatch.setitem(sys.modules, "tangle_sandbox", sdk)
    monkeypatch.setenv("TANGLE_API_KEY", "sk-tan-test")
    tangle_mod._shared_clients.clear()
    return box, client


def test_tangle_is_a_built_in_runtime() -> None:
    config = TangleConfig()
    assert backend_cls(config) is TangleBackend
    declared = {
        "task_images": TangleBackend.SUPPORTS_TASK_IMAGES,
        "user_switching": TangleBackend.SUPPORTS_USER_SWITCHING,
        "compose": TangleBackend.SUPPORTS_COMPOSE,
        "network_policies": isinstance(config, NetworkPolicyConfig),
    }
    assert declared == {
        "task_images": True,
        "user_switching": False,
        "compose": False,
        "network_policies": True,
    }


def test_missing_sdk_is_reported(monkeypatch) -> None:
    monkeypatch.delenv("TANGLE_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "tangle_sandbox", None)
    backend = TangleBackend(TangleConfig())
    with pytest.raises(SandboxError, match="tangle-sandbox"):
        import asyncio

        asyncio.run(backend.start())


@pytest.mark.asyncio
async def test_start_run_files_and_teardown(monkeypatch) -> None:
    box, client = install_sdk(monkeypatch)
    backend = make_backend(TangleConfig(image="python:3.12-alpine", allow=[]))
    await backend.start()
    assert backend.info.id == "sbx_1"
    created = client.created[0]
    assert created.agent is False
    assert created.environment == "python:3.12-alpine"
    assert created.resources.cpu_cores == 1
    assert created.resources.memory_mb == 2048
    assert created.resources.disk_gb == 5

    view = backend.bind()
    result = await view.run(["sh", "-c", "echo hi"], {"GREETING": "hi"})
    assert result.exit_code == 3
    assert result.stdout.strip() == "hi"
    assert result.stderr.strip() == "diagnostic"
    spawn = box.spawns[-1]
    assert spawn["stdin"] == ""
    assert spawn["cwd"] == "/app"

    payload = bytes(range(256))
    await view.write("nested/data.bin", payload)
    assert await view.read("nested/data.bin") == payload
    with pytest.raises(SandboxError, match="exceeds"):
        await view.read("nested/data.bin", max_bytes=10)

    await backend.prepare_execution([])
    assert box.policies[-1].mode == "blocked"
    await backend.prepare_execution(None)
    assert box.policies[-1].mode == "open"

    await backend.stop()
    assert box.deleted == ["deleted"]
    await backend.verify_stopped()


@pytest.mark.asyncio
async def test_exec_refuses_later_stdin(monkeypatch) -> None:
    install_sdk(monkeypatch)
    backend = make_backend(TangleConfig())
    await backend.start()
    process = await backend.bind().exec(["cat"], {})
    with pytest.raises(SandboxError, match="stdin"):
        await process.write(b"ping\n")
    await process.kill()
    await backend.stop()


def test_block_list_is_refused() -> None:
    sdk = SimpleNamespace(EgressPolicy=FakeEgress)
    with pytest.raises(SandboxError, match="block list"):
        egress_policy(TangleConfig(allow=["*"], block=["example.com"]), [], sdk)


def test_allow_list_becomes_strict() -> None:
    sdk = SimpleNamespace(EgressPolicy=FakeEgress)
    policy = egress_policy(
        TangleConfig(allow=["pypi.org"]),
        ["https://tunnel.example:8080/v1"],
        sdk,
    )
    assert policy.mode == "strict"
    assert policy.allow_domains == ["tunnel.example", "pypi.org"]


def test_firecracker_requires_a_pinned_image(monkeypatch) -> None:
    install_sdk(monkeypatch)
    backend = TangleBackend(
        TangleConfig(runtime="firecracker", image="python:3.11-slim")
    )
    with pytest.raises(SandboxError, match="sha256"):
        import asyncio

        asyncio.run(backend.start())
