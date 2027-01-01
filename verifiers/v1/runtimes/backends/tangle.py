"""Remote Tangle sandbox runtime.

Uses the documented `tangle-sandbox` Python SDK (`AsyncSandbox`, process spawn,
binary file upload/download, and egress updates). Install it separately:
`pip install tangle-sandbox`. The API key is read from `TANGLE_API_KEY`.

Documented gaps are marked TODO in this module and listed in `docs/runtimes.md`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, ClassVar
from urllib.parse import urlsplit

from verifiers.v1.configs.runtime import NetworkPolicyConfig, TangleConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.base import (
    BaseRuntimeInfo,
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
    parse_gpu,
)
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.network import parse_network_rule

logger = get_logger(__name__)

_MISSING_SDK = (
    "the tangle runtime needs the tangle-sandbox package. "
    "Install it with `pip install tangle-sandbox` and set TANGLE_API_KEY."
)


class TangleRuntimeInfo(TangleConfig, BaseRuntimeInfo):
    pass


@dataclass
class _SharedClient:
    client: Any
    leases: int = 0


_shared_clients: dict[asyncio.AbstractEventLoop, _SharedClient] = {}


def _import_sdk() -> Any:
    try:
        import tangle_sandbox
    except ImportError as error:
        raise SandboxError(_MISSING_SDK) from error
    return tangle_sandbox


def _lease_client(base_url: str | None) -> Any:
    sdk = _import_sdk()
    loop = asyncio.get_running_loop()
    shared = _shared_clients.get(loop)
    if shared is None:
        kwargs: dict[str, Any] = {}
        if base_url:
            kwargs["base_url"] = base_url
        shared = _shared_clients[loop] = _SharedClient(sdk.AsyncSandbox(**kwargs))
    shared.leases += 1
    return shared.client


async def _release_client(client: Any) -> None:
    loop = asyncio.get_running_loop()
    shared = _shared_clients[loop]
    shared.leases -= 1
    if not shared.leases:
        del _shared_clients[loop]
        with contextlib.suppress(Exception):
            await client.close()


def _whole_cores(cpu: float) -> int:
    if cpu <= 0 or cpu != int(cpu):
        raise SandboxError(
            f"the tangle runtime needs a whole number of CPU cores, got {cpu}"
        )
    return int(cpu)


def _whole_gb(disk: float) -> int:
    if disk <= 0 or disk != int(disk):
        raise SandboxError(
            f"the tangle runtime needs a whole number of disk GB, got {disk}"
        )
    return int(disk)


def _resources(config: TangleConfig, sdk: Any) -> Any:
    gpu_type, gpu_count = parse_gpu(config.gpu)
    accelerator = None
    if gpu_count:
        if not gpu_type:
            raise SandboxError(
                "the tangle runtime needs a GPU kind, for example nvidia-l4 or nvidia-l4:2"
            )
        accelerator = sdk.SandboxAccelerator(kind=gpu_type, count=gpu_count)
    return sdk.SandboxResources(
        cpu_cores=_whole_cores(config.cpu),
        memory_mb=int(config.memory * 1024),
        disk_gb=_whole_gb(config.disk),
        accelerator=accelerator,
    )


def _domain(rule: str) -> str:
    parsed, host, port = parse_network_rule(rule)
    if not host:
        raise SandboxError(f"the tangle runtime cannot enforce network rule {rule!r}")
    if parsed.scheme or port is not None or parsed.path not in ("", "/"):
        raise SandboxError(f"the tangle runtime enforces host names only, not {rule!r}")
    return host


def egress_policy(
    config: NetworkPolicyConfig,
    routes: list[str] | None,
    sdk: Any,
) -> Any:
    """Map a verifiers network policy onto a documented Tangle `EgressPolicy`."""
    if routes is None or not config.network_restricted:
        return sdk.EgressPolicy(mode="open")
    if config.block and config.allow == ["*"]:
        # TODO: Tangle egress is open, strict allow-domains, or blocked. It has no
        # documented blocklist mode, so a verifiers `block` list cannot be applied.
        raise SandboxError(
            "the tangle runtime cannot enforce a network block list; "
            "use an allow list or allow=[]"
        )
    hosts = [host for host in (urlsplit(route).hostname for route in routes) if host]
    if config.allow == ["*"] or not config.allow:
        domains = hosts
    else:
        domains = [*hosts, *(_domain(rule) for rule in config.allow)]
    domains = list(dict.fromkeys(domains))
    if not domains:
        return sdk.EgressPolicy(mode="blocked", allow_control_plane=True)
    return sdk.EgressPolicy(mode="strict", allow_domains=domains)


class TangleProcess(RuntimeProcess):
    """A spawned Tangle process. stdout and stderr arrive as documented log text."""

    def __init__(self, process: Any) -> None:
        self._process = process
        self._stdout: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._stderr: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._pump = asyncio.create_task(self._read_logs())
        self.stdout = self._chunks(self._stdout)
        self.stderr = self._chunks(self._stderr)
        self._exit: int | None = None

    async def _read_logs(self) -> None:
        try:
            async for entry in self._process.logs():
                if entry.type == "gap":
                    raise SandboxError(
                        "tangle process log gap: "
                        f"{entry.missed_bytes} bytes were dropped"
                    )
                chunk = entry.data.encode()
                if entry.type == "stdout":
                    await self._stdout.put(chunk)
                elif entry.type == "stderr":
                    await self._stderr.put(chunk)
        finally:
            await self._stdout.put(None)
            await self._stderr.put(None)

    @staticmethod
    async def _chunks(queue: asyncio.Queue[bytes | None]) -> AsyncIterator[bytes]:
        while True:
            chunk = await queue.get()
            if chunk is None:
                return
            yield chunk

    async def write(self, data: bytes) -> None:
        # TODO: `spawn_exact(..., stdin=)` writes text once and then closes stdin.
        # The process handle has no documented method that writes stdin later.
        # Terminals can accept input, but they are a shell session, not this argv.
        raise SandboxError(
            "the tangle runtime cannot write to a running process stdin; "
            "the documented process API accepts stdin only at spawn"
        )

    async def wait(self) -> int:
        if self._exit is None:
            self._exit = await self._process.wait()
            await self._pump
        return self._exit

    async def poll(self) -> int | None:
        status = await self._process.status()
        if status.running:
            return None
        return status.exit_code

    async def terminate(self) -> None:
        await self._process.kill("SIGTERM", tree=True)

    async def kill(self) -> None:
        await self._process.kill("SIGKILL", tree=True)


class TangleBackend(RuntimeBackend):
    """A remote Tangle sandbox reached through the `tangle-sandbox` SDK."""

    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = True
    SUPPORTS_MEMORY_LIMIT: ClassVar[bool] = True
    SUPPORTS_DISK_LIMIT: ClassVar[bool] = True

    def __init__(self, config: TangleConfig, name: str | None = None) -> None:
        super().__init__(name)
        self.config = config.model_copy(update={"workdir": config.workdir or "/app"})
        self.info = TangleRuntimeInfo(**self.config.model_dump())
        self._client: Any = None
        self._box: Any = None

    def _target(self, path: str) -> str:
        if path.startswith("/"):
            return path
        return f"{self.config.workdir.rstrip('/')}/{path}"

    async def start(self) -> None:
        sdk = _import_sdk()
        if not os.environ.get("TANGLE_API_KEY"):
            raise SandboxError("the tangle runtime needs TANGLE_API_KEY")
        if self.config.runtime == "firecracker" and "@sha256:" not in self.config.image:
            raise SandboxError(
                "the tangle firecracker runtime needs an image pinned by "
                "repository@sha256"
            )
        self._client = _lease_client(self.config.base_url)
        try:
            options = sdk.CreateSandboxOptions(
                name=self.name,
                environment=self.config.image,
                runtime=self.config.runtime,
                agent=False,
                resources=_resources(self.config, sdk),
                idle_timeout_seconds=(
                    None
                    if self.config.idle_timeout is None
                    else int(self.config.idle_timeout)
                ),
                max_lifetime_seconds=(
                    None
                    if self.config.max_lifetime is None
                    else int(self.config.max_lifetime)
                ),
                max_spend_usd=self.config.max_spend_usd,
                egress_policy=sdk.EgressPolicy(mode="open"),
                metadata={"verifiers": self.name},
            )
            try:
                self._box = await self._client.create(options)
            except Exception as error:
                resource_id = getattr(error, "resource_id", None)
                if resource_id:
                    self.info.id = resource_id
                    with contextlib.suppress(Exception):
                        created = await self._client.get(resource_id)
                        if created is not None:
                            await created.delete(until="deleted")
                raise SandboxError(
                    f"tangle sandbox provisioning failed: {error}"
                ) from error
            self.info.id = self._box.id
            made = await self.run(
                self.bind(),
                ["mkdir", "-p", self.config.workdir],
                {},
            )
            if made.exit_code:
                raise SandboxError(
                    "tangle workdir setup failed: "
                    f"{made.stderr.strip() or made.stdout.strip()}"
                )
        except Exception:
            if self._box is not None:
                with contextlib.suppress(Exception):
                    await self._box.delete(until="deleted")
                self._box = None
            if self._client is not None:
                await _release_client(self._client)
                self._client = None
            raise
        logger.debug(
            "Started tangle runtime %s image=%s", self.info.id, self.config.image
        )

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        if self._box is None:
            raise SandboxError("the tangle runtime is not started")
        sdk = _import_sdk()
        config = network or self.config
        if routes is not None and not self.network_restricted and network is None:
            return
        policy = egress_policy(
            config if isinstance(config, NetworkPolicyConfig) else self.config,
            routes,
            sdk,
        )
        try:
            await self._box.egress_update(policy)
        except Exception as error:
            raise SandboxError(f"tangle egress policy failed: {error}") from error

    async def run(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> ProgramResult:
        process = await self._spawn(runtime, argv, env, stdin="")
        try:
            stdout, stderr, exit_code = await asyncio.gather(
                _drain(process.stdout), _drain(process.stderr), process.wait()
            )
        except BaseException:
            with contextlib.suppress(Exception):
                await process.kill()
            raise
        return ProgramResult(
            exit_code, stdout.decode(errors="replace"), stderr.decode(errors="replace")
        )

    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        return await self._spawn(runtime, argv, env, stdin=None)

    async def _spawn(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        stdin: str | None,
    ) -> TangleProcess:
        if self._box is None:
            raise SandboxError("the tangle runtime is not started")
        if not argv:
            raise SandboxError("tangle exec needs a command")
        try:
            process = await self._box.process.spawn_exact(
                argv[0],
                argv[1:],
                cwd=self.config.workdir,
                env=runtime.process_env(env),
                stdin=stdin,
            )
        except Exception as error:
            raise SandboxError(f"tangle exec failed: {error}") from error
        return TangleProcess(process)

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        if self._box is None:
            raise SandboxError("the tangle runtime is not started")
        import shlex

        target = self._target(log)
        command = (
            f"mkdir -p {shlex.quote(str(target.rsplit('/', 1)[0] or '.'))} && "
            f"exec {shlex.join(argv)} > {shlex.quote(target)} 2>&1 < /dev/null"
        )
        try:
            await self._box.process.spawn(
                command,
                cwd=self.config.workdir,
                env=runtime.process_env(env),
            )
        except Exception as error:
            raise SandboxError(f"tangle background launch failed: {error}") from error

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        if self._box is None:
            raise SandboxError("the tangle runtime is not started")
        target = self._target(path)
        try:
            data = await self._box.fs.download(target)
        except Exception as error:
            raise SandboxError(f"read {path!r}: {error}") from error
        if not isinstance(data, (bytes, bytearray)):
            raise SandboxError(f"read {path!r}: download did not return bytes")
        payload = bytes(data)
        # TODO: `fs.download` has no documented max_bytes argument, so the limit is
        # checked after the full file is transferred.
        if max_bytes is not None and len(payload) > max_bytes:
            raise SandboxError(f"read {path!r}: file exceeds {max_bytes} bytes")
        return payload

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        if self._box is None:
            raise SandboxError("the tangle runtime is not started")
        target = self._target(path)
        parent = target.rsplit("/", 1)[0]
        try:
            if parent:
                await self._box.fs.mkdir(parent, recursive=True)
            await self._box.fs.upload_data(target, data)
        except Exception as error:
            raise SandboxError(f"write {path!r}: {error}") from error

    async def teardown(self) -> None:
        box, self._box = self._box, None
        client, self._client = self._client, None
        try:
            for process in self._background:
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(5):
                        await process.kill()
                        await process.wait()
            self._background.clear()
            if box is not None and not self.info.borrowed:
                try:
                    await box.delete(until="deleted")
                except Exception as error:  # noqa: BLE001 - provider teardown is best-effort
                    logger.warning(
                        "Failed to delete tangle runtime %s - %s: %s",
                        self.info.id,
                        type(error).__name__,
                        error,
                    )
        finally:
            if client is not None:
                await _release_client(client)

    def cleanup(self) -> None:
        if self.info.id is None or self.info.borrowed:
            return
        try:
            sdk = _import_sdk()
            client = sdk.Sandbox(
                **({"base_url": self.config.base_url} if self.config.base_url else {})
            )
            try:
                box = client.get(self.info.id)
                if box is not None:
                    box.delete()
            finally:
                client.close()
        except Exception:  # noqa: BLE001 - atexit cleanup is best-effort
            return

    async def verify_stopped(self) -> None:
        if not self.stopped or self.info.borrowed:
            raise SandboxError(
                "cannot confirm termination of a live or borrowed sandbox"
            )
        if self.info.id is None:
            return
        client = _lease_client(self.config.base_url)
        try:
            box = await client.get(self.info.id)
            if box is None:
                return
            status = getattr(box.status, "value", box.status)
            if status == "deleted":
                return
            raise SandboxError(f"tangle sandbox {self.info.id} is still {status}")
        except SandboxError:
            raise
        except Exception as error:
            raise SandboxError(
                "could not confirm Tangle sandbox termination"
            ) from error
        finally:
            await _release_client(client)


async def _drain(stream: AsyncIterator[bytes]) -> bytes:
    return b"".join([chunk async for chunk in stream])
