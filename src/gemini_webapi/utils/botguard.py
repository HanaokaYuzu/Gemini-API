"""BotGuard sidecar provider for the WebChannel transport.

The BotGuard VM only runs reliably in a real browser context. This provider
starts ``botguard_sidecar.js`` (Playwright-core + Chrome) once per client and
asks it for a fresh snapshot per request over a JSON-lines pipe. Each client
gets its own sidecar process and browser context, backed by that client's
cookies; no Google API/build constants are shared between users.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import socket
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import msgspec
from curl_cffi.fingerprints import Fingerprint
from curl_cffi.requests import Session

from gemini_webapi.constants import Endpoint

from .logger import logger

_SIDECAR = Path(__file__).with_name("botguard_sidecar.js")
_LOCAL_UA_TIMEOUT = 2.0


def _probe_user_agent_once(impersonate: str | Fingerprint) -> str | None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    captured: list[str] = []

    def serve_once() -> None:
        try:
            listener.settimeout(_LOCAL_UA_TIMEOUT)
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(_LOCAL_UA_TIMEOUT)
                data = b""
                while b"\r\n\r\n" not in data and len(data) < 65536:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                for line in data.split(b"\r\n"):
                    if line.lower().startswith(b"user-agent:"):
                        captured.append(line.split(b":", 1)[1].strip().decode("latin-1"))
                        break
                with contextlib.suppress(OSError):
                    conn.sendall(
                        b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                    conn.shutdown(socket.SHUT_WR)
                    conn.settimeout(0.2)
                    while conn.recv(4096):
                        pass
        except OSError:
            return

    try:
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
        except OSError:
            return None
        port = listener.getsockname()[1]
        server_thread = threading.Thread(target=serve_once, daemon=True)
        server_thread.start()
        try:
            with Session(
                impersonate=impersonate,
                trust_env=False,
                verify=False,
                timeout=_LOCAL_UA_TIMEOUT,
            ) as session:
                session.get(f"http://127.0.0.1:{port}/")
        except Exception:
            return None
        server_thread.join(timeout=_LOCAL_UA_TIMEOUT)
        return captured[0] if captured else None
    finally:
        listener.close()


def _probe_user_agent(impersonate: str | Fingerprint) -> str | None:
    """Capture the exact default User-Agent curl_cffi sends for a profile.

    The native libcurl-impersonate profiles keep their default headers inside
    the native library, so asking a throwaway loopback server is the only way
    to stay byte-for-byte aligned with curl_cffi across browsers and versions.
    """
    for _ in range(3):
        if user_agent := _probe_user_agent_once(impersonate):
            return user_agent
    return None


@lru_cache(maxsize=64)
def _probe_string_user_agent(impersonate: str) -> str | None:
    return _probe_user_agent(impersonate)


def impersonated_user_agent(impersonate: object) -> str | None:
    """Return the exact curl_cffi default UA for any impersonation profile."""
    if isinstance(impersonate, str):
        return _probe_string_user_agent(impersonate) if impersonate else None
    if isinstance(impersonate, Fingerprint):
        return _probe_user_agent(impersonate)
    return None


def _normalize_node_path(node_path: str | None) -> str | None:
    """Accept either a node_modules directory or a project directory containing it."""
    if not node_path:
        return node_path
    path = Path(node_path).expanduser()
    nested = path / "node_modules"
    if path.name != "node_modules" and nested.is_dir():
        return str(nested)
    return str(path)


class BotGuardProvider:
    """Manage a long-lived Node/Playwright BotGuard sidecar."""

    def __init__(
        self,
        cookie_header: str,
        *,
        node_path: str | None = None,
        node: str | None = None,
        chrome_path: str | None = None,
        proxy: str | None = None,
        locale: str | None = None,
        timezone: str | None = None,
        user_agent: str | None = None,
        identity: object = None,
        verbose: bool = False,
        ready_timeout: float = 90.0,
        snapshot_timeout: float = 30.0,
    ) -> None:
        self.cookie_header = cookie_header
        self.identity = identity
        self._sidecar_cookie_header = cookie_header
        self.node_path = _normalize_node_path(node_path or os.getenv("GEMINI_BOTGUARD_NODE_PATH"))
        self.node = node or shutil.which("node")
        self.chrome_path = chrome_path or os.getenv("GEMINI_BOTGUARD_CHROME")
        self.proxy = proxy
        self.locale = locale
        self.timezone = timezone
        self.user_agent = user_agent
        self.page_url = str(Endpoint.INIT)
        self.verbose = verbose
        self.ready_timeout = ready_timeout
        self.snapshot_timeout = snapshot_timeout
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._ready = False
        self._counter = 0
        self._stderr_task: asyncio.Task | None = None

    @property
    def available(self) -> bool:
        return bool(self.node and _SIDECAR.is_file())

    async def start(self) -> None:
        """Start the sidecar and wait for its BotGuard VM to be ready."""
        async with self._start_lock:
            if self._process and self._process.returncode is None and self._ready:
                return
            if self._process is not None:
                await self._close_process()
            if not self.node:
                raise RuntimeError(
                    "Node.js is required for BotGuard. Install Node.js and ensure `node` is on PATH."
                )
            if not _SIDECAR.is_file():
                raise RuntimeError(f"BotGuard sidecar script not found: {_SIDECAR}")

            env = os.environ.copy()
            if self.chrome_path:
                env["GEMINI_BOTGUARD_CHROME"] = self.chrome_path
            if self.node_path:
                existing = env.get("NODE_PATH", "")
                env["NODE_PATH"] = (
                    f"{self.node_path}{os.pathsep}{existing}" if existing else self.node_path
                )

            self._process = await asyncio.create_subprocess_exec(
                self.node,
                str(_SIDECAR),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=sys.platform != "win32",
            )
            process = self._process
            self._stderr_task = asyncio.create_task(self._drain_stderr())
            assert process.stdin
            assert process.stdout
            init_message = {
                "method": "init",
                "cookie": self.cookie_header,
                "proxy": self.proxy or "",
                "url": self.page_url,
                "locale": self.locale or "",
                "timezone": self.timezone or "",
                "userAgent": self.user_agent or "",
            }
            try:
                process.stdin.write(msgspec.json.encode(init_message) + b"\n")
                await process.stdin.drain()
                line = await asyncio.wait_for(process.stdout.readline(), timeout=self.ready_timeout)
            except (TimeoutError, BrokenPipeError, ConnectionResetError):
                await self._close_process()
                raise RuntimeError("BotGuard sidecar did not become ready in time") from None

            if not line:
                await self._close_process()
                raise RuntimeError("BotGuard sidecar exited before becoming ready")
            try:
                payload = msgspec.json.decode(line)
            except msgspec.DecodeError:
                await self._close_process()
                raise RuntimeError(f"Invalid BotGuard sidecar response: {line[:200]!r}") from None

            if not payload.get("ready"):
                await self._close_process()
                raise RuntimeError(f"BotGuard sidecar failed to initialize: {payload.get('error')}")

            self._ready = True
            if self.verbose:
                logger.debug("BotGuard sidecar ready.")

    async def _drain_stderr(self) -> None:
        process = self._process
        if not process or not process.stderr:
            return
        while True:
            line = await process.stderr.readline()
            if not line:
                return
            if self.verbose:
                logger.debug(f"BotGuard sidecar: {line.decode(errors='replace').strip()}")

    async def snapshot(
        self,
        *,
        query_text: str = "",
        conversation_id: str = "",
        parent_request_id: str = "",
        parent_response_id: str = "",
        cookie_header: str | None = None,
    ) -> tuple[str, str]:
        """Return ``(botguard_response, botguard_salt)`` for one request."""
        async with self._lock:
            await self.start()
            process = self._process
            assert process
            assert process.stdin
            assert process.stdout
            self._counter += 1
            request_id = self._counter
            message: dict[str, Any] = {
                "id": request_id,
                "method": "snapshot",
                "queryText": query_text,
                "conversationId": conversation_id,
                "parentRequestId": parent_request_id,
                "parentResponseId": parent_response_id,
            }
            if cookie_header is not None:
                self.cookie_header = cookie_header
                if cookie_header != self._sidecar_cookie_header:
                    message["cookie"] = cookie_header
                    self._sidecar_cookie_header = cookie_header
            process.stdin.write(msgspec.json.encode(message) + b"\n")
            await process.stdin.drain()
            try:
                line = await asyncio.wait_for(
                    process.stdout.readline(), timeout=self.snapshot_timeout
                )
            except TimeoutError:
                await self.close()
                raise RuntimeError("BotGuard snapshot timed out") from None
            if not line:
                await self.close()
                raise RuntimeError("BotGuard sidecar exited during snapshot")
            payload: dict[str, Any] = msgspec.json.decode(line)
            if payload.get("error"):
                raise RuntimeError(f"BotGuard snapshot failed: {payload['error']}")
            response = payload.get("response")
            salt = payload.get("salt")
            if not isinstance(response, str) or not isinstance(salt, str):
                raise RuntimeError("BotGuard sidecar returned an invalid snapshot")
            return response, salt

    async def _kill_process(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        if sys.platform == "win32":
            # asyncio's process.kill() only kills the Node.exe process on
            # Windows; Chrome child processes launched by Playwright would be
            # left behind, so terminate the whole tree.
            with contextlib.suppress(Exception):
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/PID",
                    str(process.pid),
                    "/T",
                    "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), timeout=5)
        else:
            # The sidecar starts in its own session, so kill the whole process
            # group and take any Playwright Chrome children down with it.
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        if process.returncode is None:
            with contextlib.suppress(Exception):
                process.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(process.wait(), timeout=5)

    async def _close_process(self) -> None:
        self._ready = False
        process = self._process
        self._process = None
        stderr_task = self._stderr_task
        self._stderr_task = None
        if process and process.returncode is None:
            with contextlib.suppress(Exception):
                if process.stdin:
                    process.stdin.write(b'{"method":"close"}\n')
                    await process.stdin.drain()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except TimeoutError:
                await self._kill_process(process)
        if stderr_task:
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task

    async def close(self) -> None:
        async with self._start_lock:
            await self._close_process()
