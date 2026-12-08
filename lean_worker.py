"""Warm Lean 4 verification via cached LEAN_PATH, direct `lean`, and `lean --server` LSP."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_HEARTBEATS = 200_000
IMPORT_LINE_RE = re.compile(r"^\s*(?:public\s+|meta\s+)*import\s+\S+")


@dataclass(frozen=True)
class LeanEnv:
    lean_bin: str
    lean_path: str
    env: dict[str, str]


_ENV_CACHE: dict[Path, LeanEnv] = {}
_ENV_LOCK = threading.Lock()


def resolve_lean_env(workspace: Path) -> LeanEnv:
    """Resolve `lean` executable and `LEAN_PATH` once via `lake env` and cache per workspace."""
    resolved = workspace.resolve()
    with _ENV_LOCK:
        cached = _ENV_CACHE.get(resolved)
        if cached is not None:
            return cached

    proc_path = subprocess.run(
        ["lake", "env", "printenv", "LEAN_PATH"],
        cwd=resolved,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc_path.returncode != 0:
        err = (proc_path.stdout + proc_path.stderr).strip()
        raise RuntimeError(f"Failed to resolve LEAN_PATH via lake env: {err}")
    lean_path = proc_path.stdout.strip()

    proc_bin = subprocess.run(
        ["lake", "env", "printenv", "PATH"],
        cwd=resolved,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    lake_sys_path = (
        proc_bin.stdout.strip() if proc_bin.returncode == 0 else os.environ.get("PATH", "")
    )
    lean_bin = shutil.which("lean", path=lake_sys_path) or shutil.which("lean")
    if not lean_bin:
        raise RuntimeError("Could not locate `lean` binary in lake environment PATH.")

    env = os.environ.copy()
    env["LEAN_PATH"] = lean_path
    if lake_sys_path:
        env["PATH"] = lake_sys_path

    lean_env = LeanEnv(lean_bin=lean_bin, lean_path=lean_path, env=env)
    with _ENV_LOCK:
        _ENV_CACHE[resolved] = lean_env
    return lean_env


def clear_lean_env_cache() -> None:
    with _ENV_LOCK:
        _ENV_CACHE.clear()


def inject_max_heartbeats(source: str, max_heartbeats: int | None) -> str:
    """Inject `set_option maxHeartbeats` immediately after leading import lines when absent."""
    if not max_heartbeats or "maxHeartbeats" in source:
        return source
    lines = source.splitlines(keepends=True)
    insert_at = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("--") or stripped == "module":
            insert_at = idx + 1
            continue
        if IMPORT_LINE_RE.match(line):
            insert_at = idx + 1
            continue
        break
    option_line = f"set_option maxHeartbeats {max_heartbeats}\n"
    return "".join(lines[:insert_at]) + option_line + "".join(lines[insert_at:])


def run_direct_lean(
    candidate_path: Path,
    workspace: Path,
    *,
    timeout_s: float = 45.0,
) -> tuple[bool, str]:
    """Check a Lean file directly via cached `LEAN_PATH` + `lean`, bypassing `lake env`."""
    try:
        lean_env = resolve_lean_env(workspace)
    except Exception as exc:
        return False, str(exc)

    try:
        proc = subprocess.run(
            [lean_env.lean_bin, str(candidate_path)],
            cwd=workspace,
            env=lean_env.env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"LEAN_TIMEOUT: kernel check exceeded {timeout_s}s."

    diag = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, diag


def _write_lsp_message(stream: Any, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stream.write(header + body)
    stream.flush()


def _read_lsp_message(stream: Any) -> dict[str, Any] | None:
    content_length: int | None = None
    while True:
        raw_line = stream.readline()
        if not raw_line:
            return None
        line = raw_line.decode("ascii", errors="replace").strip()
        if not line:
            break
        if line.lower().startswith("content-length:"):
            content_length = int(line.split(":", 1)[1].strip())
    if content_length is None:
        return None
    body = stream.read(content_length)
    if len(body) < content_length:
        return None
    return json.loads(body.decode("utf-8"))


class LeanServerWorker:
    """Persistent `lean --server` LSP worker keeping imported Mathlib `.olean`s warm in RAM."""

    def __init__(
        self,
        workspace: Path,
        *,
        worker_id: int = 0,
        max_heartbeats: int = DEFAULT_MAX_HEARTBEATS,
    ) -> None:
        self.workspace = workspace.resolve()
        self.worker_id = worker_id
        self.max_heartbeats = max_heartbeats
        self._uri = (self.workspace / f".lean_lsp_w{worker_id}.lean").as_uri()
        self._proc: subprocess.Popen[bytes] | None = None
        self._msg_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._version = 0
        self._opened = False
        self._next_req_id = 1

    def _start(self) -> None:
        self.close()
        lean_env = resolve_lean_env(self.workspace)
        self._msg_queue = queue.Queue()
        self._proc = subprocess.Popen(
            [lean_env.lean_bin, "--server"],
            cwd=self.workspace,
            env=lean_env.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._version = 0
        self._opened = False

        init_id = self._next_req_id
        self._next_req_id += 1
        assert self._proc.stdin is not None
        _write_lsp_message(
            self._proc.stdin,
            {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "processId": os.getpid(),
                    "rootUri": self.workspace.as_uri(),
                    "capabilities": {},
                },
            },
        )
        deadline = time.monotonic() + 20.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise RuntimeError("Lean LSP initialize timed out.")
            msg = self._msg_queue.get(timeout=remaining)
            if msg is None:
                self.close()
                raise RuntimeError("Lean LSP exited during initialize.")
            if msg.get("id") == init_id:
                break

        _write_lsp_message(
            self._proc.stdin,
            {"jsonrpc": "2.0", "method": "initialized", "params": {}},
        )

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                msg = _read_lsp_message(proc.stdout)
                if msg is None:
                    break
                self._msg_queue.put(msg)
        except Exception:
            pass
        finally:
            self._msg_queue.put(None)

    def _ensure_started(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def check_source(self, source: str, *, timeout_s: float = 35.0) -> tuple[bool, str]:
        """Elaborate and kernel-check Lean source inside the warm LSP worker."""
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None

        # Drain stale notifications before submitting the next version.
        while True:
            try:
                self._msg_queue.get_nowait()
            except queue.Empty:
                break

        bounded_source = inject_max_heartbeats(source, self.max_heartbeats)
        self._version += 1
        target_version = self._version

        if not self._opened:
            _write_lsp_message(
                self._proc.stdin,
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didOpen",
                    "params": {
                        "textDocument": {
                            "uri": self._uri,
                            "languageId": "lean4",
                            "version": target_version,
                            "text": bounded_source,
                        }
                    },
                },
            )
            self._opened = True
        else:
            _write_lsp_message(
                self._proc.stdin,
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didChange",
                    "params": {
                        "textDocument": {
                            "uri": self._uri,
                            "version": target_version,
                        },
                        "contentChanges": [{"text": bounded_source}],
                    },
                },
            )

        diagnostics: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout_s
        finished = False

        while not finished:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                return False, f"LEAN_TIMEOUT: warm LSP check exceeded {timeout_s}s."
            try:
                msg = self._msg_queue.get(timeout=remaining)
            except queue.Empty:
                self.close()
                return False, f"LEAN_TIMEOUT: warm LSP check exceeded {timeout_s}s."

            if msg is None:
                self.close()
                raise RuntimeError("Lean LSP server terminated unexpectedly.")

            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "textDocument/publishDiagnostics":
                if params.get("uri") == self._uri:
                    msg_version = params.get("version")
                    if msg_version is None or msg_version == target_version:
                        diagnostics = list(params.get("diagnostics") or [])
            elif method == "$/lean/fileProgress":
                text_doc = params.get("textDocument") or {}
                if text_doc.get("uri") == self._uri:
                    doc_version = text_doc.get("version")
                    if doc_version == target_version and params.get("processing") == []:
                        finished = True

        # Drain any publishDiagnostics queued immediately alongside fileProgress=[].
        drain_deadline = time.monotonic() + 0.05
        while True:
            rem = drain_deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                msg = self._msg_queue.get(timeout=rem)
            except queue.Empty:
                break
            if msg is None:
                break
            if msg.get("method") == "textDocument/publishDiagnostics":
                params = msg.get("params") or {}
                if params.get("uri") == self._uri:
                    msg_version = params.get("version")
                    if msg_version is None or msg_version == target_version:
                        diagnostics = list(params.get("diagnostics") or [])

        errors = [d for d in diagnostics if d.get("severity") == 1]
        if not errors:
            return True, ""

        lines = []
        for err in errors:
            start = (err.get("range") or {}).get("start") or {}
            line_no = int(start.get("line", 0)) + 1
            col_no = int(start.get("character", 0)) + 1
            lines.append(f"line {line_no}:{col_no}: error: {err.get('message', '').strip()}")
        return False, "\n".join(lines)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._opened = False
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)


class LeanVerifierPool:
    """Thread-safe pool of warm `LeanServerWorker` instances with direct-`lean` fallback."""

    def __init__(
        self,
        workspace: Path,
        *,
        max_workers: int = 2,
        max_heartbeats: int = DEFAULT_MAX_HEARTBEATS,
    ) -> None:
        self.workspace = workspace.resolve()
        self.max_workers = max(1, max_workers)
        self.max_heartbeats = max_heartbeats
        self._pool: queue.Queue[LeanServerWorker] = queue.Queue()
        self._workers: list[LeanServerWorker] = []
        for idx in range(self.max_workers):
            worker = LeanServerWorker(
                self.workspace,
                worker_id=idx,
                max_heartbeats=max_heartbeats,
            )
            self._workers.append(worker)
            self._pool.put(worker)

    def check_source(
        self,
        source: str,
        *,
        fallback_path: Path | None = None,
        timeout_s: float = 45.0,
    ) -> tuple[bool, str]:
        worker = self._pool.get()
        try:
            try:
                return worker.check_source(source, timeout_s=timeout_s)
            except Exception:
                worker.close()
                if fallback_path is not None and fallback_path.exists():
                    return run_direct_lean(fallback_path, self.workspace, timeout_s=timeout_s)
                raise
        finally:
            self._pool.put(worker)

    def close(self) -> None:
        for worker in self._workers:
            worker.close()

    def __enter__(self) -> LeanVerifierPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
