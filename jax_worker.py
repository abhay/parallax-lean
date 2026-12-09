"""Persistent warm JAX evaluator worker and thread-safe pool.

Keeps JAX + XLA JIT compilations warm across evaluations so each GCT Red-Team
or Co-Design rollout runs in tens of milliseconds instead of paying cold import
and JIT startup on every step.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _worker_main() -> None:
    """Stdio JSON-lines loop executed inside each warm child process."""
    workspace = Path(__file__).resolve().parent
    cache_dir = workspace / ".jax_cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(cache_dir))

    import falsify_codesign
    import falsify_gct

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            track = req.get("track", "gct")
            cfg = dict(req.get("config") or {})
            adversarial = bool(req.get("adversarial", False))
            red_team = bool(req.get("red_team", False))

            if track == "gct":
                if red_team:
                    result = falsify_gct.run_red_team_search(cfg)
                elif adversarial:
                    result = falsify_gct.run_adversarial_suite(cfg)
                else:
                    result = falsify_gct.simulate_gca_trajectory(cfg)
            elif track == "codesign":
                if adversarial:
                    result = falsify_codesign.run_adversarial_suite(cfg)
                else:
                    result = falsify_codesign.simulate_codesign_rollouts(cfg)
            elif track == "coupled":
                import falsify_coupled

                if adversarial:
                    result = falsify_coupled.run_adversarial_suite(cfg)
                else:
                    result = falsify_coupled.simulate_coupled_rollouts(cfg)
            elif track == "multilink":
                import falsify_multilink

                if adversarial:
                    result = falsify_multilink.run_adversarial_suite(cfg)
                else:
                    result = falsify_multilink.simulate_multilink_rollouts(cfg)
            elif track == "biped":
                import falsify_biped_mujoco

                if adversarial:
                    result = falsify_biped_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_biped_mujoco.simulate_biped_mujoco(cfg)
            elif track == "biped3d":
                import falsify_biped3d_mujoco

                if adversarial:
                    result = falsify_biped3d_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_biped3d_mujoco.simulate_biped3d_mujoco(cfg)
            elif track == "coupled3d":
                import falsify_coupled3d_mujoco

                if adversarial:
                    result = falsify_coupled3d_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_coupled3d_mujoco.simulate_coupled3d_mujoco(cfg)
            elif track == "quadruped3d":
                import falsify_quadruped3d_mujoco

                if adversarial:
                    result = falsify_quadruped3d_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_quadruped3d_mujoco.simulate_quadruped3d_mujoco(cfg)
            elif track == "quadruped_climb":
                import falsify_quadruped_climb_mujoco

                if adversarial:
                    result = falsify_quadruped_climb_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_quadruped_climb_mujoco.simulate_quadruped_climb_mujoco(cfg)
            elif track == "quadruped_parkour":
                import falsify_quadruped_parkour_mujoco

                if adversarial:
                    result = falsify_quadruped_parkour_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_quadruped_parkour_mujoco.simulate_quadruped_parkour_mujoco(cfg)
            elif track == "verified_shield":
                import falsify_verified_shield_mujoco

                if adversarial:
                    result = falsify_verified_shield_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_verified_shield_mujoco.simulate_verified_shield_mujoco(cfg)
            elif track == "biped3d_climb":
                import falsify_biped3d_climb_mujoco

                if adversarial:
                    result = falsify_biped3d_climb_mujoco.run_adversarial_suite(cfg)
                else:
                    result = falsify_biped3d_climb_mujoco.simulate_biped3d_climb_mujoco(cfg)
            else:
                raise ValueError(f"Unsupported track {track!r}")

            response = {"ok": True, "result": result}
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}

        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


class JaxWorkerProcess:
    """Single persistent JAX evaluator subprocess communicating over JSON lines."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self._proc: subprocess.Popen[str] | None = None
        self._resp_queue: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None

    def _start(self) -> None:
        self.close()
        self._resp_queue = queue.Queue()
        env = os.environ.copy()
        env.setdefault("JAX_COMPILATION_CACHE_DIR", str(self.workspace / ".jax_cache"))
        self._proc = subprocess.Popen(
            [sys.executable, str(self.workspace / "jax_worker.py")],
            cwd=self.workspace,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._resp_queue.put(line)
        except Exception:
            pass
        finally:
            self._resp_queue.put(None)

    def _ensure_started(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def evaluate(
        self,
        sim_cfg: dict[str, Any],
        *,
        track: str = "gct",
        adversarial: bool = False,
        red_team: bool = False,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None

        payload = json.dumps(
            {
                "track": track,
                "config": sim_cfg,
                "adversarial": adversarial,
                "red_team": red_team,
            }
        )
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()

        deadline = time.monotonic() + timeout_s
        remaining = max(0.01, deadline - time.monotonic())
        try:
            raw = self._resp_queue.get(timeout=remaining)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError(f"Warm JAX worker exceeded {timeout_s}s timeout.") from exc

        if raw is None:
            self.close()
            raise RuntimeError("Warm JAX worker exited unexpectedly.")

        resp = json.loads(raw)
        if not resp.get("ok"):
            raise RuntimeError(f"Warm JAX worker error: {resp.get('error', 'unknown error')}")
        return dict(resp["result"])

    def close(self) -> None:
        proc = self._proc
        self._proc = None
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


class JaxWorkerPool:
    """Thread-safe pool of warm `JaxWorkerProcess` instances."""

    def __init__(self, workspace: Path, *, max_workers: int = 2) -> None:
        self.workspace = workspace.resolve()
        self.max_workers = max(1, max_workers)
        self._pool: queue.Queue[JaxWorkerProcess] = queue.Queue()
        self._workers: list[JaxWorkerProcess] = []
        for _ in range(self.max_workers):
            worker = JaxWorkerProcess(self.workspace)
            self._workers.append(worker)
            self._pool.put(worker)

    def evaluate(
        self,
        sim_cfg: dict[str, Any],
        *,
        track: str = "gct",
        adversarial: bool = False,
        red_team: bool = False,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        worker = self._pool.get()
        try:
            return worker.evaluate(
                sim_cfg,
                track=track,
                adversarial=adversarial,
                red_team=red_team,
                timeout_s=timeout_s,
            )
        finally:
            self._pool.put(worker)

    def close(self) -> None:
        for worker in self._workers:
            worker.close()

    def __enter__(self) -> JaxWorkerPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


if __name__ == "__main__":
    _worker_main()
