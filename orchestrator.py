"""Multi-agent neuro-symbolic orchestrator routing LLM providers, Lean 4, and JAX."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openai import APITimeoutError, AsyncOpenAI, BadRequestError

from archive import MAPElitesArchive
from providers import DEFAULT_PROVIDER, PROVIDERS, ProviderSpec
from verify import audit_lean_source, compute_axiom_hashes, run_jax_falsifier, run_lean_check

if TYPE_CHECKING:
    from jax_worker import JaxWorkerPool
    from lean_worker import LeanVerifierPool

_DEFAULT_RUN_LEAN_CHECK = run_lean_check
_DEFAULT_RUN_JAX_FALSIFIER = run_jax_falsifier

PROPOSER_SYSTEM_PROMPT = (
    "You are a formal robotics & 3D vision architect working on the Geometric Context Transformer "
    "(GCT) formal audit gym. "
    "Sample parent mechanisms from the archive and apply categorical mutations "
    "(Add, Substitute, Crossover) to fix GCT failure modes: "
    "(1) unbounded O(T) per-frame KV memory growth, "
    "(2) near-wall anchor scale degeneracy, "
    "(3) train-inference bidirectional vs causal sliding-window mismatch, "
    "(4) temporal Video RoPE OOB degradation on long loops & parallax starvation. "
    "Declare concrete Lean parameter `def`s matching the simulator schema "
    "(`k_window`, `compact_bank_cap`, `anchor_refresh_ratio`, `spatial_grid_cell_m`, "
    "`min_parallax_ratio`, `causal_window_align`) so the Lean proof is the source of truth "
    "reconciled into JAX simulation. "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete Candidate.lean importing GCTAxioms with zero sorry or custom axioms), "
    "and 'sim_config' (dict using falsify_gct.py keys: "
    "'use_spatial_rope': bool, 'use_anchor_refresh': bool, 'min_parallax_ctrl': bool, "
    "'causal_window_align': bool, 'bounded_memory': bool, 'k_window': int, "
    "'compact_bank_cap': int, 'anchor_refresh_ratio': float, 'spatial_grid_cell_m': float, "
    "'min_parallax_ratio': float)."
)

CODESIGN_PROPOSER_SYSTEM_PROMPT = (
    "You are a formal robotics morphology & control co-design architect. "
    "Sample parent designs from the archive and apply categorical mutations "
    "(Add, Substitute, Crossover) to jointly optimize rigid-body dynamics, parallel elastic "
    "tendon compliance, actuator torque-speed feasibility, unilateral Coulomb friction cones, "
    "and Lyapunov-stable energy-shaping / PD control. "
    "Declare concrete Lean parameter `def`s matching the simulator schema "
    "(`mass`, `length`, `inertia`, `k_t`, `c_t`, `q0`, `tau_max`, `omega_max`, `mu`, "
    "`kp`, `kd`, `energy_shaping_gain`) so the Lean proof is the source of truth "
    "reconciled into JAX simulation. "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete CoDesignCandidate.lean importing Axioms.CoDesign with zero sorry or "
    "custom axioms), "
    "and 'sim_config' (dict with keys: 'mass', 'length', 'inertia', 'k_t', 'c_t', 'q0', "
    "'tau_max', 'omega_max', 'mu', 'kp', 'kd', 'energy_shaping_gain')."
)

PROVER_SYSTEM_PROMPT = (
    "Fix the Lean 4 proof errors in the candidate file. "
    "Output ONLY valid Lean 4 code with no prose. "
    "Do not use sorry, admit, native_decide, unsafe, or custom axioms, "
    "and do not weaken or alter theorem statements."
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
LEAN_FENCE_RE = re.compile(r"```(?:lean4?|)\s*\n(.*?)```", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```(?:json|)\s*\n(.*?)```", re.DOTALL)
REQUEST_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class TrackSpec:
    name: str
    axiom_rel: str
    candidate_rel: str
    system_prompt: str


TRACK_SPECS: dict[str, TrackSpec] = {
    "gct": TrackSpec(
        name="gct",
        axiom_rel="GCTAxioms.lean",
        candidate_rel="Candidate.lean",
        system_prompt=PROPOSER_SYSTEM_PROMPT,
    ),
    "codesign": TrackSpec(
        name="codesign",
        axiom_rel="Axioms/CoDesign.lean",
        candidate_rel="CoDesignCandidate.lean",
        system_prompt=CODESIGN_PROPOSER_SYSTEM_PROMPT,
    ),
}

DEFAULT_CODESIGN_FIXED_CONFIG: dict[str, float] = {
    "mass": 2.0,
    "length": 0.5,
    "inertia": 0.6,
    "k_t": 15.0,
    "c_t": 2.5,
    "q0": 0.0,
    "tau_max": 12.0,
    "omega_max": 12.0,
    "mu": 0.7,
    "kp": 6.0,
    "kd": 2.0,
    "energy_shaping_gain": 0.1,
}


DEFAULT_LOCAL_WORKERS = min(4, os.cpu_count() or 4)


@dataclass(frozen=True)
class OrchestratorConfig:
    workspace: Path
    provider: str
    base_url: str
    api_key: str
    proposer_model: str
    prover_model: str
    steps: int = 50
    repair_rounds: int = 4
    adversarial: bool = False
    track: str = "gct"
    workers: int = 8
    local_workers: int = DEFAULT_LOCAL_WORKERS
    pro_ratio: float = 0.2
    proposer_override: str | None = None
    jax_first: bool = True
    use_warm_workers: bool = True
    red_team: bool = False


def get_track_spec(track: str) -> TrackSpec:
    """Look up track metadata or fail loudly on unknown track names."""
    if track not in TRACK_SPECS:
        raise ValueError(f"Unsupported track {track!r}; expected one of {sorted(TRACK_SPECS)}.")
    return TRACK_SPECS[track]


def reconcile_parameters(
    lean_source: str,
    proposed_config: dict[str, Any],
    *,
    track: str = "gct",
) -> tuple[dict[str, Any], list[str]]:
    """Reconcile proposed sim_config with Lean parameter defs via lean_extract when available."""
    try:
        from lean_extract import reconcile_sim_config
    except ImportError:
        return dict(proposed_config), []
    return reconcile_sim_config(lean_source, proposed_config, track=track)


def load_dotenv(env_path: Path, environ: dict[str, str] | None = None) -> None:
    """Populate environment variables from a .env file without overriding existing values."""
    if not env_path.exists():
        return
    target = os.environ if environ is None else environ
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in target:
            target[key] = value


def strip_think_blocks(raw_response: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by reasoning models."""
    cleaned = THINK_BLOCK_RE.sub("", raw_response)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def extract_lean_code(raw_response: str) -> str:
    """Extract raw Lean 4 source from an LLM response that may include think tags or fences."""
    cleaned = strip_think_blocks(raw_response)
    match = LEAN_FENCE_RE.search(cleaned)
    if match:
        return match.group(1).strip() + "\n"
    cleaned = cleaned.strip("`").strip()
    for prefix in ("lean4\n", "lean\n"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.strip() + "\n"


def extract_json_object(raw_response: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating think blocks and markdown fences."""
    cleaned = strip_think_blocks(raw_response)
    candidates: list[str] = [cleaned]

    fence_match = JSON_FENCE_RE.search(cleaned)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    last_err: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not parse JSON object from proposer response: {last_err}")


def append_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def load_recent_ledger(ledger_path: Path, limit: int = 10) -> str:
    if not ledger_path.exists():
        return "No prior iterations."
    lines = ledger_path.read_text(encoding="utf-8").splitlines()[-limit:]
    return "\n".join(lines) if lines else "No prior iterations."


async def _request_proposal(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    fallback_model: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Call Proposer with JSON mode, falling back on unsupported response_format or timeout."""

    async def _call(target_model: str) -> dict[str, Any]:
        try:
            resp = await client.chat.completions.create(
                model=target_model,
                response_format={"type": "json_object"},
                messages=messages,  # type: ignore[arg-type]
            )
        except BadRequestError:
            resp = await client.chat.completions.create(
                model=target_model,
                messages=messages,  # type: ignore[arg-type]
            )
        content = resp.choices[0].message.content or ""
        return extract_json_object(content)

    try:
        return await _call(model), model
    except (APITimeoutError, TimeoutError):
        if fallback_model and fallback_model != model:
            return await _call(fallback_model), fallback_model
        raise


def _select_step_proposer(cfg: OrchestratorConfig, step_id: int) -> tuple[str, str | None]:
    spec = PROVIDERS.get(cfg.provider)
    if spec is None:
        return cfg.proposer_model, None
    return spec.select_proposer_for_step(
        step_id,
        pro_ratio=cfg.pro_ratio,
        proposer_override=cfg.proposer_override,
    )


async def _run_lean_gate(
    workspace: Path,
    scratch_rel: str,
    axiom_hashes: dict[str, str],
    *,
    local_sem: asyncio.Semaphore | None,
    lean_pool: LeanVerifierPool | None,
) -> tuple[bool, str]:
    kwargs: dict[str, Any] = {"expected_axiom_hashes": axiom_hashes}
    if lean_pool is not None:
        kwargs["lean_pool"] = lean_pool
    if local_sem is None:
        return await asyncio.to_thread(run_lean_check, workspace, scratch_rel, **kwargs)
    async with local_sem:
        return await asyncio.to_thread(run_lean_check, workspace, scratch_rel, **kwargs)


async def _run_jax_gate(
    sim_cfg: dict[str, Any],
    workspace: Path,
    *,
    adversarial: bool,
    track: str,
    red_team: bool,
    local_sem: asyncio.Semaphore | None,
    jax_pool: JaxWorkerPool | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "adversarial": adversarial,
        "track": track,
        "red_team": red_team,
    }
    if jax_pool is not None:
        kwargs["jax_pool"] = jax_pool
    if local_sem is None:
        return await asyncio.to_thread(run_jax_falsifier, sim_cfg, workspace, **kwargs)
    async with local_sem:
        return await asyncio.to_thread(run_jax_falsifier, sim_cfg, workspace, **kwargs)


async def step_iteration(
    step_id: int,
    cfg: OrchestratorConfig,
    client: AsyncOpenAI,
    archive: MAPElitesArchive,
    axiom_hashes: dict[str, str],
    *,
    worker_id: int = 0,
    state_lock: asyncio.Lock | None = None,
    local_sem: asyncio.Semaphore | None = None,
    lean_pool: LeanVerifierPool | None = None,
    jax_pool: JaxWorkerPool | None = None,
) -> dict[str, Any]:
    workspace = cfg.workspace
    track_spec = get_track_spec(cfg.track)
    lock = state_lock or asyncio.Lock()
    ledger_path = workspace / "ledger.jsonl"
    winner_path = workspace / track_spec.candidate_rel
    scratch_rel = f"Candidate_{cfg.track}_{os.getpid()}_w{worker_id}.lean"
    scratch_path = workspace / scratch_rel
    axioms = (workspace / track_spec.axiom_rel).read_text(encoding="utf-8")

    async with lock:
        history_summary = load_recent_ledger(ledger_path)
        parents = archive.sample_parents(k=2, track=cfg.track)
        archive_summary = archive.format_summary(track=cfg.track)

    parent_block = (
        json.dumps(
            [
                {
                    "niche": p["niche_key"],
                    "hypothesis": p["hypothesis"],
                    "sim_config": p["sim_config"],
                    "score": p["score"],
                }
                for p in parents
            ],
            indent=2,
        )
        if parents
        else "None yet"
    )

    proposer_model, fallback_model = _select_step_proposer(cfg, step_id)
    worker_tag = f"[Step {step_id}][W{worker_id}][{cfg.track}]"
    print(f"{worker_tag} Proposing via {cfg.provider}/{proposer_model}...", flush=True)
    try:
        proposal, used_model = await _request_proposal(
            client,
            proposer_model,
            [
                {"role": "system", "content": track_spec.system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Read-only {track_spec.axiom_rel}:\n{axioms}\n\n"
                        f"MAP-Elites Archive ({cfg.track}):\n{archive_summary}\n\n"
                        f"Sampled Parents for Mutation/Crossover:\n{parent_block}\n\n"
                        f"Recent Ledger:\n{history_summary}"
                    ),
                },
            ],
            fallback_model=fallback_model,
        )
        hypothesis = str(proposal["hypothesis"])
        lean_code = extract_lean_code(str(proposal["lean_code"]))
        sim_config = dict(proposal.get("sim_config", {}))
    except Exception as exc:
        entry = {
            "step": step_id,
            "track": cfg.track,
            "proposer_model": proposer_model,
            "status": "PROPOSER_ERROR",
            "error": str(exc)[:500],
        }
        async with lock:
            append_ledger(ledger_path, entry)
        print(f"{worker_tag} PROPOSER_ERROR -> {entry['error']}", flush=True)
        return entry

    try:
        scratch_path.write_text(lean_code, encoding="utf-8")

        pre_sim_res: dict[str, Any] | None = None
        pre_reconciled_cfg: dict[str, Any] | None = None
        pre_mismatches: list[str] = []

        if cfg.jax_first:
            ok_audit, _ = audit_lean_source(lean_code)
            if ok_audit:
                pre_reconciled_cfg, pre_mismatches = reconcile_parameters(
                    lean_code,
                    sim_config,
                    track=cfg.track,
                )
                try:
                    pre_sim_res = await _run_jax_gate(
                        pre_reconciled_cfg,
                        workspace,
                        adversarial=cfg.adversarial,
                        track=cfg.track,
                        red_team=cfg.red_team,
                        local_sem=local_sem,
                        jax_pool=jax_pool,
                    )
                except Exception:
                    pre_sim_res = None
                if pre_sim_res is not None and not pre_sim_res.get("passed", False):
                    entry = {
                        "step": step_id,
                        "track": cfg.track,
                        "proposer_model": used_model,
                        "status": "FALSIFIED_IN_SIM",
                        "hypothesis": hypothesis,
                        "sim_config": pre_reconciled_cfg,
                        "param_mismatches": pre_mismatches,
                        "sim": pre_sim_res,
                        "pre_screened": True,
                        "archived": False,
                    }
                    async with lock:
                        append_ledger(ledger_path, entry)
                    print(
                        f"{worker_tag} FALSIFIED_IN_SIM (pre-screen) -> {entry['sim']}",
                        flush=True,
                    )
                    return entry

        lean_ok, diag = await _run_lean_gate(
            workspace,
            scratch_rel,
            axiom_hashes,
            local_sem=local_sem,
            lean_pool=lean_pool,
        )
        for repair_idx in range(1, cfg.repair_rounds + 1):
            if lean_ok:
                break
            print(
                f"{worker_tag} Lean repair {repair_idx}/{cfg.repair_rounds} "
                f"via {cfg.provider}/{cfg.prover_model}...",
                flush=True,
            )
            try:
                repair_resp = await client.chat.completions.create(
                    model=cfg.prover_model,
                    messages=[
                        {"role": "system", "content": PROVER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Code:\n{scratch_path.read_text(encoding='utf-8')}\n\n"
                                f"Lean Diagnostic:\n{diag}"
                            ),
                        },
                    ],
                )
                repaired = extract_lean_code(repair_resp.choices[0].message.content or "")
                scratch_path.write_text(repaired, encoding="utf-8")
                lean_ok, diag = await _run_lean_gate(
                    workspace,
                    scratch_rel,
                    axiom_hashes,
                    local_sem=local_sem,
                    lean_pool=lean_pool,
                )
            except Exception as exc:
                diag = f"PROVER_ERROR: {exc}"
                break

        if not lean_ok:
            entry = {
                "step": step_id,
                "track": cfg.track,
                "proposer_model": used_model,
                "status": "LEAN_FAIL",
                "hypothesis": hypothesis,
                "error": diag[:500],
            }
            async with lock:
                append_ledger(ledger_path, entry)
        else:
            final_lean = scratch_path.read_text(encoding="utf-8")
            reconciled_cfg, param_mismatches = reconcile_parameters(
                final_lean,
                sim_config,
                track=cfg.track,
            )
            try:
                if pre_sim_res is not None and reconciled_cfg == pre_reconciled_cfg:
                    sim_res = pre_sim_res
                else:
                    sim_res = await _run_jax_gate(
                        reconciled_cfg,
                        workspace,
                        adversarial=cfg.adversarial,
                        track=cfg.track,
                        red_team=cfg.red_team,
                        local_sem=local_sem,
                        jax_pool=jax_pool,
                    )
            except Exception as exc:
                entry = {
                    "step": step_id,
                    "track": cfg.track,
                    "proposer_model": used_model,
                    "status": "SIM_ERROR",
                    "hypothesis": hypothesis,
                    "sim_config": reconciled_cfg,
                    "param_mismatches": param_mismatches,
                    "error": str(exc)[:500],
                }
                async with lock:
                    append_ledger(ledger_path, entry)
            else:
                async with lock:
                    archived, niche_key = archive.upsert(
                        step_id=step_id,
                        hypothesis=hypothesis,
                        lean_code=final_lean,
                        sim_config=reconciled_cfg,
                        sim_result=sim_res,
                        track=cfg.track,
                    )
                    if sim_res.get("passed", False):
                        winner_path.write_text(final_lean, encoding="utf-8")
                    entry = {
                        "step": step_id,
                        "track": cfg.track,
                        "proposer_model": used_model,
                        "status": "VERIFIED" if sim_res["passed"] else "FALSIFIED_IN_SIM",
                        "hypothesis": hypothesis,
                        "sim_config": reconciled_cfg,
                        "param_mismatches": param_mismatches,
                        "sim": sim_res,
                        "niche": niche_key,
                        "archived": archived,
                    }
                    append_ledger(ledger_path, entry)
    finally:
        scratch_path.unlink(missing_ok=True)

    print(
        f"{worker_tag} {entry['status']} -> {entry.get('sim', entry.get('error', ''))}",
        flush=True,
    )
    return entry


def run_local_check(
    workspace: Path,
    *,
    adversarial: bool = False,
    track: str = "gct",
    red_team: bool = False,
) -> int:
    """Validate local Lean kernel + JAX falsifier pipeline without calling LLM endpoints."""
    track_spec = get_track_spec(track)
    axiom_hashes = compute_axiom_hashes(workspace)
    lean_ok, diag = run_lean_check(
        workspace,
        track_spec.candidate_rel,
        expected_axiom_hashes=axiom_hashes,
    )
    print(f"[Local Lean Gate:{track}] ok={lean_ok}")
    if not lean_ok:
        print(diag)
        return 1

    if track == "gct":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="gct",
            red_team=red_team,
        )
        fixed = run_jax_falsifier(
            {
                "use_spatial_rope": True,
                "use_anchor_refresh": True,
                "min_parallax_ctrl": True,
                "causal_window_align": True,
                "bounded_memory": True,
            },
            workspace,
            adversarial=adversarial,
            track="gct",
            red_team=red_team,
        )
    else:
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="codesign",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_CODESIGN_FIXED_CONFIG,
            track="codesign",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="codesign",
        )

    print(f"[Local JAX Baseline:{track}] {json.dumps(baseline)}")
    print(f"[Local JAX Fixed:{track}]    {json.dumps(fixed)}")
    if baseline["passed"]:
        print(f"ERROR: baseline {track} unexpectedly passed falsification.")
        return 1
    if not fixed["passed"]:
        print(f"ERROR: fixed {track} candidate failed falsification.")
        return 1
    return 0


def _resolve_secret(env_var: str) -> str:
    secret = os.environ.get(env_var, "").strip()
    if not secret:
        raise SystemExit(f"{env_var} is not set. Add it to .env (see .env.example).")
    return secret


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return value


def _unit_ratio(raw: str) -> float:
    value = float(raw)
    if not (0.0 <= value <= 1.0):
        raise argparse.ArgumentTypeError("value must be between 0.0 and 1.0")
    return value


def build_config(workspace: Path, args: argparse.Namespace) -> OrchestratorConfig:
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.local_workers < 1:
        raise ValueError("--local-workers must be >= 1")
    get_track_spec(args.track)
    spec: ProviderSpec = PROVIDERS[args.provider]
    proposer_model, prover_model = spec.resolve_roles(
        proposer_override=args.proposer_model,
        prover_override=args.prover_model,
    )
    return OrchestratorConfig(
        workspace=workspace,
        provider=args.provider,
        base_url=spec.base_url,
        api_key=_resolve_secret(spec.api_key_env),
        proposer_model=proposer_model,
        prover_model=prover_model,
        steps=args.steps,
        repair_rounds=args.repair_rounds,
        adversarial=args.adversarial,
        track=args.track,
        workers=args.workers,
        local_workers=args.local_workers,
        pro_ratio=args.pro_ratio,
        proposer_override=args.proposer_model,
        jax_first=not args.no_jax_first,
        use_warm_workers=not args.no_warm_workers,
        red_team=args.red_team,
    )


async def run_loop(cfg: OrchestratorConfig) -> list[dict[str, Any]]:
    if cfg.workers < 1:
        raise ValueError("workers must be >= 1")
    if cfg.local_workers < 1:
        raise ValueError("local_workers must be >= 1")
    get_track_spec(cfg.track)

    axiom_hashes = compute_axiom_hashes(cfg.workspace)
    archive = MAPElitesArchive(cfg.workspace / "archive.db")
    client = AsyncOpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        timeout=REQUEST_TIMEOUT_S,
    )

    start_step = 1
    ledger_path = cfg.workspace / "ledger.jsonl"
    if ledger_path.exists():
        start_step = len(ledger_path.read_text(encoding="utf-8").splitlines()) + 1

    queue: asyncio.Queue[int] = asyncio.Queue()
    for offset in range(cfg.steps):
        queue.put_nowait(start_step + offset)

    state_lock = asyncio.Lock()
    local_sem = asyncio.Semaphore(cfg.local_workers)

    with ExitStack() as stack:
        lean_pool: LeanVerifierPool | None = None
        jax_pool: JaxWorkerPool | None = None
        if cfg.use_warm_workers and run_lean_check is _DEFAULT_RUN_LEAN_CHECK:
            from lean_worker import LeanVerifierPool as _LeanVerifierPool

            lean_pool = stack.enter_context(
                _LeanVerifierPool(cfg.workspace, max_workers=cfg.local_workers)
            )
        if cfg.use_warm_workers and run_jax_falsifier is _DEFAULT_RUN_JAX_FALSIFIER:
            from jax_worker import JaxWorkerPool as _JaxWorkerPool

            jax_pool = stack.enter_context(
                _JaxWorkerPool(cfg.workspace, max_workers=cfg.local_workers)
            )

        async def _worker(worker_id: int) -> list[dict[str, Any]]:
            entries: list[dict[str, Any]] = []
            while True:
                try:
                    step_id = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                try:
                    entry = await step_iteration(
                        step_id=step_id,
                        cfg=cfg,
                        client=client,
                        archive=archive,
                        axiom_hashes=axiom_hashes,
                        worker_id=worker_id,
                        state_lock=state_lock,
                        local_sem=local_sem,
                        lean_pool=lean_pool,
                        jax_pool=jax_pool,
                    )
                    entries.append(entry)
                finally:
                    queue.task_done()
            return entries

        try:
            worker_count = min(cfg.workers, cfg.steps)
            if worker_count <= 0:
                return []
            batches = await asyncio.gather(*(_worker(wid) for wid in range(worker_count)))
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                maybe_coro = close()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro

    all_entries = [entry for batch in batches for entry in batch]
    all_entries.sort(key=lambda item: int(item["step"]))
    return all_entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GCT-Robotics neuro-symbolic gym orchestrator")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help="Provider name defined in providers.py (marin or inference)",
    )
    parser.add_argument(
        "--track",
        choices=sorted(TRACK_SPECS),
        default="gct",
        help="Discovery track: gct (3D vision audit) or codesign (morphology/control)",
    )
    parser.add_argument("--steps", type=int, default=50, help="Number of discovery iterations")
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=8,
        help="Number of concurrent async LLM workers (>= 1)",
    )
    parser.add_argument(
        "--local-workers",
        type=_positive_int,
        default=DEFAULT_LOCAL_WORKERS,
        help="Max concurrent local Lean + JAX verification workers (>= 1)",
    )
    parser.add_argument(
        "--pro-ratio",
        type=_unit_ratio,
        default=0.2,
        help="Fraction of steps using the Pro proposer when Flash is also available (0.0..1.0)",
    )
    parser.add_argument("--repair-rounds", type=int, default=4, help="Max Lean repair loops")
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="Run adversarial scenario suite in the track falsifier",
    )
    parser.add_argument(
        "--red-team",
        action="store_true",
        help="Enable Red-Team adversarial search in falsify_gct.py (gct track)",
    )
    parser.add_argument(
        "--no-jax-first",
        action="store_true",
        help="Disable JAX pre-screening before Lean proof-repair",
    )
    parser.add_argument(
        "--no-warm-workers",
        action="store_true",
        help="Disable persistent warm Lean LSP and JAX worker pools",
    )
    parser.add_argument(
        "--check-local",
        action="store_true",
        help="Verify local Lean + JAX gates without querying LLM endpoints",
    )
    parser.add_argument("--proposer-model", help="Override auto-selected proposer model")
    parser.add_argument("--prover-model", help="Override auto-selected prover model")
    return parser.parse_args(argv)


def main() -> None:
    workspace = Path(__file__).resolve().parent
    load_dotenv(workspace / ".env")
    args = parse_args()

    if args.check_local:
        raise SystemExit(
            run_local_check(
                workspace,
                adversarial=args.adversarial,
                track=args.track,
                red_team=args.red_team,
            )
        )

    cfg = build_config(workspace, args)
    asyncio.run(run_loop(cfg))


if __name__ == "__main__":
    main()
