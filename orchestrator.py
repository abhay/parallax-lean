"""Multi-agent neuro-symbolic orchestrator routing LLM providers, Lean 4, and JAX."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI, BadRequestError

from archive import MAPElitesArchive
from providers import DEFAULT_PROVIDER, PROVIDERS, ProviderSpec
from verify import compute_axiom_hashes, run_jax_falsifier, run_lean_check

PROPOSER_SYSTEM_PROMPT = (
    "You are a formal robotics & 3D vision architect working on the Geometric Context Transformer "
    "(GCT) formal audit and morphology/control co-design gym. "
    "Sample parent mechanisms from the archive and apply categorical mutations "
    "(Add, Substitute, Crossover) to fix GCT failure modes: "
    "(1) unbounded O(T) per-frame KV memory growth, "
    "(2) near-wall anchor scale degeneracy, "
    "(3) train-inference bidirectional vs causal sliding-window mismatch, "
    "(4) temporal Video RoPE OOB degradation on long loops & parallax starvation. "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete Candidate.lean importing GCTAxioms with zero sorry or custom axioms), "
    "and 'sim_config' (dict using ONLY these falsify_gct.py keys: "
    "'use_spatial_rope': bool, 'use_anchor_refresh': bool, 'min_parallax_ctrl': bool, "
    "'causal_window_align': bool, 'bounded_memory': bool, 'k_window': int)."
)

PROVER_SYSTEM_PROMPT = (
    "Fix the Lean 4 proof errors in Candidate.lean. "
    "Output ONLY valid Lean 4 code with no prose. "
    "Do not use sorry, admit, native_decide, unsafe, or custom axioms, "
    "and do not weaken or alter theorem statements."
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
LEAN_FENCE_RE = re.compile(r"```(?:lean4?|)\s*\n(.*?)```", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```(?:json|)\s*\n(.*?)```", re.DOTALL)
REQUEST_TIMEOUT_S = 120.0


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
) -> dict[str, Any]:
    """Call Proposer with JSON mode, falling back if the endpoint rejects response_format."""
    try:
        resp = await client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=messages,  # type: ignore[arg-type]
        )
    except BadRequestError:
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
        )
    content = resp.choices[0].message.content or ""
    return extract_json_object(content)


async def step_iteration(
    step_id: int,
    cfg: OrchestratorConfig,
    client: AsyncOpenAI,
    archive: MAPElitesArchive,
    axiom_hashes: dict[str, str],
) -> dict[str, Any]:
    workspace = cfg.workspace
    ledger_path = workspace / "ledger.jsonl"
    candidate_path = workspace / "Candidate.lean"
    axioms = (workspace / "GCTAxioms.lean").read_text(encoding="utf-8")
    history_summary = load_recent_ledger(ledger_path)
    parents = archive.sample_parents(k=2)
    archive_summary = archive.format_summary()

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

    print(f"[Step {step_id}] Proposing via {cfg.provider}/{cfg.proposer_model}...", flush=True)
    try:
        proposal = await _request_proposal(
            client,
            cfg.proposer_model,
            [
                {"role": "system", "content": PROPOSER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Read-only GCTAxioms.lean:\n{axioms}\n\n"
                        f"MAP-Elites Archive:\n{archive_summary}\n\n"
                        f"Sampled Parents for Mutation/Crossover:\n{parent_block}\n\n"
                        f"Recent Ledger:\n{history_summary}"
                    ),
                },
            ],
        )
        hypothesis = str(proposal["hypothesis"])
        lean_code = extract_lean_code(str(proposal["lean_code"]))
        sim_config = dict(proposal.get("sim_config", {}))
    except Exception as exc:
        entry = {"step": step_id, "status": "PROPOSER_ERROR", "error": str(exc)[:500]}
        append_ledger(ledger_path, entry)
        print(f"[Step {step_id}] PROPOSER_ERROR -> {entry['error']}", flush=True)
        return entry

    candidate_path.write_text(lean_code, encoding="utf-8")

    lean_ok, diag = run_lean_check(workspace, expected_axiom_hashes=axiom_hashes)
    for repair_idx in range(1, cfg.repair_rounds + 1):
        if lean_ok:
            break
        print(
            f"[Step {step_id}] Lean repair {repair_idx}/{cfg.repair_rounds} "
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
                            f"Code:\n{candidate_path.read_text(encoding='utf-8')}\n\n"
                            f"Lean Diagnostic:\n{diag}"
                        ),
                    },
                ],
            )
            repaired = extract_lean_code(repair_resp.choices[0].message.content or "")
            candidate_path.write_text(repaired, encoding="utf-8")
            lean_ok, diag = run_lean_check(workspace, expected_axiom_hashes=axiom_hashes)
        except Exception as exc:
            diag = f"PROVER_ERROR: {exc}"
            break

    if not lean_ok:
        entry = {
            "step": step_id,
            "status": "LEAN_FAIL",
            "hypothesis": hypothesis,
            "error": diag[:500],
        }
    else:
        final_lean = candidate_path.read_text(encoding="utf-8")
        try:
            sim_res = run_jax_falsifier(sim_config, workspace, adversarial=cfg.adversarial)
        except Exception as exc:
            entry = {
                "step": step_id,
                "status": "SIM_ERROR",
                "hypothesis": hypothesis,
                "error": str(exc)[:500],
            }
        else:
            archived, niche_key = archive.upsert(
                step_id=step_id,
                hypothesis=hypothesis,
                lean_code=final_lean,
                sim_config=sim_config,
                sim_result=sim_res,
            )
            entry = {
                "step": step_id,
                "status": "VERIFIED" if sim_res["passed"] else "FALSIFIED_IN_SIM",
                "hypothesis": hypothesis,
                "sim_config": sim_config,
                "sim": sim_res,
                "niche": niche_key,
                "archived": archived,
            }

    append_ledger(ledger_path, entry)
    print(
        f"[Step {step_id}] {entry['status']} -> {entry.get('sim', entry.get('error', ''))}",
        flush=True,
    )
    return entry


def run_local_check(workspace: Path, *, adversarial: bool = False) -> int:
    """Validate local Lean kernel + JAX falsifier pipeline without calling LLM endpoints."""
    axiom_hashes = compute_axiom_hashes(workspace)
    lean_ok, diag = run_lean_check(workspace, expected_axiom_hashes=axiom_hashes)
    print(f"[Local Lean Gate] ok={lean_ok}")
    if not lean_ok:
        print(diag)
        return 1

    baseline = run_jax_falsifier({}, workspace, adversarial=adversarial)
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
    )
    print(f"[Local JAX Baseline] {json.dumps(baseline)}")
    print(f"[Local JAX Fixed]    {json.dumps(fixed)}")
    if baseline["passed"]:
        print("ERROR: baseline GCT unexpectedly passed falsification.")
        return 1
    if not fixed["passed"]:
        print("ERROR: fixed candidate failed falsification.")
        return 1
    return 0


def _resolve_secret(env_var: str) -> str:
    secret = os.environ.get(env_var, "").strip()
    if not secret:
        raise SystemExit(f"{env_var} is not set. Add it to .env (see .env.example).")
    return secret


def build_config(workspace: Path, args: argparse.Namespace) -> OrchestratorConfig:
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
    )


async def run_loop(cfg: OrchestratorConfig) -> None:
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

    for offset in range(cfg.steps):
        await step_iteration(
            step_id=start_step + offset,
            cfg=cfg,
            client=client,
            archive=archive,
            axiom_hashes=axiom_hashes,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GCT-Robotics neuro-symbolic gym orchestrator")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help="Provider name defined in providers.py (marin or inference)",
    )
    parser.add_argument("--steps", type=int, default=50, help="Number of discovery iterations")
    parser.add_argument("--repair-rounds", type=int, default=4, help="Max Lean repair loops")
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="Run Red-Team adversarial scenario suite in falsify_gct.py",
    )
    parser.add_argument(
        "--check-local",
        action="store_true",
        help="Verify local Lean + JAX gates without querying LLM endpoints",
    )
    parser.add_argument("--proposer-model", help="Override auto-selected proposer model")
    parser.add_argument("--prover-model", help="Override auto-selected prover model")
    return parser.parse_args()


def main() -> None:
    workspace = Path(__file__).resolve().parent
    load_dotenv(workspace / ".env")
    args = parse_args()

    if args.check_local:
        raise SystemExit(run_local_check(workspace, adversarial=args.adversarial))

    cfg = build_config(workspace, args)
    asyncio.run(run_loop(cfg))


if __name__ == "__main__":
    main()
