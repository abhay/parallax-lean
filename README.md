# parallax-lean

Local neuro-symbolic **Lean 4 + JAX** research gym for auditing the Geometric Context Transformer (GCT) and co-designing formally verified perception-to-control robotics architectures.

## Layout

- [GCTAxioms.lean](GCTAxioms.lean) — Read-only first-principles GCT definitions, parallax coupling state, and formal audit theorems.
- [Axioms/CoDesign.lean](Axioms/CoDesign.lean) — Read-only robotics control & morphology co-design axioms (rigid links, elastic tendons, actuator torque-speed envelopes, friction cones, Lyapunov certificates).
- [Axioms/Discovered.lean](Axioms/Discovered.lean) — Target library where verified macro-axioms are promoted by the Meta-Supervisor.
- [Candidate.lean](Candidate.lean) & [CoDesignCandidate.lean](CoDesignCandidate.lean) — Agent-editable starter candidates for the `gct` and `codesign` tracks.
- [lean_extract.py](lean_extract.py) — Authoritative Lean↔JAX parameter extractor and config reconciler (Lean constants override proposed `sim_config` values).
- [falsify_gct.py](falsify_gct.py) — Continuous-parameter JAX trajectory falsifier and `jax.vmap` Red-Team counterexample searcher (`--adversarial`, `--red-team`).
- [falsify_codesign.py](falsify_codesign.py) — Vectorized JAX closed-loop stance-recovery rollout evaluator scoring Cost of Transport and recovery basin across payload/friction perturbations.
- [lean_worker.py](lean_worker.py) — Cached `LEAN_PATH` + direct `lean` invocation, `maxHeartbeats` bounding, and persistent `lean --server` LSP verifier pool (~260 ms warm checks).
- [jax_worker.py](jax_worker.py) — Persistent warm JAX evaluator worker pool with disk XLA cache (`.jax_cache/`, ~6–115 ms warm checks).
- [verify.py](verify.py) — Hard verification and anti-cheat gates (comment-aware static audit, SHA-256 axiom integrity check, warm Lean LSP / direct Lean kernel check, warm JAX runner).
- [archive.py](archive.py) — Multi-track SQLite MAP-Elites Quality-Diversity archive (`gct` and `codesign` behavioral grids, WAL-enabled for multi-process runs).
- [providers.py](providers.py) — Provider configs (`marin`, `inference`) with automatic role splitting and tiered Pro/Flash scheduling (secrets live in `.env`).
- [orchestrator.py](orchestrator.py) — Parallel async multi-track orchestrator (`--workers`, `--local-workers`, `--pro-ratio`, `--track`, `--red-team`, JAX pre-screening) routing LLM providers to Lean 4, JAX, `archive.db`, and `ledger.jsonl`.
- [promote.py](promote.py) — Meta-Supervisor review and safe Lean promotion utility into [Axioms/Discovered.lean](Axioms/Discovered.lean).
- [ANTIGRAVITY.md](ANTIGRAVITY.md) — Meta-Supervisor operating protocol.

## Quickstart

### 1. Build Lean 4 libraries

```bash
lake build
```

### 2. Sync Python environment

```bash
uv sync
```

### 3. Verify local Lean + JAX gates (no LLM endpoints required)

```bash
uv run python orchestrator.py --check-local --track gct --red-team
uv run python orchestrator.py --check-local --track codesign --adversarial
```

### 4. Run multi-agent discovery loop

Copy `.env.example` to `.env` and set the secret for the provider you want (`MARIN_API_KEY` or `INFERENCE_NET_API_KEY`). Provider URLs and available models live in [providers.py](providers.py); role splitting between Proposer and Proof-Repair Worker is automatic:

- `marin` (default) — splits `kimi-k3.1-pro-abliterated` (Proposer) and `deepseek-v4.1-flash-1017` (Proof-Repair) on `https://fabric.marin.io/v1`
- `inference` — uses `deepseek-v4.1-flash-1017` on `https://api.inference.net/v1`

```bash
cp .env.example .env
# Edit .env and add MARIN_API_KEY and/or INFERENCE_NET_API_KEY

# Track 1: GCT formal audit + Red-Team counterexample search (4 concurrent workers)
uv run python orchestrator.py --provider marin --track gct --red-team --workers 4 --steps 25

# Track 2: Control & morphology co-design
uv run python orchestrator.py --provider marin --track codesign --adversarial --workers 4 --steps 25
```

### 5. Meta-Review & Promote Verified Mechanisms

```bash
uv run python promote.py --report
uv run python promote.py --promote <niche_key> --dry-run
uv run python promote.py --promote <niche_key>
```

## Development Checks

```bash
lake build
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Performance & Future Optimizations

Wall-clock time per step is dominated by LLM inference (~85%), followed by cold Lean 4 import loading (~10–15%; the C++ kernel itself takes <50 ms) and cold JAX JIT startup when spawned per step. Python orchestration glue (`asyncio`, JSON, SQLite, static audit) is <5 ms/step (<0.01%), so rewriting the driver in Rust is intentionally deferred unless future phases require:

- High-throughput non-differentiable CPU contact physics outside JAX/XLA (e.g., millions of hybrid-impact rollouts where XLA dispatch overhead dominates and `jax.grad` is not needed).
- Multi-node / 1,000+ worker orchestration where Python process memory or GIL contention becomes measurable.

Implemented Python + Lean 4 throughput optimizations:

- **Orchestrator concurrency & scheduling:** Decoupled high-concurrency async I/O workers (`--workers`, default `8`) with a local CPU semaphore (`--local-workers`), tiered Flash/Pro proposer scheduling (`--pro-ratio`, default `0.2` with automatic Flash fallback on Pro timeouts), and fast JAX pre-screening before spending Lean proof-repair rounds on physically falsified candidates.
- **Warm JAX verification (`jax_worker.py`):** Persistent worker pool + `.jax_cache/` XLA compilation cache (~6 ms Co-Design adversarial / ~115 ms GCT 128-corner Red-Team once warm).
- **Warm Lean 4 verification (`lean_worker.py` + Lean 4.36 `module` system):** Cached `LEAN_PATH` + direct `lean` binary invocation, persistent `lean --server` LSP verifier pool (~260 ms warm checks vs. ~4–8s cold `lake env lean`), `maxHeartbeats` tactic bounds, and Lean 4.36 `module` headers across all axiom libraries.
