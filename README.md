# parallax-lean

Local neuro-symbolic **Lean 4 + JAX + Marin** research gym for auditing the Geometric Context Transformer (GCT) and co-designing formally verified perception-to-control robotics architectures.

## Layout

- [GCTAxioms.lean](GCTAxioms.lean) — Read-only first-principles GCT definitions, parallax coupling state, and formal audit theorems.
- [Axioms/CoDesign.lean](Axioms/CoDesign.lean) — Read-only robotics control & morphology co-design axioms (rigid links, elastic tendons, actuator torque-speed envelopes, friction cones, Lyapunov certificates).
- [Axioms/Discovered.lean](Axioms/Discovered.lean) — Target library where verified macro-axioms are promoted by the Meta-Supervisor.
- [Candidate.lean](Candidate.lean) — Agent-editable compositional design and Lean 4 proofs.
- [falsify_gct.py](falsify_gct.py) — JAX trajectory falsifier and Red-Team boundary scenario suite testing memory growth, anchor scale degeneracy, causal window mismatch, temporal RoPE loop drift, and parallax starvation.
- [verify.py](verify.py) — Hard verification and anti-cheat gates (comment-aware static audit, SHA-256 axiom integrity check, `lake env lean` kernel check, isolated JAX falsifier runner).
- [archive.py](archive.py) — SQLite MAP-Elites Quality-Diversity archive indexing verified candidates across `(complexity, memory_tier, ate_tier)` niches.
- [providers.py](providers.py) — Provider presets, base URLs, model IDs, and secret env-var mappings (secrets live in `.env`).
- [orchestrator.py](orchestrator.py) — Async blackboard loop connecting configured LLM providers to Lean 4, JAX, `archive.db`, and append-only `ledger.jsonl`.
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

### 3. Verify local Lean + JAX gates (no Marin endpoints required)

```bash
uv run python orchestrator.py --check-local
uv run python orchestrator.py --check-local --adversarial
```

### 4. Run multi-agent discovery loop

Copy `.env.example` to `.env` and set the secret for the provider you want (`MARIN_API_KEY` or `INFERENCE_NET_API_KEY`). Provider URLs and available models live in [providers.py](providers.py); role splitting between Proposer and Proof-Repair Worker is handled automatically based on each provider's available models:

- `marin` (default) — splits `kimi-k3.1-pro-abliterated` (Proposer) and `deepseek-v4.1-flash-1017` (Proof-Repair) on `https://fabric.marin.io/v1`
- `inference` — uses `deepseek-v4.1-flash-1017` on `https://api.inference.net/v1`

```bash
cp .env.example .env
# Edit .env and add MARIN_API_KEY and/or INFERENCE_NET_API_KEY

uv run python orchestrator.py --provider marin --steps 3 --adversarial
uv run python orchestrator.py --provider inference --steps 3 --adversarial
```

## Development Checks

```bash
lake build
uv run ruff check .
uv run pytest
```
