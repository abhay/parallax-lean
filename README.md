# parallax-lean

**Version 0.1.0** — Formally audited streaming 3D perception (**Verified-GCT**) and perception-to-control robotics co-design in **Lean 4.36**, **JAX**, **PyTorch**, and **MuJoCo 4.1**.

- **Living Technical Paper (v0.1.0):** [paper/verified_gct_and_codesign.pdf](paper/verified_gct_and_codesign.pdf) ([LaTeX source](paper/verified_gct_and_codesign.tex))
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **Contributing:** [AGENTS.md](AGENTS.md)
- **License:** [MIT](LICENSE)

## What's Inside

1. **Lean 4.36 Formal Proofs (`GCTAxioms.lean`, `Axioms/*.lean`):**
   - `Axioms/GCTAudit.lean` — Machine-checked refutations and constructive resolutions for 4 scaling gaps in Geometric Context Transformers (`Robbyant/lingbot-map`): $O(T)$ KV growth, near-wall $1/s$ gradient blowup, bidirectional-vs-causal window shift, and temporal Video-RoPE loop/horizon crashes.
   - `Axioms/CoDesign.lean`, `Axioms/Coupled.lean`, `Axioms/MultiLink.lean`, `Axioms/Biped3Link.lean` — Perception-aware adaptive gain scheduling $k_p(\varepsilon) = k_{p,0}/(1 + \beta\varepsilon)$ with uniform drift-torque caps, actuator torque-speed envelopes, friction cones, 2-link hybrid-impact energy bounds, and 3-link bipedal Poincaré contraction.
   - `Axioms/Discovered.lean` — Promoted macro-axioms discovered by the MAP-Elites neuro-symbolic gym.
2. **Verified-GCT Implementations (`gct_verified_jax.py`, `lingbot_verified_patch.py`):**
   - Full differentiable multi-layer JAX streaming transformer with static-shape $O(1)$ spatially deduplicated ring-bank KV caching (`benchmark_verified_gct.py`).
   - Drop-in `verified_mode=True` PyTorch runtime patch and `SpatialGridWanRotaryPosEmbed` evaluated live on the 1.16B `Robbyant/lingbot-map` checkpoint (`scripts/eval_tum_rgbd.py`, `scripts/finetune_lingbot_lora.py`, `scripts/modal_lingbot_gpu.py`).
3. **Neuro-Symbolic Co-Design Gym (`orchestrator.py`, `verify.py`, `archive.py`, `promote.py`):**
   - Warm `lean --server` LSP verification + warm JAX/MuJoCo falsification across 5 tracks (`gct`, `codesign`, `coupled`, `multilink`, `biped`), with SHA-256 axiom integrity checks and authoritative Lean-to-sim parameter reconciliation (`lean_extract.py`).

## Quickstart

```bash
# 1. Build Lean 4.36 axiom libraries
lake build

# 2. Sync Python environment
uv sync

# 3. Verify local Lean + JAX + MuJoCo gates (no external LLM/GPU required)
uv run python orchestrator.py --check-local --track gct --red-team
uv run python orchestrator.py --check-local --track coupled --adversarial
uv run python benchmark_verified_gct.py

# 4. Run full lint and test checks
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

### Live 1.16B `Robbyant/lingbot-map` GPU Benchmarks (Modal H100)

```bash
uv run --with modal modal run scripts/modal_lingbot_gpu.py --mode eval-tum --max-frames 400
uv run --with modal modal run scripts/modal_lingbot_gpu.py --mode multi-scene-se3 --steps 300
```

### Multi-Agent Discovery Sweeps

Copy `.env.example` to `.env`, set `MARIN_API_KEY`, and run any track:

```bash
uv run python orchestrator.py --provider marin --track biped --adversarial --workers 12 --steps 12
uv run python promote.py --report
```

### Consuming `parallax-lean` as a Dependency

Downstream Lean 4 and Python projects can depend directly on `parallax-lean`:

```toml
# lakefile.toml
[[require]]
name = "parallax-lean"
git = "https://github.com/abhay/parallax-lean.git"
rev = "main"
```

```toml
# pyproject.toml (uv)
[tool.uv.sources]
parallax-lean = { git = "https://github.com/abhay/parallax-lean.git", rev = "main" }
```

## Acknowledgments

- Thanks to the [Marin](https://marin.io) team for providing free serverless inference (`fabric.marin.io`) powering the multi-agent discovery and Lean 4 proof-repair sweeps.
- Live 1.16B NVIDIA H100 GPU evaluations and LoRA runs were executed using [Modal](https://modal.com) (independent paid compute; not sponsored).
