# parallax-lean

**Version 0.2.0** — Formal verification and neuro-symbolic co-design for streaming 3D perception, runtime safety shielding, and closed-loop robotics in **Lean 4.36**, **JAX**, **PyTorch**, and **MuJoCo 4.1**.

- **Technical Paper (v0.2.0):** [paper/parallax_lean.pdf](paper/parallax_lean.pdf) ([LaTeX source](paper/parallax_lean.tex))
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **Contributing:** [AGENTS.md](AGENTS.md)
- **License:** [MIT](LICENSE)

## What's Inside

1. **Lean 4.36 Formal Proofs (`GCTAxioms.lean`, `Axioms/*.lean`):**
   - **Streaming 3D Perception Audit (`GCTAxioms.lean`, `Axioms/GCTAudit.lean`):** Machine-checked refutations and constructive resolutions for 4 scaling gaps in streaming 3D transformers, instantiated as our **Verified-GCT** case study on `Robbyant/lingbot-map`: $O(T)$ KV growth, near-wall $1/s$ gradient blowup, bidirectional-vs-causal window shift, and temporal Video-RoPE loop/horizon crashes.
   - **2D & 3D Legged Robotics Co-Design (`Axioms/CoDesign.lean`, `Axioms/Coupled.lean`, `Axioms/MultiLink.lean`, `Axioms/Biped3Link.lean`, `Axioms/Biped3D.lean`, `Axioms/Coupled3D.lean`, `Axioms/Quadruped3D.lean`):** Perception-aware adaptive gain scheduling $k_p(\varepsilon) = k_{p,0}/(1 + \beta\varepsilon)$, actuator torque-speed envelopes, 3D Coulomb & icy friction cones, active ankle ZMP / capture-point push arrest, lift-first stair clearance, foothold/overhang barriers, and Poincaré contraction.
   - **Policy-Agnostic Runtime Safety Shields & Edge Primitives (`Axioms/VerifiedShield.lean`, `Axioms/EdgeMapping.lean`, `Axioms/InferenceCache.lean`, `Axioms/TelemetryAudit.lean`):** Minimally invasive box, rate+saturation, CBF trunk-tilt, blackout isolation, zero-$k_p$-mutation fixed-PD joint-target ($q_{\text{des}}$) torque-headroom shields, monotone latched-fallen dissipation, $O(1)$ edge VRAM budgets, batched multi-camera Lipschitz staleness bounds, and monotone run-audit contracts.
   - **Promoted Macro-Axioms (`Axioms/Discovered.lean`):** Kernel-verified elites promoted by the Parallax co-design gym across all 12 tracks (including `Discovered.QuadrupedParkourVerifiedChampion`, `Discovered.VerifiedShieldChampion`, and `Discovered.Biped3DClimbVerifiedChampion`).
2. **Verified Streaming 3D Implementations & Edge Primitives:**
   - Static-shape differentiable multi-layer JAX streaming transformer (`gct_verified_jax.py`, `benchmark_verified_gct.py`) and drop-in PyTorch `verified_mode=True` patch for `Robbyant/lingbot-map` (`lingbot_verified_patch.py`, `scripts/eval_tum_rgbd.py`, `scripts/finetune_lingbot_lora.py`, `scripts/modal_lingbot_gpu.py`).
   - Hardware-agnostic edge deployment modules: fixed-PD `q_des` shield + closed-loop ONNX wrapper (`onnx_shield_harness.py`), $O(1)$ VRAM-budgeted world-frame metric mapper (`streaming_world_mapper.py`), batched multi-camera encoder & bounded-staleness embedding cache (`multicam_inference_cache.py`), and schema-configurable telemetry run auditor (`run_audit.py`).
3. **Parallax Neuro-Symbolic Co-Design Gym (`orchestrator.py`, `gym_polish.py`, `verify.py`, `archive.py`, `promote.py`):**
   - Warm `lean --server` LSP verification + warm JAX/MuJoCo falsification across 12 tracks (`gct`, `codesign`, `coupled`, `multilink`, `biped`, `biped3d`, `coupled3d`, `quadruped3d`, `quadruped_climb`, `quadruped_parkour`, `verified_shield`, `biped3d_climb`), with SHA-256 axiom integrity checks, authoritative Lean-to-sim extraction (`lean_extract.py`), Lean-reverified continuous pattern-search polish (`--polish`), and elite-triggered live `64×80` occluded depth-camera screening (`--camera-screen`).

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

## AI-Assisted Development & Verification

This repository — including its Lean 4 formal proofs, differentiable JAX/PyTorch implementations, MuJoCo benchmarks, and technical paper — was built with AI assistance using **Google Antigravity** (powered by **Neon**) for research orchestration and software engineering, alongside [Marin](https://marin.io) (`fabric.marin.io`, `kimi-k3.1-pro-abliterated` and `deepseek-v4.1-flash-1017`) for inner-loop Lean 4 proof repair and MAP-Elites discovery (see [ANTIGRAVITY.md](ANTIGRAVITY.md)).

AI-generated artifacts are never trusted on faith: every theorem in `GCTAxioms.lean` and `Axioms/*.lean` is independently machine-checked by the **Lean 4.36 kernel** with zero `sorry`s and zero custom axioms, simulator configs are reconciled against Lean-declared constants via `lean_extract.py`, and all empirical benchmarks are backed by reproducible scripts.

## Citation

If you use `parallax-lean` or its formal proofs in your work, please cite it (also available via [CITATION.cff](CITATION.cff) / GitHub's **Cite this repository** button):

```bibtex
@software{Kumar_Parallax-Lean_Formally_Verified_2026,
  author  = {Kumar, Abhay},
  license = {MIT},
  month   = dec,
  title   = {{Parallax-Lean: Formally Verified Streaming 3D Perception and Closed-Loop Robotics Co-Design}},
  url     = {https://github.com/abhay/parallax-lean},
  version = {0.2.0},
  year    = {2026}
}
```

## Acknowledgments

- Thanks to the [Marin](https://marin.io) team for providing free serverless inference (`fabric.marin.io`) powering the multi-agent discovery and Lean 4 proof-repair sweeps.
- Live 1.16B NVIDIA H100 GPU evaluations and LoRA runs were executed using [Modal](https://modal.com) (independent paid compute; not sponsored).
