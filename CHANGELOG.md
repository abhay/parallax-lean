# Changelog

All notable changes to `parallax-lean` (Lean 4 proofs, JAX/PyTorch Verified-GCT implementations, MuJoCo/JAX co-design gym, and the versioned living technical paper [paper/verified_gct_and_codesign.pdf](paper/verified_gct_and_codesign.pdf)) are documented here.

Version numbers are kept strictly synchronized across `lakefile.toml`, `pyproject.toml`, `README.md`, `CHANGELOG.md`, and `\paperversion` in `paper/verified_gct_and_codesign.tex`.

## [0.1.0] - 2026-12-08

Initial public open-science release of `parallax-lean` and the merged living technical report (`v0.1.0`).

### Lean 4.36 Formal Libraries (`GCTAxioms`, `Axioms`)
- Added zero-`sorry`, zero-custom-axiom formal audit and constructive resolutions for 4 scaling gaps in Geometric Context Transformers (`GCTAxioms.lean`, `Axioms/GCTAudit.lean`): $O(T)$ KV growth, near-wall $1/s$ gradient blowup, bidirectional-vs-causal window shift, and temporal Video-RoPE loop/horizon crashes.
- Added closed-loop perception-to-control and morphology co-design libraries (`Axioms/CoDesign.lean`, `Axioms/Coupled.lean`, `Axioms/MultiLink.lean`, `Axioms/Biped3Link.lean`) proving adaptive gain scheduling $k_p(\varepsilon) = k_{p,0}/(1+\beta\varepsilon)$ uniform drift-torque caps, actuator torque-speed headroom preservation, 2-link hybrid-impact dissipation, and 3-link bipedal Poincaré contraction.
- Promoted MAP-Elites verified macro-axioms (`Axioms/Discovered.lean`), including `Discovered.HighCompactTight`, `Discovered.CodesignUltraMediumCompliant`, `Discovered.CoupledTightUltraCompact`, `Discovered.MultilinkUltraHighAdaptive`, and `Discovered.BipedUltraContractingAdaptive`.

### Verified-GCT Implementations & Live 1.16B H100 Benchmarks
- Added full differentiable multi-layer JAX streaming transformer (`gct_verified_jax.py`, `benchmark_verified_gct.py`) with static-shape $O(1)$ ring-bank KV caching (2,258 FPS under `jax.jit`, 18.2× eager speedup, 13.6× smaller KV cache at $T=512$, 93.9% vs. 5.2% 9,000-frame revisit share).
- Added drop-in PyTorch runtime patch (`lingbot_verified_patch.py`) and live NVIDIA H100 evaluation/LoRA scripts (`scripts/audit_lingbot_gpu.py`, `scripts/eval_tum_rgbd.py`, `scripts/finetune_lingbot_lora.py`, `scripts/modal_lingbot_gpu.py`) on `Robbyant/lingbot-map` (`lingbot-map.pt`):
  - Zero-shot `verified_mode=True` delivers +45.8% to +54.4% FPS, 66–82× fewer special KV tokens, and eliminates the $T=1024$ crash on both held-out `freiburg3_long_office_household` and unseen `freiburg2_pioneer_slam`.
  - Added multi-scene gauge-invariant $\mathrm{SE}(3)$ (rotation + translation + pairwise RPE) stride-1 LoRA training (`--mode multi-scene-se3`) and documented controlled ablations across gentle 150-step (-19.9% long-horizon ATE), stride-4 translation-only, and 3-scene short-window $\mathrm{SE}(3)$ regimes.

### Co-Design Gym, Packaging & Living Paper
- Added warm `lean --server` LSP verifier (`lean_worker.py`), warm JAX pool (`jax_worker.py`), authoritative Lean-to-sim extraction (`lean_extract.py`), MuJoCo 4.1 3-link biped track (`assets/biped_3link.xml`, `falsify_biped_mujoco.py`), and Marin multi-agent orchestrator (`orchestrator.py`).
- Merged the formal audit and streaming implementation manuscripts into the single versioned living paper `paper/verified_gct_and_codesign.tex` + tracked `paper/verified_gct_and_codesign.pdf` (`v0.1.0`), added MIT `LICENSE`, `AGENTS.md`, and simplified `README.md`.
