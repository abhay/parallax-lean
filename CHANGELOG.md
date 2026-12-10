# Changelog

All notable changes to `parallax-lean` (Lean 4 proofs, streaming 3D perception implementations, MuJoCo/JAX co-design gym, and the technical paper [paper/parallax_lean.pdf](paper/parallax_lean.pdf)) are documented here.

Version numbers are kept strictly synchronized across `lakefile.toml`, `pyproject.toml`, `CITATION.cff`, `README.md`, `CHANGELOG.md`, and `\paperversion` in `paper/parallax_lean.tex`.

## [0.2.0] - 2026-12-09

Expands `parallax-lean` to a 12-track 3D legged co-design gym with live occluded depth-camera screening, policy-agnostic Lean 4 runtime safety shields, and four hardware-agnostic edge deployment primitives, accompanied by the updated technical paper (`v0.2.0`).

### 3D Legged Co-Design, Live Depth-Cam Screening & Promoted Champions
- **`biped3d` & `coupled3d` (`Axioms/Biped3D.lean`, `Axioms/Coupled3D.lean`):** Added 12-DOF free-floating 3D bipedal walking, active 2-axis deadbanded ankle push arrest, ground-speed-matched zero-slip touchdown, 3-axis adaptive perception-drift caps, and Verified-GCT uneven-step coupling; promoted `Discovered.Biped3dPerfectDeadbandAdaptive` (100% 64/64 adversarial survival, CoT 0.0073) and `Discovered.Coupled3dRobustVerifiedWalker` (100% standard / 91.7% adversarial survival over 3.6 cm steps).
- **`quadruped3d`, `quadruped_climb` (v1–v3), & `quadruped_parkour` (`Axioms/Quadruped3D.lean`, `quad_depth_perception.py`):** Added 12-DOF quadruped diagonal trotting, L1-projected GRF friction cones, Trot↔3-Foot Static Crawl tall-ledge and two-step staircase climbing (`21–25 cm`), terrain-aligned ascent/descent pitch, riser edge-avoidance, and a 6-stone open-chasm (`-0.60 m`) + slippery-ice (`geom_priority=1`) parkour track with live `64×80` egocentric depth-camera perception under 42% edge-blanking occlusion; promoted `Discovered.Quadruped3dRobustVerifiedTrotter`, `Discovered.QuadrupedClimbV3StairChampion`, and `Discovered.QuadrupedParkourVerifiedChampion` (100% canyon clearance on both standard and live occluded depth-cam suites vs. 0% unpatched).
- **`verified_shield` & `biped3d_climb` (`Axioms/VerifiedShield.lean`, `Axioms/Biped3D.lean`):** Formalized policy-agnostic runtime safety shields (box, actuator rate+saturation, GRF friction-cone, foothold barrier, discrete-time CBF trunk-tilt invariance, and 12-DOF quadruped/biped blackout energy isolation) wrapping 2-layer MLP residual policies under OOD hallucination bursts; promoted `Discovered.VerifiedShieldChampion` (100% canyon clearance, 0 gap drops, 0 slew violations vs. 0% / 618 unshielded) and `Discovered.Biped3DClimbVerifiedChampion` (100% standard / 83.3% live occluded depth-cam stair clearance, 0 slew violations vs. 0% unshielded and 18.8% unpatched GCT).
- **Parallax Gym Engine Upgrades (`gym_polish.py`, `orchestrator.py`):** Added Lean-reverified continuous coordinate pattern-search polish (`--polish`) with automatic kernel rollback and an elite-triggered live MuJoCo `64×80` occluded depth-camera screening gate (`--camera-screen`).

### Edge Deployment Primitives for Fixed-PD RL & World-Frame Mapping
- **Fixed-PD `q_des` Shield & ONNX Harness (`Axioms/VerifiedShield.lean`, `onnx_shield_harness.py`):** Proved zero-`kp`-mutation fixed-PD joint-target torque-headroom & slew shields (`fixed_pd_qdes_torque_headroom`, `fixed_pd_qdes_rate_slew_safe`), monotone latched-fallen passive dissipation (`latched_fallen_passive_safe`), and map-confidence navigation velocity envelopes (`nav_velocity_envelope_from_map_uncertainty`), paired with a closed-loop ONNX/stateful policy harness.
- **Edge-Budgeted World-Frame Metric Mapper (`Axioms/EdgeMapping.lean`, `streaming_world_mapper.py`):** Proved hard $O(1)$ total edge memory budgets across infinite streaming horizons (`edge_vram_budget_invariant`), clamped time-invariant 360°/loop spatial RoPE phase (`spatial_grid_360_rope_phase_bounded`), and scale-floored 2.5D elevation bounds, backed by a rolling 2.5D traversability mapper.
- **Multi-Cam Batching & Bounded Embedding-Staleness Cache (`Axioms/InferenceCache.lean`, `multicam_inference_cache.py`):** Proved exact batched-vs-sequential multi-camera encoder equivalence, Lipschitz cached-embedding staleness bounds (`K_skip`), and amortized latency savings, paired with a 3-mode latency/parity profiler.
- **Reusable Telemetry Run Auditor (`Axioms/TelemetryAudit.lean`, `run_audit.py`):** Proved monotone torque-headroom alerting, camera-occlusion bounds, and sustained fall hysteresis, paired with a schema-configurable JSON/Markdown audit CLI.

### Documentation & Technical Paper
- Updated `paper/parallax_lean.tex` and recompiled tracked `paper/parallax_lean.pdf` (`v0.2.0`) with zero TeX layout warnings, adding 3D legged co-design, live depth-cam screening, runtime safety shield, and edge deployment sections and summary tables.
- Synchronized version `0.2.0` across `lakefile.toml`, `pyproject.toml`, `CITATION.cff`, `README.md`, `CHANGELOG.md`, and the technical paper.

## [0.1.0] - 2026-12-08

Initial public open-science release of `parallax-lean` and the unified technical paper (`v0.1.0`).

### Lean 4.36 Formal Libraries (`GCTAxioms`, `Axioms`)
- Added zero-`sorry`, zero-custom-axiom formal audit and constructive resolutions for 4 scaling gaps in Geometric Context Transformers (`GCTAxioms.lean`, `Axioms/GCTAudit.lean`): $O(T)$ KV growth, near-wall $1/s$ gradient blowup, bidirectional-vs-causal window shift, and temporal Video-RoPE loop/horizon crashes.
- Added closed-loop perception-to-control and morphology co-design libraries (`Axioms/CoDesign.lean`, `Axioms/Coupled.lean`, `Axioms/MultiLink.lean`, `Axioms/Biped3Link.lean`) proving adaptive gain scheduling $k_p(\varepsilon) = k_{p,0}/(1+\beta\varepsilon)$ uniform drift-torque caps, actuator torque-speed headroom preservation, 2-link hybrid-impact dissipation, and 3-link bipedal Poincaré contraction.
- Promoted MAP-Elites verified macro-axioms (`Axioms/Discovered.lean`), including `Discovered.HighCompactTight`, `Discovered.CodesignUltraMediumCompliant`, `Discovered.CoupledTightUltraCompact`, `Discovered.MultilinkUltraHighAdaptive`, and `Discovered.BipedUltraContractingAdaptive`.

### Verified-GCT Implementations & Live 1.16B H100 Benchmarks
- Added full differentiable multi-layer JAX streaming transformer (`gct_verified_jax.py`, `benchmark_verified_gct.py`) with static-shape $O(1)$ ring-bank KV caching (2,258 FPS under `jax.jit`, 18.2× eager speedup, 13.6× smaller KV cache at $T=512$, 93.9% vs. 5.2% 9,000-frame revisit share).
- Added drop-in PyTorch runtime patch (`lingbot_verified_patch.py`) and live NVIDIA H100 evaluation/LoRA scripts (`scripts/audit_lingbot_gpu.py`, `scripts/eval_tum_rgbd.py`, `scripts/finetune_lingbot_lora.py`, `scripts/modal_lingbot_gpu.py`) on `Robbyant/lingbot-map` (`lingbot-map.pt`):
  - Zero-shot `verified_mode=True` delivers +45.8% to +54.4% FPS, 66–82× fewer special KV tokens, and eliminates the $T=1024$ crash on both held-out `freiburg3_long_office_household` and unseen `freiburg2_pioneer_slam`.
  - Added multi-scene gauge-invariant $\mathrm{SE}(3)$ (rotation + translation + pairwise RPE) stride-1 LoRA training (`--mode multi-scene-se3`) and documented controlled ablations across gentle 150-step (-19.9% long-horizon ATE), stride-4 translation-only, and 3-scene short-window $\mathrm{SE}(3)$ regimes.

### Co-Design Gym, Packaging & Technical Paper
- Added warm `lean --server` LSP verifier (`lean_worker.py`), warm JAX pool (`jax_worker.py`), authoritative Lean-to-sim extraction (`lean_extract.py`), MuJoCo 4.1 3-link biped track (`assets/biped_3link.xml`, `falsify_biped_mujoco.py`), and Marin multi-agent orchestrator (`orchestrator.py`).
- Merged the formal audit and streaming implementation manuscripts into the unified technical paper `paper/parallax_lean.tex` + tracked `paper/parallax_lean.pdf` (`v0.1.0`), added MIT `LICENSE`, `AGENTS.md`, and simplified `README.md` with transparent AI-assisted development disclosures.
