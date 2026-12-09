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
from gym_polish import (
    apply_camera_screen_gate,
    polish_verified_candidate,
    run_camera_screen,
    should_trigger_camera_screen,
)
from providers import DEFAULT_PROVIDER, PROVIDERS, ProviderSpec
from verify import (
    audit_lean_source,
    compute_axiom_hashes,
    run_jax_falsifier,
    run_lean_check,
    strip_lean_comments,
)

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
    "Proof bar: you MUST prove at least one coupled dynamic stability or stiffness/torque-margin "
    "theorem linking your declared morphology, tendon, and controller parameters "
    "(e.g., effective stiffness margin `k_t + kp > 1.25 * mass * 9.81 * length`, "
    "or a closed-loop actuator torque-envelope bound under a non-zero perturbed state) "
    "— do NOT submit only rest-equilibrium identities and an uncoupled `V(x) = x^2` lemma. "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete CoDesignCandidate.lean importing Axioms.CoDesign with zero sorry or "
    "custom axioms), "
    "and 'sim_config' (dict with keys: 'mass', 'length', 'inertia', 'k_t', 'c_t', 'q0', "
    "'tau_max', 'omega_max', 'mu', 'kp', 'kd', 'energy_shaping_gain')."
)

COUPLED_PROPOSER_SYSTEM_PROMPT = (
    "You are a formal robotics perception-to-control architect working on the coupled "
    "GCT-to-CoDesign gym. "
    "Sample parent designs from the archive and apply categorical mutations "
    "(Add, Substitute, Crossover) to jointly certify bounded-memory 3D visual odometry "
    "(GCT perception) and compliant rigid-body tendon/PD control (Co-Design) under perception "
    "drift coupling into closed-loop actuation. "
    "Declare concrete Lean parameter `def`s matching the union of GCT and Co-Design simulator "
    "schemas (`k_window`, `compact_bank_cap`, `anchor_refresh_ratio`, `spatial_grid_cell_m`, "
    "`min_parallax_ratio`, `causal_window_align`, `mass`, `length`, `inertia`, `k_t`, `c_t`, "
    "`q0`, `tau_max`, `omega_max`, `mu`, `kp`, `kd`, `energy_shaping_gain`) so the Lean proof "
    "is the source of truth reconciled into JAX simulation. "
    "Prove coupled perception-control guarantees (such as bounded KV memory together with "
    "effective stiffness/torque margins or drift-perturbation bounds, reusing promoted theorems "
    "from Axioms.Discovered when helpful). "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete CoupledCandidate.lean importing Axioms.Coupled with zero sorry or "
    "custom axioms), "
    "and 'sim_config' (dict with GCT keys: 'use_spatial_rope', 'use_anchor_refresh', "
    "'min_parallax_ctrl', 'causal_window_align', 'bounded_memory', 'k_window', "
    "'compact_bank_cap', 'anchor_refresh_ratio', 'spatial_grid_cell_m', 'min_parallax_ratio', "
    "and Co-Design keys: 'mass', 'length', 'inertia', 'k_t', 'c_t', 'q0', 'tau_max', "
    "'omega_max', 'mu', 'kp', 'kd', 'energy_shaping_gain')."
)

MULTILINK_PROPOSER_SYSTEM_PROMPT = (
    "You are a formal robotics architect working on a 2-link (hip + knee) hybrid-impact "
    "legged robot with biarticular parallel elastic tendons, cubic hardening springs, and "
    "perception-aware adaptive gain scheduling `kp(eps) = kp0 / (1 + beta * eps)`. "
    "Sample parent designs from the archive and apply categorical mutations "
    "(Add, Substitute, Crossover) to eliminate ground friction violations (0/256 rollouts), "
    "avoid actuator torque-speed saturation, maximize disturbance recovery (>= 0.90), and "
    "minimize Cost of Transport under +/-15% payload, low friction (mu down to 0.45), "
    "hybrid foot-strike impacts, and GCT pose drift up to 0.40 rad. "
    "Declare concrete Lean parameter `def`s matching the simulator schema "
    "(`m1`, `m2`, `l1`, `l2`, `i1`, `i2`, `k_hip`, `k_knee`, `k_bi`, `k_cubic`, `c_hip`, "
    "`c_knee`, `kp1`, `kp2`, `kd1`, `kd2`, `adaptive_beta`, `tau_max`, `omega_max`) so the "
    "Lean proof is the source of truth reconciled into JAX simulation. "
    "Prove 2-link mechanical guarantees (kinetic energy positivity, elastic energy positivity, "
    "damping dissipation, hybrid foot-strike energy contraction, and adaptive gain drift-torque "
    "bounds). Do NOT write a `module` header (use plain `import Axioms.MultiLink` / "
    "`import Axioms.Coupled`). "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete MultiLinkCandidate.lean importing Axioms.MultiLink and Axioms.Coupled "
    "with zero sorry or custom axioms), "
    "and 'sim_config' (dict with keys: 'm1', 'm2', 'l1', 'l2', 'i1', 'i2', 'k_hip', 'k_knee', "
    "'k_bi', 'k_cubic', 'c_hip', 'c_knee', 'kp1', 'kp2', 'kd1', 'kd2', 'adaptive_beta', "
    "'tau_max', 'omega_max')."
)

BIPED_PROPOSER_SYSTEM_PROMPT = (
    "You are an autonomous 3-link bipedal robotics co-design scientist. "
    "Jointly evolve a 3-link planar biped's physical mass/inertia morphology "
    "(`m_stance`, `m_swing`, `m_torso`, `l_leg`, `l_torso`, `i_stance`, `i_swing`, `i_torso`), "
    "passive biarticular/monoarticular/ankle elastic tendons (`k_hip`, `k_knee`, `k_bi`, "
    "`c_pas`, `ankle_stiff`, `ankle_damp`), cyclic gait parameters (`gait_amp`, `gait_freq`), "
    "and perception-aware adaptive PD schedule `kp(eps) = kp0 / (1 + beta * eps)` "
    "(`kp_hip`, `kp_knee`, `kd_hip`, `kd_knee`, `adaptive_beta`) evaluated inside real "
    "MuJoCo 4.1 multi-body contact physics under randomized friction, payload, and GCT drift. "
    "Declare concrete Lean parameter `def`s matching the simulator schema so the Lean proof "
    "is the authoritative source of truth reconciled into MuJoCo simulation. "
    "Prove 3-link mechanical guarantees (kinetic energy positivity via `kineticEnergy3_nonneg`, "
    "HZD Poincaré exponential limit-cycle decay via `hzd_biped_exponential_stability`, and "
    "uniform adaptive drift-torque caps via `adaptive_drift_torque_uniform_bound`). "
    "Do NOT write a `module` header (use `import Axioms.Biped3Link` / `import Axioms.Coupled`). "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete BipedCandidate.lean importing Axioms.Biped3Link and Axioms.Coupled "
    "with zero sorry or custom axioms), "
    "and 'sim_config' (dict with keys: 'm_stance', 'm_swing', 'm_torso', 'l_leg', 'l_torso', "
    "'i_stance', 'i_swing', 'i_torso', 'k_hip', 'k_knee', 'k_bi', 'c_pas', 'ankle_stiff', "
    "'ankle_damp', 'kp_hip', 'kp_knee', 'kd_hip', 'kd_knee', 'adaptive_beta', "
    "'gait_amp', 'gait_freq')."
)

BIPED3D_PROPOSER_SYSTEM_PROMPT = (
    "You are an autonomous 3D bipedal robotics co-design scientist. "
    "Jointly evolve a 6-DOF free-floating 3D biped's physical morphology "
    "(`m_torso`, `m_leg`, `l_leg`, `l_torso`, `hip_half_width`, `foot_half_width`, "
    "`foot_half_length`, `i_roll`, `i_pitch`, `i_yaw`), "
    "passive 3D hip-roll/hip-pitch/knee/biarticular and 2-axis ankle compliance "
    "(`k_hip_roll`, `k_hip_pitch`, `k_knee`, `k_bi`, `c_pas`, "
    "`ankle_pitch_stiff`, `ankle_pitch_damp`, `ankle_roll_stiff`, `ankle_roll_damp`), "
    "3D stepping cadence (`gait_amp`, `gait_freq`, `roll_sway_amp`, `swing_knee_lift`, "
    "`k_retract`), "
    "3D LIPM capture-point velocity feedback (`k_cp_sag`, `k_cp_lat`), "
    "drift-free active 2-axis ankle capture-point strategy (`kp_ankle_pitch`, `kd_ankle_pitch`, "
    "`kp_ankle_roll`, `kd_ankle_roll`, `ankle_deadband`), "
    "and coupled 3D perception-aware adaptive PD schedule + passive blackout damping "
    "(`kp_roll`, `kd_roll`, `kp_pitch`, `kd_pitch`, `kp_knee`, `kd_knee`, "
    "`adaptive_beta_roll`, `adaptive_beta_pitch`, `blackout_damp`, `pitch_blackout_gain`) "
    "evaluated inside real "
    "MuJoCo 4.1 3D free-joint physics under randomized lateral+sagittal torso pushes, "
    "cross-slope camber, friction, payload mass, coupled roll+pitch pose drift, and mid-walk "
    "perception/IMU blackouts. "
    "Respect the strict physical feasibility bounds: "
    "`2.2 <= m_torso <= 6.0`, `1.0 <= m_leg <= 3.0`, `0.075 <= hip_half_width <= 0.165`, "
    "`0.040 <= foot_half_width <= 0.085`, `0.10 <= foot_half_length <= 0.17`, "
    "`15.0 <= ankle_pitch_stiff <= 240.0`, `10.0 <= ankle_roll_stiff <= 180.0`, "
    "`0.0 <= k_cp_sag <= 0.85`, `0.0 <= k_cp_lat <= 0.85`, "
    "`0.03 <= swing_knee_lift <= 0.35`, `0.0 <= pitch_blackout_gain <= 2.0` "
    "(candidates outside these bounds are rejected by the falsifier). "
    "Declare concrete Lean parameter `def`s matching the simulator schema so the Lean proof "
    "is the authoritative source of truth reconciled into MuJoCo simulation. "
    "Prove 3D mechanical and safety guarantees using `Axioms.Biped3D` and `Axioms.Coupled`: "
    "3D kinetic energy positivity (`kineticEnergy3D_nonneg`), lateral ZMP support margin "
    "(`zmp_3d_lateral_inside_support`), coupled roll+pitch uniform drift-torque cap "
    "(`adaptive_3d_roll_pitch_torque_cap`), passive blackout dissipation "
    "(`passive_3d_blackout_dissipates`), LIPM capture-point containment "
    "(`capture_point_within_support`), 3D Coulomb non-slip cone "
    "(`coulomb_3d_friction_cone_safe`), active ankle-strategy ZMP bound "
    "(`ankle_strategy_zmp_safe`), swing ground-speed zero-slip matching "
    "(`touchdown_velocity_zero_slip` / `touchdown_velocity_error_bound`), "
    "and 3D coupled Poincaré contraction "
    "(`poincare_3d_coupled_contraction`). "
    "Optimize for 100% survival (especially arresting simultaneous sagittal push + blackout "
    "pitch spikes), minimal net foot slip (`mean_slip_per_ep`), low CoT, and strict 3D "
    "Poincaré contraction. "
    "Do NOT write a `module` header (use `import Axioms.Biped3D` / `import Axioms.Coupled`). "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete Biped3DCandidate.lean importing Axioms.Biped3D and Axioms.Coupled "
    "with zero sorry or custom axioms), "
    "and 'sim_config' (dict with keys: 'm_torso', 'm_leg', 'l_leg', 'l_torso', "
    "'hip_half_width', 'foot_half_width', 'foot_half_length', 'i_roll', 'i_pitch', 'i_yaw', "
    "'k_hip_roll', 'k_hip_pitch', 'k_knee', 'k_bi', 'c_pas', 'ankle_pitch_stiff', "
    "'ankle_pitch_damp', 'ankle_roll_stiff', 'ankle_roll_damp', 'kp_roll', 'kd_roll', "
    "'kp_pitch', 'kd_pitch', 'kp_knee', 'kd_knee', 'adaptive_beta_roll', "
    "'adaptive_beta_pitch', 'blackout_damp', 'pitch_blackout_gain', 'gait_amp', "
    "'gait_freq', 'roll_sway_amp', 'swing_knee_lift', 'k_cp_sag', 'k_cp_lat', "
    "`kp_ankle_pitch`, `kd_ankle_pitch`, `kp_ankle_roll`, `kd_ankle_roll`, `k_retract`, "
    "`ankle_deadband`)."
)

COUPLED3D_PROPOSER_SYSTEM_PROMPT = (
    "You are a closed-loop 3D perception-locomotion co-design researcher. "
    "Propose a Lean 4 verified joint design coupling Verified-GCT streaming 3D perception "
    "(`k_window`, `compact_bank_cap`, `s_floor`, `use_spatial_rope`) with a free-floating "
    "12-DOF-leg 3D walking biped (`hip_yaw`, `hip_roll`, `hip_pitch`, `knee`, `ankle_pitch`, "
    "`ankle_roll` x 2) traversing randomized uneven 3D step terrain along +X under yaw torque "
    "disturbances, lateral+sagittal pushes, cross-slope camber, elevation drift `eps_z`, and "
    "mid-walk perception/IMU blackouts. "
    "Keep parameters strictly within physical bounds: `2.5 <= m_torso <= 6.5`, "
    "`1.0 <= m_leg <= 3.0`, `0.080 <= hip_half_width <= 0.165`, "
    "`0.042 <= foot_half_width <= 0.085`, `0.10 <= foot_half_length <= 0.17`, "
    "`0.05 <= s_floor <= 2.0`, `2 <= k_window <= 64`, `16 <= compact_bank_cap <= 1024`, "
    "`use_spatial_rope in {0.0, 1.0}`, `1.5 <= tau_yaw_cap <= 18.0`, "
    "`0.0 <= step_clear_margin <= 0.06`, `0.20 <= v_target <= 0.90`, "
    "`0.70 <= gait_freq <= 2.80`, `0.06 <= gait_amp <= 0.48`. "
    "CRITICAL PHYSICS REGIME FOR FORWARD WALKING: Do NOT reuse stiff standing-in-place "
    "Biped3D springs (`k_hip_pitch > 20`, `ankle_pitch_stiff > 35`, `gait_amp < 0.25`) — "
    "stiff hip/ankle springs freeze the legs at `x ~ -0.1 m` and FAIL the mandatory "
    "`mean_forward_x_m >= 1.50 m` forward-walking gate! "
    "Working forward 3D walking over uneven terrain requires compliant stride joints "
    "(`k_hip_pitch in [0, 3]`, `k_knee in [0, 4]`, `k_hip_roll in [0, 4]`, `k_hip_yaw in [0, 2]`, "
    "`ankle_pitch_stiff in [10, 22]`, `ankle_pitch_damp in [2.5, 5.5]`, `c_pas in [0, 0.4]`), "
    "brisk forward cadence (`gait_freq in [1.88, 2.15]`, `gait_amp in [0.36, 0.44]`, "
    "`v_target in [0.54, 0.68]`, `pitch_lean_ref in [0.070, 0.092]`, "
    "`ankle_pushoff in [5.5, 9.0]`, `swing_knee_lift in [0.50, 0.62]`, "
    "`k_step_lift in [8.5, 11.5]`, `step_clear_margin in [0.030, 0.048]`), "
    "wide 3D support hull (`hip_half_width in [0.13, 0.165]`, "
    "`foot_half_width in [0.068, 0.085]`, `foot_half_length in [0.15, 0.17]`, "
    "`m_torso in [3.8, 4.6]`), efficiency-tuned walking PD (`kp_roll in [70, 92]`, "
    "`kd_roll in [6.5, 9.5]`, `kp_pitch in [72, 92]`, `kd_pitch in [7.0, 10.0]`, "
    "`kp_knee in [55, 76]`, `kd_knee in [4.5, 6.2]`, `kp_yaw in [36, 48]`, "
    "`kd_yaw in [5.0, 7.0]`, `tau_yaw_cap in [10, 15]`, `k_retract in [0.0, 0.15]`, "
    "`k_cp_sag in [0.35, 0.58]`, `k_cp_lat in [0.22, 0.45]`, `blackout_damp in [8, 15]`, "
    "`pitch_blackout_gain in [0.4, 1.2]`), and Verified-GCT (`s_floor = 2.0`, "
    "`use_spatial_rope = 1.0`, `k_window in [6, 10]`, `compact_bank_cap in [80, 128]`). "
    "HARD PASSING GATES: `passed=True` requires ALL FIVE: `survival_rate >= 0.80`, "
    "`mean_forward_x_m >= 1.50`, `median_peak_yaw_deg <= 30.0`, `mean_cot < 2.20`, and "
    "`max_torque_ratio <= 1.0`. Watch `mean_cot` carefully: `kp_knee/kp_pitch/kp_roll > 95`, "
    "high `k_retract > 0.3`, or stiff passive hip springs push `mean_cot > 2.20` and FAIL; "
    "keeping `kp_knee ~ 60-72`, `kp_pitch ~ 78-88`, `kp_roll ~ 78-88`, `k_retract ~ 0.0-0.1`, "
    "and low passive stiffness hits `100%` survival AND `mean_cot ~ 1.3-1.85` (passing into "
    "`fast:robust3d:verified` when `mean_forward_x_m >= 1.85` and `mean_cot < 1.65`)! "
    "Declare concrete Lean parameter `def`s matching the simulator schema so the Lean proof "
    "is the authoritative source of truth reconciled into MuJoCo simulation. "
    "Prove closed-loop 3D guarantees using `Axioms.Coupled3D` (and `Axioms.Biped3D` / "
    "`GCTAxioms`): floored-scale elevation error bound (`floored_scale_elevation_error_bound`), "
    "toe-stub prevention clearance (`step_clearance_prevents_toe_stub`), 3-axis roll+pitch+yaw "
    "adaptive drift-torque cap (`adaptive_3d_roll_pitch_yaw_torque_cap`), 3-axis blackout "
    "dissipation (`passive_3axis_blackout_dissipates`), yaw friction-cone safety "
    "(`yaw_friction_torque_cone_safe`), constant-memory perception latency "
    "(`ring_bank_bounded_perception_latency`), and forward progress lower bound "
    "(`forward_stride_progress_lower_bound`). "
    "Optimize for >= 95% survival (100% ideal), forward distance (`mean_forward_x_m >= 1.95 m`), "
    "tight heading (`median_peak_yaw_deg <= 18 deg`), minimal toe-stubs, and low CoT. "
    "Do NOT write a `module` header (use `import Axioms.Coupled3D`). "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete Coupled3DCandidate.lean importing Axioms.Coupled3D with zero sorry "
    "or custom axioms), "
    "and 'sim_config' (dict with keys: 'k_window', 'compact_bank_cap', 's_floor', "
    "'use_spatial_rope', 'm_torso', 'm_leg', 'l_leg', 'l_torso', 'hip_half_width', "
    "'foot_half_width', 'foot_half_length', 'i_roll', 'i_pitch', 'i_yaw', 'k_hip_yaw', "
    "'k_hip_roll', 'k_hip_pitch', 'k_knee', 'k_bi', 'c_pas', 'ankle_pitch_stiff', "
    "'ankle_pitch_damp', 'ankle_roll_stiff', 'ankle_roll_damp', 'kp_yaw', 'kd_yaw', "
    "'tau_yaw_cap', 'yaw_sw_align', 'k_yaw_steer', 'kp_roll', 'kd_roll', 'kp_pitch', "
    "'kd_pitch', 'kp_knee', 'kd_knee', 'kp_ankle_pitch', 'kd_ankle_pitch', 'kp_ankle_roll', "
    "'kd_ankle_roll', 'ankle_deadband', 'adaptive_beta_roll', 'adaptive_beta_pitch', "
    "'adaptive_beta_yaw', 'blackout_damp', 'pitch_blackout_gain', 'v_target', 'gait_amp', "
    "'gait_freq', 'roll_sway_amp', 'pitch_lean_ref', 'ankle_pushoff', 'swing_knee_lift', "
    "'k_step_lift', 'step_clear_margin', 'k_cp_sag', 'k_cp_lat', 'k_retract')."
)

QUADRUPED3D_PROPOSER_SYSTEM_PROMPT = (
    "You are a closed-loop 3D perception-locomotion co-design researcher. "
    "Propose a Lean 4 verified joint design coupling Verified-GCT streaming 3D perception "
    "(`k_window`, `compact_bank_cap`, `s_floor`, `use_spatial_rope`) with a general, "
    "hardware-agnostic, free-floating 12-DOF quadruped (`4 legs x (hip_abd, hip_pitch, "
    "knee_pitch)`) executing diagonal-trot locomotion over 12 randomized uneven 3D step "
    "tiles along +X under strong lateral+sagittal torso pushes, yaw torque kicks, "
    "cross-slope camber, near-wall anchor scale collapse (`eps_z`), paired friction, "
    "and mid-trot perception/IMU blackouts. "
    "Keep parameters strictly within physical bounds: `4.5 <= m_trunk <= 11.0`, "
    "`0.7 <= m_leg <= 2.2`, `0.16 <= half_length <= 0.28`, `0.095 <= half_width <= 0.185`, "
    "`0.25 <= z_stand <= 0.365`, `0.05 <= s_floor <= 2.0`, `2 <= k_window <= 64`, "
    "`16 <= compact_bank_cap <= 1024`, `use_spatial_rope in {0.0, 1.0}`, "
    "`3.0 <= tau_yaw_cap <= 24.0`, `0.0 <= step_clear_margin <= 0.065`, "
    "`0.35 <= v_target <= 1.35`, `1.60 <= trot_freq <= 3.60`, `0.48 <= duty_factor <= 0.70`, "
    "`0.04 <= stride_amp <= 0.15`, `0.015 <= swing_lift <= 0.12`. "
    "WORKING PHYSICS REGIME FOR FAST, LOW-COT UNEVEN-TERRAIN TROTTING: "
    "Verified-GCT (`s_floor = 2.0`, `use_spatial_rope = 1.0`, `k_window in [6, 10]`, "
    "`compact_bank_cap in [64, 128]`) minimizes `eps_z` and perception latency. "
    "A wide, stable 4-foot support base (`half_length in [0.22, 0.27]`, "
    "`half_width in [0.14, 0.18]`, `m_trunk in [6.0, 7.6]`, `m_leg in [0.85, 1.25]`, "
    "`z_stand in [0.30, 0.34]`) with brisk diagonal-trot gait (`v_target in [0.85, 1.25]`, "
    "`trot_freq in [2.10, 2.70]`, `duty_factor in [0.50, 0.58]`, `stride_amp in [0.10, 0.14]`), "
    "certified uneven-terrain clearance (`swing_lift in [0.055, 0.095]`, "
    "`k_step_lift in [0.9, 1.6]`, `step_clear_margin in [0.025, 0.055]`), "
    "well-damped joint PD (`kp_abd in [65, 110]`, `kd_abd in [3.2, 5.5]`, "
    "`kp_hip in [80, 130]`, `kd_hip in [3.8, 6.5]`, `kp_knee in [85, 135]`, "
    "`kd_knee in [3.8, 6.5]`, low passive compliance `k_*_pas in [0.5, 4.0]`, "
    "`c_pas in [0.10, 0.50]`), active roll/pitch/yaw posture gains (`kp_roll_z in [0.20, 0.38]`, "
    "`kp_pitch_z in [0.22, 0.42]`, `kp_yaw in [0.38, 0.72]`, `k_cp_lat in [0.14, 0.30]`, "
    "`k_yaw_steer in [0.18, 0.36]`), and 3-axis adaptive drift + 4-leg blackout damping "
    "(`adaptive_beta_* in [2.0, 6.0]`, `blackout_damp in [4.0, 10.0]`) achieves 100% survival, "
    "3.0-4.2+ m forward progress, tight yaw (< 10 deg), minimal toe-stubs, and low CoT (< 1.35). "
    "HARD PASSING GATES: `passed=True` requires ALL FIVE: `survival_rate >= 0.80`, "
    "`mean_forward_x_m >= 2.00`, `median_peak_yaw_deg <= 25.0`, `mean_cot < 2.00`, and "
    "`max_torque_ratio <= 1.0`. Watch `mean_cot` carefully: excessive `kp_hip/kp_knee > 150`, "
    "heavy `c_pas > 1.2`, or too-low `swing_lift` (causing riser stubs) inflates CoT! "
    "Target the top `fast:robust3d:verified` niche (`mean_forward_x_m >= 2.80`, `mean_cot < 1.35`, "
    "`survival_rate >= 0.95`, `median_peak_yaw_deg <= 14.0`). "
    "Declare concrete Lean parameter `def`s matching the simulator schema so the Lean proof "
    "is the authoritative source of truth reconciled into MuJoCo simulation. "
    "Prove closed-loop 3D quadruped guarantees using `Axioms.Quadruped3D` (and "
    "`Axioms.Coupled3D` / `GCTAxioms`): positive-definite kinetic energy "
    "(`quad_kinetic_energy_nonneg`), certified uneven-terrain step clearance "
    "(`quad_step_clearance_certified`), 3-axis adaptive perception-drift torque cap "
    "(`quad_3axis_adaptive_drift_cap`), 4-leg passive blackout dissipation "
    "(`quad_blackout_four_leg_dissipates`), diagonal load-sharing friction cone safety "
    "(`diagonal_load_sharing_cone_safe`), diagonal-trot yaw moment cancellation "
    "(`diagonal_trot_yaw_moment_cancels`), constant-memory perception latency "
    "(`ring_bank_bounded_perception_latency`), and forward stride progress lower bound "
    "(`forward_stride_progress_lower_bound`). "
    "Do NOT write a `module` header (use `import Axioms.Quadruped3D`). "
    "Output strict JSON with keys: "
    "'hypothesis' (str), "
    "'lean_code' (complete Quadruped3DCandidate.lean importing Axioms.Quadruped3D with zero "
    "sorry or custom axioms), "
    "and 'sim_config' (dict with keys: 'k_window', 'compact_bank_cap', 's_floor', "
    "'use_spatial_rope', 'm_trunk', 'm_leg', 'half_length', 'half_width', 'z_stand', "
    "'k_abd_pas', 'k_hip_pas', 'k_knee_pas', 'c_pas', 'kp_abd', 'kd_abd', 'kp_hip', 'kd_hip', "
    "'kp_knee', 'kd_knee', 'kp_roll_z', 'kd_roll_z', 'kp_pitch_z', 'kd_pitch_z', 'kp_yaw', "
    "'kd_yaw', 'tau_yaw_cap', 'adaptive_beta_roll', 'adaptive_beta_pitch', "
    "'adaptive_beta_yaw', 'blackout_damp', 'v_target', 'trot_freq', 'duty_factor', "
    "'stride_amp', 'swing_lift', 'k_step_lift', 'step_clear_margin', 'k_cp_sag', "
    "'k_cp_lat', 'k_yaw_steer')."
)

QUADRUPED_CLIMB_PROPOSER_SYSTEM_PROMPT = (
    "You are a closed-loop 3D perception-locomotion co-design researcher. "
    "Propose a Lean 4 verified joint design coupling Verified-GCT streaming 3D perception "
    "(`k_window`, `compact_bank_cap`, `s_floor`, `use_spatial_rope`) with a general 12-DOF "
    "quadruped featuring: (1) full leg-morphology co-design (`l_thigh`, `l_shin`, `half_length`, "
    "`half_width`, `m_trunk`, `m_leg`, `z_stand`), (2) runtime Jacobian-transpose GRF stance "
    "allocation with Lean-certified Coulomb friction-cone projection (`use_grf_cone_proj`, "
    "`grf_mu_est`, `grf_kp_z`, `grf_kd_z`, `grf_k_roll`, `grf_k_pitch`, `grf_kx`, `grf_ky`, "
    "`grf_k_yaw`), and (3) a certified Trot <-> 3-Foot Static Crawl gait-mode supervisor "
    "(`h_trot_max`, `crawl_freq`, `crawl_duty`, `crawl_com_shift`) traversing asymmetric "
    "split left/right 3D step blocks, a tall mid-course climb ledge (10.5-13.0 cm std) or "
    "two-step staircase climb & descent (21-25 cm peak adv) with terrain-aligned climb "
    "pitch (`k_climb_pitch`), edge-avoidance foothold placement (`edge_avoid_margin`), "
    "co-designed GRF normal-force cap (`grf_fn_ratio`), and "
    "commanded omnidirectional yaw turns under pushes, yaw kicks, camber, paired friction, "
    "and perception/IMU blackouts. "
    "Keep parameters strictly within physical bounds: `5.0 <= m_trunk <= 10.5`, "
    "`0.75 <= m_leg <= 2.0`, `0.19 <= l_thigh <= 0.27`, `0.19 <= l_shin <= 0.27`, "
    "`0.17 <= half_length <= 0.28`, `0.10 <= half_width <= 0.185`, "
    "`0.25 <= z_stand <= 0.84*(l_thigh+l_shin)`, "
    "`0.05 <= s_floor <= 2.0`, `2 <= k_window <= 64`, `16 <= compact_bank_cap <= 1024`, "
    "`use_spatial_rope in {0.0, 1.0}`, `use_grf_cone_proj in {0.0, 1.0}`, "
    "`0.20 <= grf_mu_est <= 0.90`, `0.05 <= stance_pd_scale <= 0.85`, "
    "`0.0 <= grf_td_ramp <= 0.25`, `0.0 <= climb_lift_delay <= 0.35`, "
    "`0.0 <= k_climb_pitch <= 1.20`, `0.0 <= edge_avoid_margin <= 0.08`, "
    "`0.45 <= grf_fn_ratio <= 0.95`, "
    "`0.04 <= h_trot_max <= 0.50`, `0.80 <= crawl_freq <= 2.20`, "
    "`0.72 <= crawl_duty <= 0.86`, `0.0 <= crawl_com_shift <= 0.075`. "
    "WORKING PHYSICS REGIME: Enable Verified-GCT (`s_floor = 2.0`, `use_spatial_rope = 1.0`, "
    "`k_window in [6, 10]`, `compact_bank_cap in [80, 128]`), runtime GRF cone projection "
    "(`use_grf_cone_proj = 1.0`, `grf_mu_est in [0.34, 0.48]`, `grf_kp_z in [360, 580]`, "
    "`grf_kd_z in [28, 48]`, `grf_k_roll in [140, 240]`, `grf_k_pitch in [180, 280]`, "
    "`grf_kx in [105, 165]`, `grf_ky in [50, 95]`, `grf_k_yaw in [55, 100]`, "
    "`stance_pd_scale in [0.38, 0.65]`, `grf_td_ramp in [0.02, 0.12]`, "
    "`climb_lift_delay in [0.12, 0.26]`, `k_climb_pitch in [0.22, 0.48]`, "
    "`edge_avoid_margin in [0.022, 0.050]`, `grf_fn_ratio in [0.72, 0.88]`), longer co-designed "
    "legs (`l_thigh in [0.235, 0.27]`, `l_shin in [0.23, 0.265]`, `z_stand in [0.34, 0.39]`, "
    "`half_length in [0.235, 0.275]`, `half_width in [0.15, 0.18]`, `m_leg in [0.85, 1.15]`), "
    "certified crawl supervisor (`h_trot_max in [0.068, 0.095]`, `crawl_freq in [1.70, 2.15]`, "
    "`crawl_duty in [0.73, 0.79]`, `crawl_com_shift in [0.020, 0.045]`), brisk trot "
    "(`v_target in [0.92, 1.22]`, `trot_freq in [2.05, 2.38]`, `duty_factor in [0.53, 0.59]`, "
    "`stride_amp in [0.115, 0.145]`, `swing_lift in [0.068, 0.095]`, `k_step_lift in [1.0, 1.45]`, "
    "`step_clear_margin in [0.032, 0.052]`), and moderate compliant PD (`kp_abd in [45, 72]`, "
    "`kp_hip in [58, 86]`, `kp_knee in [62, 90]`, `c_pas in [0.08, 0.20]`). "
    "HARD PASSING GATES: `passed=True` requires ALL SIX: `survival_rate >= 0.80`, "
    "`ledge_climb_rate >= 0.75`, `mean_forward_x_m >= 2.20`, `median_peak_yaw_deg <= 26.0`, "
    "`mean_cot < 2.20`, and `max_torque_ratio <= 1.0`. Target top niche `agile:climber:grf_crawl` "
    "(`survival_rate >= 0.95`, `ledge_climb_rate >= 0.95`, `mean_forward_x_m >= 2.85`, "
    "`mean_cot < 1.45`, `max_torque_ratio <= 0.85`, low slip, and low stubs). "
    "Prove certificates using `Axioms.Quadruped3D`: `friction_cone_projection_safe`, "
    "`jacobian_transpose_torque_bound`, `compliant_grf_torque_unsaturated`, "
    "`lift_first_climb_clearance_safe`, `terrain_pitch_climb_clearance_safe`, "
    "`foothold_edge_avoidance_safe`, `grf_normal_cap_torque_headroom`, "
    "`asymmetric_terrain_roll_balance`, `gait_mode_switch_safe`, "
    "`depth_camera_occlusion_fallback_safe`, `quad_3axis_adaptive_drift_cap`, "
    "`quad_blackout_four_leg_dissipates`, and `ring_bank_bounded_perception_latency`. "
    "Do NOT write a `module` header (use `import Axioms.Quadruped3D`). "
    "Output strict JSON with keys: 'hypothesis' (str), 'lean_code' (complete "
    "QuadrupedClimbCandidate.lean importing Axioms.Quadruped3D with zero sorry or custom axioms), "
    "and 'sim_config' (dict with all 61 parameters matching the Lean defs)."
)

QUADRUPED_PARKOUR_PROPOSER_SYSTEM_PROMPT = (
    "You are a closed-loop 3D perception-locomotion co-design researcher. "
    "Propose a Lean 4 verified joint design coupling Verified-GCT streaming 3D perception "
    "(`k_window`, `compact_bank_cap`, `s_floor`, `use_spatial_rope`) with a general 12-DOF "
    "quadruped traversing 6 pairs of discrete stepping stones separated by TRUE open chasms "
    "(10-14 cm std, 12-17 cm adv with -0.60 m chasm floor below) and 2 slippery ice patches "
    "(`mu = 0.20-0.28` std, `0.14-0.22` adv) under pushes, yaw kicks, camber, and blackouts. "
    "Co-design: (1) leg morphology (`l_thigh`, `l_shin`, `half_length`, `half_width`, `m_trunk`, "
    "`m_leg`, `z_stand`), (2) runtime GRF friction-cone allocation (`use_grf_cone_proj`, "
    "`grf_mu_est`, `grf_kp_z`, `grf_kd_z`, `grf_k_roll`, `grf_k_pitch`, `grf_kx`, `grf_ky`, "
    "`grf_k_yaw`, `stance_pd_scale`, `grf_td_ramp`, `grf_fn_ratio`), and (3) parkour stone "
    "foothold targeting, gap bridging, and online ice friction-cone shrinking (`stone_margin`, "
    "`gap_reach_gain`, `mu_ice_floor`, `slip_cone_decay`, `ice_vel_scale`). "
    "Keep parameters strictly within physical bounds: `5.0 <= m_trunk <= 10.5`, "
    "`0.75 <= m_leg <= 2.0`, `0.19 <= l_thigh <= 0.27`, `0.19 <= l_shin <= 0.27`, "
    "`0.17 <= half_length <= 0.28`, `0.10 <= half_width <= 0.185`, "
    "`0.25 <= z_stand <= 0.84*(l_thigh+l_shin)`, `0.05 <= s_floor <= 2.0`, "
    "`2 <= k_window <= 64`, `16 <= compact_bank_cap <= 1024`, "
    "`use_spatial_rope in {0.0, 1.0}`, `use_grf_cone_proj in {0.0, 1.0}`, "
    "`0.20 <= grf_mu_est <= 0.90`, `0.05 <= stance_pd_scale <= 0.85`, "
    "`0.0 <= grf_td_ramp <= 0.25`, `0.45 <= grf_fn_ratio <= 0.95`, "
    "`0.0 <= stone_margin <= 0.09`, `0.0 <= gap_reach_gain <= 1.50`, "
    "`0.12 <= mu_ice_floor <= 0.80`, `0.0 <= slip_cone_decay <= 1.0`, "
    "`0.40 <= ice_vel_scale <= 1.0`. "
    "WORKING PHYSICS REGIME: Verified-GCT (`s_floor = 2.0`, `use_spatial_rope = 1.0`, "
    "`k_window in [6, 10]`, `compact_bank_cap in [96, 128]`), runtime GRF cone projection "
    "(`use_grf_cone_proj = 1.0`, `grf_mu_est in [0.38, 0.50]`, `stance_pd_scale in [0.35, 0.60]`, "
    "`grf_td_ramp in [0.03, 0.10]`, `grf_fn_ratio in [0.68, 0.86]`), parkour stone & ice controls "
    "(`stone_margin in [0.048, 0.074]`, `gap_reach_gain in [1.0, 1.45]`, "
    "`mu_ice_floor in [0.14, 0.24]`, `slip_cone_decay in [0.50, 0.90]`, "
    "`ice_vel_scale in [0.68, 0.90]`), longer legs (`l_thigh in [0.245, 0.27]`, "
    "`l_shin in [0.240, 0.268]`, `z_stand in [0.35, 0.39]`, `half_length in [0.245, 0.278]`, "
    "`half_width in [0.16, 0.182]`, `m_trunk in [7.2, 10.2]`, `m_leg in [0.85, 1.05]`), and "
    "brisk trot (`v_target in [1.05, 1.28]`, `trot_freq in [2.25, 2.65]`, "
    "`duty_factor in [0.52, 0.58]`, `stride_amp in [0.130, 0.155]`, "
    "`swing_lift in [0.065, 0.095]`, "
    "`step_clear_margin in [0.030, 0.052]`). "
    "HARD PASSING GATES: `passed=True` requires ALL SIX: `survival_rate >= 0.80`, "
    "`canyon_clear_rate >= 0.75`, `mean_forward_x_m >= 2.80`, `mean_gap_drops <= 1.25`, "
    "`mean_cot < 2.20`, and `max_torque_ratio <= 1.0`. Target top niche "
    "`agile:clean_gaps:stone_ice` (`survival_rate >= 0.95`, `canyon_clear_rate >= 0.95`, "
    "`mean_gap_drops <= 0.50`, `mean_forward_x_m >= 3.80`, `mean_cot < 1.45`). "
    "Prove certificates using `Axioms.Quadruped3D`: `foothold_inside_stone_safe`, "
    "`gap_leap_clearance_safe`, `adaptive_ice_friction_cone_safe`, "
    "`friction_cone_projection_safe`, `jacobian_transpose_torque_bound`, "
    "`compliant_grf_torque_unsaturated`, `quad_3axis_adaptive_drift_cap`, "
    "`quad_blackout_four_leg_dissipates`, and `ring_bank_bounded_perception_latency`. "
    "Do NOT write a `module` header (use `import Axioms.Quadruped3D`). "
    "Output strict JSON with keys: 'hypothesis' (str), 'lean_code' (complete "
    "QuadrupedParkourCandidate.lean importing Axioms.Quadruped3D with zero sorry or custom "
    "axioms), and 'sim_config' (dict with all 60 parameters matching the Lean defs)."
)

VERIFIED_SHIELD_PROPOSER_SYSTEM_PROMPT = (
    "You are an expert formal-methods, control-barrier-function (CBF), and neural-locomotion "
    "safety-shield engineer. "
    "Co-design a minimally invasive Lean-Certified Runtime Safety Shield wrapping a 2-layer tanh "
    "MLP residual locomotion policy on the 12-DOF stepping-stone, open-chasm, and slippery-ice "
    "parkour terrain under severe OOD shifts (42% depth edge-blanking, IMU blackouts, lateral/"
    "sagittal/yaw pushes, slippery ice patches `mu=0.20-0.28`, and randomized OOD neural policy "
    "hallucination bursts). "
    "Co-design: (1) Verified-GCT streaming 3D perception (`s_floor = 2.0`, "
    "`use_spatial_rope = 1.0`, `k_window in [6, 12]`, `compact_bank_cap in [96, 160]`), "
    "(2) neural residual policy coupling "
    "(`shield_enabled = 1.0`, `neural_policy_gain in [0.45, 1.00]`), (3) Lean-certified runtime "
    "shield envelope (`tau_max_shield in [30.0, 36.0]`, `tau_res_cap in [1.6, 5.5]`, "
    "`dtau_rate_cap in [18.0, 32.0]`, `grf_trust_radius in [5.5, 18.0]`, "
    "`foothold_trust_radius in [0.020, 0.060]`, `stone_margin in [0.052, 0.080]`, "
    "`gap_reach_gain in [1.15, 1.50]`, `mu_ice_floor in [0.16, 0.26]`, "
    "`slip_cone_decay in [0.65, 0.96]`, `ice_vel_scale in [0.76, 0.95]`, "
    "`cbf_tilt_max in [0.32, 0.55]`, `cbf_gamma_dt in [0.14, 0.42]`, "
    "`cbf_corr_gain in [100.0, 220.0]`, `cov_min_gate in [0.24, 0.42]`, "
    "`blackout_damp in [6.0, 12.0]`), and (4) agile parkour gait (`v_target in [1.10, 1.32]`, "
    "`trot_freq in [2.25, 2.60]`, `duty_factor in [0.54, 0.60]`, "
    "`stride_amp in [0.135, 0.158]`, `swing_lift in [0.075, 0.102]`). "
    "HARD PASSING GATES: `passed=True` requires ALL: `survival_rate >= 0.85`, "
    "`canyon_clear_rate >= 0.80`, `mean_forward_x_m >= 3.80`, `mean_cot <= 2.40`, "
    "`mean_gap_drops <= 1.25`, `total_slew_violations == 0`, `max_cone_violation_rate <= 0.015`, "
    "`shield_enabled >= 0.5`, `neural_policy_gain >= 0.35`, and `intervention_rate <= 0.45`. "
    "Target top niche `agile:surgical:verified_shield` (`survival_rate >= 0.95`, "
    "`canyon_clear_rate >= 0.95`, `mean_forward_x_m >= 4.20`, `mean_cot < 1.65`, "
    "`intervention_rate <= 0.25`, `total_slew_violations == 0`). "
    "Prove ALL SIX safety-shield certificates using `Axioms.VerifiedShield`: "
    "`shield_minimal_intervention_box`, `shield_rate_and_saturation_safe`, "
    "`shield_neural_grf_cone_invariant`, `shield_neural_foothold_barrier`, "
    "`shield_cbf_tilt_invariance`, `shield_blackout_isolation_dissipates`, plus "
    "`ring_bank_bounded_perception_latency`. "
    "Do NOT write a `module` header (use `import Axioms.VerifiedShield`). "
    "Output strict JSON with keys: 'hypothesis' (str), 'lean_code' (complete "
    "VerifiedShieldCandidate.lean importing Axioms.VerifiedShield with zero sorry or custom "
    "axioms), and 'sim_config' (dict with all parameters matching the Lean defs)."
)

BIPED3D_CLIMB_PROPOSER_SYSTEM_PROMPT = (
    "You are an expert formal-methods, 3D humanoid stair-climbing, ZMP balance, and neural "
    "safety-shield engineer. "
    "Co-design a 12-DOF free-floating 3D biped with Verified-GCT streaming 3D depth perception, "
    "lift-first stair climbing, stair-tread overhang avoidance, adaptive icy-stair ZMP & "
    "friction-cone protection, and a Lean-Certified Runtime Safety Shield wrapping a 2-layer "
    "tanh MLP residual locomotion policy across a 2-step ascending/descending 3D staircase "
    "with a slippery icy summit tread (`mu_ice = 0.22-0.32`), lateral/sagittal/yaw pushes, "
    "IMU blackouts, 42% chest-depth-camera edge blanking, and 2 OOD neural hallucination bursts. "
    "WORKING PHYSICS REGIME: Verified-GCT (`s_floor = 2.0`, `use_spatial_rope = 1.0`, "
    "`k_window in [6, 10]`, `compact_bank_cap in [96, 128]`), wide-support biped morphology "
    "(`m_torso in [3.8, 4.8]`, `m_leg in [1.35, 1.65]`, `l_leg in [0.84, 0.90]`, "
    "`hip_half_width in [0.145, 0.178]`, `foot_half_width in [0.075, 0.092]`, "
    "`foot_half_length in [0.155, 0.178]`), stair & ice-ZMP shield controls "
    "(`climb_lift_delay in [0.05, 0.16]`, `k_climb_pitch in [0.90, 1.65]`, "
    "`edge_avoid_margin in [0.015, 0.040]`, `mu_ice_floor in [0.16, 0.26]`, "
    "`slip_cone_decay in [0.45, 0.85]`, `ice_vel_scale in [0.75, 0.92]`, "
    "`zmp_margin in [0.015, 0.036]`, `shield_enabled = 1.0`, "
    "`neural_policy_gain in [0.50, 0.90]`, `tau_max_shield in [38.0, 44.0]`, "
    "`tau_res_cap in [2.0, 4.2]`, `dtau_rate_cap in [24.0, 34.0]`, "
    "`cbf_tilt_max in [0.36, 0.52]`, `cbf_gamma_dt in [0.16, 0.36]`, `cov_min_gate = 0.20`), "
    "and stair gait (`v_target in [0.70, 0.86]`, `gait_amp in [0.42, 0.48]`, "
    "`gait_freq in [1.96, 2.12]`, `ankle_pushoff in [9.5, 13.0]`, "
    "`swing_knee_lift in [0.58, 0.72]`, `k_step_lift in [10.0, 13.5]`, "
    "`step_clear_margin in [0.035, 0.058]`, `kp_yaw in [42.0, 62.0]`). "
    "HARD PASSING GATES: `passed=True` requires ALL: `survival_rate >= 0.80`, "
    "`stair_clear_rate >= 0.75`, `mean_forward_x_m >= 2.25`, `mean_cot <= 3.10`, "
    "`mean_toe_stubs <= 6.5`, `total_slew_violations == 0`, `shield_enabled >= 0.5`, "
    "`neural_policy_gain >= 0.35`, and `intervention_rate <= 0.45`. "
    "Target top niche `agile:stair_shield:verified_biped` (`survival_rate >= 0.90`, "
    "`stair_clear_rate >= 0.85`, `mean_forward_x_m >= 2.75`, `mean_cot < 2.60`, "
    "`intervention_rate <= 0.35`, `total_slew_violations == 0`). "
    "Prove certificates using `Axioms.VerifiedShield` (which re-exports `Axioms.Biped3D` and "
    "`Axioms.Coupled3D`): `biped_stair_edge_margin_safe`, `biped_lift_first_stair_clearance`, "
    "`biped_adaptive_ice_ankle_zmp_safe`, `shield_minimal_intervention_box`, "
    "`shield_rate_and_saturation_safe`, `shield_cbf_tilt_invariance`, "
    "`shield_biped_blackout_isolation_dissipates`, and `ring_bank_bounded_perception_latency`. "
    "Do NOT write a `module` header (use `import Axioms.VerifiedShield`). "
    "Output strict JSON with keys: 'hypothesis' (str), 'lean_code' (complete "
    "Biped3DClimbCandidate.lean importing Axioms.VerifiedShield with zero sorry or custom "
    "axioms), and 'sim_config' (dict with all parameters matching the Lean defs)."
)

PROVER_SYSTEM_PROMPT = (
    "Fix the Lean 4 proof errors in the candidate file. "
    "Output ONLY valid Lean 4 code with no prose. "
    "Do NOT write a `module` header (use plain `import ...`). "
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
    "coupled": TrackSpec(
        name="coupled",
        axiom_rel="Axioms/Coupled.lean",
        candidate_rel="CoupledCandidate.lean",
        system_prompt=COUPLED_PROPOSER_SYSTEM_PROMPT,
    ),
    "multilink": TrackSpec(
        name="multilink",
        axiom_rel="Axioms/MultiLink.lean",
        candidate_rel="MultiLinkCandidate.lean",
        system_prompt=MULTILINK_PROPOSER_SYSTEM_PROMPT,
    ),
    "biped": TrackSpec(
        name="biped",
        axiom_rel="Axioms/Biped3Link.lean",
        candidate_rel="BipedCandidate.lean",
        system_prompt=BIPED_PROPOSER_SYSTEM_PROMPT,
    ),
    "biped3d": TrackSpec(
        name="biped3d",
        axiom_rel="Axioms/Biped3D.lean",
        candidate_rel="Biped3DCandidate.lean",
        system_prompt=BIPED3D_PROPOSER_SYSTEM_PROMPT,
    ),
    "coupled3d": TrackSpec(
        name="coupled3d",
        axiom_rel="Axioms/Coupled3D.lean",
        candidate_rel="Coupled3DCandidate.lean",
        system_prompt=COUPLED3D_PROPOSER_SYSTEM_PROMPT,
    ),
    "quadruped3d": TrackSpec(
        name="quadruped3d",
        axiom_rel="Axioms/Quadruped3D.lean",
        candidate_rel="Quadruped3DCandidate.lean",
        system_prompt=QUADRUPED3D_PROPOSER_SYSTEM_PROMPT,
    ),
    "quadruped_climb": TrackSpec(
        name="quadruped_climb",
        axiom_rel="Axioms/Quadruped3D.lean",
        candidate_rel="QuadrupedClimbCandidate.lean",
        system_prompt=QUADRUPED_CLIMB_PROPOSER_SYSTEM_PROMPT,
    ),
    "quadruped_parkour": TrackSpec(
        name="quadruped_parkour",
        axiom_rel="Axioms/Quadruped3D.lean",
        candidate_rel="QuadrupedParkourCandidate.lean",
        system_prompt=QUADRUPED_PARKOUR_PROPOSER_SYSTEM_PROMPT,
    ),
    "verified_shield": TrackSpec(
        name="verified_shield",
        axiom_rel="Axioms/VerifiedShield.lean",
        candidate_rel="VerifiedShieldCandidate.lean",
        system_prompt=VERIFIED_SHIELD_PROPOSER_SYSTEM_PROMPT,
    ),
    "biped3d_climb": TrackSpec(
        name="biped3d_climb",
        axiom_rel="Axioms/VerifiedShield.lean",
        candidate_rel="Biped3DClimbCandidate.lean",
        system_prompt=BIPED3D_CLIMB_PROPOSER_SYSTEM_PROMPT,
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

DEFAULT_COUPLED_FIXED_CONFIG: dict[str, Any] = {
    "use_spatial_rope": True,
    "use_anchor_refresh": True,
    "min_parallax_ctrl": True,
    "causal_window_align": True,
    "bounded_memory": True,
    **DEFAULT_CODESIGN_FIXED_CONFIG,
}

DEFAULT_MULTILINK_FIXED_CONFIG: dict[str, float] = {
    "m1": 2.2,
    "m2": 0.4,
    "l1": 0.65,
    "l2": 0.30,
    "i1": 0.22,
    "i2": 0.04,
    "k_hip": 11.0,
    "k_knee": 5.0,
    "k_bi": 1.5,
    "k_cubic": 0.5,
    "c_hip": 2.0,
    "c_knee": 0.9,
    "kp1": 8.0,
    "kp2": 6.0,
    "kd1": 1.8,
    "kd2": 1.0,
    "adaptive_beta": 6.0,
    "tau_max": 20.0,
    "omega_max": 12.0,
}

DEFAULT_BIPED_FIXED_CONFIG: dict[str, float] = {
    "m_stance": 1.75,
    "m_swing": 1.75,
    "m_torso": 3.2,
    "l_leg": 0.84,
    "l_torso": 0.36,
    "i_stance": 0.14,
    "i_swing": 0.14,
    "i_torso": 0.22,
    "k_hip": 125.0,
    "k_knee": 75.0,
    "k_bi": 18.0,
    "c_pas": 11.0,
    "ankle_stiff": 75.0,
    "ankle_damp": 12.0,
    "kp_hip": 30.0,
    "kp_knee": 20.0,
    "kd_hip": 3.0,
    "kd_knee": 2.0,
    "adaptive_beta": 8.0,
    "gait_amp": 0.08,
    "gait_freq": 1.2,
}

DEFAULT_BIPED3D_FIXED_CONFIG: dict[str, float] = {
    "m_torso": 3.6,
    "m_leg": 1.7,
    "l_leg": 0.86,
    "l_torso": 0.36,
    "hip_half_width": 0.115,
    "foot_half_width": 0.062,
    "foot_half_length": 0.135,
    "i_roll": 0.24,
    "i_pitch": 0.26,
    "i_yaw": 0.14,
    "k_hip_roll": 65.0,
    "k_hip_pitch": 95.0,
    "k_knee": 55.0,
    "k_bi": 14.0,
    "c_pas": 10.0,
    "ankle_pitch_stiff": 85.0,
    "ankle_pitch_damp": 13.0,
    "ankle_roll_stiff": 55.0,
    "ankle_roll_damp": 9.5,
    "kp_roll": 42.0,
    "kd_roll": 5.5,
    "kp_pitch": 36.0,
    "kd_pitch": 4.5,
    "kp_knee": 24.0,
    "kd_knee": 3.0,
    "adaptive_beta_roll": 5.0,
    "adaptive_beta_pitch": 5.0,
    "blackout_damp": 6.0,
    "gait_amp": 0.075,
    "gait_freq": 1.15,
    "roll_sway_amp": 0.025,
}

DEFAULT_COUPLED3D_FIXED_CONFIG: dict[str, float] = {
    "k_window": 8.0,
    "compact_bank_cap": 128.0,
    "s_floor": 1.0,
    "use_spatial_rope": 1.0,
    "m_torso": 4.2,
    "m_leg": 1.7,
    "l_leg": 0.86,
    "l_torso": 0.36,
    "hip_half_width": 0.10,
    "foot_half_width": 0.056,
    "foot_half_length": 0.132,
    "i_roll": 0.24,
    "i_pitch": 0.26,
    "i_yaw": 0.14,
    "k_hip_yaw": 0.0,
    "k_hip_roll": 2.0,
    "k_hip_pitch": 0.0,
    "k_knee": 2.0,
    "k_bi": 0.0,
    "c_pas": 0.2,
    "ankle_pitch_stiff": 14.0,
    "ankle_pitch_damp": 3.5,
    "ankle_roll_stiff": 50.0,
    "ankle_roll_damp": 8.0,
    "kp_yaw": 40.0,
    "kd_yaw": 5.5,
    "tau_yaw_cap": 12.0,
    "yaw_sw_align": 0.0,
    "k_yaw_steer": 0.0,
    "kp_roll": 88.0,
    "kd_roll": 9.0,
    "kp_pitch": 95.0,
    "kd_pitch": 10.0,
    "kp_knee": 85.0,
    "kd_knee": 7.0,
    "kp_ankle_pitch": 28.0,
    "kd_ankle_pitch": 3.0,
    "kp_ankle_roll": 24.0,
    "kd_ankle_roll": 3.0,
    "ankle_deadband": 0.0,
    "adaptive_beta_roll": 2.2,
    "adaptive_beta_pitch": 2.2,
    "adaptive_beta_yaw": 2.0,
    "blackout_damp": 6.5,
    "pitch_blackout_gain": 0.5,
    "v_target": 0.55,
    "gait_amp": 0.40,
    "gait_freq": 2.0,
    "roll_sway_amp": 0.032,
    "pitch_lean_ref": 0.075,
    "ankle_pushoff": 6.0,
    "swing_knee_lift": 0.50,
    "k_step_lift": 8.0,
    "step_clear_margin": 0.020,
    "k_cp_sag": 0.55,
    "k_cp_lat": 0.36,
    "k_retract": 0.0,
}

DEFAULT_QUADRUPED3D_FIXED_CONFIG: dict[str, float] = {
    "k_window": 8.0,
    "compact_bank_cap": 128.0,
    "s_floor": 1.0,
    "use_spatial_rope": 1.0,
    "m_trunk": 7.2,
    "m_leg": 1.2,
    "half_length": 0.22,
    "half_width": 0.14,
    "z_stand": 0.325,
    "k_abd_pas": 2.0,
    "k_hip_pas": 2.0,
    "k_knee_pas": 2.5,
    "c_pas": 0.30,
    "kp_abd": 85.0,
    "kd_abd": 4.0,
    "kp_hip": 100.0,
    "kd_hip": 4.5,
    "kp_knee": 105.0,
    "kd_knee": 4.5,
    "kp_roll_z": 0.24,
    "kd_roll_z": 0.036,
    "kp_pitch_z": 0.28,
    "kd_pitch_z": 0.040,
    "kp_yaw": 0.45,
    "kd_yaw": 0.08,
    "tau_yaw_cap": 12.0,
    "adaptive_beta_roll": 2.4,
    "adaptive_beta_pitch": 2.4,
    "adaptive_beta_yaw": 2.2,
    "blackout_damp": 4.5,
    "v_target": 0.88,
    "trot_freq": 2.25,
    "duty_factor": 0.54,
    "stride_amp": 0.110,
    "swing_lift": 0.055,
    "k_step_lift": 1.10,
    "step_clear_margin": 0.028,
    "k_cp_sag": 0.08,
    "k_cp_lat": 0.18,
    "k_yaw_steer": 0.24,
}

DEFAULT_QUADRUPED_CLIMB_FIXED_CONFIG: dict[str, float] = {
    "k_window": 8.0,
    "compact_bank_cap": 96.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    "m_trunk": 7.0,
    "m_leg": 1.05,
    "l_thigh": 0.245,
    "l_shin": 0.240,
    "half_length": 0.245,
    "half_width": 0.160,
    "z_stand": 0.355,
    "k_abd_pas": 1.2,
    "k_hip_pas": 1.4,
    "k_knee_pas": 1.6,
    "c_pas": 0.12,
    "use_grf_cone_proj": 1.0,
    "grf_mu_est": 0.42,
    "grf_kp_z": 440.0,
    "grf_kd_z": 36.0,
    "grf_k_roll": 150.0,
    "grf_k_pitch": 185.0,
    "grf_kx": 105.0,
    "grf_ky": 75.0,
    "grf_k_yaw": 80.0,
    "stance_pd_scale": 0.58,
    "grf_td_ramp": 0.06,
    "climb_lift_delay": 0.18,
    "k_climb_pitch": 0.55,
    "edge_avoid_margin": 0.032,
    "grf_fn_ratio": 0.68,
    "kp_abd": 60.0,
    "kd_abd": 3.4,
    "kp_hip": 70.0,
    "kd_hip": 3.8,
    "kp_knee": 74.0,
    "kd_knee": 4.0,
    "kp_roll_z": 0.26,
    "kd_roll_z": 0.042,
    "kp_pitch_z": 0.28,
    "kd_pitch_z": 0.044,
    "kp_yaw": 0.58,
    "kd_yaw": 0.095,
    "adaptive_beta_roll": 3.4,
    "adaptive_beta_pitch": 3.4,
    "adaptive_beta_yaw": 3.8,
    "blackout_damp": 6.5,
    "h_trot_max": 0.078,
    "crawl_freq": 1.85,
    "crawl_duty": 0.76,
    "crawl_com_shift": 0.032,
    "v_target": 0.98,
    "trot_freq": 2.20,
    "duty_factor": 0.56,
    "stride_amp": 0.125,
    "swing_lift": 0.072,
    "k_step_lift": 1.12,
    "step_clear_margin": 0.036,
    "k_cp_sag": 0.11,
    "k_cp_lat": 0.20,
    "k_yaw_steer": 0.28,
}

DEFAULT_QUADRUPED_PARKOUR_FIXED_CONFIG: dict[str, float] = {
    "k_window": 8.0,
    "compact_bank_cap": 112.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    "m_trunk": 8.2,
    "m_leg": 0.92,
    "l_thigh": 0.265,
    "l_shin": 0.260,
    "half_length": 0.265,
    "half_width": 0.175,
    "z_stand": 0.375,
    "k_abd_pas": 1.4,
    "k_hip_pas": 1.6,
    "k_knee_pas": 1.8,
    "c_pas": 0.10,
    "use_grf_cone_proj": 1.0,
    "grf_mu_est": 0.44,
    "grf_kp_z": 520.0,
    "grf_kd_z": 40.0,
    "grf_k_roll": 200.0,
    "grf_k_pitch": 240.0,
    "grf_kx": 135.0,
    "grf_ky": 78.0,
    "grf_k_yaw": 80.0,
    "stance_pd_scale": 0.48,
    "grf_td_ramp": 0.06,
    "grf_fn_ratio": 0.78,
    "stone_margin": 0.062,
    "gap_reach_gain": 1.30,
    "mu_ice_floor": 0.18,
    "slip_cone_decay": 0.72,
    "ice_vel_scale": 0.80,
    "kp_abd": 60.0,
    "kd_abd": 3.6,
    "kp_hip": 76.0,
    "kd_hip": 4.0,
    "kp_knee": 82.0,
    "kd_knee": 4.2,
    "kp_roll_z": 0.28,
    "kd_roll_z": 0.044,
    "kp_pitch_z": 0.30,
    "kd_pitch_z": 0.044,
    "kp_yaw": 0.64,
    "kd_yaw": 0.10,
    "adaptive_beta_roll": 3.6,
    "adaptive_beta_pitch": 3.6,
    "adaptive_beta_yaw": 4.0,
    "blackout_damp": 7.5,
    "v_target": 1.22,
    "trot_freq": 2.42,
    "duty_factor": 0.54,
    "stride_amp": 0.145,
    "swing_lift": 0.075,
    "k_step_lift": 1.25,
    "step_clear_margin": 0.038,
    "k_cp_sag": 0.11,
    "k_cp_lat": 0.22,
    "k_yaw_steer": 0.24,
}

DEFAULT_VERIFIED_SHIELD_FIXED_CONFIG: dict[str, float] = {
    **DEFAULT_QUADRUPED_PARKOUR_FIXED_CONFIG,
    "k_window": 10.0,
    "compact_bank_cap": 128.0,
    "m_trunk": 8.8,
    "l_thigh": 0.268,
    "l_shin": 0.263,
    "half_length": 0.276,
    "half_width": 0.180,
    "z_stand": 0.382,
    "k_abd_pas": 1.5,
    "k_hip_pas": 1.7,
    "k_knee_pas": 1.9,
    "c_pas": 0.09,
    "grf_mu_est": 0.46,
    "grf_kp_z": 540.0,
    "grf_k_roll": 210.0,
    "grf_k_pitch": 250.0,
    "grf_kx": 140.0,
    "grf_ky": 80.0,
    "grf_k_yaw": 85.0,
    "stance_pd_scale": 0.55,
    "grf_td_ramp": 0.08,
    "shield_enabled": 1.0,
    "neural_policy_gain": 0.75,
    "tau_max_shield": 35.0,
    "tau_res_cap": 2.6,
    "dtau_rate_cap": 28.0,
    "grf_trust_radius": 8.5,
    "foothold_trust_radius": 0.032,
    "stone_margin": 0.070,
    "gap_reach_gain": 1.42,
    "mu_ice_floor": 0.22,
    "slip_cone_decay": 0.85,
    "ice_vel_scale": 0.86,
    "cbf_tilt_max": 0.44,
    "cbf_gamma_dt": 0.25,
    "cbf_corr_gain": 150.0,
    "cov_min_gate": 0.32,
    "blackout_damp": 8.0,
    "kp_roll_z": 0.30,
    "kd_roll_z": 0.045,
    "kp_pitch_z": 0.32,
    "kd_pitch_z": 0.045,
    "kp_yaw": 0.66,
    "adaptive_beta_roll": 3.8,
    "adaptive_beta_pitch": 3.8,
    "adaptive_beta_yaw": 4.2,
    "v_target": 1.20,
    "trot_freq": 2.38,
    "duty_factor": 0.57,
    "stride_amp": 0.148,
    "swing_lift": 0.090,
    "k_step_lift": 1.35,
    "step_clear_margin": 0.050,
    "k_cp_sag": 0.12,
    "k_cp_lat": 0.23,
}

DEFAULT_BIPED3D_CLIMB_FIXED_CONFIG: dict[str, float] = {
    **DEFAULT_COUPLED3D_FIXED_CONFIG,
    "k_window": 8.0,
    "compact_bank_cap": 112.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    "m_torso": 4.2,
    "m_leg": 1.48,
    "l_leg": 0.86,
    "l_torso": 0.36,
    "hip_half_width": 0.165,
    "foot_half_width": 0.085,
    "foot_half_length": 0.170,
    "k_hip_yaw": 0.8,
    "k_hip_roll": 1.8,
    "k_hip_pitch": 1.0,
    "k_knee": 1.8,
    "k_bi": 0.0,
    "c_pas": 0.06,
    "ankle_pitch_stiff": 15.0,
    "ankle_pitch_damp": 3.8,
    "ankle_roll_stiff": 26.0,
    "ankle_roll_damp": 6.0,
    "kp_yaw": 48.0,
    "kd_yaw": 7.0,
    "tau_yaw_cap": 14.0,
    "yaw_sw_align": 0.0,
    "k_yaw_steer": 0.0,
    "kp_roll": 78.0,
    "kd_roll": 7.4,
    "kp_pitch": 80.0,
    "kd_pitch": 7.8,
    "kp_knee": 64.0,
    "kd_knee": 5.0,
    "kp_ankle_pitch": 24.0,
    "kd_ankle_pitch": 3.0,
    "kp_ankle_roll": 20.0,
    "kd_ankle_roll": 2.8,
    "ankle_deadband": 0.04,
    "adaptive_beta_roll": 3.0,
    "adaptive_beta_pitch": 3.0,
    "adaptive_beta_yaw": 3.0,
    "blackout_damp": 12.0,
    "pitch_blackout_gain": 0.50,
    "climb_lift_delay": 0.10,
    "k_climb_pitch": 1.25,
    "edge_avoid_margin": 0.022,
    "mu_ice_floor": 0.22,
    "slip_cone_decay": 0.65,
    "ice_vel_scale": 0.84,
    "zmp_margin": 0.024,
    "shield_enabled": 1.0,
    "neural_policy_gain": 0.72,
    "tau_max_shield": 42.0,
    "tau_res_cap": 2.8,
    "dtau_rate_cap": 30.0,
    "cbf_tilt_max": 0.44,
    "cbf_gamma_dt": 0.24,
    "cbf_corr_gain": 85.0,
    "cov_min_gate": 0.20,
    "v_target": 0.78,
    "gait_amp": 0.45,
    "gait_freq": 2.04,
    "roll_sway_amp": 0.012,
    "pitch_lean_ref": 0.089,
    "ankle_pushoff": 11.5,
    "swing_knee_lift": 0.64,
    "k_step_lift": 11.5,
    "step_clear_margin": 0.048,
    "k_cp_sag": 0.44,
    "k_cp_lat": 0.27,
    "k_retract": 0.03,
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
    polish: bool = False
    polish_budget: int = 12
    camera_screen: bool = False
    camera_episodes: int = 4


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


_PROMOTED_DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
    r"(?:def|theorem|lemma|structure|inductive|abbrev|instance)\b"
)
_PROMOTED_NS_RE = re.compile(r"(?m)^\s*namespace\s+Discovered\.\w+")


def load_discovered_axioms(workspace: Path) -> str | None:
    """Read Axioms/Discovered.lean when it contains promoted definitions beyond the empty stub."""
    discovered_path = workspace / "Axioms" / "Discovered.lean"
    if not discovered_path.exists():
        return None
    raw = discovered_path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    cleaned = strip_lean_comments(raw)
    if _PROMOTED_NS_RE.search(cleaned) or _PROMOTED_DECL_RE.search(cleaned):
        return raw
    return None


def is_exploration_step(step_id: int, occupied_count: int, unoccupied: list[str]) -> bool:
    """Return True when MAP-Elites should steer the Proposer toward an unoccupied niche."""
    return bool(unoccupied) and (occupied_count < 4 or step_id % 3 == 0)


def build_exploration_directive(
    step_id: int,
    occupied_count: int,
    unoccupied: list[str],
    track: str,
) -> str:
    """Build a MAP-Elites steering directive for basin-jump exploration or parent refinement."""
    if is_exploration_step(step_id, occupied_count, unoccupied):
        target_niche = unoccupied[(step_id - 1) % len(unoccupied)]
        if track == "codesign":
            guidance = (
                "Vary morphology scale (`mass`, `length`, `inertia`) and tendon stiffness (`k_t`, "
                "including rigid `k_t = 0.0` vs compliant `k_t > 0.0`) boldly instead of "
                "micro-tweaking the same parent."
            )
        elif track == "gct":
            guidance = (
                "Vary `k_window`, `compact_bank_cap`, and mechanism complexity flags "
                "(`use_spatial_rope`, `use_anchor_refresh`, `min_parallax_ctrl`, "
                "`causal_window_align`, `bounded_memory`) boldly to reach the target regime."
            )
        elif track == "coupled":
            guidance = (
                "Jointly balance perception memory/window budget (`k_window`, `compact_bank_cap`, "
                "`use_spatial_rope`, `use_anchor_refresh`, `min_parallax_ctrl`) and tendon "
                "compliance/control (`k_t`, `c_t`, `kp`, `kd`, `energy_shaping_gain`) to reach "
                "the target safety, efficiency, and memory tier."
            )
        elif track == "multilink":
            guidance = (
                "Jointly tune 2-link morphology (`m1`, `m2`, `l1`, `l2`), biarticular/cubic "
                "tendons (`k_hip`, `k_knee`, `k_bi`, `k_cubic`, `c_hip`, `c_knee`), and adaptive "
                "gain scheduling (`kp1`, `kp2`, `kd1`, `kd2`, `adaptive_beta`) to achieve zero "
                "friction violations, >= 98% recovery, and ultra-low Cost of Transport."
            )
        elif track == "biped":
            guidance = (
                "Jointly evolve 3-link MuJoCo masses (`m_torso`, `m_stance`, `m_swing`), "
                "compliant ankle and biarticular hip-knee tendons (`ankle_stiff`, `ankle_damp`, "
                "`k_hip`, `k_knee`, `k_bi`, `c_pas`), gait cadence (`gait_amp`, `gait_freq`), "
                "and adaptive gain scheduling (`kp_hip`, `kp_knee`, `adaptive_beta`) to reach "
                ">= 95% survival, Poincaré ratio <= 1.05, and ultra-low CoT (< 0.006)."
            )
        elif track == "biped3d":
            guidance = (
                "Jointly evolve 3D stance/foot geometry (`hip_half_width`, `foot_half_width`, "
                "`foot_half_length`, `m_torso`, `m_leg`), 3D passive roll/pitch/biarticular "
                "tendons and 2-axis ankles (`k_hip_roll`, `k_hip_pitch`, `k_knee`, `k_bi`, "
                "`c_pas`, `ankle_pitch_stiff`, `ankle_roll_stiff`, `ankle_roll_damp`), "
                "coupled roll+pitch adaptive schedules (`adaptive_beta_roll`, "
                "`adaptive_beta_pitch`), `blackout_damp`, `pitch_blackout_gain`, "
                "3D LIPM capture-point gains (`k_cp_sag`, `k_cp_lat`), and 3D stepping "
                "(`gait_amp`, `gait_freq`, `roll_sway_amp`, `swing_knee_lift`) to survive "
                "lateral+sagittal pushes, cross-slope camber, and IMU blackouts with "
                "100% survival, minimal net foot slip, roll <= 6 deg, Poincaré <= 1.05, "
                "and CoT < 0.009."
            )
        elif track == "coupled3d":
            guidance = (
                "Jointly co-evolve Verified-GCT streaming 3D perception (`s_floor = 2.0`, "
                "`k_window`, `compact_bank_cap`, `use_spatial_rope = 1.0`) with 12-DOF forward "
                "3D bipedal walking (`hip_half_width`, `foot_half_width`, `foot_half_length`, "
                "`v_target`, `gait_amp`, `gait_freq`, `pitch_lean_ref`, `ankle_pushoff`, "
                "`swing_knee_lift`, `k_step_lift`, `step_clear_margin`, `kp_yaw`, `kd_yaw`, "
                "`tau_yaw_cap`, `k_cp_sag`, `k_cp_lat`, `adaptive_beta_roll/pitch/yaw`, "
                "`blackout_damp`, `pitch_blackout_gain`) while keeping swing PD moderate "
                "(`kp_knee ~ 58-74`, `kp_pitch ~ 76-88`, `kp_roll ~ 76-88`, `k_retract <= 0.15`, "
                "low passive hip/knee springs) so `mean_cot < 1.65` (must be `< 2.20` to pass!) "
                "alongside `100%` survival, `mean_forward_x_m >= 1.85 m`, "
                "`median_peak_yaw_deg <= 18 deg`, and minimal toe-stubs."
            )
        elif track == "quadruped3d":
            guidance = (
                "Jointly co-evolve Verified-GCT streaming 3D perception (`s_floor = 2.0`, "
                "`k_window`, `compact_bank_cap`, `use_spatial_rope = 1.0`) with general 12-DOF "
                "quadruped diagonal-trot locomotion (`half_length`, `half_width`, `m_trunk`, "
                "`m_leg`, `z_stand`, `v_target`, `trot_freq`, `duty_factor`, `stride_amp`, "
                "`swing_lift`, `k_step_lift`, `step_clear_margin`, `kp_abd/hip/knee`, "
                "`kp_roll_z`, `kp_pitch_z`, `kp_yaw`, `k_cp_sag`, `k_cp_lat`, `k_yaw_steer`, "
                "`adaptive_beta_roll/pitch/yaw`, `blackout_damp`) for 100% survival over "
                "randomized uneven 3D step tiles, `mean_forward_x_m >= 3.0 m`, "
                "`median_peak_yaw_deg <= 12 deg`, minimal toe-stubs, and `mean_cot < 1.35`."
            )
        elif track == "quadruped_climb":
            guidance = (
                "Jointly co-evolve Verified-GCT (`s_floor = 2.0`, `use_spatial_rope = 1.0`), "
                "leg morphology (`l_thigh`, `l_shin`, `half_length`, `half_width`, `z_stand`), "
                "runtime GRF friction-cone allocation (`use_grf_cone_proj = 1.0`, `grf_mu_est`, "
                "`grf_kp_z`, `grf_k_roll/pitch`, `grf_kx/ky/k_yaw`), and the certified Trot <-> "
                "3-Foot Static Crawl supervisor (`h_trot_max`, `crawl_freq`, `crawl_duty`, "
                "`crawl_com_shift`) for 100% survival, 100% tall-ledge climb (`11-15 cm`), "
                "`mean_forward_x_m >= 3.0 m`, low slip, minimal toe-stubs, and `mean_cot < 1.35`."
            )
        elif track == "quadruped_parkour":
            guidance = (
                "Jointly co-evolve Verified-GCT (`s_floor = 2.0`, `use_spatial_rope = 1.0`), "
                "long-reach leg morphology (`l_thigh`, `l_shin`, `half_length`, `half_width`), "
                "runtime GRF cone allocation (`use_grf_cone_proj = 1.0`, `stance_pd_scale`, "
                "`grf_fn_ratio`), stone foothold targeting (`stone_margin`, `gap_reach_gain`), "
                "and adaptive ice friction-cone shrinking (`mu_ice_floor`, `slip_cone_decay`, "
                "`ice_vel_scale`) for 100% canyon clearance across open gaps & slick ice, "
                "`mean_gap_drops <= 0.50`, `mean_forward_x_m >= 3.80 m`, and `mean_cot < 1.45`."
            )
        else:
            guidance = "Explore a distinct parameter basin rather than micro-tweaking one parent."
        return (
            f"Mode: EXPLORE (basin-jump exploration). "
            f"Target unoccupied niche: `{target_niche}` "
            f"({occupied_count} niches occupied, {len(unoccupied)} target niches remaining). "
            f"{guidance}"
        )

    return (
        f"Mode: EXPLOIT (mutation/crossover refinement). "
        f"Refine or recombine the sampled parent elites ({occupied_count} niches occupied) to "
        "improve score and formal proof strength while preserving physical feasibility."
    )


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
    camera_lock: asyncio.Lock | None = None,
    local_sem: asyncio.Semaphore | None = None,
    lean_pool: LeanVerifierPool | None = None,
    jax_pool: JaxWorkerPool | None = None,
) -> dict[str, Any]:
    workspace = cfg.workspace
    track_spec = get_track_spec(cfg.track)
    lock = state_lock or asyncio.Lock()
    cam_lock = camera_lock or asyncio.Lock()
    ledger_path = workspace / "ledger.jsonl"
    winner_path = workspace / track_spec.candidate_rel
    scratch_rel = f"Candidate_{cfg.track}_{os.getpid()}_w{worker_id}.lean"
    scratch_path = workspace / scratch_rel
    axioms = (workspace / track_spec.axiom_rel).read_text(encoding="utf-8")

    async with lock:
        history_summary = load_recent_ledger(ledger_path)
        parents = archive.sample_parents(k=2, track=cfg.track)
        archive_summary = archive.format_summary(track=cfg.track)
        occupied_count = len(archive.all_elites(track=cfg.track))
        unoccupied = archive.unoccupied_niches(track=cfg.track)

    mode = "explore" if is_exploration_step(step_id, occupied_count, unoccupied) else "exploit"
    exploration_directive = build_exploration_directive(
        step_id,
        occupied_count,
        unoccupied,
        cfg.track,
    )
    discovered_axioms = load_discovered_axioms(workspace)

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

    prompt_sections = [f"Read-only {track_spec.axiom_rel}:\n{axioms}"]
    if discovered_axioms is not None:
        prompt_sections.append(
            "Promoted Macro-Axioms (Axioms/Discovered.lean — you may import Axioms.Discovered "
            f"to reuse and compose these):\n{discovered_axioms}"
        )
    prompt_sections.extend(
        [
            f"MAP-Elites Archive ({cfg.track}):\n{archive_summary}",
            f"Search Directive:\n{exploration_directive}",
            f"Sampled Parents for Mutation/Crossover:\n{parent_block}",
            f"Recent Ledger:\n{history_summary}",
            "Formatting Rule: Do NOT put a `module` header in `lean_code`; use plain `import ...`.",
        ]
    )
    user_prompt = "\n\n".join(prompt_sections)

    proposer_model, fallback_model = _select_step_proposer(cfg, step_id)
    worker_tag = f"[Step {step_id}][W{worker_id}][{cfg.track}]"
    print(f"{worker_tag} Proposing via {cfg.provider}/{proposer_model} ({mode})...", flush=True)
    try:
        proposal, used_model = await _request_proposal(
            client,
            proposer_model,
            [
                {"role": "system", "content": track_spec.system_prompt},
                {"role": "user", "content": user_prompt},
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
            "mode": mode,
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
                        "mode": mode,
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
                "mode": mode,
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
                    "mode": mode,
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
                polish_meta: dict[str, Any] | None = None
                if cfg.polish and sim_res.get("passed", False):

                    async def _polish_sim(cand_cfg: dict[str, Any]) -> dict[str, Any]:
                        return await _run_jax_gate(
                            cand_cfg,
                            workspace,
                            adversarial=cfg.adversarial,
                            track=cfg.track,
                            red_team=cfg.red_team,
                            local_sem=local_sem,
                            jax_pool=jax_pool,
                        )

                    async def _polish_lean(patched_src: str) -> tuple[bool, str]:
                        scratch_path.write_text(patched_src, encoding="utf-8")
                        return await _run_lean_gate(
                            workspace,
                            scratch_rel,
                            axiom_hashes,
                            local_sem=local_sem,
                            lean_pool=lean_pool,
                        )

                    polish_res = await polish_verified_candidate(
                        lean_code=final_lean,
                        sim_config=reconciled_cfg,
                        sim_result=sim_res,
                        track=cfg.track,
                        sim_fn=_polish_sim,
                        lean_check_fn=_polish_lean,
                        budget=cfg.polish_budget,
                        seed=step_id,
                    )
                    polish_meta = {
                        "improved": polish_res.improved,
                        "evals": polish_res.evals,
                        "delta_score": polish_res.delta_score,
                        "lean_rechecks": polish_res.lean_rechecks,
                        "patched_params": polish_res.patched_params,
                    }
                    if polish_res.improved:
                        final_lean = polish_res.lean_code
                        reconciled_cfg = polish_res.sim_config
                        sim_res = polish_res.sim_result
                        print(
                            f"{worker_tag} POLISHED +{polish_res.delta_score:.2f} "
                            f"({polish_res.evals} evals, {polish_res.lean_rechecks} Lean rechecks) "
                            f"-> {polish_res.patched_params}",
                            flush=True,
                        )

                cam_ok = True
                cam_res: dict[str, Any] | None = None
                if cfg.camera_screen and sim_res.get("passed", False):
                    async with lock:
                        run_cam, _ = should_trigger_camera_screen(
                            archive,
                            reconciled_cfg,
                            sim_res,
                            track=cfg.track,
                        )
                    if run_cam:
                        print(
                            f"{worker_tag} Live depth-cam screen ({cfg.camera_episodes} ep)...",
                            flush=True,
                        )
                        async with cam_lock:
                            cam_res = await asyncio.to_thread(
                                run_camera_screen,
                                reconciled_cfg,
                                track=cfg.track,
                                adversarial=cfg.adversarial,
                                n_episodes=cfg.camera_episodes,
                            )
                        sim_res, cam_ok = apply_camera_screen_gate(sim_res, cam_res)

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
                    if not cam_ok:
                        status_str = "FALSIFIED_IN_CAMERA"
                    elif sim_res["passed"]:
                        status_str = "VERIFIED"
                    else:
                        status_str = "FALSIFIED_IN_SIM"
                    entry = {
                        "step": step_id,
                        "track": cfg.track,
                        "mode": mode,
                        "proposer_model": used_model,
                        "status": status_str,
                        "hypothesis": hypothesis,
                        "sim_config": reconciled_cfg,
                        "param_mismatches": param_mismatches,
                        "sim": sim_res,
                        "niche": niche_key,
                        "archived": archived,
                    }
                    if polish_meta is not None:
                        entry["polish"] = polish_meta
                    if cam_res is not None:
                        entry["camera_screen"] = cam_res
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
    elif track == "codesign":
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
    elif track == "coupled":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="coupled",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_COUPLED_FIXED_CONFIG,
            track="coupled",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="coupled",
        )
    elif track == "multilink":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="multilink",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_MULTILINK_FIXED_CONFIG,
            track="multilink",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="multilink",
        )
    elif track == "biped":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="biped",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_BIPED_FIXED_CONFIG,
            track="biped",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="biped",
        )
    elif track == "biped3d":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="biped3d",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_BIPED3D_FIXED_CONFIG,
            track="biped3d",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="biped3d",
        )
    elif track == "coupled3d":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="coupled3d",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_COUPLED3D_FIXED_CONFIG,
            track="coupled3d",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="coupled3d",
        )
    elif track == "quadruped3d":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="quadruped3d",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_QUADRUPED3D_FIXED_CONFIG,
            track="quadruped3d",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="quadruped3d",
        )
    elif track == "quadruped_climb":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="quadruped_climb",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_QUADRUPED_CLIMB_FIXED_CONFIG,
            track="quadruped_climb",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="quadruped_climb",
        )
    elif track == "quadruped_parkour":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="quadruped_parkour",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_QUADRUPED_PARKOUR_FIXED_CONFIG,
            track="quadruped_parkour",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="quadruped_parkour",
        )
    elif track == "verified_shield":
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="verified_shield",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_VERIFIED_SHIELD_FIXED_CONFIG,
            track="verified_shield",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="verified_shield",
        )
    else:
        baseline = run_jax_falsifier(
            {},
            workspace,
            adversarial=adversarial,
            track="biped3d_climb",
        )
        candidate_source = (workspace / track_spec.candidate_rel).read_text(encoding="utf-8")
        fixed_cfg, _ = reconcile_parameters(
            candidate_source,
            DEFAULT_BIPED3D_CLIMB_FIXED_CONFIG,
            track="biped3d_climb",
        )
        fixed = run_jax_falsifier(
            fixed_cfg,
            workspace,
            adversarial=adversarial,
            track="biped3d_climb",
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
        polish=args.polish,
        polish_budget=args.polish_budget,
        camera_screen=args.camera_screen,
        camera_episodes=args.camera_episodes,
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
    camera_lock = asyncio.Lock()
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
                        camera_lock=camera_lock,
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
        help="Provider name defined in providers.py (marin)",
    )
    parser.add_argument(
        "--track",
        choices=sorted(TRACK_SPECS),
        default="gct",
        help=(
            "Discovery track: gct, codesign, coupled, multilink, biped, biped3d, "
            "coupled3d, quadruped3d, quadruped_climb, quadruped_parkour, "
            "verified_shield, or biped3d_climb"
        ),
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
        "--polish",
        action="store_true",
        help="Run Lean-reverified continuous parameter polish on verified candidates",
    )
    parser.add_argument(
        "--polish-budget",
        type=_positive_int,
        default=12,
        help="Max simulator evaluations per candidate during continuous polish (>= 1)",
    )
    parser.add_argument(
        "--camera-screen",
        action="store_true",
        help="Run elite-triggered live depth-camera screening gate on vision tracks",
    )
    parser.add_argument(
        "--camera-episodes",
        type=_positive_int,
        default=4,
        help="Number of live occluded depth-cam episodes per elite screen (>= 1)",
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
