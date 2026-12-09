"""Tests for `--track biped3d_climb` (12-DOF 3D biped stair climb, ice ZMP & safety shield)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from archive import compute_niche, format_niche_key
from falsify_biped3d_climb_mujoco import (
    DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE,
    VERIFIED_BIPED_CLIMB_SEED,
    BipedSafetyShield,
    evaluate_biped3d_climb_mujoco,
)
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper

WORKSPACE = Path(__file__).resolve().parent.parent


def test_biped3d_climb_lean_reconcile_archive_and_promote_strip() -> None:
    lean_src = (WORKSPACE / "Biped3DClimbCandidate.lean").read_text(encoding="utf-8")

    proposed = {
        "shield_enabled": 0.0,
        "climb_lift_delay": 0.0,
        "edge_avoid_margin": 0.0,
        "zmp_margin": 0.0,
    }
    cfg, mismatches = reconcile_sim_config(lean_src, proposed, track="biped3d_climb")
    assert len(mismatches) == 4
    assert cfg["shield_enabled"] == 1.0
    assert cfg["climb_lift_delay"] > 0.0
    assert cfg["edge_avoid_margin"] > 0.0
    assert cfg["zmp_margin"] > 0.0

    stripped = strip_candidate_wrapper(lean_src)
    assert "namespace Biped3DClimbCandidate" not in stripped
    assert "end Biped3DClimbCandidate" not in stripped
    assert "theorem icy_stair_ankle_zmp_cone_certified" in stripped

    top_niche = format_niche_key(
        compute_niche(
            cfg,
            {
                "survival_rate": 0.95,
                "stair_clear_rate": 0.90,
                "mean_forward_x_m": 2.90,
                "mean_cot": 2.30,
                "intervention_rate": 0.28,
                "total_slew_violations": 0,
            },
            track="biped3d_climb",
        ),
        track="biped3d_climb",
    )
    assert top_niche == "biped3d_climb:agile:stair_shield:verified_biped"

    failed_niche = format_niche_key(
        compute_niche(
            DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE,
            {
                "survival_rate": 0.0,
                "stair_clear_rate": 0.0,
                "mean_forward_x_m": 0.60,
                "mean_cot": 3.0,
                "intervention_rate": 0.0,
                "total_slew_violations": 25,
            },
            track="biped3d_climb",
        ),
        track="biped3d_climb",
    )
    assert failed_niche == "biped3d_climb:slow:failed:basic"


def test_biped_safety_shield_invariants() -> None:
    shield = BipedSafetyShield(VERIFIED_BIPED_CLIMB_SEED)

    # 1. Icy ZMP ankle torque filter keeps CoP strictly inside sole margin and scales down on ice
    tau_dry, _ = shield.filter_ankle_zmp_ice(40.0, f_z_est=100.0, slip_level=0.0)
    tau_ice, did_ice = shield.filter_ankle_zmp_ice(40.0, f_z_est=100.0, slip_level=0.95)
    assert did_ice
    assert abs(tau_dry) <= 100.0 * (shield.foot_hl - shield.zmp_margin) + 1e-6
    assert abs(tau_ice) < abs(tau_dry)

    # 2. 12-DOF actuator box + slew-rate + saturation shield against adversarial +/-500 Nm spikes
    tau_prev = np.zeros(12, dtype=np.float64)
    tau_nn = np.full(12, 500.0, dtype=np.float64)
    tau_safe, did_int = shield.filter_12dof_torques(
        tau_prev,
        tau_base=np.zeros(12, dtype=np.float64),
        tau_nn_res=tau_nn,
        dq=np.ones(12, dtype=np.float64),
        in_blackout=False,
        coverage=1.0,
    )
    assert did_int
    assert shield.slew_violations == 0
    assert float(np.max(np.abs(tau_safe))) <= shield.tau_res_cap + 1e-6

    # 3. 12-DOF blackout isolation strictly dissipates energy for arbitrary corrupted neural torques
    dq = np.array([1.5, -2.0, 3.0, -2.5, 1.0, -1.0] * 2, dtype=np.float64)
    tau_bo, did_bo = shield.filter_12dof_torques(
        np.zeros(12, dtype=np.float64),
        tau_base=np.zeros(12, dtype=np.float64),
        tau_nn_res=np.full(12, 999.0, dtype=np.float64),
        dq=dq,
        in_blackout=True,
        coverage=0.1,
    )
    assert did_bo
    assert float(np.dot(tau_bo, dq)) < 0.0


def test_biped3d_climb_mujoco_discriminates_unshielded_vs_shielded() -> None:
    lean_src = (WORKSPACE / "Biped3DClimbCandidate.lean").read_text(encoding="utf-8")
    cfg, mismatches = reconcile_sim_config(lean_src, {}, track="biped3d_climb")
    assert mismatches == []

    baseline = evaluate_biped3d_climb_mujoco(DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE, n_episodes=4)
    shielded = evaluate_biped3d_climb_mujoco(cfg, n_episodes=4)

    assert not baseline["passed"]
    assert baseline["stair_clear_rate"] == 0.0
    assert baseline["total_slew_violations"] > 0

    assert shielded["survival_rate"] >= 0.75
    assert shielded["stair_clear_rate"] >= 0.75
    assert shielded["total_slew_violations"] == 0
