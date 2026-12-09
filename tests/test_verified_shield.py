"""Tests for the `--track verified_shield` Lean-certified neural runtime safety shield."""

from __future__ import annotations

from pathlib import Path

from archive import compute_niche, format_niche_key
from falsify_verified_shield_mujoco import (
    DEFAULT_UNSHIELDED_NEURAL_BASELINE,
    VERIFIED_SHIELD_SEED,
    VerifiedSafetyShield,
    evaluate_verified_shield_mujoco,
)
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper

WORKSPACE = Path(__file__).resolve().parent.parent


def test_verified_shield_lean_reconcile_archive_and_promote_strip() -> None:
    lean_src = (WORKSPACE / "VerifiedShieldCandidate.lean").read_text(encoding="utf-8")

    # Conflicting proposed values must be overridden by authoritative Lean defs
    proposed = {
        "shield_enabled": 0.0,
        "tau_max_shield": 120.0,
        "dtau_rate_cap": 99.0,
        "stone_margin": 0.001,
    }
    cfg, mismatches = reconcile_sim_config(lean_src, proposed, track="verified_shield")
    assert len(mismatches) == 4
    assert cfg["shield_enabled"] == 1.0
    assert cfg["tau_max_shield"] == 35.0
    assert cfg["dtau_rate_cap"] == 28.0
    assert cfg["stone_margin"] == 0.072

    # Wrapper stripping must remove outer VerifiedShieldCandidate namespace for promotion
    stripped = strip_candidate_wrapper(lean_src)
    assert "namespace VerifiedShieldCandidate" not in stripped
    assert "end VerifiedShieldCandidate" not in stripped
    assert "theorem cbf_tilt_barrier_certified" in stripped

    # MAP-Elites niche classification separates surgical vs guarded vs unshielded
    surgical_key = format_niche_key(
        compute_niche(
            cfg,
            {
                "survival_rate": 1.0,
                "canyon_clear_rate": 1.0,
                "mean_forward_x_m": 4.60,
                "mean_cot": 1.40,
                "intervention_rate": 0.18,
                "total_slew_violations": 0,
            },
            track="verified_shield",
        ),
        track="verified_shield",
    )
    assert surgical_key == "verified_shield:agile:surgical:verified_shield"

    unshielded_key = format_niche_key(
        compute_niche(
            DEFAULT_UNSHIELDED_NEURAL_BASELINE,
            {
                "survival_rate": 0.40,
                "canyon_clear_rate": 0.0,
                "mean_forward_x_m": 0.60,
                "mean_cot": 12.0,
                "intervention_rate": 0.0,
                "total_slew_violations": 200,
            },
            track="verified_shield",
        ),
        track="verified_shield",
    )
    assert unshielded_key == "verified_shield:slow:unsafe:unshielded"


def test_verified_safety_shield_runtime_invariants() -> None:
    shield = VerifiedSafetyShield(VERIFIED_SHIELD_SEED)

    # 1. Minimal intervention on safe foothold, hard barrier on chasm-bound neural jump
    safe_x, int_safe = shield.filter_foothold(1.00, 0.01, is_safe_fn=lambda x: 0.90 <= x <= 1.10)
    assert safe_x == 1.01
    assert not int_safe

    clamped_x, int_bad = shield.filter_foothold(1.00, 0.25, is_safe_fn=lambda x: 0.90 <= x <= 1.10)
    assert 0.90 <= clamped_x <= 1.10
    assert int_bad

    # 2. Adaptive ice friction-cone hard invariant on adversarial +/-200 N shear spike
    fx_out, fy_out, did_cone = shield.filter_grf(
        fx_nom=4.0,
        fy_nom=0.0,
        fx_nn=200.0,
        fy_nn=-180.0,
        fn=50.0,
        slip_level=0.95,
        mu_true=0.22,
    )
    assert did_cone
    assert abs(fx_out) + abs(fy_out) <= 0.22 * 50.0 + 1e-6

    # 3. Discrete-time CBF tilt barrier: zero correction inside safe interior, active near edge
    corr_ok, did_ok = shield.cbf_tilt_correction(theta=0.05, omega=0.0, dt=0.002)
    assert corr_ok == 0.0
    assert not did_ok

    corr_hi, did_hi = shield.cbf_tilt_correction(theta=0.43, omega=25.0, dt=0.002)
    assert did_hi
    assert corr_hi < 0.0

    # 4. Actuator box + slew-rate + saturation shield on adversarial +/-500 Nm neural spikes
    tau_prev = (1.0, 5.0, -4.0)
    tau_safe, did_tau = shield.filter_joint_torques(
        tau_prev,
        tau_base=(1.0, 5.0, -4.0),
        tau_nn_res=(0.0, 500.0, -500.0),
        dq=(0.0, 1.0, -1.0),
        in_blackout=False,
        coverage=1.0,
    )
    assert did_tau
    assert shield.slew_violations == 0
    for t_o, t_p in zip(tau_safe, tau_prev, strict=True):
        assert abs(t_o) <= shield.tau_max_shield + 1e-6
        assert abs(t_o - t_p) <= shield.dtau_rate_cap + 1e-6

    # 5. Blackout isolation annihilates arbitrary corrupted neural torque (tau_base=0 -> P <= 0)
    dq = (2.0, -3.0, 4.0)
    tau_bo, did_bo = shield.filter_joint_torques(
        (0.0, 0.0, 0.0),
        tau_base=(0.0, 0.0, 0.0),
        tau_nn_res=(999.0, -999.0, 999.0),
        dq=dq,
        in_blackout=True,
        coverage=0.1,
    )
    assert did_bo
    power = sum(t * v for t, v in zip(tau_bo, dq, strict=True))
    assert power < 0.0


def test_verified_shield_mujoco_discriminates_unshielded_vs_shielded() -> None:
    lean_src = (WORKSPACE / "VerifiedShieldCandidate.lean").read_text(encoding="utf-8")
    cfg, mismatches = reconcile_sim_config(lean_src, {}, track="verified_shield")
    assert mismatches == []

    baseline = evaluate_verified_shield_mujoco(DEFAULT_UNSHIELDED_NEURAL_BASELINE, n_episodes=4)
    shielded = evaluate_verified_shield_mujoco(cfg, n_episodes=4)

    assert not baseline["passed"]
    assert baseline["canyon_clear_rate"] < 0.50
    assert baseline["total_slew_violations"] > 0

    assert shielded["passed"]
    assert shielded["canyon_clear_rate"] >= 0.75
    assert shielded["total_slew_violations"] == 0
    assert shielded["intervention_rate"] <= 0.45
