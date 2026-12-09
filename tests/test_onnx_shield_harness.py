"""Contract tests for FixedPDJointTargetShield and ONNXClosedLoopPolicyWrapper."""

from __future__ import annotations

import numpy as np
import pytest

from onnx_shield_harness import (
    FixedPDJointTargetShield,
    FixedPDShieldConfig,
    ONNXClosedLoopPolicyWrapper,
    evaluate_fixed_pd_closed_loop,
    fixed_pd_torque,
    nav_velocity_envelope,
)


def test_fixed_pd_qdes_shield_enforces_headroom_slew_transparency_and_optimality() -> None:
    """Protects Lean Theorems 8 & 9: hard headroom + slew + transparency at fixed (kp, kd)."""
    kp = np.array([40.0, 50.0, 45.0, 35.0], dtype=np.float64)
    kd = np.array([1.5, 2.0, 1.8, 1.2], dtype=np.float64)
    tau_max = np.array([20.0, 20.0, 24.0, 24.0], dtype=np.float64)
    tau_margin = np.array([1.5, 1.5, 2.0, 2.0], dtype=np.float64)
    dtau_max = np.array([6.0, 6.0, 8.0, 8.0], dtype=np.float64)

    cfg = FixedPDShieldConfig(
        kp=kp,
        kd=kd,
        tau_max=tau_max,
        tau_margin=tau_margin,
        dtau_max=dtau_max,
    )
    shield = FixedPDJointTargetShield(cfg)
    rng = np.random.default_rng(7)

    # First tick: already-safe command must pass through with zero intervention.
    q0 = np.zeros(4)
    dq0 = np.zeros(4)
    q_des_safe_in = np.array([0.05, -0.04, 0.08, -0.06])
    res0 = shield.filter_q_des(q0, dq0, q_des_safe_in)
    assert not res0.intervened
    np.testing.assert_allclose(res0.q_des_safe, q_des_safe_in, atol=1e-12)
    tau_prev = res0.tau_out.copy()

    # Subsequent ticks: inject extreme OOD q_des spikes and verify hard invariants.
    for _ in range(40):
        q = rng.uniform(-0.8, 0.8, size=4)
        dq = rng.uniform(-3.0, 3.0, size=4)
        q_des_ood = rng.uniform(-25.0, 25.0, size=4)
        res = shield.filter_q_des(q, dq, q_des_ood)

        assert np.array_equal(shield.config.kp, kp)
        assert np.array_equal(shield.config.kd, kd)
        assert np.all(np.abs(res.tau_out) <= cfg.tau_limit + 1e-9)
        assert np.all(np.abs(res.tau_out - tau_prev) <= cfg.dtau_max + 1e-9)

        # Verify L1 minimal intervention on single-joint headroom projection:
        # any random safe candidate v cannot be strictly closer to q_des_ood.
        tau_lo = np.maximum(-cfg.tau_limit, tau_prev - cfg.dtau_max)
        tau_hi = np.minimum(cfg.tau_limit, tau_prev + cfg.dtau_max)
        v_safe = q + (kd * dq + rng.uniform(tau_lo, tau_hi)) / kp
        assert np.all(np.abs(res.q_des_safe - q_des_ood) <= np.abs(v_safe - q_des_ood) + 1e-9)
        tau_prev = res.tau_out.copy()


def test_latched_fallen_hysteresis_ignores_glitches_and_dissipates_once_latched() -> None:
    """Protects Lean Theorem 10: hysteresis rejects 1-tick glitches; latch persists & dissipates."""
    cfg = FixedPDShieldConfig(
        kp=np.array([40.0, 40.0]),
        kd=np.array([1.5, 1.5]),
        tau_max=np.array([20.0, 20.0]),
        fall_tilt_rad=1.0,
        fall_hysteresis_ticks=3,
        passive_damp=3.0,
    )
    shield = FixedPDJointTargetShield(cfg)
    q = np.array([0.1, -0.1])
    dq = np.array([2.0, -1.5])

    # Two high-tilt ticks followed by an upright tick must NOT latch.
    for tilt in (1.3, 1.4, 0.2):
        res = shield.filter_q_des(q, dq, q + 0.05, tilt_rad=tilt)
        assert not res.fallen_latched

    # Three consecutive inverted ticks latch the fallen state permanently until reset().
    for i in range(3):
        res = shield.filter_q_des(q, dq, np.array([50.0, -50.0]), tilt_rad=1.4)
        assert res.fallen_latched == (i == 2)

    # Subsequent upright tick must stay latched and strictly dissipate power (tau . dq <= 0).
    res_after = shield.filter_q_des(q, dq, np.array([100.0, -100.0]), tilt_rad=0.0)
    assert res_after.fallen_latched
    assert float(np.dot(res_after.tau_out, dq)) <= 0.0

    # Explicit operator reset clears the latch.
    shield.reset()
    assert not shield.fallen_latched


def test_closed_loop_stateful_policy_comparison_and_nav_velocity_envelope() -> None:
    """Protects closed-loop non-interference on nominal ticks, OOD clamping, and nav gating."""
    cfg = FixedPDShieldConfig(
        kp=np.array([35.0, 35.0]),
        kd=np.array([1.2, 1.2]),
        tau_max=np.array([20.0, 20.0]),
        tau_margin=1.5,
        dtau_max=7.0,
    )

    # Stateful policy: tracks reference cleanly except for an OOD spike at steps 12..15.
    def stateful_policy(obs: np.ndarray, hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step = int(round(float(hidden[0])))
        q_ref = obs[2:4].astype(np.float64)
        q_des = q_ref + (np.array([4.0, -4.0]) if 12 <= step <= 15 else np.zeros(2))
        return q_des, np.array([step + 1.0], dtype=np.float32)

    wrapper = ONNXClosedLoopPolicyWrapper(
        stateful_policy, initial_hidden=np.array([0.0], dtype=np.float32)
    )

    state = {"q": np.zeros(2), "dq": np.zeros(2)}
    dt = 0.02

    def reset_env() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        state["q"] = np.zeros(2)
        state["dq"] = np.zeros(2)
        q_ref = np.zeros(2)
        obs = np.concatenate([state["q"], q_ref]).astype(np.float32)
        return obs, state["q"].copy(), state["dq"].copy(), 0.0

    def step_env(
        q_cmd: np.ndarray, step_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        tau = fixed_pd_torque(cfg.kp, cfg.kd, state["q"], state["dq"], q_cmd)
        acc = tau / 0.8 - 0.5 * state["dq"]
        state["dq"] = state["dq"] + dt * acc
        state["q"] = state["q"] + dt * state["dq"]
        q_ref = np.array(
            [0.12 * np.sin(0.15 * (step_idx + 1)), -0.10 * np.sin(0.15 * (step_idx + 1))]
        )
        obs = np.concatenate([state["q"], q_ref]).astype(np.float32)
        return obs, state["q"].copy(), state["dq"].copy(), 0.0, q_ref

    metrics = evaluate_fixed_pd_closed_loop(
        wrapper, cfg, n_steps=30, step_env=step_env, reset_env=reset_env
    )
    assert metrics.kp_unchanged
    assert metrics.unshielded_torque_violations > 0
    assert metrics.unshielded_slew_violations > 0
    assert metrics.shielded_torque_violations == 0
    assert metrics.shielded_slew_violations == 0
    assert metrics.shielded_peak_headroom_ratio <= (18.5 / 20.0) + 1e-6
    assert metrics.tracking_rmse_shielded < metrics.tracking_rmse_unshielded
    assert not metrics.fallen_latched

    # Nav velocity envelope: proportional scaling and full stop at zero confidence.
    v_half, w_half = nav_velocity_envelope(1.5, -1.2, v_max=1.0, w_max=0.8, map_confidence=0.5)
    assert v_half == pytest.approx(0.5)
    assert w_half == pytest.approx(-0.4)
    assert nav_velocity_envelope(1.5, -1.2, v_max=1.0, w_max=0.8, map_confidence=0.0) == (0.0, 0.0)
