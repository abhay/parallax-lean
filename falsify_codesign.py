"""Vectorized JAX rollout falsifier for Control & Morphology Co-Design.

Grounded in `Axioms/CoDesign.lean`, this evaluator simulates planar passive-assisted
stance-balancing and perturbation-recovery dynamics across randomized payload shifts,
initial conditions, terrain slopes, disturbance impulses, and friction perturbations.
"""

from __future__ import annotations

import json
import math
import sys
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

GRAVITY = 9.81
MAX_COT_THRESHOLD = 0.8
MIN_RECOVERY_RATE = 0.90

DEFAULT_CONFIG: dict[str, Any] = {
    "mass": 2.0,
    "length": 0.5,
    "inertia": 0.15,
    "k_t": 0.0,
    "c_t": 0.0,
    "q0": 0.0,
    "tau_max": 12.0,
    "omega_max": 12.0,
    "mu": 0.7,
    "kp": 0.0,
    "kd": 0.0,
    "energy_shaping_gain": 0.0,
    "num_rollouts": 256,
    "steps": 400,
    "dt": 0.01,
    "payload_shift_pct": 0.15,
    "seed": 0,
}


def _params_valid(
    mass: float,
    length: float,
    inertia: float,
    k_t: float,
    c_t: float,
    q0: float,
    tau_max: float,
    omega_max: float,
    mu: float,
    kp: float,
    kd: float,
    energy_shaping_gain: float,
    num_rollouts: int,
    steps: int,
    dt: float,
    payload_shift_pct: float,
) -> bool:
    scalars = (
        mass,
        length,
        inertia,
        k_t,
        c_t,
        q0,
        tau_max,
        omega_max,
        mu,
        kp,
        kd,
        energy_shaping_gain,
        dt,
        payload_shift_pct,
    )
    if not all(math.isfinite(x) for x in scalars):
        return False
    return (
        mass > 0.0
        and length > 0.0
        and inertia > 0.0
        and k_t >= 0.0
        and c_t >= 0.0
        and tau_max > 0.0
        and omega_max > 0.0
        and mu >= 0.0
        and num_rollouts > 0
        and steps > 0
        and dt > 0.0
        and 0.0 <= payload_shift_pct < 1.0
    )


@partial(jax.jit, static_argnames=("num_rollouts", "steps"))
def _run_batch_rollouts(
    mass: jax.Array,
    length: jax.Array,
    inertia: jax.Array,
    k_t: jax.Array,
    c_t: jax.Array,
    q0: jax.Array,
    tau_max: jax.Array,
    omega_max: jax.Array,
    mu: jax.Array,
    kp: jax.Array,
    kd: jax.Array,
    energy_shaping_gain: jax.Array,
    dt: jax.Array,
    payload_shift_pct: jax.Array,
    seed: jax.Array,
    *,
    num_rollouts: int,
    steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Simulate a vectorized batch of closed-loop stance-recovery rollouts."""
    key = jax.random.PRNGKey(seed)
    k_mass, k_q, k_qd, k_slope, k_samp, k_sphase, k_iamp, k_itc, k_mu = jax.random.split(key, 9)

    horizon_time = dt * jnp.asarray(steps, dtype=jnp.float32)
    mass_scales = jax.random.uniform(
        k_mass,
        shape=(num_rollouts,),
        minval=1.0 - payload_shift_pct,
        maxval=1.0 + payload_shift_pct,
    )
    m_eff_batch = mass * mass_scales
    q_init_batch = jax.random.uniform(k_q, shape=(num_rollouts,), minval=-0.45, maxval=0.45)
    qdot_init_batch = jax.random.uniform(k_qd, shape=(num_rollouts,), minval=-1.2, maxval=1.2)
    slope_batch = jax.random.uniform(k_slope, shape=(num_rollouts,), minval=-0.06, maxval=0.06)
    sway_amp_batch = jax.random.uniform(k_samp, shape=(num_rollouts,), minval=1.5, maxval=2.6)
    sway_phase_batch = jax.random.uniform(
        k_sphase, shape=(num_rollouts,), minval=0.0, maxval=2.0 * jnp.pi
    )
    imp_amp_batch = jax.random.uniform(k_iamp, shape=(num_rollouts,), minval=-1.5, maxval=1.5)
    imp_tc_batch = jax.random.uniform(
        k_itc,
        shape=(num_rollouts,),
        minval=0.20 * horizon_time,
        maxval=0.55 * horizon_time,
    )
    mu_batch = mu * jax.random.uniform(k_mu, shape=(num_rollouts,), minval=0.95, maxval=1.05)

    i_nom = inertia + mass * length * length
    mgl_nom = mass * GRAVITY * length
    imp_sigma = jnp.asarray(0.08, dtype=jnp.float32)
    sway_end = 0.65 * horizon_time
    step_times = jnp.arange(steps, dtype=jnp.float32) * dt

    def evaluate_forces(
        q: jax.Array,
        qdot: jax.Array,
        t: jax.Array,
        m_eff: jax.Array,
        i_eff: jax.Array,
        slope: jax.Array,
        sway_amp: jax.Array,
        sway_phase: jax.Array,
        imp_amp: jax.Array,
        imp_tc: jax.Array,
        mu_eff: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        # Passive parallel elastic tendon anchored to the terrain-aligned foot
        # (reduces identically to Axioms/CoDesign.lean passiveTorque on level ground)
        tau_pas = -k_t * (q - slope - q0) - c_t * qdot

        # Symbolic state-feedback + passivity-based energy shaping
        energy_nom = 0.5 * i_nom * qdot * qdot + mgl_nom * (1.0 - jnp.cos(q))
        tau_cmd = -kp * q - kd * qdot - energy_shaping_gain * qdot * energy_nom

        # Actuator torque-speed envelope: |tau_m| <= tau_max * max(0, 1 - |qdot| / omega_max)
        tau_avail = tau_max * jnp.maximum(0.0, 1.0 - jnp.abs(qdot) / omega_max)
        tau_applied = jnp.clip(tau_cmd, -tau_avail, tau_avail)
        torque_ratio = jnp.abs(tau_cmd) / jnp.maximum(tau_avail, 1e-3)

        # Windowed stance sway loading + smooth external push impulse
        sway_window = jnp.where(t < sway_end, jnp.sin(jnp.pi * t / sway_end), 0.0)
        tau_sway = sway_amp * sway_window * jnp.sin(3.5 * t + sway_phase)
        tau_imp = imp_amp * jnp.exp(-0.5 * jnp.square((t - imp_tc) / imp_sigma))

        # Rigid-body planar inverted-pendulum dynamics
        tau_grav = m_eff * GRAVITY * length * jnp.sin(q)
        qddot = (tau_grav + tau_pas + tau_applied + tau_sway + tau_imp) / i_eff

        # Ground contact normal & tangential reaction forces in tilted terrain frame
        sin_q = jnp.sin(q)
        cos_q = jnp.cos(q)
        f_n_world = m_eff * (GRAVITY - length * qddot * sin_q - length * qdot * qdot * cos_q)
        f_t_world = m_eff * length * (qddot * cos_q - qdot * qdot * sin_q)

        cos_s = jnp.cos(slope)
        sin_s = jnp.sin(slope)
        f_n = f_n_world * cos_s + f_t_world * sin_s
        f_t = f_t_world * cos_s - f_n_world * sin_s

        contact_viol = (f_n < 0.0) | (jnp.abs(f_t) > mu_eff * f_n)
        return qddot, tau_applied, torque_ratio, contact_viol

    def single_rollout(
        m_eff: jax.Array,
        q_init: jax.Array,
        qdot_init: jax.Array,
        slope: jax.Array,
        sway_amp: jax.Array,
        sway_phase: jax.Array,
        imp_amp: jax.Array,
        imp_tc: jax.Array,
        mu_eff: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        i_eff = inertia + m_eff * length * length

        def scan_step(
            carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            t: jax.Array,
        ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
            q, qdot, energy_acc, max_q, max_ratio, had_viol = carry

            qddot1, _tau1, ratio1, viol1 = evaluate_forces(
                q,
                qdot,
                t,
                m_eff,
                i_eff,
                slope,
                sway_amp,
                sway_phase,
                imp_amp,
                imp_tc,
                mu_eff,
            )

            # RK2 midpoint stage
            q_mid = q + 0.5 * dt * qdot
            qdot_mid = qdot + 0.5 * dt * qddot1
            qddot2, tau2, ratio2, viol2 = evaluate_forces(
                q_mid,
                qdot_mid,
                t + 0.5 * dt,
                m_eff,
                i_eff,
                slope,
                sway_amp,
                sway_phase,
                imp_amp,
                imp_tc,
                mu_eff,
            )

            q_next = q + dt * qdot_mid
            qdot_next = qdot + dt * qddot2

            power = jnp.abs(tau2 * qdot_mid) + 0.02 * tau2 * tau2
            energy_next = energy_acc + power * dt
            max_q_next = jnp.maximum(max_q, jnp.abs(q_next))
            max_ratio_next = jnp.maximum(max_ratio, jnp.maximum(ratio1, ratio2))
            had_viol_next = had_viol | viol1 | viol2

            return (
                (q_next, qdot_next, energy_next, max_q_next, max_ratio_next, had_viol_next),
                None,
            )

        init_carry = (
            q_init,
            qdot_init,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.abs(q_init),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(False),
        )
        (q_final, qdot_final, energy_total, max_q, max_ratio, had_viol), _ = jax.lax.scan(
            scan_step, init_carry, step_times
        )

        finite = (
            jnp.isfinite(q_final)
            & jnp.isfinite(qdot_final)
            & jnp.isfinite(energy_total)
            & jnp.isfinite(max_q)
            & jnp.isfinite(max_ratio)
        )
        stabilized = (
            finite & (jnp.abs(q_final) < 0.08) & (jnp.abs(qdot_final) < 0.25) & (max_q < 1.2)
        )
        cot = energy_total / (m_eff * GRAVITY * length * horizon_time)
        return stabilized, cot, max_ratio, had_viol, finite

    stabilized_b, cot_b, max_ratio_b, viol_b, finite_b = jax.vmap(single_rollout)(
        m_eff_batch,
        q_init_batch,
        qdot_init_batch,
        slope_batch,
        sway_amp_batch,
        sway_phase_batch,
        imp_amp_batch,
        imp_tc_batch,
        mu_batch,
    )

    recovery_rate = jnp.mean(stabilized_b.astype(jnp.float32))
    mean_cot = jnp.mean(cot_b)
    peak_torque_ratio = jnp.max(max_ratio_b)
    friction_violations = jnp.sum(viol_b.astype(jnp.int32))
    all_finite = jnp.all(finite_b)
    return recovery_rate, mean_cot, peak_torque_ratio, friction_violations, all_finite


def simulate_codesign_rollouts(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a control & morphology candidate over a vectorized batch of rollouts."""
    mass = float(config.get("mass", DEFAULT_CONFIG["mass"]))
    length = float(config.get("length", DEFAULT_CONFIG["length"]))
    inertia = float(config.get("inertia", DEFAULT_CONFIG["inertia"]))
    k_t = float(config.get("k_t", DEFAULT_CONFIG["k_t"]))
    c_t = float(config.get("c_t", DEFAULT_CONFIG["c_t"]))
    q0 = float(config.get("q0", DEFAULT_CONFIG["q0"]))
    tau_max = float(config.get("tau_max", DEFAULT_CONFIG["tau_max"]))
    omega_max = float(config.get("omega_max", DEFAULT_CONFIG["omega_max"]))
    mu = float(config.get("mu", DEFAULT_CONFIG["mu"]))

    kp = float(config.get("kp", DEFAULT_CONFIG["kp"]))
    kd = float(config.get("kd", DEFAULT_CONFIG["kd"]))
    energy_shaping_gain = float(
        config.get("energy_shaping_gain", DEFAULT_CONFIG["energy_shaping_gain"])
    )

    num_rollouts = int(config.get("num_rollouts", DEFAULT_CONFIG["num_rollouts"]))
    steps = int(config.get("steps", DEFAULT_CONFIG["steps"]))
    dt = float(config.get("dt", DEFAULT_CONFIG["dt"]))
    payload_shift_pct = float(config.get("payload_shift_pct", DEFAULT_CONFIG["payload_shift_pct"]))
    seed = int(config.get("seed", DEFAULT_CONFIG["seed"]))

    if not _params_valid(
        mass,
        length,
        inertia,
        k_t,
        c_t,
        q0,
        tau_max,
        omega_max,
        mu,
        kp,
        kd,
        energy_shaping_gain,
        num_rollouts,
        steps,
        dt,
        payload_shift_pct,
    ):
        return {
            "passed": False,
            "score": 0.0,
            "cost_of_transport": 999.0,
            "recovery_rate": 0.0,
            "max_torque_ratio": 999.0,
            "friction_violations": max(num_rollouts, 1),
            "payload_shift_pct": round(payload_shift_pct, 4)
            if math.isfinite(payload_shift_pct)
            else 0.0,
            "num_rollouts": max(num_rollouts, 0),
        }

    rec_arr, cot_arr, ratio_arr, viol_arr, finite_arr = _run_batch_rollouts(
        jnp.asarray(mass, dtype=jnp.float32),
        jnp.asarray(length, dtype=jnp.float32),
        jnp.asarray(inertia, dtype=jnp.float32),
        jnp.asarray(k_t, dtype=jnp.float32),
        jnp.asarray(c_t, dtype=jnp.float32),
        jnp.asarray(q0, dtype=jnp.float32),
        jnp.asarray(tau_max, dtype=jnp.float32),
        jnp.asarray(omega_max, dtype=jnp.float32),
        jnp.asarray(mu, dtype=jnp.float32),
        jnp.asarray(kp, dtype=jnp.float32),
        jnp.asarray(kd, dtype=jnp.float32),
        jnp.asarray(energy_shaping_gain, dtype=jnp.float32),
        jnp.asarray(dt, dtype=jnp.float32),
        jnp.asarray(payload_shift_pct, dtype=jnp.float32),
        jnp.asarray(seed, dtype=jnp.int32),
        num_rollouts=num_rollouts,
        steps=steps,
    )

    recovery_rate = float(rec_arr) if math.isfinite(float(rec_arr)) else 0.0
    cost_of_transport = float(cot_arr) if math.isfinite(float(cot_arr)) else 999.0
    max_torque_ratio = float(ratio_arr) if math.isfinite(float(ratio_arr)) else 999.0
    friction_violations = int(viol_arr)
    all_finite = bool(finite_arr)

    passed = (
        all_finite
        and recovery_rate >= MIN_RECOVERY_RATE
        and cost_of_transport < MAX_COT_THRESHOLD
        and friction_violations == 0
    )
    score = (10.0 * recovery_rate / (cost_of_transport + 0.15)) if passed else 0.0

    return {
        "passed": passed,
        "score": round(score, 4),
        "cost_of_transport": round(cost_of_transport, 4),
        "recovery_rate": round(recovery_rate, 4),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "friction_violations": friction_violations,
        "payload_shift_pct": round(payload_shift_pct, 4),
        "num_rollouts": num_rollouts,
    }


def run_adversarial_suite(config: dict[str, Any]) -> dict[str, Any]:
    """Run adversarial robustness scenarios against a co-design candidate."""
    cfg_mu = float(config.get("mu", DEFAULT_CONFIG["mu"]))
    scenarios = {
        "nominal": {"payload_shift_pct": 0.15},
        "heavy_payload": {"payload_shift_pct": 0.25},
        "low_friction": {"mu": min(cfg_mu, 0.45)},
    }

    results: dict[str, dict[str, Any]] = {}
    for name, overrides in scenarios.items():
        merged = {**config, **overrides}
        results[name] = simulate_codesign_rollouts(merged)

    all_passed = all(r["passed"] for r in results.values())
    min_score = min(r["score"] for r in results.values())
    worst_cot = max(r["cost_of_transport"] for r in results.values())
    min_recovery = min(r["recovery_rate"] for r in results.values())
    max_ratio = max(r["max_torque_ratio"] for r in results.values())
    total_violations = sum(r["friction_violations"] for r in results.values())

    return {
        "passed": all_passed,
        "score": round(min_score, 4),
        "cost_of_transport": round(worst_cot, 4),
        "recovery_rate": round(min_recovery, 4),
        "max_torque_ratio": round(max_ratio, 4),
        "friction_violations": int(total_violations),
        "scenarios": results,
    }


def main() -> None:
    args = sys.argv[1:]
    adversarial = False
    if "--adversarial" in args:
        adversarial = True
        args = [a for a in args if a != "--adversarial"]

    cfg = json.loads(args[0]) if args else {}
    res = run_adversarial_suite(cfg) if adversarial else simulate_codesign_rollouts(cfg)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
