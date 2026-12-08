"""Vectorized 2-link (hip + knee) hybrid-impact legged robot JAX falsifier.

Evaluates a 2-DOF planar stance/hopping leg with:
  - Full 2x2 configuration-dependent mass matrix M(q2) and Coriolis/gravity forces
    matching `Axioms/MultiLink.lean`.
  - Monoarticular + biarticular parallel elastic tendons and cubic hardening springs.
  - Discrete hybrid foot-strike velocity restitution (e in [0, 1]) + impact energy check.
  - Perception-aware adaptive proportional gain scheduling `kp(eps) = kp0 / (1 + beta * eps)`
    matching `Axioms/Coupled.lean`, comparing fixed high-gain PD vs. biarticular compliant
    + adaptive `kp(eps)` under payload, friction, impact, and GCT pose-drift perturbations.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import jax
import jax.numpy as jnp

GRAVITY = 9.81


def _two_link_rollout_single(
    q1_init: jax.Array,
    q2_init: jax.Array,
    dq1_init: jax.Array,
    dq2_init: jax.Array,
    payload_scale: jax.Array,
    mu_eff: jax.Array,
    pose_drift_eps: jax.Array,
    impact_restitution: jax.Array,
    params: dict[str, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run one 2-link hybrid-impact rollout with periodic foot-strike impulses."""
    m1 = params["m1"] * payload_scale
    m2 = params["m2"] * payload_scale
    l1 = params["l1"]
    l2 = params["l2"]
    i1 = params["i1"] * payload_scale
    i2 = params["i2"] * payload_scale

    k_hip = params["k_hip"]
    k_knee = params["k_knee"]
    k_bi = params["k_bi"]
    k_cubic = params["k_cubic"]
    c_hip = params["c_hip"]
    c_knee = params["c_knee"]

    kp1_base = params["kp1"]
    kp2_base = params["kp2"]
    kd1 = params["kd1"]
    kd2 = params["kd2"]
    beta = params["adaptive_beta"]

    tau_max = params["tau_max"]
    omega_max = params["omega_max"]
    dt = jnp.array(0.01, dtype=jnp.float32)

    # Adaptive perception-aware gain scheduling kp(eps) = kp0 / (1 + beta * eps)
    kp1 = kp1_base / (1.0 + beta * pose_drift_eps)
    kp2 = kp2_base / (1.0 + beta * pose_drift_eps)

    def _step(carry: tuple[Any, ...], step_idx: jax.Array) -> tuple[tuple[Any, ...], None]:
        q1, q2, dq1, dq2, work_acc, max_tr, fric_viol, sat_viol = carry

        # Periodic hybrid foot-strike velocity contraction (steps 40 and 120)
        is_impact = (step_idx == 40) | (step_idx == 120)
        dq1 = jnp.where(is_impact, impact_restitution * dq1 + 0.15, dq1)
        dq2 = jnp.where(is_impact, impact_restitution * dq2 - 0.12, dq2)

        # Sinusoidal GCT pose estimation drift bounded by pose_drift_eps
        err1 = pose_drift_eps * jnp.sin(0.07 * step_idx)
        err2 = pose_drift_eps * jnp.cos(0.05 * step_idx)
        q1_obs = q1 + err1
        q2_obs = q2 + err2

        # Passive monoarticular + biarticular + cubic hardening tendon torques (drift-immune)
        tau_pas1 = -k_hip * q1 - k_bi * (q1 + q2) - k_cubic * (q1**3) - c_hip * dq1
        tau_pas2 = -k_knee * q2 - k_bi * (q1 + q2) - k_cubic * (q2**3) - c_knee * dq2

        # Active perception-driven feedback torques
        tau_act1_raw = -kp1 * q1_obs - kd1 * dq1
        tau_act2_raw = -kp2 * q2_obs - kd2 * dq2

        # Speed-dependent actuator torque-speed envelopes
        lim1 = jnp.maximum(0.0, tau_max * (1.0 - jnp.abs(dq1) / omega_max))
        lim2 = jnp.maximum(0.0, tau_max * (1.0 - jnp.abs(dq2) / omega_max))
        sat1 = jnp.abs(tau_act1_raw) > lim1 + 1e-6
        sat2 = jnp.abs(tau_act2_raw) > lim2 + 1e-6
        sat_viol = sat_viol + sat1.astype(jnp.int32) + sat2.astype(jnp.int32)

        tau_act1 = jnp.clip(tau_act1_raw, -lim1, lim1)
        tau_act2 = jnp.clip(tau_act2_raw, -lim2, lim2)

        tr = jnp.maximum(
            jnp.abs(tau_act1_raw) / jnp.maximum(lim1, 1e-3),
            jnp.abs(tau_act2_raw) / jnp.maximum(lim2, 1e-3),
        )
        max_tr = jnp.maximum(max_tr, tr)

        tau1 = tau_pas1 + tau_act1
        tau2 = tau_pas2 + tau_act2

        # Full 2x2 mass-inertia matrix M(q2) matching Axioms/MultiLink.lean
        c2 = jnp.cos(q2)
        s2 = jnp.sin(q2)
        m11 = i1 + i2 + m1 * (l1 / 2.0) ** 2 + m2 * (l1**2 + (l2 / 2.0) ** 2 + l1 * l2 * c2)
        m12 = i2 + m2 * ((l2 / 2.0) ** 2 + 0.5 * l1 * l2 * c2)
        m22 = i2 + m2 * (l2 / 2.0) ** 2
        det = jnp.maximum(m11 * m22 - m12 * m12, 1e-5)

        # Coriolis / centrifugal and inverted-stance gravity terms
        h_cor = -0.5 * m2 * l1 * l2 * s2
        cor1 = h_cor * (2.0 * dq1 * dq2 + dq2**2)
        cor2 = -h_cor * (dq1**2)
        grav1 = (0.5 * m1 * l1 + m2 * l1) * GRAVITY * jnp.sin(
            q1
        ) + 0.5 * m2 * l2 * GRAVITY * jnp.sin(q1 + q2)
        grav2 = 0.5 * m2 * l2 * GRAVITY * jnp.sin(q1 + q2)

        rhs1 = tau1 - cor1 + grav1
        rhs2 = tau2 - cor2 + grav2
        ddq1 = (m22 * rhs1 - m12 * rhs2) / det
        ddq2 = (-m12 * rhs1 + m11 * rhs2) / det

        dq1_next = jnp.clip(dq1 + dt * ddq1, -omega_max, omega_max)
        dq2_next = jnp.clip(dq2 + dt * ddq2, -omega_max, omega_max)
        q1_next = jnp.clip(q1 + dt * dq1_next, -1.5, 1.5)
        q2_next = jnp.clip(q2 + dt * dq2_next, -1.5, 1.5)

        # Ground contact friction cone check at hip base
        total_m = m1 + m2
        f_normal = jnp.maximum(0.5, total_m * GRAVITY * jnp.cos(0.5 * q1))
        f_tangential = jnp.abs(tau1 / jnp.maximum(l1, 0.1))
        fric_viol = fric_viol + (f_tangential > mu_eff * f_normal).astype(jnp.int32)

        # Active mechanical work (passive springs do zero net electrical work)
        work_step = (jnp.abs(tau_act1 * dq1) + jnp.abs(tau_act2 * dq2)) * dt
        work_acc = work_acc + work_step

        return (q1_next, q2_next, dq1_next, dq2_next, work_acc, max_tr, fric_viol, sat_viol), None

    init_carry = (
        q1_init,
        q2_init,
        dq1_init,
        dq2_init,
        jnp.array(0.0, dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(0, dtype=jnp.int32),
    )
    final_carry, _ = jax.lax.scan(_step, init_carry, jnp.arange(200, dtype=jnp.int32))
    q1_f, q2_f, dq1_f, dq2_f, work_acc, max_tr, fric_viol, sat_viol = final_carry

    recovered = (
        (jnp.abs(q1_f) < 0.22)
        & (jnp.abs(q2_f) < 0.22)
        & (jnp.abs(dq1_f) < 0.6)
        & (jnp.abs(dq2_f) < 0.6)
    )
    cot = work_acc / ((m1 + m2) * GRAVITY * (l1 + l2))
    return cot, recovered.astype(jnp.float32), max_tr, fric_viol, sat_viol


@jax.jit
def _eval_batch(
    q1s: jax.Array,
    q2s: jax.Array,
    dq1s: jax.Array,
    dq2s: jax.Array,
    payloads: jax.Array,
    mus: jax.Array,
    drifts: jax.Array,
    restitutions: jax.Array,
    params: dict[str, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    return jax.vmap(
        _two_link_rollout_single,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None),
    )(q1s, q2s, dq1s, dq2s, payloads, mus, drifts, restitutions, params)


def evaluate_multilink(
    cfg: dict[str, Any], *, n_rollouts: int = 256, seed: int = 0
) -> dict[str, Any]:
    """Evaluate a 2-link morphology/controller across hybrid-impact & pose-drift perturbations."""
    params = {
        "m1": jnp.array(float(cfg.get("m1", 1.2)), dtype=jnp.float32),
        "m2": jnp.array(float(cfg.get("m2", 0.8)), dtype=jnp.float32),
        "l1": jnp.array(float(cfg.get("l1", 0.45)), dtype=jnp.float32),
        "l2": jnp.array(float(cfg.get("l2", 0.45)), dtype=jnp.float32),
        "i1": jnp.array(float(cfg.get("i1", 0.14)), dtype=jnp.float32),
        "i2": jnp.array(float(cfg.get("i2", 0.10)), dtype=jnp.float32),
        "k_hip": jnp.array(float(cfg.get("k_hip", 4.0)), dtype=jnp.float32),
        "k_knee": jnp.array(float(cfg.get("k_knee", 3.0)), dtype=jnp.float32),
        "k_bi": jnp.array(float(cfg.get("k_bi", 2.5)), dtype=jnp.float32),
        "k_cubic": jnp.array(float(cfg.get("k_cubic", 1.5)), dtype=jnp.float32),
        "c_hip": jnp.array(float(cfg.get("c_hip", 0.5)), dtype=jnp.float32),
        "c_knee": jnp.array(float(cfg.get("c_knee", 0.4)), dtype=jnp.float32),
        "kp1": jnp.array(float(cfg.get("kp1", 14.0)), dtype=jnp.float32),
        "kp2": jnp.array(float(cfg.get("kp2", 10.0)), dtype=jnp.float32),
        "kd1": jnp.array(float(cfg.get("kd1", 3.0)), dtype=jnp.float32),
        "kd2": jnp.array(float(cfg.get("kd2", 2.2)), dtype=jnp.float32),
        "adaptive_beta": jnp.array(float(cfg.get("adaptive_beta", 4.0)), dtype=jnp.float32),
        "tau_max": jnp.array(float(cfg.get("tau_max", 22.0)), dtype=jnp.float32),
        "omega_max": jnp.array(float(cfg.get("omega_max", 12.0)), dtype=jnp.float32),
    }

    keys = jax.random.split(jax.random.PRNGKey(seed), 8)
    q1s = jax.random.uniform(keys[0], (n_rollouts,), minval=-0.28, maxval=0.28)
    q2s = jax.random.uniform(keys[1], (n_rollouts,), minval=-0.28, maxval=0.28)
    dq1s = jax.random.uniform(keys[2], (n_rollouts,), minval=-0.4, maxval=0.4)
    dq2s = jax.random.uniform(keys[3], (n_rollouts,), minval=-0.4, maxval=0.4)
    payloads = jax.random.uniform(keys[4], (n_rollouts,), minval=0.85, maxval=1.15)
    mus = jax.random.uniform(keys[5], (n_rollouts,), minval=0.45, maxval=0.90)
    drifts = jax.random.uniform(keys[6], (n_rollouts,), minval=0.0, maxval=0.40)
    restitutions = jax.random.uniform(keys[7], (n_rollouts,), minval=0.55, maxval=0.85)

    cots, recs, trs, frics, sats = _eval_batch(
        q1s, q2s, dq1s, dq2s, payloads, mus, drifts, restitutions, params
    )
    return {
        "n_rollouts": n_rollouts,
        "mean_cot": round(float(jnp.mean(cots)), 4),
        "recovery_rate": round(float(jnp.mean(recs)), 4),
        "max_torque_ratio": round(float(jnp.max(trs)), 4),
        "friction_violations": int(jnp.sum(frics)),
        "saturation_violations": int(jnp.sum(sats)),
    }


def _check_multilink_bounds(cfg: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    checks = [
        ("m1", 0.3, 5.0),
        ("m2", 0.2, 4.0),
        ("l1", 0.2, 1.2),
        ("l2", 0.2, 1.2),
        ("i1", 0.02, 2.0),
        ("i2", 0.02, 2.0),
        ("tau_max", 5.0, 40.0),
        ("omega_max", 4.0, 20.0),
    ]
    for key, lo, hi in checks:
        val = float(cfg.get(key, 1.0))
        if not (lo <= val <= hi):
            failures.append(f"bounds_{key}")
    nonneg = (
        "k_hip",
        "k_knee",
        "k_bi",
        "k_cubic",
        "c_hip",
        "c_knee",
        "kp1",
        "kp2",
        "kd1",
        "kd2",
        "adaptive_beta",
    )
    for key in nonneg:
        if float(cfg.get(key, 0.0)) < 0.0:
            failures.append(f"negative_{key}")
    return failures


def simulate_multilink_rollouts(
    cfg: dict[str, Any],
    *,
    n_rollouts: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a 2-link hybrid-impact design with gym pass/fail and scoring gates."""
    # Default empty config represents rigid fixed-gain PD baseline (fails friction gate)
    merged: dict[str, Any] = {
        "m1": 1.2,
        "m2": 0.8,
        "l1": 0.45,
        "l2": 0.45,
        "i1": 0.14,
        "i2": 0.10,
        "k_hip": 0.0,
        "k_knee": 0.0,
        "k_bi": 0.0,
        "k_cubic": 0.0,
        "c_hip": 0.05,
        "c_knee": 0.05,
        "kp1": 24.0,
        "kp2": 18.0,
        "kd1": 3.5,
        "kd2": 2.5,
        "adaptive_beta": 0.0,
        "tau_max": 18.0,
        "omega_max": 12.0,
        **cfg,
    }
    failure_modes = _check_multilink_bounds(merged)
    if failure_modes:
        return {
            "passed": False,
            "score": 0.0,
            "cost_of_transport": 999.0,
            "recovery_rate": 0.0,
            "max_torque_ratio": 999.0,
            "friction_violations": 99999,
            "saturation_violations": 99999,
            "failure_modes": failure_modes,
        }

    raw = evaluate_multilink(merged, n_rollouts=n_rollouts, seed=seed)
    cot = float(raw["mean_cot"])
    rec = float(raw["recovery_rate"])
    max_tr = float(raw["max_torque_ratio"])
    fric = int(raw["friction_violations"])
    sat = int(raw["saturation_violations"])

    if fric > 0:
        failure_modes.append("friction_violation")
    if sat > 0:
        failure_modes.append("saturation_violation")
    if rec < 0.90:
        failure_modes.append("low_recovery")
    if max_tr > 0.85:
        failure_modes.append("torque_limit")
    if cot > 0.25:
        failure_modes.append("high_cot")

    passed = len(failure_modes) == 0
    score = round((10.0 / (cot + 0.05)) * rec, 4) if passed else 0.0
    return {
        "passed": passed,
        "score": score,
        "cost_of_transport": cot,
        "recovery_rate": rec,
        "max_torque_ratio": max_tr,
        "friction_violations": fric,
        "saturation_violations": sat,
        "failure_modes": failure_modes,
    }


def run_adversarial_suite(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run nominal + harsh-seed adversarial 2-link hybrid-impact verification."""
    res_nom = simulate_multilink_rollouts(cfg, n_rollouts=256, seed=0)
    res_adv = simulate_multilink_rollouts(cfg, n_rollouts=256, seed=7)
    failure_modes = sorted(set(res_nom["failure_modes"]) | set(res_adv["failure_modes"]))
    passed = bool(res_nom["passed"] and res_adv["passed"])
    worst_cot = max(float(res_nom["cost_of_transport"]), float(res_adv["cost_of_transport"]))
    worst_rec = min(float(res_nom["recovery_rate"]), float(res_adv["recovery_rate"]))
    worst_tr = max(float(res_nom["max_torque_ratio"]), float(res_adv["max_torque_ratio"]))
    total_fric = int(res_nom["friction_violations"]) + int(res_adv["friction_violations"])
    total_sat = int(res_nom["saturation_violations"]) + int(res_adv["saturation_violations"])
    score = round((10.0 / (worst_cot + 0.05)) * worst_rec, 4) if passed else 0.0
    return {
        "passed": passed,
        "score": score,
        "cost_of_transport": round(worst_cot, 4),
        "recovery_rate": round(worst_rec, 4),
        "max_torque_ratio": round(worst_tr, 4),
        "friction_violations": total_fric,
        "saturation_violations": total_sat,
        "failure_modes": failure_modes,
    }


def benchmark_multilink_ablation(n_rollouts: int = 256) -> list[dict[str, Any]]:
    """Compare rigid PD vs. biarticular compliant vs. adaptive kp(ε) on 2-link hybrid leg."""
    suites = [
        (
            "rigid_pd_fixed_kp",
            {
                "k_hip": 0.0,
                "k_knee": 0.0,
                "k_bi": 0.0,
                "k_cubic": 0.0,
                "c_hip": 0.05,
                "c_knee": 0.05,
                "kp1": 24.0,
                "kp2": 18.0,
                "kd1": 3.5,
                "kd2": 2.5,
                "adaptive_beta": 0.0,
                "tau_max": 18.0,
            },
        ),
        (
            "biarticular_fixed_kp",
            {
                "k_hip": 6.0,
                "k_knee": 4.5,
                "k_bi": 3.5,
                "k_cubic": 2.0,
                "c_hip": 0.8,
                "c_knee": 0.6,
                "kp1": 16.0,
                "kp2": 12.0,
                "kd1": 2.8,
                "kd2": 2.0,
                "adaptive_beta": 0.0,
                "tau_max": 18.0,
            },
        ),
        (
            "biarticular_adaptive_kp",
            {
                "k_hip": 6.0,
                "k_knee": 4.5,
                "k_bi": 3.5,
                "k_cubic": 2.0,
                "c_hip": 0.8,
                "c_knee": 0.6,
                "kp1": 16.0,
                "kp2": 12.0,
                "kd1": 2.8,
                "kd2": 2.0,
                "adaptive_beta": 6.0,
                "tau_max": 18.0,
            },
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_multilink(cfg, n_rollouts=n_rollouts)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="2-link hybrid-impact legged robot JAX benchmark")
    parser.add_argument("--rollouts", type=int, default=256)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("config_json", nargs="?", default=None)
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg)
            if args.adversarial
            else simulate_multilink_rollouts(cfg, n_rollouts=args.rollouts)
        )
        print(json.dumps(res))
        return

    rows = benchmark_multilink_ablation(n_rollouts=args.rollouts)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<26} CoT={r['mean_cot']:.4f} | rec={r['recovery_rate']:.4f} | "
            f"max_tr={r['max_torque_ratio']:.4f} | fric={r['friction_violations']} | "
            f"sat={r['saturation_violations']}"
        )


if __name__ == "__main__":
    main()
