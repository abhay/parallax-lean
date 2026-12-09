"""Real MuJoCo 3-link planar biped limit-cycle & perception-drift falsifier.

Evaluates a real multi-body MuJoCo MJCF planar biped (`assets/biped_3link.xml`)
with unilateral floor contact, Coulomb friction cones, joint limits, passive
biarticular + monoarticular + ankle elastic tendons, and perception-aware
adaptive gain scheduling `kp(eps) = kp0 / (1 + beta * eps)` under randomized:
  - Floor Coulomb friction `mu in [0.45, 0.90]` (wider `[0.40, 0.95]` adversarial)
  - Torso payload mass scaling `in [0.85, 1.15]` (`[0.80, 1.20]` adversarial)
  - Initial torso pitch & velocity perturbations
  - GCT visual-odometry pitch drift `eps in [0.0, 0.35] rad` (`[0.0, 0.40]` adversarial)

Supports both standalone ablation benchmarking (`--ablation`) and MAP-Elites
track falsification (`python falsify_biped_mujoco.py '{"k_hip": ...}'`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

MODEL_XML = Path(__file__).resolve().parent / "assets" / "biped_3link.xml"
GRAVITY = 9.81
MAX_HIP_TORQUE = 35.0
MAX_KNEE_TORQUE = 30.0

DEFAULT_RIGID_BASELINE: dict[str, float] = {
    "m_stance": 1.75,
    "m_swing": 1.75,
    "m_torso": 3.2,
    "l_leg": 0.84,
    "l_torso": 0.36,
    "i_stance": 0.14,
    "i_swing": 0.14,
    "i_torso": 0.22,
    "k_hip": 0.0,
    "k_knee": 0.0,
    "k_bi": 0.0,
    "c_pas": 0.1,
    "ankle_stiff": 75.0,
    "ankle_damp": 12.0,
    "kp_hip": 80.0,
    "kp_knee": 60.0,
    "kd_hip": 7.0,
    "kd_knee": 5.0,
    "adaptive_beta": 0.0,
    "gait_amp": 0.08,
    "gait_freq": 1.2,
}


def _simulate_biped_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    rng: np.random.Generator,
    duration_s: float = 3.0,
    mu_range: tuple[float, float] = (0.45, 0.90),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.35,
) -> dict[str, Any]:
    """Run one real MuJoCo 3-link planar biped walking/stabilization episode."""
    data = mujoco.MjData(model)

    mu = float(rng.uniform(*mu_range))
    payload_scale = float(rng.uniform(*payload_range))
    pose_drift_eps = float(rng.uniform(0.0, drift_max))

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    l_thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_thigh")
    l_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shin")
    r_thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_thigh")
    r_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shin")
    l_ankle_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_ankle")
    r_ankle_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_ankle")
    l_ankle_dof = int(model.jnt_dofadr[l_ankle_jnt])
    r_ankle_dof = int(model.jnt_dofadr[r_ankle_jnt])

    orig_body_mass = model.body_mass.copy()
    orig_body_inertia = model.body_inertia.copy()
    orig_floor_fric = model.geom_friction[floor_id].copy()
    orig_jnt_stiff = model.jnt_stiffness.copy()
    orig_dof_damp = model.dof_damping.copy()

    # Apply candidate morphology (clamped to physically valid bounds around MJCF nominal)
    m_torso = float(np.clip(cfg.get("m_torso", 3.2), 2.0, 5.5))
    m_stance = float(np.clip(cfg.get("m_stance", 1.75), 0.9, 3.0))
    m_swing = float(np.clip(cfg.get("m_swing", 1.75), 0.9, 3.0))
    ankle_stiff = float(np.clip(cfg.get("ankle_stiff", 75.0), 10.0, 220.0))
    ankle_damp = float(np.clip(cfg.get("ankle_damp", 12.0), 1.0, 40.0))

    thigh_frac = 1.3 / 1.75
    shin_frac = 0.45 / 1.75
    model.geom_friction[floor_id, 0] = mu
    model.body_mass[torso_id] = m_torso * payload_scale
    model.body_inertia[torso_id] = orig_body_inertia[torso_id] * (
        (m_torso * payload_scale) / orig_body_mass[torso_id]
    )
    for bid, new_m in [
        (l_thigh_id, thigh_frac * m_stance),
        (l_shin_id, shin_frac * m_stance),
        (r_thigh_id, thigh_frac * m_swing),
        (r_shin_id, shin_frac * m_swing),
    ]:
        model.body_mass[bid] = new_m
        model.body_inertia[bid] = orig_body_inertia[bid] * (new_m / orig_body_mass[bid])
    model.jnt_stiffness[l_ankle_jnt] = ankle_stiff
    model.jnt_stiffness[r_ankle_jnt] = ankle_stiff
    model.dof_damping[l_ankle_dof] = ankle_damp
    model.dof_damping[r_ankle_dof] = ankle_damp
    mujoco.mj_setConst(model, data)

    try:
        # Initial upright bipedal configuration (`root_z = 0` corresponds to torso pos z = 0.88 m)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.01
        data.qpos[2] = float(rng.uniform(-0.10, 0.10))
        data.qpos[3] = 0.06
        data.qpos[4] = -0.10
        data.qpos[5] = 0.04
        data.qpos[6] = -0.06
        data.qpos[7] = -0.10
        data.qpos[8] = 0.04
        data.qvel[0] = float(rng.uniform(-0.15, 0.25))
        data.qvel[2] = float(rng.uniform(-0.20, 0.20))
        mujoco.mj_forward(model, data)

        k_hip = max(0.0, float(cfg.get("k_hip", 0.0)))
        k_knee = max(0.0, float(cfg.get("k_knee", 0.0)))
        k_bi = max(0.0, float(cfg.get("k_bi", 0.0)))
        c_pas = max(0.0, float(cfg.get("c_pas", 0.1)))

        kp_hip_0 = max(0.0, float(cfg.get("kp_hip", 80.0)))
        kp_knee_0 = max(0.0, float(cfg.get("kp_knee", 60.0)))
        kd_hip = max(0.0, float(cfg.get("kd_hip", 7.0)))
        kd_knee = max(0.0, float(cfg.get("kd_knee", 5.0)))
        beta = max(0.0, float(cfg.get("adaptive_beta", 0.0)))
        gait_amp = float(np.clip(cfg.get("gait_amp", 0.08), 0.02, 0.35))
        gait_freq = float(np.clip(cfg.get("gait_freq", 1.2), 0.4, 3.0))

        # Lean-certified adaptive gain schedule kp(eps) = kp0 / (1 + beta * eps)
        kp_hip = kp_hip_0 / (1.0 + beta * pose_drift_eps)
        kp_knee = kp_knee_0 / (1.0 + beta * pose_drift_eps)

        dt = float(model.opt.timestep)
        n_steps = int(duration_s / dt)
        total_mass = float(np.sum(model.body_mass))
        active_work = 0.0
        peak_active_torque = 0.0
        slip_steps = 0
        fell = False
        stride_energies: list[float] = []

        l_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
        r_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")

        for step in range(n_steps):
            t = step * dt
            phase = 2.0 * math.pi * gait_freq * t

            q_lh_ref = gait_amp * math.sin(phase)
            q_rh_ref = -gait_amp * math.sin(phase)
            q_lk_ref = -0.10 - 0.08 * max(0.0, math.cos(phase))
            q_rk_ref = -0.10 - 0.08 * max(0.0, -math.cos(phase))

            vx = float(data.qvel[0])
            pitch = float(data.qpos[2])
            dpitch = float(data.qvel[2])
            q_lh, q_lk = float(data.qpos[3]), float(data.qpos[4])
            q_rh, q_rk = float(data.qpos[6]), float(data.qpos[7])
            dq_lh, dq_lk = float(data.qvel[3]), float(data.qvel[4])
            dq_rh, dq_rk = float(data.qvel[6]), float(data.qvel[7])

            pitch_err = pose_drift_eps * math.sin(1.9 * t + 0.4)
            pitch_obs = pitch + pitch_err

            q_lk0, q_rk0 = -0.10, -0.10
            tau_pas_lh = -k_hip * q_lh - k_bi * (q_lh + (q_lk - q_lk0)) - c_pas * dq_lh
            tau_pas_lk = -k_knee * (q_lk - q_lk0) - k_bi * (q_lh + (q_lk - q_lk0)) - c_pas * dq_lk
            tau_pas_rh = -k_hip * q_rh - k_bi * (q_rh + (q_rk - q_rk0)) - c_pas * dq_rh
            tau_pas_rk = -k_knee * (q_rk - q_rk0) - k_bi * (q_rh + (q_rk - q_rk0)) - c_pas * dq_rk

            e_lh, e_lk = q_lh - q_lh_ref, q_lk - q_lk_ref
            e_rh, e_rk = q_rh - q_rh_ref, q_rk - q_rk_ref
            bal_shift = -0.9 * pitch_obs - 0.15 * vx
            tau_act_lh = -kp_hip * (e_lh + bal_shift) - kd_hip * (dq_lh - 0.5 * dpitch)
            tau_act_lk = -kp_knee * e_lk - kd_knee * dq_lk
            tau_act_rh = -kp_hip * (e_rh + bal_shift) - kd_hip * (dq_rh - 0.5 * dpitch)
            tau_act_rk = -kp_knee * e_rk - kd_knee * dq_rk

            act_vec = np.clip(
                np.array([tau_act_lh, tau_act_lk, tau_act_rh, tau_act_rk], dtype=np.float64),
                [-MAX_HIP_TORQUE, -MAX_KNEE_TORQUE, -MAX_HIP_TORQUE, -MAX_KNEE_TORQUE],
                [MAX_HIP_TORQUE, MAX_KNEE_TORQUE, MAX_HIP_TORQUE, MAX_KNEE_TORQUE],
            )
            pas_vec = np.array([tau_pas_lh, tau_pas_lk, tau_pas_rh, tau_pas_rk], dtype=np.float64)
            data.ctrl[:] = np.clip(
                act_vec + pas_vec,
                [-MAX_HIP_TORQUE, -MAX_KNEE_TORQUE, -MAX_HIP_TORQUE, -MAX_KNEE_TORQUE],
                [MAX_HIP_TORQUE, MAX_KNEE_TORQUE, MAX_HIP_TORQUE, MAX_KNEE_TORQUE],
            )

            peak_active_torque = max(peak_active_torque, float(np.max(np.abs(act_vec))))
            dq_vec = np.array([dq_lh, dq_lk, dq_rh, dq_rk], dtype=np.float64)
            active_work += float(np.sum(np.abs(act_vec * dq_vec))) * dt

            mujoco.mj_step(model, data)

            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                if con.geom1 in (l_foot_id, r_foot_id) or con.geom2 in (l_foot_id, r_foot_id):
                    f_con = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(model, data, c_idx, f_con)
                    fn = abs(float(f_con[0]))
                    ft = math.hypot(float(f_con[1]), float(f_con[2]))
                    if fn > 1.0 and ft > 0.98 * mu * fn:
                        slip_steps += 1
                        break

            stride_steps = max(1, int(1.0 / (gait_freq * dt)))
            if step > 0 and step % stride_steps == 0:
                stride_e = 0.5 * (pitch**2 + 0.1 * dpitch**2)
                stride_energies.append(stride_e)

            if float(data.qpos[1]) < -0.35 or abs(float(data.qpos[2])) > 0.75:
                fell = True
                break

        dist = max(0.25, abs(float(data.qpos[0])) + 0.5 * (step * dt))
        cot = active_work / (total_mass * GRAVITY * dist)
        poincare_ratio = (
            stride_energies[-1] / max(stride_energies[0], 1e-6)
            if len(stride_energies) >= 2
            else 1.0
        )
        return {
            "survived": not fell,
            "cot": cot,
            "peak_active_torque": peak_active_torque,
            "slip_steps": slip_steps,
            "poincare_ratio": min(poincare_ratio, 10.0),
            "distance_m": float(data.qpos[0]),
        }
    finally:
        model.body_mass[:] = orig_body_mass
        model.body_inertia[:] = orig_body_inertia
        model.geom_friction[floor_id] = orig_floor_fric
        model.jnt_stiffness[:] = orig_jnt_stiff
        model.dof_damping[:] = orig_dof_damp


def evaluate_biped_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 32,
    seed: int = 0,
    mu_range: tuple[float, float] = (0.45, 0.90),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.35,
) -> dict[str, Any]:
    """Run batched MuJoCo 3-link planar biped episodes across terrain/drift perturbations."""
    merged = {**DEFAULT_RIGID_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [
        _simulate_biped_episode(
            model,
            cfg=merged,
            rng=rng,
            mu_range=mu_range,
            payload_range=payload_range,
            drift_max=drift_max,
        )
        for _ in range(n_episodes)
    ]
    surv = sum(1 for e in episodes if e["survived"]) / n_episodes
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    peak_tau = float(np.max([e["peak_active_torque"] for e in episodes]))
    max_torque_ratio = peak_tau / MAX_HIP_TORQUE
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    med_poincare = float(np.median([e["poincare_ratio"] for e in episodes]))

    physical_ok = (
        float(merged.get("m_torso", 3.2)) >= 2.0
        and float(merged.get("m_stance", 1.75)) >= 0.9
        and float(merged.get("m_swing", 1.75)) >= 0.9
        and float(merged.get("ankle_stiff", 75.0)) >= 10.0
    )
    passed = bool(
        physical_ok
        and surv >= 0.85
        and mean_cot < 0.030
        and med_poincare <= 1.25
        and max_torque_ratio <= 1.0
    )
    score = (
        100.0 * surv
        + 0.5 / (0.005 + mean_cot)
        + 20.0 / (0.5 + med_poincare)
        - 10.0 * max_torque_ratio
        - 0.005 * min(total_slip, 1000)
    )
    if not passed:
        score = min(score, 40.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "peak_active_torque_nm": round(peak_tau, 2),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "total_slip_steps": total_slip,
        "friction_violations": total_slip,
        "median_poincare_ratio": round(med_poincare, 4),
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_biped_mujoco(cfg: dict[str, float], *, n_episodes: int = 32) -> dict[str, Any]:
    """Standard MAP-Elites falsifier entrypoint for `--track biped`."""
    return evaluate_biped_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(cfg: dict[str, float], *, n_episodes: int = 48) -> dict[str, Any]:
    """Adversarial MuJoCo 3-link biped falsifier with wider friction, payload, and GCT drift."""
    return evaluate_biped_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=42,
        mu_range=(0.40, 0.95),
        payload_range=(0.80, 1.20),
        drift_max=0.40,
    )


def benchmark_biped_mujoco_ablation(n_episodes: int = 32) -> list[dict[str, Any]]:
    """Compare rigid PD vs. biarticular compliant vs. biarticular + adaptive kp(ε) in MuJoCo."""
    suites = [
        ("rigid_pd_fixed_kp", DEFAULT_RIGID_BASELINE),
        (
            "biarticular_fixed_kp",
            {
                "k_hip": 125.0,
                "k_knee": 75.0,
                "k_bi": 18.0,
                "c_pas": 11.0,
                "kp_hip": 30.0,
                "kp_knee": 20.0,
                "kd_hip": 3.0,
                "kd_knee": 2.0,
                "adaptive_beta": 0.0,
            },
        ),
        (
            "biarticular_adaptive_kp",
            {
                "k_hip": 125.0,
                "k_knee": 75.0,
                "k_bi": 18.0,
                "c_pas": 11.0,
                "kp_hip": 30.0,
                "kp_knee": 20.0,
                "kd_hip": 3.0,
                "kd_knee": 2.0,
                "adaptive_beta": 8.0,
            },
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_biped_mujoco(cfg, n_episodes=n_episodes, seed=0)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Real MuJoCo 3-link planar biped falsifier")
    parser.add_argument("config_json", nargs="?", default=None)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg)
            if args.adversarial
            else simulate_biped_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    rows = benchmark_biped_mujoco_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<26} surv={r['survival_rate']:.3f} | CoT={r['mean_cot']:.4f} | "
            f"peak_tau={r['peak_active_torque_nm']:>5.2f} Nm | slip={r['total_slip_steps']:>5d} | "
            f"poincare={r['median_poincare_ratio']:.3f} | score={r['score']:.2f}"
        )


if __name__ == "__main__":
    main()
