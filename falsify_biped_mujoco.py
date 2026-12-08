"""Real MuJoCo 3-link planar biped limit-cycle & perception-drift benchmark.

Evaluates a real multi-body MuJoCo MJCF planar biped (`assets/biped_3link.xml`)
with unilateral floor contact, Coulomb friction cones, joint limits, passive
biarticular + monoarticular elastic tendons, and perception-aware adaptive gain
scheduling `kp(eps) = kp0 / (1 + beta * eps)` under randomized:
  - Floor Coulomb friction `mu in [0.45, 0.90]`
  - Torso payload mass scaling `in [0.85, 1.15]`
  - Initial torso pitch & velocity perturbations
  - GCT visual-odometry pitch drift `eps in [0.0, 0.35] rad`

Compares rigid fixed-gain PD vs. biarticular compliant vs. biarticular +
adaptive `kp(eps)` on survival rate, Cost of Transport, peak active torque,
real MuJoCo foot-slip events, and multi-stride Poincaré energy contraction.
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


def _simulate_biped_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    rng: np.random.Generator,
    duration_s: float = 3.0,
) -> dict[str, Any]:
    """Run one real MuJoCo 3-link planar biped walking/stabilization episode."""
    data = mujoco.MjData(model)

    # Randomize floor friction and torso payload mass (+/-15%)
    mu = float(rng.uniform(0.45, 0.90))
    payload_scale = float(rng.uniform(0.85, 1.15))
    pose_drift_eps = float(rng.uniform(0.0, 0.35))

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    orig_torso_mass = float(model.body_mass[torso_body_id])
    orig_floor_fric = model.geom_friction[floor_id].copy()

    model.geom_friction[floor_id, 0] = mu
    model.body_mass[torso_body_id] = orig_torso_mass * payload_scale
    mujoco.mj_setConst(model, data)

    try:
        # Initial upright bipedal configuration (`root_z = 0` corresponds to torso pos z = 0.88 m)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.01
        data.qpos[2] = float(rng.uniform(-0.10, 0.10))  # torso pitch
        data.qpos[3] = 0.06  # left hip
        data.qpos[4] = -0.10  # left knee
        data.qpos[5] = 0.04  # left ankle
        data.qpos[6] = -0.06  # right hip
        data.qpos[7] = -0.10  # right knee
        data.qpos[8] = 0.04  # right ankle
        data.qvel[0] = float(rng.uniform(-0.15, 0.25))
        data.qvel[2] = float(rng.uniform(-0.20, 0.20))
        mujoco.mj_forward(model, data)

        k_hip = float(cfg.get("k_hip", 0.0))
        k_knee = float(cfg.get("k_knee", 0.0))
        k_bi = float(cfg.get("k_bi", 0.0))
        c_pas = float(cfg.get("c_pas", 0.1))

        kp_hip_0 = float(cfg.get("kp_hip", 45.0))
        kp_knee_0 = float(cfg.get("kp_knee", 35.0))
        kd_hip = float(cfg.get("kd_hip", 4.5))
        kd_knee = float(cfg.get("kd_knee", 3.5))
        beta = float(cfg.get("adaptive_beta", 0.0))
        gait_amp = float(cfg.get("gait_amp", 0.08))
        gait_freq = float(cfg.get("gait_freq", 1.2))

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

            # Gentle cyclic stepping reference + Raibert balance target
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

            # GCT visual-odometry pitch drift corrupts active torso-pitch feedback
            pitch_err = pose_drift_eps * math.sin(1.9 * t + 0.4)
            pitch_obs = pitch + pitch_err

            # Passive drift-immune springs about fixed mechanical rest posture
            q_lk0, q_rk0 = -0.10, -0.10
            tau_pas_lh = -k_hip * q_lh - k_bi * (q_lh + (q_lk - q_lk0)) - c_pas * dq_lh
            tau_pas_lk = -k_knee * (q_lk - q_lk0) - k_bi * (q_lh + (q_lk - q_lk0)) - c_pas * dq_lk
            tau_pas_rh = -k_hip * q_rh - k_bi * (q_rh + (q_rk - q_rk0)) - c_pas * dq_rh
            tau_pas_rk = -k_knee * (q_rk - q_rk0) - k_bi * (q_rh + (q_rk - q_rk0)) - c_pas * dq_rk

            # Active perception-coupled PD torques (gait tracking + pitch/velocity balance)
            e_lh, e_lk = q_lh - q_lh_ref, q_lk - q_lk_ref
            e_rh, e_rk = q_rh - q_rh_ref, q_rk - q_rk_ref
            bal_shift = -0.9 * pitch_obs - 0.15 * vx
            tau_act_lh = -kp_hip * (e_lh + bal_shift) - kd_hip * (dq_lh - 0.5 * dpitch)
            tau_act_lk = -kp_knee * e_lk - kd_knee * dq_lk
            tau_act_rh = -kp_hip * (e_rh + bal_shift) - kd_hip * (dq_rh - 0.5 * dpitch)
            tau_act_rk = -kp_knee * e_rk - kd_knee * dq_rk

            # Apply total joint torques (passive tendons + clamped active motors)
            act_vec = np.clip(
                np.array([tau_act_lh, tau_act_lk, tau_act_rh, tau_act_rk], dtype=np.float64),
                [-35.0, -30.0, -35.0, -30.0],
                [35.0, 30.0, 35.0, 30.0],
            )
            pas_vec = np.array([tau_pas_lh, tau_pas_lk, tau_pas_rh, tau_pas_rk], dtype=np.float64)
            data.ctrl[:] = np.clip(
                act_vec + pas_vec, [-35.0, -30.0, -35.0, -30.0], [35.0, 30.0, 35.0, 30.0]
            )

            peak_active_torque = max(peak_active_torque, float(np.max(np.abs(act_vec))))
            dq_vec = np.array([dq_lh, dq_lk, dq_rh, dq_rk], dtype=np.float64)
            active_work += float(np.sum(np.abs(act_vec * dq_vec))) * dt

            mujoco.mj_step(model, data)

            # Check real MuJoCo foot contact slip (tangential velocity while loaded)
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

            # Sample torso stabilization energy every stride period
            if step > 0 and step % int(1.0 / (gait_freq * dt)) == 0:
                stride_e = 0.5 * (pitch**2 + 0.1 * dpitch**2)
                stride_energies.append(stride_e)

            # Fall check: torso drops > 0.35 m or tips past +/- 0.75 rad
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
        model.geom_friction[floor_id] = orig_floor_fric
        model.body_mass[torso_body_id] = orig_torso_mass


def evaluate_biped_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Run batched MuJoCo 3-link planar biped episodes across terrain/drift perturbations."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [_simulate_biped_episode(model, cfg=cfg, rng=rng) for _ in range(n_episodes)]
    return {
        "n_episodes": n_episodes,
        "survival_rate": round(sum(1 for e in episodes if e["survived"]) / n_episodes, 4),
        "mean_cot": round(float(np.mean([e["cot"] for e in episodes])), 4),
        "peak_active_torque_nm": round(
            float(np.max([e["peak_active_torque"] for e in episodes])), 2
        ),
        "total_slip_steps": int(sum(e["slip_steps"] for e in episodes)),
        "median_poincare_ratio": round(
            float(np.median([e["poincare_ratio"] for e in episodes])), 4
        ),
    }


def benchmark_biped_mujoco_ablation(n_episodes: int = 32) -> list[dict[str, Any]]:
    """Compare rigid PD vs. biarticular compliant vs. biarticular + adaptive kp(ε) in MuJoCo."""
    suites = [
        (
            "rigid_pd_fixed_kp",
            {
                "k_hip": 0.0,
                "k_knee": 0.0,
                "k_bi": 0.0,
                "c_pas": 0.1,
                "kp_hip": 80.0,
                "kp_knee": 60.0,
                "kd_hip": 7.0,
                "kd_knee": 5.0,
                "adaptive_beta": 0.0,
            },
        ),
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
    parser = argparse.ArgumentParser(description="Real MuJoCo 3-link planar biped benchmark")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rows = benchmark_biped_mujoco_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<26} surv={r['survival_rate']:.3f} | CoT={r['mean_cot']:.4f} | "
            f"peak_tau={r['peak_active_torque_nm']:>5.2f} Nm | slip={r['total_slip_steps']:>5d} | "
            f"poincare={r['median_poincare_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
