"""Vectorized JAX closed-loop perception-to-control falsifier (Track 3).

Couples GCT streaming visual perception (`GCTAxioms.lean`) with rigid-body +
parallel-elastic-tendon morphology and control (`Axioms/CoDesign.lean`,
`Axioms/Coupled.lean`) in a single closed-loop rollout:
1. Morphology -> Perception: robot sway velocity `v_cam = length * |qdot| + v_gait`
   determines the instantaneous parallax ratio `b / Z = (v_cam * dt) / scene_depth(t)`.
2. Perception Drift Dynamics: GCT pose drift evolves from anchor scale drift,
   causal-window lag, parallax conditioning, and spatial-grid RoPE loop closure.
3. Perception -> Control: pose drift perturbs the observed joint angle
   `q_hat = q + 0.15 * pose_err_signed` entering active PD + energy-shaping feedback,
   while the passive elastic tendon acts on true physical joint state `q`.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

GRAVITY = 9.81
DEFAULT_T_HORIZON = 10_000
DEFAULT_MAX_KV_TOKENS = 60_000
DEFAULT_MAX_ATE_METERS = 1.0
MAX_COT_THRESHOLD = 0.8
MIN_RECOVERY_RATE = 0.90

DEFAULT_CONFIG: dict[str, Any] = {
    # GCT perception parameters
    "T": DEFAULT_T_HORIZON,
    "k_window": 64,
    "n_anchor": 8,
    "m_tokens": 500,
    "c_compact": 6,
    "near_wall_depth": 0.25,
    "courtyard_depth": 15.0,
    "max_ate_meters": DEFAULT_MAX_ATE_METERS,
    "max_kv_budget": DEFAULT_MAX_KV_TOKENS,
    # Co-design morphology & control parameters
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
    # Rollout settings
    "num_rollouts": 128,
    "steps": 400,
    "dt": 0.01,
    "payload_shift_pct": 0.15,
    "seed": 0,
}


@dataclass(frozen=True)
class _ResolvedCoupledConfig:
    # GCT perception
    t_horizon: int
    k_window: int
    n_anchor: int
    m_tokens: int
    c_compact: int
    bounded_memory: bool
    compact_bank_cap: int | None
    use_anchor_refresh: bool
    anchor_refresh_ratio: float
    use_spatial_rope: bool
    spatial_grid_cell_m: float
    min_parallax_ctrl: bool
    min_parallax_ratio: float
    causal_lag_frames: int
    near_wall_depth: float
    courtyard_depth: float
    max_ate_meters: float
    max_kv_budget: int
    # Morphology & control
    mass: float
    length: float
    inertia: float
    k_t: float
    c_t: float
    q0: float
    tau_max: float
    omega_max: float
    mu: float
    kp: float
    kd: float
    energy_shaping_gain: float
    # Rollout
    num_rollouts: int
    steps: int
    dt: float
    payload_shift_pct: float
    seed: int


def _is_mechanism_enabled(config: dict[str, Any], flag_key: str, param_key: str) -> bool:
    if flag_key in config:
        return bool(config[flag_key])
    return config.get(param_key) is not None


def _resolve_config(config: dict[str, Any]) -> _ResolvedCoupledConfig:
    t_horizon = int(config.get("T", config.get("T_horizon", DEFAULT_CONFIG["T"])))
    k_window = int(config.get("k_window", DEFAULT_CONFIG["k_window"]))
    n_anchor = int(config.get("n_anchor", DEFAULT_CONFIG["n_anchor"]))
    m_tokens = int(config.get("m_tokens", DEFAULT_CONFIG["m_tokens"]))
    c_compact = int(config.get("c_compact", DEFAULT_CONFIG["c_compact"]))

    bounded_memory = _is_mechanism_enabled(config, "bounded_memory", "compact_bank_cap")
    if bounded_memory:
        raw_cap = config.get("compact_bank_cap")
        compact_bank_cap: int | None = (
            max(1, int(raw_cap)) if raw_cap is not None else max(1, k_window)
        )
    else:
        compact_bank_cap = None

    use_anchor_refresh = _is_mechanism_enabled(config, "use_anchor_refresh", "anchor_refresh_ratio")
    raw_refresh = config.get("anchor_refresh_ratio")
    anchor_refresh_ratio = max(1.05, float(raw_refresh)) if raw_refresh is not None else 2.0

    use_spatial_rope = _is_mechanism_enabled(config, "use_spatial_rope", "spatial_grid_cell_m")
    raw_cell = config.get("spatial_grid_cell_m")
    spatial_grid_cell_m = max(0.05, float(raw_cell)) if raw_cell is not None else 1.0

    min_parallax_ctrl = _is_mechanism_enabled(config, "min_parallax_ctrl", "min_parallax_ratio")
    raw_parallax = config.get("min_parallax_ratio")
    min_parallax_ratio = max(1e-4, float(raw_parallax)) if raw_parallax is not None else 0.004

    raw_lag = config.get("causal_lag_frames")
    if raw_lag is not None:
        causal_lag_frames = max(0, int(raw_lag))
    elif bool(config.get("causal_window_align", False)):
        causal_lag_frames = 0
    else:
        causal_lag_frames = min(max(1, k_window) // 2, 32)

    return _ResolvedCoupledConfig(
        t_horizon=t_horizon,
        k_window=k_window,
        n_anchor=n_anchor,
        m_tokens=m_tokens,
        c_compact=c_compact,
        bounded_memory=bounded_memory,
        compact_bank_cap=compact_bank_cap,
        use_anchor_refresh=use_anchor_refresh,
        anchor_refresh_ratio=anchor_refresh_ratio,
        use_spatial_rope=use_spatial_rope,
        spatial_grid_cell_m=spatial_grid_cell_m,
        min_parallax_ctrl=min_parallax_ctrl,
        min_parallax_ratio=min_parallax_ratio,
        causal_lag_frames=causal_lag_frames,
        near_wall_depth=float(config.get("near_wall_depth", DEFAULT_CONFIG["near_wall_depth"])),
        courtyard_depth=float(config.get("courtyard_depth", DEFAULT_CONFIG["courtyard_depth"])),
        max_ate_meters=float(config.get("max_ate_meters", DEFAULT_CONFIG["max_ate_meters"])),
        max_kv_budget=int(config.get("max_kv_budget", DEFAULT_CONFIG["max_kv_budget"])),
        mass=float(config.get("mass", DEFAULT_CONFIG["mass"])),
        length=float(config.get("length", DEFAULT_CONFIG["length"])),
        inertia=float(config.get("inertia", DEFAULT_CONFIG["inertia"])),
        k_t=float(config.get("k_t", DEFAULT_CONFIG["k_t"])),
        c_t=float(config.get("c_t", DEFAULT_CONFIG["c_t"])),
        q0=float(config.get("q0", DEFAULT_CONFIG["q0"])),
        tau_max=float(config.get("tau_max", DEFAULT_CONFIG["tau_max"])),
        omega_max=float(config.get("omega_max", DEFAULT_CONFIG["omega_max"])),
        mu=float(config.get("mu", DEFAULT_CONFIG["mu"])),
        kp=float(config.get("kp", DEFAULT_CONFIG["kp"])),
        kd=float(config.get("kd", DEFAULT_CONFIG["kd"])),
        energy_shaping_gain=float(
            config.get("energy_shaping_gain", DEFAULT_CONFIG["energy_shaping_gain"])
        ),
        num_rollouts=int(config.get("num_rollouts", DEFAULT_CONFIG["num_rollouts"])),
        steps=int(config.get("steps", DEFAULT_CONFIG["steps"])),
        dt=float(config.get("dt", DEFAULT_CONFIG["dt"])),
        payload_shift_pct=float(
            config.get("payload_shift_pct", DEFAULT_CONFIG["payload_shift_pct"])
        ),
        seed=int(config.get("seed", DEFAULT_CONFIG["seed"])),
    )


def _params_valid(cfg: _ResolvedCoupledConfig) -> bool:
    scalars = (
        cfg.anchor_refresh_ratio,
        cfg.spatial_grid_cell_m,
        cfg.min_parallax_ratio,
        cfg.near_wall_depth,
        cfg.courtyard_depth,
        cfg.max_ate_meters,
        cfg.mass,
        cfg.length,
        cfg.inertia,
        cfg.k_t,
        cfg.c_t,
        cfg.q0,
        cfg.tau_max,
        cfg.omega_max,
        cfg.mu,
        cfg.kp,
        cfg.kd,
        cfg.energy_shaping_gain,
        cfg.dt,
        cfg.payload_shift_pct,
    )
    if not all(math.isfinite(x) for x in scalars):
        return False
    return (
        cfg.t_horizon > 0
        and cfg.k_window > 0
        and cfg.n_anchor > 0
        and cfg.m_tokens > 0
        and cfg.c_compact > 0
        and cfg.near_wall_depth > 0.0
        and cfg.courtyard_depth > 0.0
        and cfg.mass > 0.0
        and cfg.length > 0.0
        and cfg.inertia > 0.0
        and cfg.k_t >= 0.0
        and cfg.c_t >= 0.0
        and cfg.tau_max > 0.0
        and cfg.omega_max > 0.0
        and cfg.mu >= 0.0
        and cfg.kp >= 0.0
        and cfg.kd >= 0.0
        and cfg.num_rollouts > 0
        and cfg.steps > 0
        and cfg.dt > 0.0
        and 0.0 <= cfg.payload_shift_pct < 1.0
    )


def _compute_kv_and_flops(cfg: _ResolvedCoupledConfig) -> tuple[int, float, float]:
    if cfg.bounded_memory and cfg.compact_bank_cap is not None:
        compact_frames = min(cfg.t_horizon, cfg.compact_bank_cap)
        compact_tokens = compact_frames * cfg.c_compact
        memory_loss_mult = 1.0 + 0.25 / (1.0 + cfg.compact_bank_cap / 32.0)
    else:
        compact_tokens = cfg.c_compact * cfg.t_horizon
        memory_loss_mult = 1.0

    max_kv_tokens = (cfg.n_anchor + cfg.k_window) * cfg.m_tokens + compact_tokens
    flops_giga = float(cfg.t_horizon * max_kv_tokens) / 1e9
    return int(max_kv_tokens), flops_giga, memory_loss_mult


def _compute_score(
    *,
    passed: bool,
    recovery_rate: float,
    cost_of_transport: float,
    ate_meters: float,
    max_kv_tokens: int,
) -> float:
    if not passed:
        return 0.0
    return (
        (10.0 * recovery_rate / (cost_of_transport + 0.15))
        * (1.0 / (ate_meters + 0.25))
        / (1.0 + 0.4 * (max_kv_tokens / 60_000.0))
    )


@partial(jax.jit, static_argnames=("num_rollouts", "steps"))
def _run_coupled_batch(
    # Morphology & control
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
    # Perception parameters (all dynamic so XLA compiles once across scenarios/ablations)
    use_anchor_refresh: jax.Array,
    anchor_refresh_ratio: jax.Array,
    use_spatial_rope: jax.Array,
    spatial_grid_cell_m: jax.Array,
    min_parallax_ctrl: jax.Array,
    min_parallax_ratio: jax.Array,
    causal_mismatch_mult: jax.Array,
    memory_loss_mult: jax.Array,
    near_wall_depth: jax.Array,
    courtyard_depth: jax.Array,
    # Rollout settings
    dt: jax.Array,
    payload_shift_pct: jax.Array,
    seed: jax.Array,
    *,
    num_rollouts: int,
    steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Simulate a vectorized batch of closed-loop perception-to-control rollouts."""
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 11)
    (
        k_mass,
        k_q,
        k_qd,
        k_slope,
        k_samp,
        k_sphase,
        k_iamp,
        k_itc,
        k_mu,
        k_dphase,
        k_dbias,
    ) = keys

    horizon_time = dt * jnp.asarray(steps, dtype=jnp.float32)
    mass_scales = jax.random.uniform(
        k_mass,
        shape=(num_rollouts,),
        minval=1.0 - payload_shift_pct,
        maxval=1.0 + payload_shift_pct,
    )
    m_eff_batch = mass * mass_scales
    q_init_batch = jax.random.uniform(k_q, shape=(num_rollouts,), minval=-0.40, maxval=0.40)
    qdot_init_batch = jax.random.uniform(k_qd, shape=(num_rollouts,), minval=-1.0, maxval=1.0)
    slope_batch = jax.random.uniform(k_slope, shape=(num_rollouts,), minval=-0.05, maxval=0.05)
    sway_amp_batch = jax.random.uniform(k_samp, shape=(num_rollouts,), minval=1.4, maxval=2.4)
    sway_phase_batch = jax.random.uniform(
        k_sphase, shape=(num_rollouts,), minval=0.0, maxval=2.0 * jnp.pi
    )
    imp_amp_batch = jax.random.uniform(k_iamp, shape=(num_rollouts,), minval=-1.4, maxval=1.4)
    imp_tc_batch = jax.random.uniform(
        k_itc,
        shape=(num_rollouts,),
        minval=0.20 * horizon_time,
        maxval=0.55 * horizon_time,
    )
    mu_batch = mu * jax.random.uniform(k_mu, shape=(num_rollouts,), minval=0.95, maxval=1.05)
    drift_phase_batch = jax.random.uniform(
        k_dphase, shape=(num_rollouts,), minval=0.0, maxval=2.0 * jnp.pi
    )
    drift_bias_batch = jax.random.uniform(k_dbias, shape=(num_rollouts,), minval=-0.7, maxval=0.7)

    i_nom = inertia + mass * length * length
    mgl_nom = mass * GRAVITY * length
    imp_sigma = jnp.asarray(0.08, dtype=jnp.float32)
    sway_end = 0.65 * horizon_time

    step_indices = jnp.arange(steps, dtype=jnp.float32)
    step_times = step_indices * dt

    # Scene depth transitions from near-wall initialization into an open courtyard loop.
    loop_depth = courtyard_depth * (
        0.18 + 0.82 * jnp.square(jnp.sin(jnp.pi * jnp.maximum(step_indices - 15.0, 0.0) / 160.0))
    )
    scene_depths = jnp.where(step_indices < 15.0, near_wall_depth, loop_depth)

    seam_err = 0.008 / jnp.maximum(anchor_refresh_ratio - 1.0, 0.15)
    retention = 1.0 - 0.035 / (0.35 + 0.65 * spatial_grid_cell_m)
    quantization_floor = 0.02 * spatial_grid_cell_m + 0.04 * jnp.maximum(
        0.0, 0.5 - spatial_grid_cell_m
    ) / jnp.maximum(spatial_grid_cell_m, 0.15)

    def evaluate_forces(
        q: jax.Array,
        qdot: jax.Array,
        t: jax.Array,
        pose_err_signed: jax.Array,
        m_eff: jax.Array,
        i_eff: jax.Array,
        slope: jax.Array,
        sway_amp: jax.Array,
        sway_phase: jax.Array,
        imp_amp: jax.Array,
        imp_tc: jax.Array,
        mu_eff: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        # Passive parallel elastic tendon acts on true physical joint state (immune to pose drift).
        tau_pas = -k_t * (q - slope - q0) - c_t * qdot

        # Active controller observes perception-corrupted angle q_hat = q + 0.15 * pose_err_signed.
        q_hat = q + 0.15 * pose_err_signed
        energy_nom = 0.5 * i_nom * qdot * qdot + mgl_nom * (1.0 - jnp.cos(q_hat))
        tau_cmd = -kp * q_hat - kd * qdot - energy_shaping_gain * qdot * energy_nom

        # DC-motor torque-speed envelope: |tau_m| <= tau_max * max(0, 1 - |qdot| / omega_max).
        tau_avail = tau_max * jnp.maximum(0.0, 1.0 - jnp.abs(qdot) / omega_max)
        tau_applied = jnp.clip(tau_cmd, -tau_avail, tau_avail)
        torque_ratio = jnp.abs(tau_cmd) / jnp.maximum(tau_avail, 1e-3)

        # Windowed stance sway loading + smooth external push impulse.
        sway_window = jnp.where(t < sway_end, jnp.sin(jnp.pi * t / sway_end), 0.0)
        tau_sway = sway_amp * sway_window * jnp.sin(3.5 * t + sway_phase)
        tau_imp = imp_amp * jnp.exp(-0.5 * jnp.square((t - imp_tc) / imp_sigma))

        # Rigid-body planar inverted-pendulum dynamics.
        tau_grav = m_eff * GRAVITY * length * jnp.sin(q)
        qddot = (tau_grav + tau_pas + tau_applied + tau_sway + tau_imp) / i_eff

        # Ground contact reaction forces in tilted terrain frame.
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
        drift_phase: jax.Array,
        drift_bias: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        i_eff = inertia + m_eff * length * length

        def scan_step(
            carry: tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
            step_inputs: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[
            tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
            None,
        ]:
            (
                q,
                qdot,
                anchor_s,
                pose_err_state,
                ate_acc,
                energy_acc,
                max_q,
                max_ratio,
                had_viol,
            ) = carry
            step_idx, t, depth_t = step_inputs

            # 1. Morphology -> Perception: instantaneous parallax b / Z from robot sway + gait.
            active_gait_speed = 0.12 + 0.38 * jnp.square(jnp.sin(1.8 * t + sway_phase))
            v_cam = length * jnp.abs(qdot) + active_gait_speed
            raw_parallax = (v_cam * dt) / jnp.maximum(depth_t, 1e-4)
            eff_parallax = jnp.where(
                min_parallax_ctrl,
                jnp.maximum(raw_parallax, min_parallax_ratio),
                raw_parallax,
            )
            gait_overhead = jnp.where(
                min_parallax_ctrl,
                4.0 * min_parallax_ratio * min_parallax_ratio,
                0.0,
            )

            # 2. GCT perception drift dynamics: anchor refresh, causal lag, parallax, RoPE.
            raw_ratio = jnp.maximum(depth_t / anchor_s, anchor_s / depth_t)
            do_refresh = use_anchor_refresh & (raw_ratio > anchor_refresh_ratio)
            next_anchor_s = jnp.where(do_refresh, depth_t, anchor_s)
            scale_ratio = jnp.maximum(depth_t / next_anchor_s, next_anchor_s / depth_t)
            seam = jnp.where(do_refresh, seam_err, 0.0)

            local_drift = (
                1.2e-5
                * causal_mismatch_mult
                * memory_loss_mult
                * scale_ratio
                / (eff_parallax + 1e-4)
                + seam
                + gait_overhead
            )

            pose_err_spatial = pose_err_state * retention + local_drift
            oob_factor = jnp.maximum(1.0, (step_idx + 1.0) / 35.0)
            pose_err_temporal = pose_err_state + local_drift * jnp.log1p(oob_factor)
            next_pose_err_state = jnp.where(use_spatial_rope, pose_err_spatial, pose_err_temporal)
            obs_pose_err = jnp.where(
                use_spatial_rope,
                next_pose_err_state + quantization_floor,
                next_pose_err_state,
            )

            # 3. Perception -> Control: signed pose drift enters active feedback torque.
            drift_wave = 0.6 * jnp.sin(4.5 * t + drift_phase) + 0.4 * drift_bias
            pose_err_signed = obs_pose_err * drift_wave

            qddot1, _tau1, ratio1, viol1 = evaluate_forces(
                q,
                qdot,
                t,
                pose_err_signed,
                m_eff,
                i_eff,
                slope,
                sway_amp,
                sway_phase,
                imp_amp,
                imp_tc,
                mu_eff,
            )

            # RK2 midpoint stage.
            q_mid = q + 0.5 * dt * qdot
            qdot_mid = qdot + 0.5 * dt * qddot1
            qddot2, tau2, ratio2, viol2 = evaluate_forces(
                q_mid,
                qdot_mid,
                t + 0.5 * dt,
                pose_err_signed,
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
            ate_next = ate_acc + obs_pose_err
            max_q_next = jnp.maximum(max_q, jnp.abs(q_next))
            max_ratio_next = jnp.maximum(max_ratio, jnp.maximum(ratio1, ratio2))
            had_viol_next = had_viol | viol1 | viol2

            return (
                (
                    q_next,
                    qdot_next,
                    next_anchor_s,
                    next_pose_err_state,
                    ate_next,
                    energy_next,
                    max_q_next,
                    max_ratio_next,
                    had_viol_next,
                ),
                None,
            )

        init_carry = (
            q_init,
            qdot_init,
            jnp.maximum(near_wall_depth, 1e-4),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.abs(q_init),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(False),
        )
        (
            (
                q_final,
                qdot_final,
                _anchor_final,
                _pose_err_final,
                ate_sum,
                energy_total,
                max_q,
                max_ratio,
                had_viol,
            ),
            _,
        ) = jax.lax.scan(scan_step, init_carry, (step_indices, step_times, scene_depths))

        ate = ate_sum / jnp.asarray(steps, dtype=jnp.float32)
        finite = (
            jnp.isfinite(q_final)
            & jnp.isfinite(qdot_final)
            & jnp.isfinite(ate)
            & jnp.isfinite(energy_total)
            & jnp.isfinite(max_q)
            & jnp.isfinite(max_ratio)
        )
        stabilized = (
            finite & (jnp.abs(q_final) < 0.08) & (jnp.abs(qdot_final) < 0.25) & (max_q < 1.2)
        )
        cot = energy_total / (m_eff * GRAVITY * length * horizon_time)
        return stabilized, ate, cot, max_ratio, had_viol, finite

    stabilized_b, ate_b, cot_b, max_ratio_b, viol_b, finite_b = jax.vmap(single_rollout)(
        m_eff_batch,
        q_init_batch,
        qdot_init_batch,
        slope_batch,
        sway_amp_batch,
        sway_phase_batch,
        imp_amp_batch,
        imp_tc_batch,
        mu_batch,
        drift_phase_batch,
        drift_bias_batch,
    )

    recovery_rate = jnp.mean(stabilized_b.astype(jnp.float32))
    mean_ate = jnp.mean(ate_b)
    mean_cot = jnp.mean(cot_b)
    peak_torque_ratio = jnp.max(max_ratio_b)
    friction_violations = jnp.sum(viol_b.astype(jnp.int32))
    all_finite = jnp.all(finite_b)
    return recovery_rate, mean_ate, mean_cot, peak_torque_ratio, friction_violations, all_finite


def simulate_coupled_rollouts(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a unified GCT perception + morphology/control candidate in closed loop."""
    cfg = _resolve_config(config)

    if not _params_valid(cfg):
        return {
            "passed": False,
            "score": 0.0,
            "ate_meters": 999.0,
            "max_kv_tokens": 999_999,
            "flops_giga": 999.0,
            "cost_of_transport": 999.0,
            "recovery_rate": 0.0,
            "max_torque_ratio": 999.0,
            "friction_violations": max(cfg.num_rollouts, 1),
        }

    max_kv_tokens, flops_giga, memory_loss_mult = _compute_kv_and_flops(cfg)
    causal_mismatch_mult = 1.0 + 1.2 * (cfg.causal_lag_frames / 32.0)

    rec_arr, ate_arr, cot_arr, ratio_arr, viol_arr, finite_arr = _run_coupled_batch(
        jnp.asarray(cfg.mass, dtype=jnp.float32),
        jnp.asarray(cfg.length, dtype=jnp.float32),
        jnp.asarray(cfg.inertia, dtype=jnp.float32),
        jnp.asarray(cfg.k_t, dtype=jnp.float32),
        jnp.asarray(cfg.c_t, dtype=jnp.float32),
        jnp.asarray(cfg.q0, dtype=jnp.float32),
        jnp.asarray(cfg.tau_max, dtype=jnp.float32),
        jnp.asarray(cfg.omega_max, dtype=jnp.float32),
        jnp.asarray(cfg.mu, dtype=jnp.float32),
        jnp.asarray(cfg.kp, dtype=jnp.float32),
        jnp.asarray(cfg.kd, dtype=jnp.float32),
        jnp.asarray(cfg.energy_shaping_gain, dtype=jnp.float32),
        jnp.asarray(cfg.use_anchor_refresh, dtype=jnp.bool_),
        jnp.asarray(cfg.anchor_refresh_ratio, dtype=jnp.float32),
        jnp.asarray(cfg.use_spatial_rope, dtype=jnp.bool_),
        jnp.asarray(cfg.spatial_grid_cell_m, dtype=jnp.float32),
        jnp.asarray(cfg.min_parallax_ctrl, dtype=jnp.bool_),
        jnp.asarray(cfg.min_parallax_ratio, dtype=jnp.float32),
        jnp.asarray(causal_mismatch_mult, dtype=jnp.float32),
        jnp.asarray(memory_loss_mult, dtype=jnp.float32),
        jnp.asarray(cfg.near_wall_depth, dtype=jnp.float32),
        jnp.asarray(cfg.courtyard_depth, dtype=jnp.float32),
        jnp.asarray(cfg.dt, dtype=jnp.float32),
        jnp.asarray(cfg.payload_shift_pct, dtype=jnp.float32),
        jnp.asarray(cfg.seed, dtype=jnp.int32),
        num_rollouts=cfg.num_rollouts,
        steps=cfg.steps,
    )

    recovery_rate = float(rec_arr) if math.isfinite(float(rec_arr)) else 0.0
    ate_meters = float(ate_arr) if math.isfinite(float(ate_arr)) else 999.0
    cost_of_transport = float(cot_arr) if math.isfinite(float(cot_arr)) else 999.0
    max_torque_ratio = float(ratio_arr) if math.isfinite(float(ratio_arr)) else 999.0
    friction_violations = int(viol_arr)
    all_finite = bool(finite_arr)

    passed = (
        all_finite
        and max_kv_tokens < cfg.max_kv_budget
        and ate_meters < cfg.max_ate_meters
        and recovery_rate >= MIN_RECOVERY_RATE
        and cost_of_transport < MAX_COT_THRESHOLD
        and friction_violations == 0
    )
    score = _compute_score(
        passed=passed,
        recovery_rate=recovery_rate,
        cost_of_transport=cost_of_transport,
        ate_meters=ate_meters,
        max_kv_tokens=max_kv_tokens,
    )

    return {
        "passed": passed,
        "score": round(score, 4),
        "ate_meters": round(ate_meters, 4),
        "max_kv_tokens": int(max_kv_tokens),
        "flops_giga": round(flops_giga, 2),
        "cost_of_transport": round(cost_of_transport, 4),
        "recovery_rate": round(recovery_rate, 4),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "friction_violations": friction_violations,
    }


def run_adversarial_suite(config: dict[str, Any]) -> dict[str, Any]:
    """Run adversarial perception + dynamics stress scenarios against a coupled candidate."""
    cfg_mu = float(config.get("mu", DEFAULT_CONFIG["mu"]))
    scenarios = {
        "nominal": {
            "near_wall_depth": 0.25,
            "payload_shift_pct": 0.15,
            "mu": cfg_mu,
        },
        "near_wall_heavy": {
            "near_wall_depth": 0.12,
            "courtyard_depth": 25.0,
            "payload_shift_pct": 0.25,
        },
        "low_friction": {
            "mu": min(cfg_mu, 0.45),
        },
    }

    results: dict[str, dict[str, Any]] = {}
    for name, overrides in scenarios.items():
        merged = {**config, **overrides}
        results[name] = simulate_coupled_rollouts(merged)

    all_passed = all(r["passed"] for r in results.values())
    min_score = min(r["score"] for r in results.values())
    worst_ate = max(r["ate_meters"] for r in results.values())
    worst_kv = max(r["max_kv_tokens"] for r in results.values())
    worst_flops = max(r["flops_giga"] for r in results.values())
    worst_cot = max(r["cost_of_transport"] for r in results.values())
    min_recovery = min(r["recovery_rate"] for r in results.values())
    max_ratio = max(r["max_torque_ratio"] for r in results.values())
    total_violations = sum(r["friction_violations"] for r in results.values())

    return {
        "passed": all_passed,
        "score": round(min_score, 4),
        "ate_meters": round(worst_ate, 4),
        "max_kv_tokens": int(worst_kv),
        "flops_giga": round(worst_flops, 2),
        "cost_of_transport": round(worst_cot, 4),
        "recovery_rate": round(min_recovery, 4),
        "max_torque_ratio": round(max_ratio, 4),
        "friction_violations": int(total_violations),
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Track 3 coupled perception-to-control JAX falsification."
    )
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="Run the multi-scenario adversarial perception + dynamics stress suite.",
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="{}",
        help="JSON-encoded candidate configuration dictionary.",
    )
    parsed = parser.parse_args()
    cfg = json.loads(parsed.config)
    res = run_adversarial_suite(cfg) if parsed.adversarial else simulate_coupled_rollouts(cfg)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
