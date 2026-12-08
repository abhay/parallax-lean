"""JAX trajectory falsifier and Red-Team counterexample searcher for GCT robotics audits.

Empirically stress-tests candidate architectures against four failure modes:
1. Linear KV-memory growth / unbounded O(T) per-frame attention compute.
2. Near-wall degenerate anchor scale initialization causing gradient/drift blowup.
3. Train-inference bidirectional vs. causal sliding-window mismatch.
4. Temporal Video RoPE out-of-distribution degradation across long loop revisits,
   coupled with low-velocity parallax starvation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

DEFAULT_MAX_ATE_METERS = 1.5
DEFAULT_MAX_KV_TOKENS = 60_000

RED_TEAM_NEAR_WALL_DEPTHS = (0.08, 0.15, 0.25, 0.40)
RED_TEAM_COURTYARD_DEPTHS = (10.0, 18.0, 26.0, 35.0)
RED_TEAM_VELOCITY_SCALES = (0.3, 0.55, 0.8, 1.0)
RED_TEAM_HORIZONS = (10_000, 14_000)


@dataclass(frozen=True)
class _ResolvedConfig:
    horizon: int
    k_win: int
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
    velocity_scale: float
    max_ate_meters: float
    max_kv_budget: int


def _is_mechanism_enabled(config: dict[str, Any], flag_key: str, param_key: str) -> bool:
    if flag_key in config:
        return bool(config[flag_key])
    return config.get(param_key) is not None


def _resolve_config(config: dict[str, Any]) -> _ResolvedConfig:
    horizon = max(1, int(config.get("T", 10_000)))
    k_win = max(1, int(config.get("k_window", 64)))
    n_anchor = max(1, int(config.get("n_anchor", 8)))
    m_tokens = max(1, int(config.get("m_tokens", 500)))
    c_compact = max(1, int(config.get("c_compact", 6)))

    bounded_memory = _is_mechanism_enabled(config, "bounded_memory", "compact_bank_cap")
    if bounded_memory:
        raw_cap = config.get("compact_bank_cap")
        compact_bank_cap: int | None = max(1, int(raw_cap)) if raw_cap is not None else k_win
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
        causal_lag_frames = min(k_win // 2, 32)

    near_wall_depth = max(1e-3, float(config.get("near_wall_depth", 0.25)))
    courtyard_depth = max(1e-3, float(config.get("courtyard_depth", 15.0)))
    velocity_scale = max(1e-3, float(config.get("velocity_scale", 1.0)))
    max_ate_meters = float(config.get("max_ate_meters", DEFAULT_MAX_ATE_METERS))
    max_kv_budget = int(config.get("max_kv_budget", DEFAULT_MAX_KV_TOKENS))

    return _ResolvedConfig(
        horizon=horizon,
        k_win=k_win,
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
        near_wall_depth=near_wall_depth,
        courtyard_depth=courtyard_depth,
        velocity_scale=velocity_scale,
        max_ate_meters=max_ate_meters,
        max_kv_budget=max_kv_budget,
    )


def _leaky_loop_drift(local_drift: jax.Array, retention: float) -> jax.Array:
    """Propagate drift with spatial loop-closure damping via jax.lax.scan."""

    def step(carry: jax.Array, step_err: jax.Array) -> tuple[jax.Array, jax.Array]:
        next_carry = carry * retention + step_err
        return next_carry, next_carry

    _, trajectory = jax.lax.scan(step, jnp.array(0.0, dtype=jnp.float32), local_drift)
    return trajectory


def _compute_kv_and_flops(cfg: _ResolvedConfig, horizon: int) -> tuple[int, float, float]:
    if cfg.bounded_memory and cfg.compact_bank_cap is not None:
        compact_frames = min(horizon, cfg.compact_bank_cap)
        compact_tokens = compact_frames * cfg.c_compact
        memory_loss_mult = 1.0 + 0.25 / (1.0 + cfg.compact_bank_cap / 32.0)
    else:
        compact_tokens = cfg.c_compact * horizon
        memory_loss_mult = 1.0

    max_kv_tokens = (cfg.n_anchor + cfg.k_win) * cfg.m_tokens + compact_tokens
    flops_giga = float(horizon * max_kv_tokens) / 1e9
    return int(max_kv_tokens), flops_giga, memory_loss_mult


def _compute_score(
    ate: float,
    max_kv_tokens: int,
    flops_giga: float,
    max_kv_budget: int,
    passed: bool,
) -> float:
    if not passed:
        return 0.0
    kv_ratio = max_kv_tokens / max(1, max_kv_budget)
    efficiency_factor = 1.0 / (1.0 + 0.5 * kv_ratio + 0.05 * flops_giga)
    return (10.0 / (ate + 0.1)) * efficiency_factor


def _simulate_drift_kernel(
    near_wall_depth: jax.Array,
    courtyard_depth: jax.Array,
    velocity_scale: jax.Array,
    *,
    horizon: int,
    n_anchor: int,
    use_anchor_refresh: bool,
    anchor_refresh_ratio: float,
    use_spatial_rope: bool,
    spatial_grid_cell_m: float,
    min_parallax_ctrl: bool,
    min_parallax_ratio: float,
    causal_lag_frames: int,
    memory_loss_mult: float,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable/vmappable JAX physics kernel returning (ate, max_drift)."""
    t = jnp.arange(horizon, dtype=jnp.float32)
    theta = 2.0 * jnp.pi * (t % 2000.0) / 2000.0
    pos_true = jnp.stack([10.0 * jnp.sin(theta), 5.0 * jnp.sin(2.0 * theta)], axis=-1)

    # Near-wall init opening into a figure-8 courtyard with doorway/open-lobe depth variation
    loop_depth = courtyard_depth * (0.12 + 0.88 * jnp.sin(theta) ** 2)
    scene_depth = jnp.where(t < 20, near_wall_depth, loop_depth)
    s_anchor_init = jnp.maximum(jnp.mean(scene_depth[: max(1, min(n_anchor, horizon))]), 1e-4)

    if use_anchor_refresh:
        seam_err = jnp.array(
            0.008 / max(anchor_refresh_ratio - 1.0, 0.15),
            dtype=jnp.float32,
        )
        ratio_thresh = jnp.array(anchor_refresh_ratio, dtype=jnp.float32)

        def refresh_step(
            anchor_s: jax.Array, depth_t: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            raw_r = jnp.maximum(depth_t / anchor_s, anchor_s / depth_t)
            do_refresh = raw_r > ratio_thresh
            next_anchor = jnp.where(do_refresh, depth_t, anchor_s)
            eff_ratio = jnp.maximum(depth_t / next_anchor, next_anchor / depth_t)
            seam = jnp.where(do_refresh, seam_err, 0.0)
            return next_anchor, (eff_ratio, seam)

        _, (scan_scale_ratio, refresh_seam_drift) = jax.lax.scan(
            refresh_step,
            s_anchor_init,
            scene_depth,
        )
        bounded_unrefreshed = jnp.clip(scene_depth / s_anchor_init, 1.0, ratio_thresh)
        scale_ratio = 0.5 * scan_scale_ratio + 0.5 * bounded_unrefreshed
    else:
        scale_ratio = scene_depth / s_anchor_init
        refresh_seam_drift = jnp.zeros_like(scene_depth)

    # Active Robotics Coupling: parallax baseline ratio b / Z
    raw_step_baseline = jnp.linalg.norm(
        jnp.diff(pos_true, axis=0, prepend=pos_true[:1]),
        axis=-1,
    )
    step_baseline = raw_step_baseline * velocity_scale
    parallax_ratio = step_baseline / jnp.maximum(scene_depth, 1e-4)

    if min_parallax_ctrl:
        eff_parallax = jnp.maximum(parallax_ratio, min_parallax_ratio)
        gait_overhead = 14.0 * (min_parallax_ratio**2)
    else:
        eff_parallax = parallax_ratio
        gait_overhead = 0.0

    # Continuous train-inference bidirectional vs. causal KV freeze bias
    causal_mismatch_mult = 1.0 + 1.2 * (causal_lag_frames / 32.0)

    local_drift = (
        1.2e-5 * causal_mismatch_mult * memory_loss_mult * scale_ratio / (eff_parallax + 2e-4)
        + refresh_seam_drift
        + gait_overhead
    )

    if use_spatial_rope:
        retention = 1.0 - 0.015 / (0.35 + 0.65 * spatial_grid_cell_m)
        quantization_floor = 0.02 * spatial_grid_cell_m + 0.04 * max(
            0.0, 0.5 - spatial_grid_cell_m
        ) / max(spatial_grid_cell_m, 0.15)
        drift_accumulation = (
            _leaky_loop_drift(local_drift, retention=retention) + quantization_floor
        )
    else:
        oob_factor = jnp.maximum(1.0, t / 320.0)
        drift_accumulation = jnp.cumsum(local_drift * jnp.log1p(oob_factor))

    ate = jnp.mean(drift_accumulation)
    max_drift = jnp.max(drift_accumulation)
    return ate, max_drift


def simulate_gca_trajectory(config: dict[str, Any]) -> dict[str, Any]:
    """Simulate a 10,000-step robot trajectory under candidate GCT mechanisms.

    Supports both legacy boolean flags and continuous physical parameters:
      - T (int): Trajectory horizon in frames (default: 10000).
      - k_window (int): Local sliding window size (default: 64).
      - n_anchor (int): Number of anchor frames (default: 8).
      - m_tokens (int): Dense tokens per frame (default: 500).
      - c_compact (int): Compact trajectory tokens per frame (default: 6).
      - bounded_memory (bool) / compact_bank_cap (int): Compact token eviction cap.
      - use_anchor_refresh (bool) / anchor_refresh_ratio (float): Anchor refresh trigger ratio.
      - use_spatial_rope (bool) / spatial_grid_cell_m (float): Spatial-grid RoPE voxel size (m).
      - min_parallax_ctrl (bool) / min_parallax_ratio (float): Enforced b / Z parallax floor.
      - causal_window_align (bool) / causal_lag_frames (int): Causal KV freeze mismatch lag.
      - near_wall_depth (float): Initial wall distance in meters (default: 0.25).
      - courtyard_depth (float): Open scene depth in meters (default: 15.0).
      - velocity_scale (float): Translational speed multiplier (default: 1.0).
      - max_ate_meters (float): Safety tube ATE threshold (default: 1.5).
      - max_kv_budget (int): Maximum allowed active KV tokens (default: 60000).
    """
    cfg = _resolve_config(config)
    max_kv_tokens, flops_proxy, memory_loss_mult = _compute_kv_and_flops(cfg, cfg.horizon)

    ate_arr, max_drift_arr = _simulate_drift_kernel(
        jnp.array(cfg.near_wall_depth, dtype=jnp.float32),
        jnp.array(cfg.courtyard_depth, dtype=jnp.float32),
        jnp.array(cfg.velocity_scale, dtype=jnp.float32),
        horizon=cfg.horizon,
        n_anchor=cfg.n_anchor,
        use_anchor_refresh=cfg.use_anchor_refresh,
        anchor_refresh_ratio=cfg.anchor_refresh_ratio,
        use_spatial_rope=cfg.use_spatial_rope,
        spatial_grid_cell_m=cfg.spatial_grid_cell_m,
        min_parallax_ctrl=cfg.min_parallax_ctrl,
        min_parallax_ratio=cfg.min_parallax_ratio,
        causal_lag_frames=cfg.causal_lag_frames,
        memory_loss_mult=memory_loss_mult,
    )

    ate = float(ate_arr)
    max_drift = float(max_drift_arr)
    passed = (ate < cfg.max_ate_meters) and (max_kv_tokens < cfg.max_kv_budget)
    score = _compute_score(ate, max_kv_tokens, flops_proxy, cfg.max_kv_budget, passed)

    return {
        "passed": passed,
        "score": round(score, 4),
        "ate_meters": round(ate, 4),
        "max_drift_meters": round(max_drift, 4),
        "max_kv_tokens": int(max_kv_tokens),
        "flops_giga": round(flops_proxy, 2),
    }


def run_adversarial_suite(config: dict[str, Any]) -> dict[str, Any]:
    """Run fixed boundary stress scenarios against a candidate configuration."""
    scenarios = {
        "nominal": {},
        "extreme_wall_init": {"near_wall_depth": 0.12, "courtyard_depth": 25.0},
        "extended_horizon": {"T": 12_000},
    }
    results: dict[str, dict[str, Any]] = {}
    for name, overrides in scenarios.items():
        merged = {**config, **overrides}
        results[name] = simulate_gca_trajectory(merged)

    all_passed = all(r["passed"] for r in results.values())
    worst_ate = max(r["ate_meters"] for r in results.values())
    worst_kv = max(r["max_kv_tokens"] for r in results.values())
    min_score = min(r["score"] for r in results.values())

    return {
        "passed": all_passed,
        "score": round(min_score, 4),
        "ate_meters": round(worst_ate, 4),
        "max_kv_tokens": int(worst_kv),
        "flops_giga": results["nominal"]["flops_giga"],
        "scenarios": results,
    }


def run_red_team_search(config: dict[str, Any]) -> dict[str, Any]:
    """Hunt for worst-case adversarial counterexamples via vectorized JAX (`jax.vmap`).

    Sweeps near-wall depths (0.08..0.40m), courtyard depths (10..35m), slow-turn
    velocity scales (0.3..1.0), and extended horizons where Lean preconditions hold.
    """
    cfg = _resolve_config(config)

    nw_grid, cy_grid, vel_grid = jnp.meshgrid(
        jnp.array(RED_TEAM_NEAR_WALL_DEPTHS, dtype=jnp.float32),
        jnp.array(RED_TEAM_COURTYARD_DEPTHS, dtype=jnp.float32),
        jnp.array(RED_TEAM_VELOCITY_SCALES, dtype=jnp.float32),
        indexing="ij",
    )
    nw_batch = nw_grid.reshape(-1)
    cy_batch = cy_grid.reshape(-1)
    vel_batch = vel_grid.reshape(-1)

    horizons = tuple(dict.fromkeys((cfg.horizon, *RED_TEAM_HORIZONS)))

    worst_ate = -1.0
    worst_max_drift = -1.0
    worst_kv = 0
    worst_flops = 0.0
    min_score = float("inf")
    counterexamples_found = 0
    total_evaluated = 0
    worst_case: dict[str, float | int] = {}

    for horizon in horizons:
        max_kv_tokens, flops_giga, memory_loss_mult = _compute_kv_and_flops(cfg, horizon)
        worst_kv = max(worst_kv, max_kv_tokens)
        worst_flops = max(worst_flops, flops_giga)

        def _eval_batch(
            nw: jax.Array,
            cy: jax.Array,
            vel: jax.Array,
            *,
            _horizon: int = horizon,
            _mem_mult: float = memory_loss_mult,
        ) -> tuple[jax.Array, jax.Array]:
            return _simulate_drift_kernel(
                nw,
                cy,
                vel,
                horizon=_horizon,
                n_anchor=cfg.n_anchor,
                use_anchor_refresh=cfg.use_anchor_refresh,
                anchor_refresh_ratio=cfg.anchor_refresh_ratio,
                use_spatial_rope=cfg.use_spatial_rope,
                spatial_grid_cell_m=cfg.spatial_grid_cell_m,
                min_parallax_ctrl=cfg.min_parallax_ctrl,
                min_parallax_ratio=cfg.min_parallax_ratio,
                causal_lag_frames=cfg.causal_lag_frames,
                memory_loss_mult=_mem_mult,
            )

        vmapped_eval = jax.jit(jax.vmap(_eval_batch))
        ates_arr, max_drifts_arr = vmapped_eval(nw_batch, cy_batch, vel_batch)

        ates = [float(x) for x in ates_arr]
        max_drifts = [float(x) for x in max_drifts_arr]
        total_evaluated += len(ates)

        kv_ok = max_kv_tokens < cfg.max_kv_budget
        for idx, ate in enumerate(ates):
            corner_passed = (ate < cfg.max_ate_meters) and kv_ok
            if not corner_passed:
                counterexamples_found += 1
            corner_score = _compute_score(
                ate, max_kv_tokens, flops_giga, cfg.max_kv_budget, corner_passed
            )
            if corner_score < min_score:
                min_score = corner_score
            if ate > worst_ate:
                worst_ate = ate
                worst_max_drift = max_drifts[idx]
                worst_case = {
                    "near_wall_depth": round(float(nw_batch[idx]), 4),
                    "courtyard_depth": round(float(cy_batch[idx]), 4),
                    "velocity_scale": round(float(vel_batch[idx]), 4),
                    "T": int(horizon),
                }

    all_passed = counterexamples_found == 0
    final_score = min_score if all_passed else 0.0

    return {
        "passed": all_passed,
        "score": round(final_score, 4),
        "ate_meters": round(worst_ate, 4),
        "max_drift_meters": round(worst_max_drift, 4),
        "max_kv_tokens": int(worst_kv),
        "flops_giga": round(worst_flops, 2),
        "worst_case": worst_case,
        "counterexamples_found": int(counterexamples_found),
        "scenarios_evaluated": int(total_evaluated),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run GCT JAX trajectory falsification or Red-Team counterexample search."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--adversarial",
        action="store_true",
        help="Run the fixed boundary adversarial suite.",
    )
    mode_group.add_argument(
        "--red-team",
        action="store_true",
        help="Run vectorized JAX Red-Team counterexample search.",
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="{}",
        help="JSON-encoded candidate configuration dictionary.",
    )
    parsed = parser.parse_args()
    cfg = json.loads(parsed.config)

    if parsed.red_team:
        res = run_red_team_search(cfg)
    elif parsed.adversarial:
        res = run_adversarial_suite(cfg)
    else:
        res = simulate_gca_trajectory(cfg)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
