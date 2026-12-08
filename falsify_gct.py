"""JAX trajectory falsifier for Geometric Context Transformer (GCT) robotics audits.

Empirically stress-tests candidate architectures against four failure modes:
1. Linear KV-memory growth / unbounded O(T) per-frame attention compute.
2. Near-wall degenerate anchor scale initialization causing gradient/drift blowup.
3. Train-inference bidirectional vs. causal sliding-window mismatch.
4. Temporal Video RoPE out-of-distribution degradation across long loop revisits,
   coupled with low-velocity parallax starvation.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import jax
import jax.numpy as jnp

DEFAULT_MAX_ATE_METERS = 1.5
DEFAULT_MAX_KV_TOKENS = 60_000


def _leaky_loop_drift(local_drift: jax.Array, retention: float) -> jax.Array:
    """Propagate drift with spatial loop-closure damping via jax.lax.scan."""

    def step(carry: jax.Array, step_err: jax.Array) -> tuple[jax.Array, jax.Array]:
        next_carry = carry * retention + step_err
        return next_carry, next_carry

    _, trajectory = jax.lax.scan(step, jnp.array(0.0, dtype=jnp.float32), local_drift)
    return trajectory


def simulate_gca_trajectory(config: dict[str, Any]) -> dict[str, Any]:
    """Simulate a 10,000-step robot trajectory under candidate GCT mechanisms.

    Config keys:
      - T (int): Trajectory horizon in frames (default: 10000).
      - k_window (int): Local sliding window size (default: 64).
      - n_anchor (int): Number of anchor frames (default: 8).
      - m_tokens (int): Dense tokens per frame (default: 500).
      - c_compact (int): Compact trajectory tokens per frame (default: 6).
      - use_spatial_rope (bool): Spatial-grid RoPE enabling loop-closure damping.
      - use_anchor_refresh (bool): Refresh anchor scale when local/anchor depth diverges.
      - min_parallax_ctrl (bool): Enforce minimum active parallax baseline via gait/gimbal.
      - causal_window_align (bool): Align training attention mask with causal streaming KV freeze.
      - bounded_memory (bool): Evict/merge compact tokens to cap active KV history.
      - near_wall_depth (float): Initial wall distance in meters (default: 0.25).
      - courtyard_depth (float): Open scene depth in meters (default: 15.0).
      - max_ate_meters (float): Safety tube ATE threshold (default: 1.5).
      - max_kv_budget (int): Maximum allowed active KV tokens (default: 60000).
    """
    horizon = int(config.get("T", 10_000))
    k_win = int(config.get("k_window", 64))
    n_anchor = int(config.get("n_anchor", 8))
    m_tokens = int(config.get("m_tokens", 500))
    c_compact = int(config.get("c_compact", 6))

    use_spatial_rope = bool(config.get("use_spatial_rope", False))
    use_anchor_refresh = bool(config.get("use_anchor_refresh", False))
    min_parallax_ctrl = bool(config.get("min_parallax_ctrl", False))
    causal_window_align = bool(config.get("causal_window_align", False))
    bounded_memory = bool(config.get("bounded_memory", False))

    near_wall_depth = float(config.get("near_wall_depth", 0.25))
    courtyard_depth = float(config.get("courtyard_depth", 15.0))
    max_ate_meters = float(config.get("max_ate_meters", DEFAULT_MAX_ATE_METERS))
    max_kv_budget = int(config.get("max_kv_budget", DEFAULT_MAX_KV_TOKENS))

    # Figure-8 loop repeated every 2,000 steps (revisits t=50 location around t=2050..8050)
    t = jnp.arange(horizon, dtype=jnp.float32)
    theta = 2.0 * jnp.pi * (t % 2000.0) / 2000.0
    pos_true = jnp.stack([10.0 * jnp.sin(theta), 5.0 * jnp.sin(2.0 * theta)], axis=-1)

    # Bug 2: Near-wall degenerate anchor initialization opening into a large courtyard
    scene_depth = jnp.where(t < 20, near_wall_depth, courtyard_depth)
    s_anchor = jnp.mean(scene_depth[: max(1, min(n_anchor, horizon))])

    if use_anchor_refresh:
        scale_ratio = jnp.clip(scene_depth / jnp.maximum(s_anchor, 0.5), 1.0, 2.0)
    else:
        scale_ratio = scene_depth / jnp.maximum(s_anchor, 1e-4)

    # Active Robotics Coupling: parallax baseline ratio b / Z
    step_baseline = jnp.linalg.norm(
        jnp.diff(pos_true, axis=0, prepend=pos_true[:1]),
        axis=-1,
    )
    if min_parallax_ctrl:
        step_baseline = jnp.maximum(step_baseline, 0.05)

    # Bug 3: Train-inference bidirectional window mismatch adds systematic streaming bias
    causal_mismatch_mult = 1.0 if causal_window_align else 2.2
    local_drift = 1.5e-4 * causal_mismatch_mult * scale_ratio / (step_baseline + 1e-3)

    # Bug 4: Temporal Video RoPE OOB extrapolation beyond T_train = 320 vs. Spatial-Grid RoPE
    if use_spatial_rope:
        # Spatial indexing anchors revisited cells regardless of |t2 - t1|, bounding drift
        drift_accumulation = _leaky_loop_drift(local_drift, retention=0.985)
    else:
        oob_factor = jnp.maximum(1.0, t / 320.0)
        drift_accumulation = jnp.cumsum(local_drift * jnp.log1p(oob_factor))

    ate = float(jnp.mean(drift_accumulation))
    max_drift = float(jnp.max(drift_accumulation))

    # Bug 1: Unbounded linear KV growth vs. bounded memory eviction/merging
    compact_tokens = k_win * c_compact if bounded_memory else c_compact * horizon
    max_kv_tokens = (n_anchor + k_win) * m_tokens + compact_tokens
    flops_proxy = float(horizon * max_kv_tokens) / 1e9

    passed = (ate < max_ate_meters) and (max_kv_tokens < max_kv_budget)
    score = (10.0 / (ate + 0.1)) if passed else 0.0

    return {
        "passed": passed,
        "score": round(score, 4),
        "ate_meters": round(ate, 4),
        "max_drift_meters": round(max_drift, 4),
        "max_kv_tokens": int(max_kv_tokens),
        "flops_giga": round(flops_proxy, 2),
    }


def run_adversarial_suite(config: dict[str, Any]) -> dict[str, Any]:
    """Run Red-Team boundary stress scenarios against a candidate configuration."""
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


def main() -> None:
    args = sys.argv[1:]
    adversarial = False
    if "--adversarial" in args:
        adversarial = True
        args = [a for a in args if a != "--adversarial"]

    cfg = json.loads(args[0]) if args else {}
    res = run_adversarial_suite(cfg) if adversarial else simulate_gca_trajectory(cfg)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
