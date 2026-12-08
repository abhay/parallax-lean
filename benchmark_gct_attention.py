"""Real JAX Q/K/V attention, RoPE, and gradient micro-benchmarks for the 4 GCT audit gaps.

Measures actual differentiable JAX tensor behavior corresponding to the four
formalized theorems in `Axioms/GCTAudit.lean`:
1. KV-cache scaling: linear O(T) KV bytes and per-frame attention latency vs.
   constant O(1) bounded ring-bank storage.
2. Anchor scale degeneracy: exact `jax.grad` translation loss gradient explosion
   as s -> 0 vs. bounded gradients under `s_eff = max(1, s)`.
3. Train-inference window mismatch: multi-head bidirectional vs. causal attention
   output L2 shift, KL divergence, and leaked future attention mass vs. zero shift
   under shared causal masking.
4. Temporal Video-RoPE OOB loop collapse: real rotary embedding dephasing and
   revisit softmax attention collapse at |t2 - t1| = 9,000 vs. time-invariant
   revisit attention under Spatial-Grid RoPE.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import jax
import jax.numpy as jnp


def _scaled_dot_product_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute multi-head attention output and weights for shapes (H, Q, D), (H, K, D)."""
    scale = jnp.sqrt(jnp.array(q.shape[-1], dtype=q.dtype))
    logits = jnp.einsum("hqd,hkd->hqk", q, k) / scale
    if mask is not None:
        logits = jnp.where(mask, logits, -1e9)
    weights = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("hqk,hkd->hqd", weights, v)
    return out, weights


def _apply_1d_rope(x: jax.Array, positions: jax.Array, base: float = 10000.0) -> jax.Array:
    """Apply standard rotary positional embeddings along the last dimension."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half, dtype=jnp.float32) * 2.0 / d))
    angles = positions[..., None] * inv_freq
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return jnp.stack([rot_even, rot_odd], axis=-1).reshape(x.shape)


def _apply_2d_spatial_rope(
    x: jax.Array,
    cell_xy: jax.Array,
    base: float = 10000.0,
) -> jax.Array:
    """Apply 2D Spatial-Grid RoPE splitting head dimensions across (cell_x, cell_y)."""
    d = x.shape[-1]
    half_d = d // 2
    x_part = _apply_1d_rope(x[..., :half_d], cell_xy[..., 0], base=base)
    y_part = _apply_1d_rope(x[..., half_d:], cell_xy[..., 1], base=base)
    return jnp.concatenate([x_part, y_part], axis=-1)


def benchmark_kv_scaling(
    horizons: tuple[int, ...] = (320, 1000, 3000, 10_000),
    *,
    n_anchor: int = 8,
    k_window: int = 32,
    m_tokens: int = 500,
    c_compact: int = 6,
    compact_bank_cap: int = 144,
    n_layers: int = 24,
    n_heads: int = 8,
    d_head: int = 64,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Measure KV-cache size, attention GFLOPs, and real JAX matmul latency across horizons."""
    key = jax.random.PRNGKey(seed)
    q_bench_tokens = 16
    q = jax.random.normal(key, (n_heads, q_bench_tokens, d_head), dtype=jnp.float32)

    @jax.jit
    def attn_step(q_arr: jax.Array, k_arr: jax.Array, v_arr: jax.Array) -> jax.Array:
        out, _ = _scaled_dot_product_attention(q_arr, k_arr, v_arr)
        return out

    # Bytes per KV token across all layers in FP16 (K + V, 2 bytes each)
    bytes_per_token = 2 * n_layers * n_heads * d_head * 2
    d_model = n_heads * d_head

    # Fixed capped bank benchmark (timed once for exact comparison)
    capped_kv_tokens = (n_anchor + k_window) * m_tokens + compact_bank_cap
    # Scale physical tensor length by 1/16 to keep CPU benchmark fast while preserving exact ratio
    bench_scale = 16
    capped_len = max(64, capped_kv_tokens // bench_scale)
    k_cap = jax.random.normal(
        jax.random.PRNGKey(seed + 1), (n_heads, capped_len, d_head), dtype=jnp.float32
    )
    v_cap = jax.random.normal(
        jax.random.PRNGKey(seed + 2), (n_heads, capped_len, d_head), dtype=jnp.float32
    )
    attn_step(q, k_cap, v_cap).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(5):
        attn_step(q, k_cap, v_cap).block_until_ready()
    capped_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        gca_kv_tokens = (n_anchor + k_window) * m_tokens + c_compact * horizon
        gca_len = max(64, gca_kv_tokens // bench_scale)
        k_gca = jax.random.normal(
            jax.random.PRNGKey(seed + 10 + horizon), (n_heads, gca_len, d_head), dtype=jnp.float32
        )
        v_gca = jax.random.normal(
            jax.random.PRNGKey(seed + 20 + horizon), (n_heads, gca_len, d_head), dtype=jnp.float32
        )
        attn_step(q, k_gca, v_gca).block_until_ready()
        t_start = time.perf_counter()
        for _ in range(5):
            attn_step(q, k_gca, v_gca).block_until_ready()
        gca_ms = (time.perf_counter() - t_start) * 1000.0 / 5.0

        # Per-frame attention FLOPs across all layers: 4 * L * M * N_kv * d_model
        gca_gflops = (4.0 * n_layers * m_tokens * gca_kv_tokens * d_model) / 1e9
        capped_gflops = (4.0 * n_layers * m_tokens * capped_kv_tokens * d_model) / 1e9

        rows.append(
            {
                "horizon_T": horizon,
                "gca_kv_tokens": gca_kv_tokens,
                "capped_kv_tokens": capped_kv_tokens,
                "gca_kv_mb_fp16": round((gca_kv_tokens * bytes_per_token) / (1024**2), 2),
                "capped_kv_mb_fp16": round((capped_kv_tokens * bytes_per_token) / (1024**2), 2),
                "gca_frame_gflops": round(gca_gflops, 2),
                "capped_frame_gflops": round(capped_gflops, 2),
                "gca_attn_ms": round(gca_ms, 3),
                "capped_attn_ms": round(capped_ms, 3),
                "kv_reduction_ratio": round(gca_kv_tokens / capped_kv_tokens, 2),
            }
        )
    return rows


def benchmark_anchor_scale_gradients(
    scales: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
    *,
    s_floor: float = 1.0,
) -> list[dict[str, Any]]:
    """Measure exact `jax.grad` norms of GCT relative translation loss vs. floored scale."""
    t_true = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    t_pred = jnp.array([0.4, -0.8, 0.0], dtype=jnp.float32)  # ||t_true - t_pred||_2 = 1.0

    def gct_l2_loss(pred: jax.Array, s: jax.Array) -> jax.Array:
        return jnp.linalg.norm((t_true - pred) / s)

    def gct_mse_loss(pred: jax.Array, s: jax.Array) -> jax.Array:
        diff = (t_true - pred) / s
        return 0.5 * jnp.sum(diff * diff)

    def floored_l2_loss(pred: jax.Array, s: jax.Array) -> jax.Array:
        s_eff = jnp.maximum(jnp.array(s_floor, dtype=jnp.float32), s)
        return jnp.linalg.norm((t_true - pred) / s_eff)

    def floored_mse_loss(pred: jax.Array, s: jax.Array) -> jax.Array:
        s_eff = jnp.maximum(jnp.array(s_floor, dtype=jnp.float32), s)
        diff = (t_true - pred) / s_eff
        return 0.5 * jnp.sum(diff * diff)

    grad_gct_l2 = jax.jit(jax.grad(gct_l2_loss))
    grad_gct_mse = jax.jit(jax.grad(gct_mse_loss))
    grad_floor_l2 = jax.jit(jax.grad(floored_l2_loss))
    grad_floor_mse = jax.jit(jax.grad(floored_mse_loss))

    rows: list[dict[str, Any]] = []
    for s_val in scales:
        s = jnp.array(s_val, dtype=jnp.float32)
        g_l2 = float(jnp.linalg.norm(grad_gct_l2(t_pred, s)))
        g_mse = float(jnp.linalg.norm(grad_gct_mse(t_pred, s)))
        f_l2 = float(jnp.linalg.norm(grad_floor_l2(t_pred, s)))
        f_mse = float(jnp.linalg.norm(grad_floor_mse(t_pred, s)))
        rows.append(
            {
                "anchor_scale_s": s_val,
                "gct_l2_grad_norm": round(g_l2, 4),
                "floored_l2_grad_norm": round(f_l2, 4),
                "gct_mse_grad_norm": round(g_mse, 4),
                "floored_mse_grad_norm": round(f_mse, 4),
                "mse_amplification_factor": round(g_mse / max(f_mse, 1e-8), 2),
            }
        )
    return rows


def benchmark_causal_window_shift(
    *,
    k_window: int = 32,
    n_heads: int = 8,
    d_head: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure train-inference distribution shift between bidirectional and causal windows."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    q = jax.random.normal(k1, (n_heads, k_window, d_head), dtype=jnp.float32)
    k = jax.random.normal(k2, (n_heads, k_window, d_head), dtype=jnp.float32)
    v = jax.random.normal(k3, (n_heads, k_window, d_head), dtype=jnp.float32)

    idx = jnp.arange(k_window)
    bidir_mask = jnp.ones((k_window, k_window), dtype=bool)
    causal_mask = idx[None, :] <= idx[:, None]
    future_mask = idx[None, :] > idx[:, None]

    out_bidir, w_bidir = _scaled_dot_product_attention(q, k, v, bidir_mask)
    out_causal, w_causal = _scaled_dot_product_attention(q, k, v, causal_mask)

    # Exclude final frame where causal and bidirectional masks coincide
    diff = out_bidir[:, :-1, :] - out_causal[:, :-1, :]
    rel_l2_shift = float(
        jnp.linalg.norm(diff) / jnp.maximum(jnp.linalg.norm(out_bidir[:, :-1, :]), 1e-8)
    )
    mean_l2_shift = float(jnp.mean(jnp.linalg.norm(diff, axis=-1)))
    leaked_future_mass = float(jnp.mean(jnp.sum(jnp.where(future_mask, w_bidir, 0.0), axis=-1)))

    # KL(w_causal || w_bidir) over non-final queries
    eps = 1e-9
    kl_causal_to_bidir = float(
        jnp.mean(
            jnp.sum(
                w_causal[:, :-1, :]
                * (jnp.log(w_causal[:, :-1, :] + eps) - jnp.log(w_bidir[:, :-1, :] + eps)),
                axis=-1,
            )
        )
    )

    # Under our causal-aligned fix, training and streaming inference share `causal_mask`
    out_aligned_train, w_aligned_train = _scaled_dot_product_attention(q, k, v, causal_mask)
    aligned_rel_shift = float(jnp.linalg.norm(out_aligned_train - out_causal))
    aligned_future_mass = float(
        jnp.mean(jnp.sum(jnp.where(future_mask, w_aligned_train, 0.0), axis=-1))
    )

    return {
        "k_window": k_window,
        "gct_bidir_vs_causal_rel_l2_shift": round(rel_l2_shift, 4),
        "gct_bidir_vs_causal_mean_l2_shift": round(mean_l2_shift, 4),
        "gct_kl_divergence_nats": round(kl_causal_to_bidir, 4),
        "gct_leaked_future_attention_mass": round(leaked_future_mass, 4),
        "aligned_causal_rel_l2_shift": round(aligned_rel_shift, 6),
        "aligned_leaked_future_attention_mass": round(aligned_future_mass, 6),
    }


def benchmark_video_rope_loop_revisit(
    gaps: tuple[int, ...] = (0, 50, 320, 1000, 3000, 9000),
    *,
    d_head: int = 64,
    n_distractors: int = 63,
    t_start: int = 50,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Measure real RoPE revisit cosine similarity and softmax weight across loop gaps."""
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    # Unit-norm landmark feature revisited with mild viewpoint noise
    base_feat = jax.random.normal(k1, (d_head,), dtype=jnp.float32)
    base_feat = base_feat / jnp.linalg.norm(base_feat)
    noise = jax.random.normal(k2, (d_head,), dtype=jnp.float32)
    noise = 0.15 * (noise / jnp.linalg.norm(noise))
    q_raw = base_feat + noise
    q_raw = q_raw / jnp.linalg.norm(q_raw) * jnp.sqrt(jnp.array(d_head, dtype=jnp.float32))
    k_match_raw = base_feat * jnp.sqrt(jnp.array(d_head, dtype=jnp.float32))

    # Distractor keys at distinct historical times and spatial cells
    distractors = jax.random.normal(k3, (n_distractors, d_head), dtype=jnp.float32)
    distractors = (
        distractors
        / jnp.linalg.norm(distractors, axis=-1, keepdims=True)
        * jnp.sqrt(jnp.array(d_head, dtype=jnp.float32))
    )
    distractor_cells = jax.random.randint(
        k4, (n_distractors, 2), minval=2, maxval=40, dtype=jnp.int32
    ).astype(jnp.float32)
    revisit_cell = jnp.array([0.0, 0.0], dtype=jnp.float32)

    scale = jnp.sqrt(jnp.array(d_head, dtype=jnp.float32))
    all_keys_raw = jnp.concatenate([k_match_raw[None, :], distractors], axis=0)
    all_cells = jnp.concatenate([revisit_cell[None, :], distractor_cells], axis=0)

    # Spatial-Grid RoPE depends only on cell coordinate (cx, cy), invariant to |t2 - t1|
    q_spatial = _apply_2d_spatial_rope(q_raw, revisit_cell)
    k_spatial = _apply_2d_spatial_rope(all_keys_raw, all_cells)
    spatial_cos = float(
        jnp.dot(q_spatial, k_spatial[0])
        / (jnp.linalg.norm(q_spatial) * jnp.linalg.norm(k_spatial[0]))
    )
    spatial_logits = jnp.einsum("d,kd->k", q_spatial, k_spatial) / scale
    spatial_weight = float(jax.nn.softmax(spatial_logits)[0])

    rows: list[dict[str, Any]] = []
    for gap in gaps:
        t_revisit = t_start + gap
        # Distractors placed near recent frames (within active context)
        distractor_times = jnp.maximum(
            0.0, jnp.array(t_revisit, dtype=jnp.float32) - jnp.arange(1, n_distractors + 1)
        )
        key_times = jnp.concatenate(
            [jnp.array([float(t_start)], dtype=jnp.float32), distractor_times]
        )

        q_temp = _apply_1d_rope(q_raw, jnp.array(float(t_revisit), dtype=jnp.float32))
        k_temp = _apply_1d_rope(all_keys_raw, key_times)

        temp_cos = float(
            jnp.dot(q_temp, k_temp[0]) / (jnp.linalg.norm(q_temp) * jnp.linalg.norm(k_temp[0]))
        )
        temp_logits = jnp.einsum("d,kd->k", q_temp, k_temp) / scale
        temp_weight = float(jax.nn.softmax(temp_logits)[0])

        rows.append(
            {
                "temporal_gap": gap,
                "temporal_rope_cosine": round(temp_cos, 4),
                "spatial_rope_cosine": round(spatial_cos, 4),
                "temporal_rope_revisit_attn": round(temp_weight, 4),
                "spatial_rope_revisit_attn": round(spatial_weight, 4),
            }
        )
    return rows


def run_all_benchmarks() -> dict[str, Any]:
    """Execute all four real JAX tensor micro-benchmarks and return structured metrics."""
    return {
        "bug1_kv_scaling": benchmark_kv_scaling(),
        "bug2_anchor_scale_gradients": benchmark_anchor_scale_gradients(),
        "bug3_causal_window_shift": benchmark_causal_window_shift(),
        "bug4_video_rope_loop_revisit": benchmark_video_rope_loop_revisit(),
    }


def format_benchmarks_markdown(results: dict[str, Any]) -> str:
    """Format all four micro-benchmarks as publication-ready Markdown tables."""
    lines: list[str] = [
        "### Bug 1: KV-Cache Scaling & Real JAX Attention Latency",
        "",
        (
            "| Horizon $T$ | GCA KV Tokens | Capped KV Tokens | GCA KV (MB, FP16) "
            "| Capped KV (MB) | GCA Frame GFLOPs | Capped Frame GFLOPs | KV Reduction |"
        ),
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results["bug1_kv_scaling"]:
        lines.append(
            f"| {row['horizon_T']:,} | {row['gca_kv_tokens']:,} | {row['capped_kv_tokens']:,} "
            f"| {row['gca_kv_mb_fp16']:.2f} | {row['capped_kv_mb_fp16']:.2f} "
            f"| {row['gca_frame_gflops']:.2f} | {row['capped_frame_gflops']:.2f} "
            f"| {row['kv_reduction_ratio']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "### Bug 2: Exact `jax.grad` Anchor-Scale Translation Gradient Explosion",
            "",
            (
                "| Anchor Scale $s$ | GCT L2 Grad Norm | Floored L2 Grad Norm "
                "| GCT MSE Grad Norm | Floored MSE Grad Norm | MSE Amplification |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results["bug2_anchor_scale_gradients"]:
        lines.append(
            f"| {row['anchor_scale_s']:.2f} | {row['gct_l2_grad_norm']:.4f} "
            f"| {row['floored_l2_grad_norm']:.4f} | {row['gct_mse_grad_norm']:.4f} "
            f"| {row['floored_mse_grad_norm']:.4f} | {row['mse_amplification_factor']:.2f}x |"
        )

    b3 = results["bug3_causal_window_shift"]
    lines.extend(
        [
            "",
            f"### Bug 3: Train-Inference Bidirectional vs. Causal Shift ($k={b3['k_window']}$)",
            "",
            "| Mask Regime | Relative Output L2 Shift | Mean KL (nats) | Leaked Future Mass |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| GCT Bidirectional Train vs. Causal Infer | "
                f"{b3['gct_bidir_vs_causal_rel_l2_shift']:.4f} | "
                f"{b3['gct_kl_divergence_nats']:.4f} | "
                f"{b3['gct_leaked_future_attention_mass']:.4f} |"
            ),
            (
                f"| Shared Causal Mask (Fix) | "
                f"{b3['aligned_causal_rel_l2_shift']:.6f} | 0.0000 | "
                f"{b3['aligned_leaked_future_attention_mass']:.6f} |"
            ),
            "",
            "### Bug 4: Real Rotary Positional Embedding Revisit Collapse on Loops",
            "",
            (
                "| Temporal Gap $|t_2 - t_1|$ | Temporal RoPE Cosine | Spatial-Grid RoPE Cosine "
                "| Temporal RoPE Softmax Weight | Spatial-Grid Softmax Weight |"
            ),
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results["bug4_video_rope_loop_revisit"]:
        lines.append(
            f"| {row['temporal_gap']:,} | {row['temporal_rope_cosine']:.4f} "
            f"| {row['spatial_rope_cosine']:.4f} | {row['temporal_rope_revisit_attn']:.4f} "
            f"| {row['spatial_rope_revisit_attn']:.4f} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Real JAX Q/K/V RoPE & gradient micro-benchmarks")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    args = parser.parse_args(argv)

    results = run_all_benchmarks()
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_benchmarks_markdown(results), end="")


if __name__ == "__main__":
    main()
