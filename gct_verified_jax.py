"""Full differentiable Verified-GCT vs. Baseline GCT streaming transformer in JAX.

Implements a multi-layer Geometric Context Transformer supporting both baseline
GCA behavior (growing O(t) KV cache, unfloored 1/s translation normalization,
bidirectional training window, monotonic temporal RoPE) and the four machine-
checked fixes proved in `Axioms/GCTAudit.lean`:
  1. Static-shape O(1) spatially deduplicated ring-bank KV cache (`jax.jit`
     compiled once with zero shape recompilations across arbitrary horizons).
  2. Floored anchor scale normalization `s_eff = max(s_floor, s)`.
  3. Shared causal local-window masking across training and streaming inference.
  4. Time-invariant 2D Spatial-Grid RoPE keyed on quantized spatial cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from benchmark_gct_attention import _apply_1d_rope, _apply_2d_spatial_rope


@dataclass(frozen=True)
class GCTModelConfig:
    """Configuration for a differentiable streaming GCT model."""

    n_layers: int = 4
    n_heads: int = 4
    d_head: int = 32
    m_tokens: int = 16
    c_compact: int = 6
    n_anchor: int = 4
    k_window: int = 8
    compact_bank_cap: int = 48
    s_floor: float = 1.0
    spatial_grid_cell_m: float = 0.5
    rope_base: float = 10000.0
    # Architectural verification toggles
    bounded_ring_bank: bool = True
    floored_scale_norm: bool = True
    causal_window_mask: bool = True
    spatial_grid_rope: bool = True

    @property
    def d_model(self) -> int:
        return self.n_heads * self.d_head

    @property
    def static_kv_len(self) -> int:
        return (self.n_anchor + self.k_window) * self.m_tokens + self.compact_bank_cap


class LayerParams(NamedTuple):
    ln1_scale: jax.Array
    w_q: jax.Array
    w_k: jax.Array
    w_v: jax.Array
    w_o: jax.Array
    ln2_scale: jax.Array
    w_ff1: jax.Array
    w_ff2: jax.Array


class GCTParams(NamedTuple):
    layers: tuple[LayerParams, ...]
    final_ln_scale: jax.Array
    w_pose: jax.Array
    w_compact: jax.Array


class VerifiedKVState(NamedTuple):
    """Fixed-shape O(1) KV cache for zero-recompile `jax.jit` streaming."""

    anchor_k: jax.Array  # (L, H, n_anchor * m_tokens, d_head)
    anchor_v: jax.Array  # (L, H, n_anchor * m_tokens, d_head)
    anchor_valid: jax.Array  # (n_anchor * m_tokens,) bool
    window_k: jax.Array  # (L, H, k_window * m_tokens, d_head)
    window_v: jax.Array  # (L, H, k_window * m_tokens, d_head)
    window_valid: jax.Array  # (k_window * m_tokens,) bool
    compact_k: jax.Array  # (L, H, compact_bank_cap, d_head)
    compact_v: jax.Array  # (L, H, compact_bank_cap, d_head)
    compact_valid: jax.Array  # (compact_bank_cap,) bool
    compact_cells: jax.Array  # (compact_bank_cap, 2) int32
    frame_idx: jax.Array  # scalar int32
    win_ptr: jax.Array  # scalar int32 in [0, k_window)
    compact_ptr: jax.Array  # scalar int32 in [0, compact_bank_cap // c_compact)


class BaselineKVState(NamedTuple):
    """Dynamically growing O(t) KV cache matching baseline GCA special-token append."""

    anchor_k: jax.Array
    anchor_v: jax.Array
    anchor_valid: jax.Array
    window_k: jax.Array
    window_v: jax.Array
    window_valid: jax.Array
    compact_k: jax.Array  # (L, H, T_evicted * c_compact, d_head) -- grows linearly in t!
    compact_v: jax.Array
    frame_idx: int
    win_ptr: int


def init_gct_params(cfg: GCTModelConfig, seed: int = 0) -> GCTParams:
    """Initialize a multi-layer streaming GCT parameter tree."""
    key = jax.random.PRNGKey(seed)
    d = cfg.d_model
    ff_dim = 2 * d
    scale = 1.0 / jnp.sqrt(float(d))
    ff_scale = 1.0 / jnp.sqrt(float(ff_dim))

    layers: list[LayerParams] = []
    for _ in range(cfg.n_layers):
        key, kq, kk, kv, ko, kf1, kf2 = jax.random.split(key, 7)
        layers.append(
            LayerParams(
                ln1_scale=jnp.ones((d,), dtype=jnp.float32),
                w_q=jax.random.normal(kq, (d, d), dtype=jnp.float32) * scale,
                w_k=jax.random.normal(kk, (d, d), dtype=jnp.float32) * scale,
                w_v=jax.random.normal(kv, (d, d), dtype=jnp.float32) * scale,
                w_o=jax.random.normal(ko, (d, d), dtype=jnp.float32) * scale,
                ln2_scale=jnp.ones((d,), dtype=jnp.float32),
                w_ff1=jax.random.normal(kf1, (d, ff_dim), dtype=jnp.float32) * scale,
                w_ff2=jax.random.normal(kf2, (ff_dim, d), dtype=jnp.float32) * ff_scale,
            )
        )

    key, kp, kc = jax.random.split(key, 3)
    return GCTParams(
        layers=tuple(layers),
        final_ln_scale=jnp.ones((d,), dtype=jnp.float32),
        w_pose=jax.random.normal(kp, (d, 3), dtype=jnp.float32) * scale,
        w_compact=jax.random.normal(kc, (cfg.c_compact, cfg.m_tokens), dtype=jnp.float32)
        / jnp.sqrt(float(cfg.m_tokens)),
    )


def init_verified_kv_state(cfg: GCTModelConfig) -> VerifiedKVState:
    """Allocate a zero-initialized static-shape O(1) KV cache."""
    anchor_len = cfg.n_anchor * cfg.m_tokens
    win_len = cfg.k_window * cfg.m_tokens
    cap = cfg.compact_bank_cap
    return VerifiedKVState(
        anchor_k=jnp.zeros((cfg.n_layers, cfg.n_heads, anchor_len, cfg.d_head), dtype=jnp.float32),
        anchor_v=jnp.zeros((cfg.n_layers, cfg.n_heads, anchor_len, cfg.d_head), dtype=jnp.float32),
        anchor_valid=jnp.zeros((anchor_len,), dtype=bool),
        window_k=jnp.zeros((cfg.n_layers, cfg.n_heads, win_len, cfg.d_head), dtype=jnp.float32),
        window_v=jnp.zeros((cfg.n_layers, cfg.n_heads, win_len, cfg.d_head), dtype=jnp.float32),
        window_valid=jnp.zeros((win_len,), dtype=bool),
        compact_k=jnp.zeros((cfg.n_layers, cfg.n_heads, cap, cfg.d_head), dtype=jnp.float32),
        compact_v=jnp.zeros((cfg.n_layers, cfg.n_heads, cap, cfg.d_head), dtype=jnp.float32),
        compact_valid=jnp.zeros((cap,), dtype=bool),
        compact_cells=jnp.full((cap, 2), -999999, dtype=jnp.int32),
        frame_idx=jnp.array(0, dtype=jnp.int32),
        win_ptr=jnp.array(0, dtype=jnp.int32),
        compact_ptr=jnp.array(0, dtype=jnp.int32),
    )


def init_baseline_kv_state(cfg: GCTModelConfig) -> BaselineKVState:
    """Allocate a baseline dynamically-growing KV cache."""
    anchor_len = cfg.n_anchor * cfg.m_tokens
    win_len = cfg.k_window * cfg.m_tokens
    return BaselineKVState(
        anchor_k=jnp.zeros((cfg.n_layers, cfg.n_heads, anchor_len, cfg.d_head), dtype=jnp.float32),
        anchor_v=jnp.zeros((cfg.n_layers, cfg.n_heads, anchor_len, cfg.d_head), dtype=jnp.float32),
        anchor_valid=jnp.zeros((anchor_len,), dtype=bool),
        window_k=jnp.zeros((cfg.n_layers, cfg.n_heads, win_len, cfg.d_head), dtype=jnp.float32),
        window_v=jnp.zeros((cfg.n_layers, cfg.n_heads, win_len, cfg.d_head), dtype=jnp.float32),
        window_valid=jnp.zeros((win_len,), dtype=bool),
        compact_k=jnp.zeros((cfg.n_layers, cfg.n_heads, 0, cfg.d_head), dtype=jnp.float32),
        compact_v=jnp.zeros((cfg.n_layers, cfg.n_heads, 0, cfg.d_head), dtype=jnp.float32),
        frame_idx=0,
        win_ptr=0,
    )


def _rms_norm(x: jax.Array, scale: jax.Array, eps: float = 1e-6) -> jax.Array:
    rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * scale


def _project_qkv(
    h: jax.Array,
    layer: LayerParams,
    n_heads: int,
    d_head: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project hidden states (S, D) -> Q, K, V each of shape (H, S, d_head)."""
    seq_len = h.shape[0]
    q = (h @ layer.w_q).reshape(seq_len, n_heads, d_head).transpose(1, 0, 2)
    k = (h @ layer.w_k).reshape(seq_len, n_heads, d_head).transpose(1, 0, 2)
    v = (h @ layer.w_v).reshape(seq_len, n_heads, d_head).transpose(1, 0, 2)
    return q, k, v


def _apply_rope_tokens(
    x: jax.Array,
    *,
    frame_pos: jax.Array,
    cell_xy: jax.Array,
    use_spatial_rope: bool,
    base: float,
) -> jax.Array:
    """Apply either Spatial-Grid 2D RoPE or monotonic 1D temporal RoPE to (H, S, d_head)."""
    if use_spatial_rope:
        return _apply_2d_spatial_rope(x, cell_xy.astype(jnp.float32), base=base)
    return _apply_1d_rope(x, frame_pos.astype(jnp.float32), base=base)


def _multihead_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Scaled dot-product attention for (H, Q, d_head) and (H, K, d_head)."""
    scale = jnp.sqrt(jnp.array(q.shape[-1], dtype=jnp.float32))
    logits = jnp.einsum("hqd,hkd->hqk", q, k) / scale
    if mask is not None:
        logits = jnp.where(mask, logits, -1e9)
    weights = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("hqk,hkd->hqd", weights, v)
    return out, weights


def _merge_heads_and_ffn(
    h: jax.Array,
    attn_out: jax.Array,
    layer: LayerParams,
) -> jax.Array:
    seq_len = h.shape[0]
    d_model = h.shape[1]
    merged = attn_out.transpose(1, 0, 2).reshape(seq_len, d_model)
    h = h + merged @ layer.w_o
    h_norm2 = _rms_norm(h, layer.ln2_scale)
    h = h + jax.nn.silu(h_norm2 @ layer.w_ff1) @ layer.w_ff2
    return h


def quantize_spatial_cell(pos_xy: jax.Array, cell_m: float) -> jax.Array:
    """Quantize continuous (x, y) coordinates into integer spatial grid cells."""
    return jnp.floor(pos_xy / cell_m).astype(jnp.int32)


def forward_window_train(
    params: GCTParams,
    frame_tokens: jax.Array,
    frame_indices: jax.Array,
    frame_pos_xy: jax.Array,
    cfg: GCTModelConfig,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable multi-layer training forward pass over a window of K frames.

    Args:
        frame_tokens: (K, M, D) input patch embeddings.
        frame_indices: (K,) integer frame timestamps.
        frame_pos_xy: (K, 2) world-frame camera (x, y) coordinates.

    Returns:
        hidden: (K, M, D) final layer hidden states.
        pred_trans: (K, 3) predicted relative translations per frame.
    """
    k_frames, m_tokens, d_model = frame_tokens.shape
    seq_len = k_frames * m_tokens
    h = frame_tokens.reshape(seq_len, d_model)

    token_frame_idx = jnp.repeat(frame_indices, m_tokens)
    cells = quantize_spatial_cell(frame_pos_xy, cfg.spatial_grid_cell_m)
    token_cells = jnp.repeat(cells, m_tokens, axis=0)

    if cfg.causal_window_mask:
        mask = token_frame_idx[None, :] <= token_frame_idx[:, None]
    else:
        mask = jnp.ones((seq_len, seq_len), dtype=bool)
    mask = mask[None, :, :]  # broadcast over heads

    for layer in params.layers:
        h_norm = _rms_norm(h, layer.ln1_scale)
        q, k, v = _project_qkv(h_norm, layer, cfg.n_heads, cfg.d_head)
        q = _apply_rope_tokens(
            q,
            frame_pos=token_frame_idx[None, :],
            cell_xy=token_cells[None, :, :],
            use_spatial_rope=cfg.spatial_grid_rope,
            base=cfg.rope_base,
        )
        k = _apply_rope_tokens(
            k,
            frame_pos=token_frame_idx[None, :],
            cell_xy=token_cells[None, :, :],
            use_spatial_rope=cfg.spatial_grid_rope,
            base=cfg.rope_base,
        )
        attn_out, _ = _multihead_attention(q, k, v, mask=mask)
        h = _merge_heads_and_ffn(h, attn_out, layer)

    h_final = _rms_norm(h, params.final_ln_scale).reshape(k_frames, m_tokens, d_model)
    pooled = jnp.mean(h_final, axis=1)
    pred_trans = pooled @ params.w_pose
    return h_final, pred_trans


def translation_loss(
    pred_trans: jax.Array,
    target_trans: jax.Array,
    anchor_scale: jax.Array,
    cfg: GCTModelConfig,
) -> jax.Array:
    """Compute GCT relative translation MSE loss with optional scale floor (Fix 2)."""
    if cfg.floored_scale_norm:
        s_eff = jnp.maximum(jnp.array(cfg.s_floor, dtype=jnp.float32), anchor_scale)
    else:
        s_eff = anchor_scale
    diff = (target_trans - pred_trans) / s_eff
    return 0.5 * jnp.mean(jnp.sum(diff * diff, axis=-1))


def verified_stream_step(
    params: GCTParams,
    kv_state: VerifiedKVState,
    frame_tokens: jax.Array,
    pos_xy: jax.Array,
    cfg: GCTModelConfig,
) -> tuple[jax.Array, jax.Array, VerifiedKVState, jax.Array]:
    """Execute one static-shape O(1) streaming frame step in `VerifiedGCT`.

    Every tensor in `VerifiedKVState` has constant shape independent of
    `frame_idx`, allowing `jax.jit` to compile once and run at O(1) per-frame
    cost indefinitely.

    Returns:
        hidden: (M, D) final frame representation.
        pred_trans: (3,) predicted translation.
        next_state: updated static-shape `VerifiedKVState`.
        compact_attn_weights: (H, M, compact_bank_cap) attention weights over the
            ring-bank compact slots from the final transformer layer.
    """
    m_tokens = cfg.m_tokens
    t_idx = kv_state.frame_idx
    cell_xy = quantize_spatial_cell(pos_xy, cfg.spatial_grid_cell_m)
    token_frame_idx = jnp.full((1, m_tokens), t_idx, dtype=jnp.int32)
    token_cells = jnp.broadcast_to(cell_xy[None, None, :], (1, m_tokens, 2))

    # Build static masks for anchor, window, compact bank, plus self-frame tokens
    self_valid = jnp.ones((m_tokens,), dtype=bool)
    full_valid = jnp.concatenate(
        [kv_state.anchor_valid, kv_state.window_valid, kv_state.compact_valid, self_valid],
        axis=0,
    )
    attn_mask = full_valid[None, None, :]  # (1, 1, static_kv_len + M)

    h = frame_tokens
    new_k_layers: list[jax.Array] = []
    new_v_layers: list[jax.Array] = []
    new_ck_layers: list[jax.Array] = []
    new_cv_layers: list[jax.Array] = []
    last_compact_weights = jnp.zeros(
        (cfg.n_heads, m_tokens, cfg.compact_bank_cap), dtype=jnp.float32
    )

    anchor_len = cfg.n_anchor * m_tokens
    win_len = cfg.k_window * m_tokens
    compact_start = anchor_len + win_len
    compact_end = compact_start + cfg.compact_bank_cap

    for layer_idx, layer in enumerate(params.layers):
        h_norm = _rms_norm(h, layer.ln1_scale)
        q, k_cur, v_cur = _project_qkv(h_norm, layer, cfg.n_heads, cfg.d_head)
        q_rot = _apply_rope_tokens(
            q,
            frame_pos=token_frame_idx,
            cell_xy=token_cells,
            use_spatial_rope=cfg.spatial_grid_rope,
            base=cfg.rope_base,
        )
        k_rot = _apply_rope_tokens(
            k_cur,
            frame_pos=token_frame_idx,
            cell_xy=token_cells,
            use_spatial_rope=cfg.spatial_grid_rope,
            base=cfg.rope_base,
        )

        # Compact trajectory tokens extracted via learned linear bottleneck
        ck_cur = jnp.einsum("cm,hmd->hcd", params.w_compact, k_rot)
        cv_cur = jnp.einsum("cm,hmd->hcd", params.w_compact, v_cur)

        k_all = jnp.concatenate(
            [
                kv_state.anchor_k[layer_idx],
                kv_state.window_k[layer_idx],
                kv_state.compact_k[layer_idx],
                k_rot,
            ],
            axis=1,
        )
        v_all = jnp.concatenate(
            [
                kv_state.anchor_v[layer_idx],
                kv_state.window_v[layer_idx],
                kv_state.compact_v[layer_idx],
                v_cur,
            ],
            axis=1,
        )

        attn_out, weights = _multihead_attention(q_rot, k_all, v_all, mask=attn_mask)
        if layer_idx == cfg.n_layers - 1:
            last_compact_weights = weights[:, :, compact_start:compact_end]

        h = _merge_heads_and_ffn(h, attn_out, layer)
        new_k_layers.append(k_rot)
        new_v_layers.append(v_cur)
        new_ck_layers.append(ck_cur)
        new_cv_layers.append(cv_cur)

    h_final = _rms_norm(h, params.final_ln_scale)
    pred_trans = jnp.mean(h_final, axis=0) @ params.w_pose

    k_stack = jnp.stack(new_k_layers, axis=0)  # (L, H, M, d_head)
    v_stack = jnp.stack(new_v_layers, axis=0)
    ck_stack = jnp.stack(new_ck_layers, axis=0)  # (L, H, C, d_head)
    cv_stack = jnp.stack(new_cv_layers, axis=0)

    # 1. Populate anchor slots for the first n_anchor frames
    is_anchor = t_idx < cfg.n_anchor
    anchor_slot = jnp.minimum(t_idx, cfg.n_anchor - 1) * m_tokens
    updated_anchor_k = jax.lax.dynamic_update_slice(
        kv_state.anchor_k, k_stack, (0, 0, anchor_slot, 0)
    )
    updated_anchor_v = jax.lax.dynamic_update_slice(
        kv_state.anchor_v, v_stack, (0, 0, anchor_slot, 0)
    )
    updated_anchor_valid = jax.lax.dynamic_update_slice(
        kv_state.anchor_valid, jnp.ones((m_tokens,), dtype=bool), (anchor_slot,)
    )
    anchor_k = jnp.where(is_anchor, updated_anchor_k, kv_state.anchor_k)
    anchor_v = jnp.where(is_anchor, updated_anchor_v, kv_state.anchor_v)
    anchor_valid = jnp.where(is_anchor, updated_anchor_valid, kv_state.anchor_valid)

    # 2. Update circular sliding dense window (for t >= n_anchor)
    win_slot = kv_state.win_ptr * m_tokens
    updated_win_k = jax.lax.dynamic_update_slice(kv_state.window_k, k_stack, (0, 0, win_slot, 0))
    updated_win_v = jax.lax.dynamic_update_slice(kv_state.window_v, v_stack, (0, 0, win_slot, 0))
    updated_win_valid = jax.lax.dynamic_update_slice(
        kv_state.window_valid, jnp.ones((m_tokens,), dtype=bool), (win_slot,)
    )
    window_k = jnp.where(is_anchor, kv_state.window_k, updated_win_k)
    window_v = jnp.where(is_anchor, kv_state.window_v, updated_win_v)
    window_valid = jnp.where(is_anchor, kv_state.window_valid, updated_win_valid)
    next_win_ptr = jnp.where(is_anchor, kv_state.win_ptr, (kv_state.win_ptr + 1) % cfg.k_window)

    # 3. Spatially deduplicated O(1) compact ring bank update
    n_blocks = max(1, cfg.compact_bank_cap // cfg.c_compact)
    block_cells = kv_state.compact_cells[:: cfg.c_compact]  # (n_blocks, 2)
    block_valid = kv_state.compact_valid[:: cfg.c_compact]  # (n_blocks,)
    same_cell = block_valid & jnp.all(block_cells == cell_xy[None, :], axis=-1)
    has_match = jnp.any(same_cell)
    match_block = jnp.argmax(same_cell).astype(jnp.int32)
    target_block = jnp.where(has_match, match_block, kv_state.compact_ptr)
    compact_slot = target_block * cfg.c_compact

    compact_k = jax.lax.dynamic_update_slice(kv_state.compact_k, ck_stack, (0, 0, compact_slot, 0))
    compact_v = jax.lax.dynamic_update_slice(kv_state.compact_v, cv_stack, (0, 0, compact_slot, 0))
    compact_valid = jax.lax.dynamic_update_slice(
        kv_state.compact_valid, jnp.ones((cfg.c_compact,), dtype=bool), (compact_slot,)
    )
    cell_block = jnp.broadcast_to(cell_xy[None, :], (cfg.c_compact, 2))
    compact_cells = jax.lax.dynamic_update_slice(
        kv_state.compact_cells, cell_block, (compact_slot, 0)
    )
    next_compact_ptr = jnp.where(
        has_match, kv_state.compact_ptr, (kv_state.compact_ptr + 1) % n_blocks
    )

    next_state = VerifiedKVState(
        anchor_k=anchor_k,
        anchor_v=anchor_v,
        anchor_valid=anchor_valid,
        window_k=window_k,
        window_v=window_v,
        window_valid=window_valid,
        compact_k=compact_k,
        compact_v=compact_v,
        compact_valid=compact_valid,
        compact_cells=compact_cells,
        frame_idx=t_idx + 1,
        win_ptr=next_win_ptr,
        compact_ptr=next_compact_ptr,
    )
    return h_final, pred_trans, next_state, last_compact_weights


def baseline_stream_step(
    params: GCTParams,
    kv_state: BaselineKVState,
    frame_tokens: jax.Array,
    pos_xy: jax.Array,
    cfg: GCTModelConfig,
) -> tuple[jax.Array, jax.Array, BaselineKVState, jax.Array]:
    """Execute one baseline GCT streaming step with unbounded O(t) compact-token append."""
    m_tokens = cfg.m_tokens
    t_idx = kv_state.frame_idx
    cell_xy = quantize_spatial_cell(pos_xy, cfg.spatial_grid_cell_m)
    token_frame_idx = jnp.full((1, m_tokens), t_idx, dtype=jnp.int32)
    token_cells = jnp.broadcast_to(cell_xy[None, None, :], (1, m_tokens, 2))

    compact_len = kv_state.compact_k.shape[2]
    compact_valid = jnp.ones((compact_len,), dtype=bool)
    self_valid = jnp.ones((m_tokens,), dtype=bool)
    full_valid = jnp.concatenate(
        [kv_state.anchor_valid, kv_state.window_valid, compact_valid, self_valid],
        axis=0,
    )
    attn_mask = full_valid[None, None, :]

    h = frame_tokens
    new_k_layers: list[jax.Array] = []
    new_v_layers: list[jax.Array] = []
    new_ck_layers: list[jax.Array] = []
    new_cv_layers: list[jax.Array] = []
    compact_start = cfg.n_anchor * m_tokens + cfg.k_window * m_tokens
    compact_end = compact_start + compact_len
    last_compact_weights = jnp.zeros((cfg.n_heads, m_tokens, compact_len), dtype=jnp.float32)

    for layer_idx, layer in enumerate(params.layers):
        h_norm = _rms_norm(h, layer.ln1_scale)
        q, k_cur, v_cur = _project_qkv(h_norm, layer, cfg.n_heads, cfg.d_head)
        q_rot = _apply_rope_tokens(
            q,
            frame_pos=token_frame_idx,
            cell_xy=token_cells,
            use_spatial_rope=cfg.spatial_grid_rope,
            base=cfg.rope_base,
        )
        k_rot = _apply_rope_tokens(
            k_cur,
            frame_pos=token_frame_idx,
            cell_xy=token_cells,
            use_spatial_rope=cfg.spatial_grid_rope,
            base=cfg.rope_base,
        )
        ck_cur = jnp.einsum("cm,hmd->hcd", params.w_compact, k_rot)
        cv_cur = jnp.einsum("cm,hmd->hcd", params.w_compact, v_cur)

        k_all = jnp.concatenate(
            [
                kv_state.anchor_k[layer_idx],
                kv_state.window_k[layer_idx],
                kv_state.compact_k[layer_idx],
                k_rot,
            ],
            axis=1,
        )
        v_all = jnp.concatenate(
            [
                kv_state.anchor_v[layer_idx],
                kv_state.window_v[layer_idx],
                kv_state.compact_v[layer_idx],
                v_cur,
            ],
            axis=1,
        )
        attn_out, weights = _multihead_attention(q_rot, k_all, v_all, mask=attn_mask)
        if layer_idx == cfg.n_layers - 1:
            last_compact_weights = weights[:, :, compact_start:compact_end]
        h = _merge_heads_and_ffn(h, attn_out, layer)
        new_k_layers.append(k_rot)
        new_v_layers.append(v_cur)
        new_ck_layers.append(ck_cur)
        new_cv_layers.append(cv_cur)

    h_final = _rms_norm(h, params.final_ln_scale)
    pred_trans = jnp.mean(h_final, axis=0) @ params.w_pose

    k_stack = jnp.stack(new_k_layers, axis=0)
    v_stack = jnp.stack(new_v_layers, axis=0)
    ck_stack = jnp.stack(new_ck_layers, axis=0)
    cv_stack = jnp.stack(new_cv_layers, axis=0)

    if t_idx < cfg.n_anchor:
        slot = t_idx * m_tokens
        anchor_k = kv_state.anchor_k.at[:, :, slot : slot + m_tokens, :].set(k_stack)
        anchor_v = kv_state.anchor_v.at[:, :, slot : slot + m_tokens, :].set(v_stack)
        anchor_valid = kv_state.anchor_valid.at[slot : slot + m_tokens].set(True)
        window_k, window_v, window_valid = (
            kv_state.window_k,
            kv_state.window_v,
            kv_state.window_valid,
        )
        next_win_ptr = kv_state.win_ptr
    else:
        slot = kv_state.win_ptr * m_tokens
        anchor_k, anchor_v, anchor_valid = (
            kv_state.anchor_k,
            kv_state.anchor_v,
            kv_state.anchor_valid,
        )
        window_k = kv_state.window_k.at[:, :, slot : slot + m_tokens, :].set(k_stack)
        window_v = kv_state.window_v.at[:, :, slot : slot + m_tokens, :].set(v_stack)
        window_valid = kv_state.window_valid.at[slot : slot + m_tokens].set(True)
        next_win_ptr = (kv_state.win_ptr + 1) % cfg.k_window

    # Baseline appends c_compact tokens every frame without eviction -> O(t) growth
    compact_k = jnp.concatenate([kv_state.compact_k, ck_stack], axis=2)
    compact_v = jnp.concatenate([kv_state.compact_v, cv_stack], axis=2)

    next_state = BaselineKVState(
        anchor_k=anchor_k,
        anchor_v=anchor_v,
        anchor_valid=anchor_valid,
        window_k=window_k,
        window_v=window_v,
        window_valid=window_valid,
        compact_k=compact_k,
        compact_v=compact_v,
        frame_idx=t_idx + 1,
        win_ptr=next_win_ptr,
    )
    return h_final, pred_trans, next_state, last_compact_weights


def make_jit_verified_step(cfg: GCTModelConfig) -> Any:
    """Return a single-compilation `jax.jit` streaming step for `VerifiedGCT`."""

    @jax.jit
    def _step(
        params: GCTParams,
        kv_state: VerifiedKVState,
        frame_tokens: jax.Array,
        pos_xy: jax.Array,
    ) -> tuple[jax.Array, jax.Array, VerifiedKVState, jax.Array]:
        return verified_stream_step(params, kv_state, frame_tokens, pos_xy, cfg)

    return _step
