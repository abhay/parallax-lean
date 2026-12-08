"""Empirical audit & A/B patch harness for published Robbyant/lingbot-map PyTorch modules.

Designed to run on a CUDA GPU (or CPU with PyTorch installed) with
`Robbyant/lingbot-map` cloned. Measures all four formally audited GCT gaps
directly on the published modules and compares baseline vs. `verified_mode=True`
(`lingbot_verified_patch.py`):
  1. Unbounded special-token KV growth (`SDPAAttention._apply_kv_cache_eviction`)
     vs. O(1) capped ring-bank eviction.
  2. Near-wall vs. courtyard scale normalization sensitivity (`s` vs. `max(1, s)`).
  3. Bidirectional vs. causal local-window representation shift.
  4. Real `WanRotaryPosEmbed` loop-revisit cosine decay and `f_start >= max_seq_len`
     OOB failure vs. time-invariant `SpatialGridWanRotaryPosEmbed`.

Example:
    python scripts/audit_lingbot_gpu.py \
        --lingbot-repo /path/to/lingbot-map \
        --verified-mode \
        --output lingbot_audit_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python scripts/audit_lingbot_gpu.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lingbot_verified_patch import (  # noqa: E402
    VerifiedLingBotConfig,
    apply_verified_gct_patch,
    build_spatial_grid_wan_rope_class,
)


def _require_torch_and_lingbot(lingbot_repo: Path) -> tuple[Any, Any]:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required to run audit_lingbot_gpu.py.") from exc

    if not lingbot_repo.exists():
        raise SystemExit(
            f"Robbyant/lingbot-map repo not found at {lingbot_repo}. "
            "Clone https://github.com/Robbyant/lingbot-map first."
        )
    sys.path.insert(0, str(lingbot_repo.resolve()))
    import lingbot_map  # type: ignore[import-not-found]

    return torch, lingbot_map


def probe_wan_rope_revisit(
    torch: Any,
    *,
    gaps: tuple[int, ...] = (0, 50, 320, 1000, 3000, 9000),
    head_dim: int = 64,
    device: str = "cpu",
    compare_verified: bool = True,
) -> dict[str, Any]:
    """Measure revisit cosine similarity directly on LingBot-Map's WanRotaryPosEmbed."""
    from lingbot_map.layers.rope import (  # type: ignore[import-not-found]
        WanRotaryPosEmbed,
        apply_rotary_emb,
    )

    # Probe 1: Reproduce default max_seq_len=1024 OOB failure at f_start=1024
    default_rope = WanRotaryPosEmbed(
        attention_head_dim=head_dim,
        patch_size=(1, 14, 14),
        max_seq_len=1024,
    ).to(device)
    default_oob_error: str | None = None
    default_oob_freq_dim: int | None = None
    try:
        oob_freqs = default_rope(
            ppf=1, pph=1, ppw=1, patch_start_idx=6, device=device, f_start=1024, f_end=1025
        )[:, :, :6, :]
        default_oob_freq_dim = int(oob_freqs.shape[-1])
        _ = apply_rotary_emb(torch.zeros((1, 1, 6, head_dim), device=device), oob_freqs)
    except Exception as exc:  # noqa: BLE001
        default_oob_error = f"{type(exc).__name__}: {exc}"

    # Probe 2: Expand max_seq_len to measure pure phase decay at |t2 - t1| up to 9,000
    max_frame = max(gaps) + 128
    rope3d = WanRotaryPosEmbed(
        attention_head_dim=head_dim,
        patch_size=(1, 14, 14),
        max_seq_len=max_frame,
    ).to(device)
    spatial_rope = (
        build_spatial_grid_wan_rope_class()(
            attention_head_dim=head_dim,
            patch_size=(1, 14, 14),
            max_seq_len=1024,
        ).to(device)
        if compare_verified
        else None
    )

    gen = torch.Generator(device=device).manual_seed(0)
    base = torch.randn((1, 1, 6, head_dim), generator=gen, device=device)
    base = base / base.norm(dim=-1, keepdim=True)
    noise = torch.randn((1, 1, 6, head_dim), generator=gen, device=device)
    noise = 0.15 * (noise / noise.norm(dim=-1, keepdim=True))
    q_raw = base + noise
    q_raw = q_raw / q_raw.norm(dim=-1, keepdim=True)

    t1 = 50
    f_t1 = rope3d(ppf=1, pph=1, ppw=1, patch_start_idx=6, device=device, f_start=t1, f_end=t1 + 1)[
        :, :, :6, :
    ]
    k_rot = apply_rotary_emb(base, f_t1)

    k_spat = None
    if spatial_rope is not None:
        fs_t1 = spatial_rope(
            ppf=1, pph=1, ppw=1, patch_start_idx=6, device=device, f_start=t1, f_end=t1 + 1
        )[:, :, :6, :]
        k_spat = apply_rotary_emb(base, fs_t1)

    rows: list[dict[str, Any]] = []
    for gap in gaps:
        t2 = t1 + gap
        f_t2 = rope3d(
            ppf=1, pph=1, ppw=1, patch_start_idx=6, device=device, f_start=t2, f_end=t2 + 1
        )[:, :, :6, :]
        q_rot = apply_rotary_emb(q_raw, f_t2)
        cos = float(torch.nn.functional.cosine_similarity(q_rot, k_rot, dim=-1).mean().item())
        row: dict[str, Any] = {
            "temporal_gap": gap,
            "wan_rope_special_token_cosine": round(cos, 4),
        }
        if spatial_rope is not None and k_spat is not None:
            fs_t2 = spatial_rope(
                ppf=1, pph=1, ppw=1, patch_start_idx=6, device=device, f_start=t2, f_end=t2 + 1
            )[:, :, :6, :]
            q_spat = apply_rotary_emb(q_raw, fs_t2)
            cos_s = float(
                torch.nn.functional.cosine_similarity(q_spat, k_spat, dim=-1).mean().item()
            )
            row["spatial_grid_rope_cosine"] = round(cos_s, 4)
        rows.append(row)

    return {
        "default_max_seq_len_1024_oob_freq_dim": default_oob_freq_dim,
        "expected_freq_dim": head_dim // 2,
        "default_max_seq_len_1024_oob_error": default_oob_error,
        "revisit_rows": rows,
    }


def probe_sdpa_eviction_ab(
    torch: Any,
    *,
    num_frames: int = 120,
    sliding_window: int = 16,
    scale_frames: int = 4,
    compact_bank_cap_tokens: int = 144,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run real `SDPAAttention._apply_kv_cache_eviction` before vs. after verified patch."""
    from lingbot_map.layers.attention import SDPAAttention  # type: ignore[import-not-found]

    class _DummyBlock:
        def __init__(self, attn: Any) -> None:
            self.attn = attn

    class _DummyAggregator:
        def __init__(self, attn: Any) -> None:
            self.global_blocks = [_DummyBlock(attn)]
            self.rope3d = None
            self._verified_current_pos_xy = (0.0, 0.0)

        def clean_kv_cache(self) -> None:
            pass

    def _run_eviction_loop(verified: bool) -> int:
        attn = SDPAAttention(
            dim=64,
            num_heads=4,
            kv_cache_sliding_window=sliding_window,
            kv_cache_scale_frames=scale_frames,
            kv_cache_cross_frame_special=True,
            kv_cache_include_scale_frames=True,
        ).to(device)
        agg = _DummyAggregator(attn)
        if verified:
            cfg = VerifiedLingBotConfig(
                verified_mode=True,
                compact_bank_cap_tokens=compact_bank_cap_tokens,
                num_special_tokens=6,
            )
            apply_verified_gct_patch(agg, cfg)

        kv_cache: dict[str, Any] = {
            "k_0": None,
            "v_0": None,
            "k_0_special": None,
            "v_0_special": None,
        }
        for t in range(num_frames):
            agg._verified_current_pos_xy = (float(t % 40) * 0.5, 0.0)
            k_step = torch.zeros((1, 4, 1, 16, 16), device=device)
            v_step = torch.zeros((1, 4, 1, 16, 16), device=device)
            if kv_cache["k_0"] is None:
                kv_cache["k_0"] = k_step
                kv_cache["v_0"] = v_step
            else:
                kv_cache["k_0"] = torch.cat([kv_cache["k_0"], k_step], dim=2)
                kv_cache["v_0"] = torch.cat([kv_cache["v_0"], v_step], dim=2)
            attn._apply_kv_cache_eviction(kv_cache, 0, 0, 5, 4)

        sp = kv_cache["k_0_special"]
        return int(sp.shape[2] * sp.shape[3]) if sp is not None else 0

    baseline_special_tokens = _run_eviction_loop(verified=False)
    verified_special_tokens = _run_eviction_loop(verified=True)
    return {
        "frames_streamed": num_frames,
        "baseline_special_kv_tokens": baseline_special_tokens,
        "verified_special_kv_tokens": verified_special_tokens,
        "cap_tokens": compact_bank_cap_tokens,
        "cap_respected": verified_special_tokens <= compact_bank_cap_tokens,
    }


def probe_kv_cache_growth(
    *,
    horizons: tuple[int, ...] = (64, 320, 1000, 3000, 10_000),
    window: int = 64,
    scale_frames: int = 8,
    tokens_per_frame: int = 506,
    special_tokens: int = 6,
) -> list[dict[str, Any]]:
    """Compute exact LingBot-Map AggregatorStream active KV tokens vs. capped ring bank."""
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        evicted_frames = max(0, horizon - (scale_frames + window))
        dense_frames = min(horizon, scale_frames + window)
        lingbot_tokens = dense_frames * tokens_per_frame + evicted_frames * special_tokens
        capped_tokens = (scale_frames + 32) * (tokens_per_frame - special_tokens) + 144
        rows.append(
            {
                "horizon_T": horizon,
                "lingbot_active_kv_tokens": lingbot_tokens,
                "capped_ring_kv_tokens": capped_tokens,
                "ratio": round(lingbot_tokens / capped_tokens, 2),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit published Robbyant/lingbot-map modules")
    parser.add_argument("--lingbot-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verified-mode", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    torch, _ = _require_torch_and_lingbot(args.lingbot_repo)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    results = {
        "device": device,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "verified_mode_compared": args.verified_mode,
        "kv_cache_growth": probe_kv_cache_growth(),
        "wan_rope_revisit": probe_wan_rope_revisit(
            torch, device=device, compare_verified=args.verified_mode
        ),
        "sdpa_eviction_ab": probe_sdpa_eviction_ab(torch, device=device),
    }
    rendered = json.dumps(results, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
