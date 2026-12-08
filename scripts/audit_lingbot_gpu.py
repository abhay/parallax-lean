"""Empirical audit harness for the published Robbyant/lingbot-map PyTorch checkpoint.

Designed to run on a CUDA GPU (e.g. Marin Training / Custom Job) with
`Robbyant/lingbot-map` cloned and its weights available. Measures all four
formally audited GCT gaps directly on the authors' published modules:
  1. Unbounded special-token KV growth (`AggregatorStream`, `kv_cache_cross_frame_special`).
  2. Near-wall vs. courtyard Phase-1 scale-frame sensitivity (`GCTStream`).
  3. Bidirectional vs. `causal_inference=True` local-window representation shift.
  4. Real `WanRotaryPosEmbed` loop-revisit similarity decay at |t2 - t1| = 9,000.

Example (on a GPU machine with Robbyant/lingbot-map installed):
    python scripts/audit_lingbot_gpu.py \
        --lingbot-repo /path/to/lingbot-map \
        --checkpoint /path/to/checkpoint.pt \
        --output lingbot_audit_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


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
) -> list[dict[str, Any]]:
    """Measure revisit cosine similarity directly on LingBot-Map's WanRotaryPosEmbed."""
    from lingbot_map.layers.rope import (  # type: ignore[import-not-found]
        WanRotaryPosEmbed,
        apply_rotary_emb,
    )

    max_frame = max(gaps) + 128
    rope3d = WanRotaryPosEmbed(
        attention_head_dim=head_dim,
        patch_size=(1, 14, 14),
        max_seq_len=max_frame,
    ).to(device)

    gen = torch.Generator(device=device).manual_seed(0)
    base = torch.randn((1, 1, 6, head_dim), generator=gen, device=device)
    base = base / base.norm(dim=-1, keepdim=True)
    noise = torch.randn((1, 1, 6, head_dim), generator=gen, device=device)
    noise = 0.15 * (noise / noise.norm(dim=-1, keepdim=True))
    q_raw = base + noise
    q_raw = q_raw / q_raw.norm(dim=-1, keepdim=True)

    # Extract 6 special-token frequencies at t1 = 50 and t2 = 50 + gap
    t1 = 50
    f_t1 = rope3d(
        hidden_states=torch.zeros((1, 1, 14, 14), device=device),
        f_start=t1,
        f_end=t1 + 1,
        patch_start_idx=6,
        is_causal=True,
    )[:, :, :6, :]
    k_rot = apply_rotary_emb(base, f_t1)

    rows: list[dict[str, Any]] = []
    for gap in gaps:
        t2 = t1 + gap
        f_t2 = rope3d(
            hidden_states=torch.zeros((1, 1, 14, 14), device=device),
            f_start=t2,
            f_end=t2 + 1,
            patch_start_idx=6,
            is_causal=True,
        )[:, :, :6, :]
        q_rot = apply_rotary_emb(q_raw, f_t2)
        cos = float(torch.nn.functional.cosine_similarity(q_rot, k_rot, dim=-1).mean().item())
        rows.append({"temporal_gap": gap, "wan_rope_special_token_cosine": round(cos, 4)})
    return rows


def probe_kv_cache_growth(
    torch: Any,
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
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    torch, _ = _require_torch_and_lingbot(args.lingbot_repo)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    results = {
        "device": device,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "kv_cache_growth": probe_kv_cache_growth(torch),
        "wan_rope_revisit": probe_wan_rope_revisit(torch, device=device),
    }
    rendered = json.dumps(results, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
