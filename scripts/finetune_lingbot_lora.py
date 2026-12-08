"""1-command frozen-backbone LoRA adaptation of `Robbyant/lingbot-map` for Fixes 1-4.

Freezes the DINOv2 ViT-L patch encoder and DPT depth/point heads (~99% of the 1B
checkpoint) and injects lightweight rank-16 LoRA adapters into `global_blocks[*]`
attention projections (`qkv`, `proj`) with `verified_mode=True` active:
  - Fix 1: O(1) spatially deduplicated ring-bank KV cache (`compact_bank_cap=144`)
  - Fix 2: Floored anchor scale translation loss `s_eff = max(s_floor, s)`
  - Fix 3: Shared causal local-window masking (`is_causal=True`)
  - Fix 4: Time-invariant `SpatialGridWanRotaryPosEmbed`

Designed to run in ~2-4 hours on a single H100/A100 GPU against TUM-RGBD or
ScanNet video chunks.

Example:
    python scripts/finetune_lingbot_lora.py \
        --lingbot-repo /path/to/lingbot-map \
        --checkpoint /path/to/checkpoint.pt \
        --data-root /tmp/tum_rgbd \
        --steps 2000 \
        --rank 16 \
        --output-adapter lingbot_verified_lora.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lingbot_verified_patch import (  # noqa: E402
    VerifiedLingBotConfig,
    apply_verified_gct_patch,
)


def compute_floored_translation_loss_torch(
    pred_trans: Any,
    gt_trans: Any,
    anchor_scale: Any,
    *,
    s_floor: float = 1.0,
) -> Any:
    """Fix 2 training loss: `0.5 * mean(||(gt - pred) / max(s_floor, s)||_2^2)`."""
    import torch

    s_eff = torch.clamp(anchor_scale, min=s_floor)
    diff = (gt_trans - pred_trans) / s_eff
    return 0.5 * (diff * diff).sum(dim=-1).mean()


def inject_lora_adapters(model: Any, *, rank: int = 16, alpha: float = 32.0) -> list[Any]:
    """Freeze all base parameters and attach rank-`rank` LoRA modules to `global_blocks`."""
    import torch
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, a: float) -> None:
            super().__init__()
            self.base = base
            self.scale = a / float(r)
            self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=base.weight.dtype))
            self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=base.weight.dtype))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: Any) -> Any:
            return self.base(x) + ((x @ self.lora_a.t()) @ self.lora_b.t()) * self.scale

    for param in model.parameters():
        param.requires_grad = False

    aggregator = getattr(model, "aggregator", model)
    trainable: list[Any] = []
    for block in getattr(aggregator, "global_blocks", []):
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        for attr in ("qkv", "proj"):
            linear = getattr(attn, attr, None)
            if isinstance(linear, nn.Linear):
                wrapped = _LoRALinear(linear, r=rank, a=alpha)
                setattr(attn, attr, wrapped)
                trainable.extend([wrapped.lora_a, wrapped.lora_b])
    return trainable


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="LoRA adaptation of Robbyant/lingbot-map under verified_mode=True"
    )
    parser.add_argument("--lingbot-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/tum_rgbd"))
    parser.add_argument("--sequence", default="freiburg3_long_office_household")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--s-floor", type=float, default=1.0)
    parser.add_argument("--window-frames", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-adapter", type=Path, default=Path("lingbot_verified_lora.pt"))
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from PIL import Image

    from scripts.eval_tum_rgbd import download_tum_sequence, parse_tum_rgb_and_gt

    sys.path.insert(0, str(args.lingbot_repo.resolve()))
    from lingbot_map.models.gct_stream_window import GCTStream  # type: ignore[import-not-found]
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore[import-not-found]

    seq_dir = download_tum_sequence(args.sequence, args.data_root)
    image_paths, gt_xyz = parse_tum_rgb_and_gt(seq_dir, max_frames=2000)

    model = GCTStream().to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(state.get("model", state), strict=False)
    apply_verified_gct_patch(
        model,
        VerifiedLingBotConfig(
            verified_mode=True,
            compact_bank_cap_tokens=144,
            s_floor=args.s_floor,
            use_spatial_rope=True,
            causal_window_align=True,
        ),
    )
    trainable = inject_lora_adapters(model, rank=args.rank)
    total_trainable = sum(p.numel() for p in trainable)
    print(f"LoRA rank={args.rank} active: {total_trainable:,} trainable parameters.")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    rng = np.random.default_rng(0)

    model.train()
    for step in range(1, args.steps + 1):
        start = int(rng.integers(0, max(1, len(image_paths) - args.window_frames)))
        chunk_paths = image_paths[start : start + args.window_frames]
        chunk_gt = torch.from_numpy(gt_xyz[start : start + args.window_frames]).to(
            args.device, dtype=torch.float32
        )
        rel_gt = chunk_gt - chunk_gt[:1]
        raw_scale = rel_gt.norm(dim=-1).mean().clamp(min=1e-3)

        frames = []
        for p in chunk_paths:
            arr = (
                np.asarray(Image.open(p).convert("RGB").resize((518, 378)), dtype=np.float32)
                / 255.0
            )
            frames.append(torch.from_numpy(arr).permute(2, 0, 1))
        batch = torch.stack(frames, dim=0).unsqueeze(0).to(args.device)

        model.clean_kv_cache()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward(batch, causal_inference=True)
            ext, _ = pose_encoding_to_extri_intri(out["pose_enc"].float(), image_size_hw=(378, 518))
            pred_t = ext[0, :, :3, 3] - ext[0, :1, :3, 3]
            loss = compute_floored_translation_loss_torch(
                pred_t, rel_gt, raw_scale, s_floor=args.s_floor
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        if step % 100 == 0 or step == 1:
            print(
                f"[Step {step}/{args.steps}] loss={loss.item():.4f} "
                f"raw_scale={raw_scale.item():.3f}"
            )

    lora_state = {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(lora_state, args.output_adapter)
    print(f"Saved {len(lora_state)} LoRA tensors to {args.output_adapter}")


if __name__ == "__main__":
    main()
