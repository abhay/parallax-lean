"""1-command frozen-backbone LoRA adaptation of `Robbyant/lingbot-map` for Fixes 1-4.

Freezes the DINOv2 ViT-L patch encoder and DPT depth/point heads (~99% of the 1B
checkpoint) and injects lightweight rank-16 LoRA adapters into `global_blocks[*]`
attention projections (`qkv`, `proj`) with `verified_mode=True` active:
  - Fix 1: O(1) spatially deduplicated ring-bank KV cache (`compact_bank_cap=144`)
  - Fix 2: Floored anchor scale translation loss `s_eff = max(s_floor, s)`
  - Fix 3: Frame-by-frame causal streaming rollout (zero train/test mask mismatch)
  - Fix 4: Time-invariant `SpatialGridWanRotaryPosEmbed`

Example:
    python scripts/finetune_lingbot_lora.py \
        --lingbot-repo /path/to/lingbot-map \
        --checkpoint /path/to/lingbot-map.pt \
        --data-root /tmp/tum_rgbd \
        --start-frame 500 \
        --steps 150 \
        --rank 16 \
        --output-adapter lingbot_verified_lora.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
            dev = base.weight.device
            dtype = base.weight.dtype
            self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dtype))
            self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dtype))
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
    parser.add_argument("--start-frame", type=int, default=500)
    parser.add_argument("--max-train-frames", type=int, default=1800)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--s-floor", type=float, default=1.0)
    parser.add_argument("--window-frames", type=int, default=6)
    parser.add_argument("--scale-frames", type=int, default=2)
    parser.add_argument("--chunk-stride", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-adapter", type=Path, default=Path("lingbot_verified_lora.pt"))
    parser.add_argument("--output-summary", type=Path, default=None)
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from PIL import Image

    from scripts.eval_tum_rgbd import (
        build_lingbot_stream_model,
        download_tum_sequence,
        parse_tum_rgb_and_gt,
    )

    seq_dir = download_tum_sequence(args.sequence, args.data_root)
    image_paths, gt_xyz = parse_tum_rgb_and_gt(
        seq_dir,
        max_frames=args.max_train_frames,
        start_frame=args.start_frame,
    )

    model = build_lingbot_stream_model(
        args.lingbot_repo,
        args.checkpoint,
        device=args.device,
        use_gradient_checkpoint=False,
    )
    from lingbot_map.utils.pose_enc import (  # type: ignore[import-not-found]
        pose_encoding_to_extri_intri,
    )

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
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA rank={args.rank} active: {total_trainable:,} / {total_params:,} "
        f"trainable parameters ({100.0 * total_trainable / max(1, total_params):.2f}%)."
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.05
    )
    rng = np.random.default_rng(0)

    # Pre-decode training frames once into CPU RAM for fast H100 iteration
    decoded_frames = []
    for p in image_paths:
        arr = np.asarray(Image.open(p).convert("RGB").resize((518, 378)), dtype=np.float32) / 255.0
        decoded_frames.append(torch.from_numpy(arr).permute(2, 0, 1))

    loss_history: list[float] = []
    max_grad_norm = 0.0
    t0 = time.perf_counter()
    c_stride = max(1, args.chunk_stride)
    span = (args.window_frames - 1) * c_stride + 1
    model.train()
    for step in range(1, args.steps + 1):
        start = int(rng.integers(0, max(1, len(decoded_frames) - span)))
        idxs = [start + k * c_stride for k in range(args.window_frames)]
        chunk_gt = torch.from_numpy(gt_xyz[idxs]).to(args.device, dtype=torch.float32)
        rel_gt = chunk_gt - chunk_gt[:1]
        raw_scale = rel_gt.norm(dim=-1).mean().clamp(min=1e-3)
        batch = (
            torch.stack([decoded_frames[k] for k in idxs], dim=0)
            .unsqueeze(0)
            .to(args.device, non_blocking=True)
        )

        model.clean_kv_cache()
        model.aggregator._verified_current_pos_xy = (0.0, 0.0)
        if hasattr(model.aggregator.rope3d, "set_current_position"):
            model.aggregator.rope3d.set_current_position((0.0, 0.0))
        optimizer.zero_grad(set_to_none=True)
        scale_n = min(args.scale_frames, args.window_frames)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Fix 3: causal streaming rollout matching exact inference semantics
            pose_chunks = []
            scale_out = model.forward(
                batch[:, :scale_n],
                num_frame_for_scale=scale_n,
                num_frame_per_block=scale_n,
                causal_inference=True,
            )
            pose_chunks.append(scale_out["pose_enc"].float())
            for fi in range(scale_n, args.window_frames):
                # Feed current chunk's relative GT/prev pose into Spatial-Grid RoPE
                prev_xy = (float(rel_gt[fi - 1, 0].item()), float(rel_gt[fi - 1, 1].item()))
                model.aggregator._verified_current_pos_xy = prev_xy
                if hasattr(model.aggregator.rope3d, "set_current_position"):
                    model.aggregator.rope3d.set_current_position(prev_xy)
                step_out = model.forward(
                    batch[:, fi : fi + 1],
                    num_frame_for_scale=scale_n,
                    num_frame_per_block=1,
                    causal_inference=True,
                )
                pose_chunks.append(step_out["pose_enc"].float())

            pose_all = torch.cat(pose_chunks, dim=1)
            ext, _ = pose_encoding_to_extri_intri(pose_all, image_size_hw=(378, 518))
            pred_t = ext[0, :, :3, 3] - ext[0, :1, :3, 3]
            loss = compute_floored_translation_loss_torch(
                pred_t, rel_gt, raw_scale, s_floor=args.s_floor
            )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
        max_grad_norm = max(max_grad_norm, grad_norm)
        optimizer.step()
        scheduler.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if step % 25 == 0 or step == 1 or step == args.steps:
            print(
                f"[Step {step}/{args.steps}] loss={loss_val:.4f} "
                f"grad_norm={grad_norm:.3f} raw_scale={raw_scale.item():.3f}"
            )

    elapsed = time.perf_counter() - t0
    lora_state = {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(lora_state, args.output_adapter)
    summary = {
        "sequence": args.sequence,
        "train_start_frame": args.start_frame,
        "train_frames": len(decoded_frames),
        "steps": args.steps,
        "rank": args.rank,
        "trainable_params": total_trainable,
        "total_params": total_params,
        "initial_loss_mean_10": round(float(np.mean(loss_history[:10])), 4),
        "final_loss_mean_10": round(float(np.mean(loss_history[-10:])), 4),
        "max_grad_norm": round(max_grad_norm, 4),
        "elapsed_s": round(elapsed, 2),
        "adapter_path": str(args.output_adapter),
    }
    print(json.dumps(summary, indent=2))
    if args.output_summary is not None:
        args.output_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
