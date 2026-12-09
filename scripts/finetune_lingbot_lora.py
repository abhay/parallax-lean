"""Multi-scene SE(3) frozen-backbone LoRA adaptation of `Robbyant/lingbot-map` for Fixes 1-4.

Freezes the DINOv2 ViT-L patch encoder and DPT depth/point heads (~99% of the 1.16B
checkpoint) and injects lightweight LoRA adapters into `global_blocks[*]` attention
projections (`qkv`, `proj`) with `verified_mode=True` active:
  - Fix 1: O(1) spatially deduplicated ring-bank KV cache (`compact_bank_cap=144`)
  - Fix 2: Floored anchor scale translation loss `s_eff = max(s_floor, s)`
  - Fix 3: Frame-by-frame causal streaming rollout (exact inference stride = 1)
  - Fix 4: Time-invariant `SpatialGridWanRotaryPosEmbed`
  - Gauge-invariant SE(3) supervision: frame-0 relative `c2w` translation (with
    scale alignment + pairwise RPE) AND SO(3) relative rotation (anchor + pairwise RPE)
    across multiple diverse TUM-RGBD scenes (`--sequences`).

Example:
    python scripts/finetune_lingbot_lora.py \
        --lingbot-repo /path/to/lingbot-map \
        --checkpoint /path/to/lingbot-map.pt \
        --data-root /tmp/tum_rgbd \
        --sequences freiburg3_long_office_household:500,freiburg1_room:0,freiburg1_desk:0 \
        --steps 300 --rank 16 --lr 8e-5 --chunk-stride 1 \
        --output-adapter lingbot_verified_lora_se3.pt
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


def compute_se3_relative_loss_torch(
    pred_w2c: Any,
    gt_c2w: Any,
    *,
    s_floor: float = 0.25,
    rot_weight: float = 1.0,
    rpe_weight: float = 0.5,
) -> tuple[Any, dict[str, float]]:
    """Gauge-invariant frame-0 relative SE(3) loss (Fix 2 floored scale + SO(3) + RPE).

    Converts `pred_w2c` `(W, 3, 4)` to camera-to-world `(R_c2w, p_c2w)`, transforms
    both predicted and ground-truth `gt_c2w` `(W, 4, 4)` into frame-0's local optical
    camera frame (100% invariant to world origin and orientation), aligns monocular
    chunk scale via a detached bounded ratio, and supervises both:
      - anchor-relative + pairwise step translation under Fix 2 `max(s_floor, s_gt)`
      - anchor-relative + pairwise step SO(3) rotation via smooth Frobenius distance.
    """
    import torch

    r_w2c = pred_w2c[:, :3, :3]
    t_w2c = pred_w2c[:, :3, 3]
    r_p = r_w2c.transpose(-1, -2)
    p_p = -(r_p @ t_w2c.unsqueeze(-1)).squeeze(-1)

    r_g = gt_c2w[:, :3, :3]
    p_g = gt_c2w[:, :3, 3]

    # Transform both trajectories into frame-0 camera frame: inv(T_0) @ T_k
    r0_p_t = r_p[0].transpose(-1, -2)
    r_rel_p = r0_p_t.unsqueeze(0) @ r_p
    t_rel_p = (r0_p_t.unsqueeze(0) @ (p_p - p_p[0:1]).unsqueeze(-1)).squeeze(-1)

    r0_g_t = r_g[0].transpose(-1, -2)
    r_rel_g = r0_g_t.unsqueeze(0) @ r_g
    t_rel_g = (r0_g_t.unsqueeze(0) @ (p_g - p_g[0:1]).unsqueeze(-1)).squeeze(-1)

    # Detached bounded Sim(3) scale factor for monocular chunk alignment
    denom = (t_rel_p * t_rel_p).sum().clamp(min=1e-6)
    s_align = ((t_rel_p * t_rel_g).sum() / denom).clamp(min=0.2, max=5.0).detach()
    t_rel_p_scaled = s_align * t_rel_p

    raw_scale = t_rel_g.norm(dim=-1).mean().clamp(min=1e-3)
    s_eff = torch.clamp(raw_scale, min=s_floor)

    # Anchor-relative + pairwise step translation loss
    l_trans_anchor = compute_floored_translation_loss_torch(
        t_rel_p_scaled, t_rel_g, raw_scale, s_floor=s_floor
    )
    dt_p = t_rel_p_scaled[1:] - t_rel_p_scaled[:-1]
    dt_g = t_rel_g[1:] - t_rel_g[:-1]
    l_trans_rpe = 0.5 * (((dt_g - dt_p) / s_eff) ** 2).sum(dim=-1).mean()
    l_trans = l_trans_anchor + rpe_weight * l_trans_rpe

    # Anchor-relative + pairwise step SO(3) rotation loss (Frobenius norm^2)
    l_rot_anchor = 0.5 * ((r_rel_p - r_rel_g) ** 2).sum(dim=(-2, -1)).mean()
    dr_p = r_rel_p[:-1].transpose(-1, -2) @ r_rel_p[1:]
    dr_g = r_rel_g[:-1].transpose(-1, -2) @ r_rel_g[1:]
    l_rot_rpe = 0.5 * ((dr_p - dr_g) ** 2).sum(dim=(-2, -1)).mean()
    l_rot = l_rot_anchor + rpe_weight * l_rot_rpe

    total = l_trans + rot_weight * l_rot
    stats = {
        "loss_trans": float(l_trans.detach().item()),
        "loss_rot": float(l_rot.detach().item()),
        "raw_scale": float(raw_scale.detach().item()),
        "s_align": float(s_align.item()),
    }
    return total, stats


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


def _parse_sequence_specs(
    sequences_arg: str | None,
    fallback_sequence: str,
    fallback_start: int,
) -> list[tuple[str, int]]:
    if not sequences_arg:
        return [(fallback_sequence, fallback_start)]
    specs: list[tuple[str, int]] = []
    for raw in sequences_arg.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            name, start_s = tok.split(":", 1)
            specs.append((name.strip(), int(start_s)))
        else:
            specs.append((tok, 0))
    return specs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Multi-scene SE(3) LoRA adaptation of Robbyant/lingbot-map"
    )
    parser.add_argument("--lingbot-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/tum_rgbd"))
    parser.add_argument("--sequence", default="freiburg3_long_office_household")
    parser.add_argument(
        "--sequences",
        default=None,
        help="Optional comma-separated `seq[:start_frame]` list for multi-scene SE(3) training.",
    )
    parser.add_argument("--start-frame", type=int, default=500)
    parser.add_argument("--max-train-frames", type=int, default=1800)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--s-floor", type=float, default=0.25)
    parser.add_argument("--rot-weight", type=float, default=1.0)
    parser.add_argument("--window-frames", type=int, default=10)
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
        parse_tum_rgb_and_se3_gt,
    )

    seq_specs = _parse_sequence_specs(args.sequences, args.sequence, args.start_frame)
    datasets: list[dict[str, Any]] = []
    for seq_name, s_frame in seq_specs:
        seq_dir = download_tum_sequence(seq_name, args.data_root)
        image_paths, gt_c2w = parse_tum_rgb_and_se3_gt(
            seq_dir,
            max_frames=args.max_train_frames,
            start_frame=s_frame,
        )
        decoded = []
        for p in image_paths:
            arr = (
                np.asarray(Image.open(p).convert("RGB").resize((518, 378)), dtype=np.float32)
                / 255.0
            )
            decoded.append(torch.from_numpy(arr).permute(2, 0, 1))
        datasets.append(
            {
                "name": seq_name,
                "start_frame": s_frame,
                "frames": decoded,
                "gt_c2w": gt_c2w,
            }
        )
        print(f"Loaded training scene {seq_name} (start={s_frame}, n={len(decoded)} frames)")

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

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.05
    )
    rng = np.random.default_rng(0)

    loss_history: list[float] = []
    rot_loss_history: list[float] = []
    trans_loss_history: list[float] = []
    max_grad_norm = 0.0
    t0 = time.perf_counter()
    c_stride = max(1, args.chunk_stride)
    span = (args.window_frames - 1) * c_stride + 1
    model.train()

    for step in range(1, args.steps + 1):
        # Round-robin / uniform random scene sampling across all training scenes
        ds = datasets[int(rng.integers(0, len(datasets)))]
        frames_ds = ds["frames"]
        gt_c2w_ds = ds["gt_c2w"]
        start = int(rng.integers(0, max(1, len(frames_ds) - span)))
        idxs = [start + k * c_stride for k in range(args.window_frames)]
        chunk_gt = torch.from_numpy(gt_c2w_ds[idxs]).to(args.device, dtype=torch.float32)
        # Relative GT XY in frame-0 optical coordinates for Spatial-Grid RoPE conditioning
        r0_inv = chunk_gt[0, :3, :3].transpose(-1, -2)
        rel_xyz_gt = (
            r0_inv.unsqueeze(0) @ (chunk_gt[:, :3, 3] - chunk_gt[0:1, :3, 3]).unsqueeze(-1)
        ).squeeze(-1)

        batch = (
            torch.stack([frames_ds[k] for k in idxs], dim=0)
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
            pose_chunks = []
            scale_out = model.forward(
                batch[:, :scale_n],
                num_frame_for_scale=scale_n,
                num_frame_per_block=scale_n,
                causal_inference=True,
            )
            pose_chunks.append(scale_out["pose_enc"].float())
            for fi in range(scale_n, args.window_frames):
                prev_xy = (
                    float(rel_xyz_gt[fi - 1, 0].item()),
                    float(rel_xyz_gt[fi - 1, 2].item()),
                )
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
            loss, stats = compute_se3_relative_loss_torch(
                ext[0],
                chunk_gt,
                s_floor=args.s_floor,
                rot_weight=args.rot_weight,
            )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
        max_grad_norm = max(max_grad_norm, grad_norm)
        optimizer.step()
        scheduler.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        trans_loss_history.append(stats["loss_trans"])
        rot_loss_history.append(stats["loss_rot"])
        if step % 25 == 0 or step == 1 or step == args.steps:
            print(
                f"[Step {step}/{args.steps}] scene={ds['name']} loss={loss_val:.4f} "
                f"(trans={stats['loss_trans']:.4f} rot={stats['loss_rot']:.4f}) "
                f"grad_norm={grad_norm:.3f} s_align={stats['s_align']:.2f}"
            )

    elapsed = time.perf_counter() - t0
    lora_state = {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(lora_state, args.output_adapter)
    summary = {
        "train_sequences": [
            {"name": ds["name"], "start_frame": ds["start_frame"], "frames": len(ds["frames"])}
            for ds in datasets
        ],
        "steps": args.steps,
        "rank": args.rank,
        "lr": args.lr,
        "chunk_stride": c_stride,
        "window_frames": args.window_frames,
        "rot_weight": args.rot_weight,
        "s_floor": args.s_floor,
        "trainable_params": total_trainable,
        "total_params": total_params,
        "initial_loss_mean_10": round(float(np.mean(loss_history[:10])), 4),
        "final_loss_mean_10": round(float(np.mean(loss_history[-10:])), 4),
        "initial_rot_loss_10": round(float(np.mean(rot_loss_history[:10])), 4),
        "final_rot_loss_10": round(float(np.mean(rot_loss_history[-10:])), 4),
        "max_grad_norm": round(max_grad_norm, 4),
        "elapsed_s": round(elapsed, 2),
        "adapter_path": str(args.output_adapter),
    }
    print(json.dumps(summary, indent=2))
    if args.output_summary is not None:
        args.output_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
