"""1-command TUM-RGBD RGB streaming A/B/C evaluator for `Robbyant/lingbot-map`.

Downloads a public TUM-RGBD sequence (no NDA required, e.g.
`rgbd_dataset_freiburg3_long_office_household`), runs upstream `GCTStream`
(SDPA backend with 3D RoPE enabled) both unpatched and with `verified_mode=True`
(`lingbot_verified_patch.py`), optionally loads a LoRA adapter, aligns predicted
camera translations to ground truth via Umeyama Sim(3), and logs ATE RMSE (m),
final special KV token count, peak GPU VRAM (MB), and streaming FPS.

Example (on a 1x A100/H100 GPU box):
    python scripts/eval_tum_rgbd.py \
        --lingbot-repo /path/to/lingbot-map \
        --checkpoint /path/to/lingbot-map.pt \
        --sequence freiburg3_long_office_household \
        --max-frames 400 \
        --output tum_ab_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lingbot_verified_patch import VerifiedLingBotConfig, apply_verified_gct_patch  # noqa: E402
from scripts.finetune_lingbot_lora import inject_lora_adapters  # noqa: E402

TUM_SEQUENCES: dict[str, str] = {
    "freiburg3_long_office_household": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/"
        "rgbd_dataset_freiburg3_long_office_household.tgz"
    ),
    "freiburg2_pioneer_slam": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam.tgz"
    ),
    "freiburg1_room": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz"
    ),
    "freiburg1_desk": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz"
    ),
}


def download_tum_sequence(sequence: str, data_root: Path) -> Path:
    """Download and extract a public TUM-RGBD sequence if not already cached."""
    if sequence not in TUM_SEQUENCES:
        raise ValueError(f"Unknown sequence {sequence!r}; choose from {sorted(TUM_SEQUENCES)}.")
    data_root.mkdir(parents=True, exist_ok=True)
    seq_dir = data_root / f"rgbd_dataset_{sequence}"
    if seq_dir.exists():
        return seq_dir

    url = TUM_SEQUENCES[sequence]
    tgz_path = data_root / f"rgbd_dataset_{sequence}.tgz"
    if not tgz_path.exists():
        print(f"Downloading {url} -> {tgz_path} ...")
        urllib.request.urlretrieve(url, tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=data_root)
    return seq_dir


def parse_tum_rgb_and_gt(
    seq_dir: Path,
    *,
    max_frames: int = 1500,
    start_frame: int = 0,
    stride: int = 1,
    max_dt: float = 0.02,
) -> tuple[list[Path], np.ndarray]:
    """Associate TUM-RGBD `rgb.txt` frames with nearest `groundtruth.txt` 3D translations."""
    rgb_entries: list[tuple[float, Path]] = []
    for line in (seq_dir / "rgb.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        ts, rel = line.split()[:2]
        rgb_entries.append((float(ts), seq_dir / rel))

    gt_ts: list[float] = []
    gt_xyz: list[list[float]] = []
    for line in (seq_dir / "groundtruth.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        gt_ts.append(float(parts[0]))
        gt_xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
    gt_ts_arr = np.asarray(gt_ts, dtype=np.float64)
    gt_xyz_arr = np.asarray(gt_xyz, dtype=np.float64)

    matched_paths: list[Path] = []
    matched_gt: list[np.ndarray] = []
    for ts, path in rgb_entries[start_frame :: max(1, stride)]:
        idx = int(np.argmin(np.abs(gt_ts_arr - ts)))
        if abs(gt_ts_arr[idx] - ts) <= max_dt:
            matched_paths.append(path)
            matched_gt.append(gt_xyz_arr[idx])
        if len(matched_paths) >= max_frames:
            break
    if not matched_paths:
        raise RuntimeError(f"No matched RGB/groundtruth pairs found in {seq_dir}")
    return matched_paths, np.stack(matched_gt, axis=0)


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_tum_rgb_and_se3_gt(
    seq_dir: Path,
    *,
    max_frames: int = 1500,
    start_frame: int = 0,
    stride: int = 1,
    max_dt: float = 0.02,
) -> tuple[list[Path], np.ndarray]:
    """Associate TUM-RGBD `rgb.txt` frames with full `(N, 4, 4)` camera-to-world SE(3) poses."""
    rgb_entries: list[tuple[float, Path]] = []
    for line in (seq_dir / "rgb.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        ts, rel = line.split()[:2]
        rgb_entries.append((float(ts), seq_dir / rel))

    gt_ts: list[float] = []
    gt_c2w: list[np.ndarray] = []
    for line in (seq_dir / "groundtruth.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        gt_ts.append(float(parts[0]))
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = _quat_xyzw_to_rot(np.array([float(parts[4 + k]) for k in range(4)]))
        mat[:3, 3] = [float(parts[1]), float(parts[2]), float(parts[3])]
        gt_c2w.append(mat)
    gt_ts_arr = np.asarray(gt_ts, dtype=np.float64)

    matched_paths: list[Path] = []
    matched_c2w: list[np.ndarray] = []
    for ts, path in rgb_entries[start_frame :: max(1, stride)]:
        idx = int(np.argmin(np.abs(gt_ts_arr - ts)))
        if abs(gt_ts_arr[idx] - ts) <= max_dt:
            matched_paths.append(path)
            matched_c2w.append(gt_c2w[idx])
        if len(matched_paths) >= max_frames:
            break
    if not matched_paths:
        raise RuntimeError(f"No matched RGB/SE(3) groundtruth pairs found in {seq_dir}")
    return matched_paths, np.stack(matched_c2w, axis=0)


def umeyama_ate_rmse(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> float:
    """Compute Sim(3) Umeyama-aligned Absolute Trajectory Error (ATE RMSE, meters)."""
    if pred_xyz.shape != gt_xyz.shape or pred_xyz.ndim != 2 or pred_xyz.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) trajectories, got {pred_xyz.shape} vs {gt_xyz.shape}")
    mu_p = pred_xyz.mean(axis=0)
    mu_g = gt_xyz.mean(axis=0)
    p_c = pred_xyz - mu_p
    g_c = gt_xyz - mu_g
    var_p = float(np.mean(np.sum(p_c * p_c, axis=1)))
    if var_p < 1e-12:
        return float(np.sqrt(np.mean(np.sum((g_c) ** 2, axis=1))))

    cov = (g_c.T @ p_c) / pred_xyz.shape[0]
    u, singular, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[2] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(singular * d)) / var_p
    trans = mu_g - scale * (rot @ mu_p)
    aligned = (scale * (rot @ pred_xyz.T)).T + trans
    return float(np.sqrt(np.mean(np.sum((aligned - gt_xyz) ** 2, axis=1))))


def build_lingbot_stream_model(
    lingbot_repo: Path,
    checkpoint: Path,
    *,
    device: str = "cuda",
    use_gradient_checkpoint: bool = False,
    kv_cache_sliding_window: int = 64,
    kv_cache_scale_frames: int = 8,
    max_frame_num: int = 1024,
) -> Any:
    """Instantiate upstream `GCTStream` (SDPA + 3D RoPE) and load checkpoint weights."""
    import torch

    repo_str = str(lingbot_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from lingbot_map.models.gct_stream import GCTStream  # type: ignore[import-not-found]

    model = GCTStream(
        img_size=518,
        patch_size=14,
        enable_3d_rope=True,
        max_frame_num=max_frame_num,
        kv_cache_sliding_window=kv_cache_sliding_window,
        kv_cache_scale_frames=kv_cache_scale_frames,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=True,
        use_gradient_checkpoint=use_gradient_checkpoint,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state), strict=False)
    return model.to(device)


def _stream_frames_and_collect_poses(
    model: Any,
    images: Any,
    *,
    device: str,
    num_scale_frames: int = 8,
    update_spatial_pos: bool = False,
) -> tuple[np.ndarray, int, float, float]:
    """Run causal streaming inference frame-by-frame and collect C2W translations.

    Returns `(pred_xyz, final_special_kv_tokens_layer0, fps, peak_vram_mb)`.
    """
    import torch
    from lingbot_map.utils.pose_enc import (  # type: ignore[import-not-found]
        pose_encoding_to_extri_intri,
    )

    total_frames = int(images.shape[1])
    scale_frames = min(num_scale_frames, total_frames)
    image_hw = (int(images.shape[-2]), int(images.shape[-1]))
    model.clean_kv_cache()
    if update_spatial_pos:
        model.aggregator._verified_current_pos_xy = (0.0, 0.0)
        if hasattr(model.aggregator.rope3d, "set_current_position"):
            model.aggregator.rope3d.set_current_position((0.0, 0.0))

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    all_pose_enc: list[Any] = []
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        scale_batch = images[:, :scale_frames].to(device, non_blocking=True)
        scale_out = model.forward(
            scale_batch,
            num_frame_for_scale=scale_frames,
            num_frame_per_block=scale_frames,
            causal_inference=True,
        )
        all_pose_enc.append(scale_out["pose_enc"].float().cpu())
        if update_spatial_pos:
            ext, _ = pose_encoding_to_extri_intri(
                scale_out["pose_enc"].float(), image_size_hw=image_hw
            )
            last_xy = (float(ext[0, -1, 0, 3].item()), float(ext[0, -1, 1, 3].item()))
            model.aggregator._verified_current_pos_xy = last_xy
            if hasattr(model.aggregator.rope3d, "set_current_position"):
                model.aggregator.rope3d.set_current_position(last_xy)
        del scale_out

        for i in range(scale_frames, total_frames):
            frame_batch = images[:, i : i + 1].to(device, non_blocking=True)
            frame_out = model.forward(
                frame_batch,
                num_frame_for_scale=scale_frames,
                num_frame_per_block=1,
                causal_inference=True,
            )
            all_pose_enc.append(frame_out["pose_enc"].float().cpu())
            if update_spatial_pos:
                ext, _ = pose_encoding_to_extri_intri(
                    frame_out["pose_enc"].float(), image_size_hw=image_hw
                )
                cur_xy = (float(ext[0, 0, 0, 3].item()), float(ext[0, 0, 1, 3].item()))
                model.aggregator._verified_current_pos_xy = cur_xy
                if hasattr(model.aggregator.rope3d, "set_current_position"):
                    model.aggregator.rope3d.set_current_position(cur_xy)
            del frame_out

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_mb = 0.0
    elapsed = time.perf_counter() - t0

    k0_special = model.aggregator.kv_cache.get("k_0_special")
    final_special_tokens = (
        int(k0_special.shape[2] * k0_special.shape[3]) if k0_special is not None else 0
    )

    pose_enc_all = torch.cat(all_pose_enc, dim=1)
    ext_all, _ = pose_encoding_to_extri_intri(pose_enc_all, image_size_hw=image_hw)
    pred_xyz = ext_all[0, :, :3, 3].numpy().astype(np.float64)
    fps = len(pred_xyz) / max(elapsed, 1e-6)
    return pred_xyz, final_special_tokens, fps, peak_mb


def run_ab_on_cuda(
    *,
    lingbot_repo: Path,
    checkpoint: Path,
    image_paths: list[Path],
    gt_xyz: np.ndarray,
    device: str = "cuda",
    use_spatial_rope: bool = False,
    lora_adapter: Path | None = None,
    lora_rank: int = 16,
    compact_bank_cap_tokens: int = 144,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run baseline vs. verified_mode=True (and optional LoRA) `GCTStream` on TUM-RGBD."""
    import torch
    from PIL import Image

    frames = []
    for p in image_paths:
        img = Image.open(p).convert("RGB").resize((518, 378))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        frames.append(torch.from_numpy(arr).permute(2, 0, 1))
    images = torch.stack(frames, dim=0).unsqueeze(0)  # (1, S, 3, H, W) on CPU

    def _eval_once(
        *, verified: bool, spatial_rope: bool, adapter_path: Path | None
    ) -> dict[str, Any]:
        model = build_lingbot_stream_model(
            lingbot_repo,
            checkpoint,
            device=device,
            use_gradient_checkpoint=False,
        ).eval()
        if verified:
            apply_verified_gct_patch(
                model,
                VerifiedLingBotConfig(
                    verified_mode=True,
                    compact_bank_cap_tokens=compact_bank_cap_tokens,
                    use_spatial_rope=spatial_rope,
                ),
            )
        if adapter_path is not None:
            inject_lora_adapters(model, rank=lora_rank)
            lora_state = torch.load(adapter_path, map_location=device, weights_only=True)
            model.load_state_dict(lora_state, strict=False)
            model.eval()

        try:
            pred_xyz, special_tokens, fps, peak_mb = _stream_frames_and_collect_poses(
                model,
                images,
                device=device,
                num_scale_frames=8,
                update_spatial_pos=verified,
            )
            ate = umeyama_ate_rmse(pred_xyz, gt_xyz[: len(pred_xyz)])
            res: dict[str, Any] = {
                "status": "ok",
                "frames": len(pred_xyz),
                "ate_rmse_m": round(ate, 4),
                "fps": round(fps, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "final_special_kv_tokens_layer0": special_tokens,
            }
        except Exception as exc:
            res = {
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "frames_attempted": int(images.shape[1]),
            }
        finally:
            model.clean_kv_cache()
            del model
            gc.collect()
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return res

    out: dict[str, Any] = {}
    if include_baseline:
        out["baseline"] = _eval_once(verified=False, spatial_rope=False, adapter_path=None)
    out["verified_mode"] = _eval_once(
        verified=True, spatial_rope=use_spatial_rope, adapter_path=None
    )
    if lora_adapter is not None:
        out["verified_lora_spatial_rope"] = _eval_once(
            verified=True, spatial_rope=True, adapter_path=lora_adapter
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TUM-RGBD A/B evaluation for Robbyant/lingbot-map")
    parser.add_argument("--lingbot-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", default="freiburg3_long_office_household")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/tum_rgbd"))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--compact-bank-cap", type=int, default=144)
    parser.add_argument("--use-spatial-rope", action="store_true")
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    seq_dir = download_tum_sequence(args.sequence, args.data_root)
    image_paths, gt_xyz = parse_tum_rgb_and_gt(
        seq_dir,
        max_frames=args.max_frames,
        start_frame=args.start_frame,
        stride=args.stride,
    )
    results = run_ab_on_cuda(
        lingbot_repo=args.lingbot_repo,
        checkpoint=args.checkpoint,
        image_paths=image_paths,
        gt_xyz=gt_xyz,
        device=args.device,
        use_spatial_rope=args.use_spatial_rope,
        lora_adapter=args.lora_adapter,
        lora_rank=args.lora_rank,
        compact_bank_cap_tokens=args.compact_bank_cap,
        include_baseline=not args.skip_baseline,
    )
    rendered = json.dumps({"sequence": args.sequence, **results}, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
