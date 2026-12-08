"""1-command TUM-RGBD RGB streaming A/B evaluator for `Robbyant/lingbot-map`.

Downloads a public TUM-RGBD sequence (no NDA required, e.g.
`rgbd_dataset_freiburg3_long_office_household`), runs `GCTStream` both unpatched
and with `verified_mode=True` (`lingbot_verified_patch.py`), aligns predicted
camera translations to ground truth via Umeyama Sim(3), and logs ATE RMSE (m),
peak GPU VRAM (MB), and streaming FPS.

Example (on a 1x A100/H100 GPU box):
    python scripts/eval_tum_rgbd.py \
        --lingbot-repo /path/to/lingbot-map \
        --checkpoint /path/to/checkpoint.pt \
        --sequence freiburg3_long_office_household \
        --max-frames 1500 \
        --output tum_ab_results.json
"""

from __future__ import annotations

import argparse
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

TUM_SEQUENCES: dict[str, str] = {
    "freiburg3_long_office_household": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/"
        "rgbd_dataset_freiburg3_long_office_household.tgz"
    ),
    "freiburg2_pioneer_slam": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam.tgz"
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
    seq_dir: Path, *, max_frames: int = 1500, stride: int = 1, max_dt: float = 0.02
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
    for ts, path in rgb_entries[:: max(1, stride)]:
        idx = int(np.argmin(np.abs(gt_ts_arr - ts)))
        if abs(gt_ts_arr[idx] - ts) <= max_dt:
            matched_paths.append(path)
            matched_gt.append(gt_xyz_arr[idx])
        if len(matched_paths) >= max_frames:
            break
    if not matched_paths:
        raise RuntimeError(f"No matched RGB/groundtruth pairs found in {seq_dir}")
    return matched_paths, np.stack(matched_gt, axis=0)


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


def run_ab_on_cuda(
    *,
    lingbot_repo: Path,
    checkpoint: Path,
    image_paths: list[Path],
    gt_xyz: np.ndarray,
    device: str = "cuda",
    use_spatial_rope: bool = False,
) -> dict[str, Any]:
    """Run baseline vs. verified_mode=True `GCTStream` on real TUM-RGBD images."""
    import torch
    from PIL import Image

    sys.path.insert(0, str(lingbot_repo.resolve()))
    from lingbot_map.models.gct_stream_window import GCTStream  # type: ignore[import-not-found]
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore[import-not-found]

    frames = []
    for p in image_paths:
        img = Image.open(p).convert("RGB").resize((518, 378))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        frames.append(torch.from_numpy(arr).permute(2, 0, 1))
    images = torch.stack(frames, dim=0).unsqueeze(0)  # (1, S, 3, H, W)

    def _eval_once(verified: bool) -> dict[str, Any]:
        model = GCTStream().to(device).eval()
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state), strict=False)
        if verified:
            apply_verified_gct_patch(
                model,
                VerifiedLingBotConfig(
                    verified_mode=True,
                    compact_bank_cap_tokens=144,
                    use_spatial_rope=use_spatial_rope,
                ),
            )
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model.inference_windowed(images)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        else:
            peak_mb = 0.0
        elapsed = time.perf_counter() - t0
        ext, _ = pose_encoding_to_extri_intri(preds["pose_enc"].float(), image_size_hw=(378, 518))
        pred_xyz = ext[0, :, :3, 3].cpu().numpy().astype(np.float64)
        ate = umeyama_ate_rmse(pred_xyz, gt_xyz[: len(pred_xyz)])
        return {
            "frames": len(pred_xyz),
            "ate_rmse_m": round(ate, 4),
            "fps": round(len(pred_xyz) / max(elapsed, 1e-6), 2),
            "peak_vram_mb": round(peak_mb, 1),
        }

    return {
        "baseline": _eval_once(verified=False),
        "verified_mode": _eval_once(verified=True),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TUM-RGBD A/B evaluation for Robbyant/lingbot-map")
    parser.add_argument("--lingbot-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", default="freiburg3_long_office_household")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/tum_rgbd"))
    parser.add_argument("--max-frames", type=int, default=1500)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--use-spatial-rope", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    seq_dir = download_tum_sequence(args.sequence, args.data_root)
    image_paths, gt_xyz = parse_tum_rgb_and_gt(
        seq_dir, max_frames=args.max_frames, stride=args.stride
    )
    results = run_ab_on_cuda(
        lingbot_repo=args.lingbot_repo,
        checkpoint=args.checkpoint,
        image_paths=image_paths,
        gt_xyz=gt_xyz,
        device=args.device,
        use_spatial_rope=args.use_spatial_rope,
    )
    rendered = json.dumps({"sequence": args.sequence, **results}, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
