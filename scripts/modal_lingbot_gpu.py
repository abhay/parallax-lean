"""1-command Modal CUDA GPU runner for `Robbyant/lingbot-map` audit, TUM-RGBD eval, and LoRA.

Runs `scripts/audit_lingbot_gpu.py`, `scripts/eval_tum_rgbd.py`, or
`scripts/finetune_lingbot_lora.py` on a Modal H100 GPU with a persistent
Volume caching the `robbyant/lingbot-map` (`lingbot-map.pt`) 1B checkpoint
and TUM-RGBD RGB streams.

Examples:
    modal run scripts/modal_lingbot_gpu.py --mode audit
    modal run scripts/modal_lingbot_gpu.py --mode eval-tum --max-frames 400
    modal run scripts/modal_lingbot_gpu.py --mode finetune-lora --steps 150
    modal run scripts/modal_lingbot_gpu.py --mode full-benchmark --max-frames 400 --steps 150
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

try:
    import modal
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install Modal CLI (`uv tool install modal` or `pip install modal`).") from exc

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("parallax-lean-lingbot-gpu")
cache_vol = modal.Volume.from_name("parallax-lean-lingbot-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "ca-certificates")
    .pip_install(
        "torch",
        "torchvision",
        "einops",
        "numpy",
        "pillow",
        "tqdm",
        "huggingface_hub",
        "timm",
        "safetensors",
        "scipy",
        "opencv-python-headless",
    )
    .add_local_file(REPO_ROOT / "lingbot_verified_patch.py", "/workspace/lingbot_verified_patch.py")
    .add_local_dir(REPO_ROOT / "scripts", "/workspace/scripts")
)

CACHE_DIR = Path("/cache")
LINGBOT_REPO = CACHE_DIR / "lingbot-map"
CKPT_PATH = CACHE_DIR / "lingbot-map.pt"
TUM_DIR = CACHE_DIR / "tum_rgbd"


def _ensure_lingbot_and_checkpoint(*, need_checkpoint: bool) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not LINGBOT_REPO.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/Robbyant/lingbot-map.git",
                str(LINGBOT_REPO),
            ],
            check=True,
        )
    if need_checkpoint and not CKPT_PATH.exists():
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id="robbyant/lingbot-map",
            filename="lingbot-map.pt",
            local_dir=str(CACHE_DIR),
        )
        if Path(downloaded) != CKPT_PATH:
            Path(downloaded).rename(CKPT_PATH)
    cache_vol.commit()


@app.function(
    image=image,
    gpu="H100",
    timeout=3600 * 4,
    volumes={"/cache": cache_vol},
)
def run_lingbot_job(
    mode: str = "audit",
    sequence: str = "freiburg3_long_office_household",
    eval_sequence: str = "freiburg2_pioneer_slam",
    max_frames: int = 400,
    steps: int = 150,
    rank: int = 16,
    use_spatial_rope: bool = False,
    long_horizon_frames: int = 1040,
    chunk_stride: int = 4,
) -> str:
    """Execute audit, TUM-RGBD evaluation, LoRA fine-tuning, or cross-scene benchmark on H100."""
    need_ckpt = mode in (
        "eval-tum",
        "finetune-lora",
        "full-benchmark",
        "cross-scene",
        "multi-scene-se3",
    )
    _ensure_lingbot_and_checkpoint(need_checkpoint=need_ckpt)

    if mode == "audit":
        out_path = CACHE_DIR / "lingbot_audit_cuda.json"
        cmd = [
            "python",
            "/workspace/scripts/audit_lingbot_gpu.py",
            "--lingbot-repo",
            str(LINGBOT_REPO),
            "--device",
            "cuda",
            "--verified-mode",
            "--output",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        cache_vol.commit()
        return out_path.read_text(encoding="utf-8")

    if mode == "eval-tum":
        out_path = CACHE_DIR / f"tum_ab_{sequence}_{max_frames}.json"
        cmd = [
            "python",
            "/workspace/scripts/eval_tum_rgbd.py",
            "--lingbot-repo",
            str(LINGBOT_REPO),
            "--checkpoint",
            str(CKPT_PATH),
            "--sequence",
            sequence,
            "--data-root",
            str(TUM_DIR),
            "--start-frame",
            "0",
            "--max-frames",
            str(max_frames),
            "--device",
            "cuda",
            "--output",
            str(out_path),
        ]
        if use_spatial_rope:
            cmd.append("--use-spatial-rope")
        subprocess.run(cmd, check=True)
        cache_vol.commit()
        return out_path.read_text(encoding="utf-8")

    if mode == "finetune-lora":
        adapter_path = CACHE_DIR / f"lingbot_verified_lora_r{rank}_s{steps}.pt"
        summary_path = CACHE_DIR / f"lingbot_verified_lora_r{rank}_s{steps}.json"
        cmd = [
            "python",
            "/workspace/scripts/finetune_lingbot_lora.py",
            "--lingbot-repo",
            str(LINGBOT_REPO),
            "--checkpoint",
            str(CKPT_PATH),
            "--sequence",
            sequence,
            "--data-root",
            str(TUM_DIR),
            "--start-frame",
            str(max_frames + 100),
            "--steps",
            str(steps),
            "--rank",
            str(rank),
            "--device",
            "cuda",
            "--output-adapter",
            str(adapter_path),
            "--output-summary",
            str(summary_path),
        ]
        subprocess.run(cmd, check=True)
        cache_vol.commit()
        return summary_path.read_text(encoding="utf-8")

    if mode == "full-benchmark":
        adapter_path = CACHE_DIR / f"lingbot_verified_lora_r{rank}_s{steps}.pt"
        lora_summary_path = CACHE_DIR / f"lingbot_verified_lora_r{rank}_s{steps}.json"
        eval_ab_path = CACHE_DIR / f"tum_abc_{sequence}_{max_frames}.json"
        long_path = CACHE_DIR / f"tum_long_{sequence}_{long_horizon_frames}.json"

        # 1. Frozen-backbone LoRA adaptation on disjoint training frames [max_frames+100 :]
        subprocess.run(
            [
                "python",
                "/workspace/scripts/finetune_lingbot_lora.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequence",
                sequence,
                "--data-root",
                str(TUM_DIR),
                "--start-frame",
                str(max_frames + 100),
                "--steps",
                str(steps),
                "--rank",
                str(rank),
                "--device",
                "cuda",
                "--output-adapter",
                str(adapter_path),
                "--output-summary",
                str(lora_summary_path),
            ],
            check=True,
        )

        # 2. Held-out A/B/C evaluation on frames [0 : max_frames]
        subprocess.run(
            [
                "python",
                "/workspace/scripts/eval_tum_rgbd.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequence",
                sequence,
                "--data-root",
                str(TUM_DIR),
                "--start-frame",
                "0",
                "--max-frames",
                str(max_frames),
                "--lora-adapter",
                str(adapter_path),
                "--lora-rank",
                str(rank),
                "--device",
                "cuda",
                "--output",
                str(eval_ab_path),
            ],
            check=True,
        )

        # 3. Long-horizon (>1024 frame) OOB crash vs. survival stress test
        subprocess.run(
            [
                "python",
                "/workspace/scripts/eval_tum_rgbd.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequence",
                sequence,
                "--data-root",
                str(TUM_DIR),
                "--start-frame",
                "0",
                "--max-frames",
                str(long_horizon_frames),
                "--use-spatial-rope",
                "--lora-adapter",
                str(adapter_path),
                "--lora-rank",
                str(rank),
                "--device",
                "cuda",
                "--output",
                str(long_path),
            ],
            check=True,
        )

        combined = {
            "lora_training": json.loads(lora_summary_path.read_text(encoding="utf-8")),
            "heldout_tum_abc": json.loads(eval_ab_path.read_text(encoding="utf-8")),
            "long_horizon_1040": json.loads(long_path.read_text(encoding="utf-8")),
        }
        out_path = CACHE_DIR / f"full_benchmark_{sequence}.json"
        rendered = json.dumps(combined, indent=2) + "\n"
        out_path.write_text(rendered, encoding="utf-8")
        cache_vol.commit()
        return rendered

    if mode == "cross-scene":
        adapter_path = CACHE_DIR / f"lingbot_verified_lora_cs_r{rank}_s{steps}.pt"
        lora_summary_path = CACHE_DIR / f"lingbot_verified_lora_cs_r{rank}_s{steps}.json"
        in_scene_path = CACHE_DIR / f"tum_cs_in_{sequence}_{max_frames}.json"
        in_long_path = CACHE_DIR / f"tum_cs_in_long_{sequence}_{long_horizon_frames}.json"
        unseen_path = CACHE_DIR / f"tum_cs_unseen_{eval_sequence}_{max_frames}.json"
        unseen_long_path = (
            CACHE_DIR / f"tum_cs_unseen_long_{eval_sequence}_{long_horizon_frames}.json"
        )

        # 1. Train LoRA with strided multi-cell chunks on `sequence` [max_frames+100 :]
        subprocess.run(
            [
                "python",
                "/workspace/scripts/finetune_lingbot_lora.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequence",
                sequence,
                "--data-root",
                str(TUM_DIR),
                "--start-frame",
                str(max_frames + 100),
                "--steps",
                str(steps),
                "--rank",
                str(rank),
                "--lr",
                "3e-4",
                "--s-floor",
                "0.25",
                "--window-frames",
                "8",
                "--scale-frames",
                "2",
                "--chunk-stride",
                str(chunk_stride),
                "--device",
                "cuda",
                "--output-adapter",
                str(adapter_path),
                "--output-summary",
                str(lora_summary_path),
            ],
            check=True,
        )

        # 2. In-scene held-out [0 : max_frames] + long-horizon [0 : 1040]
        for seq_name, frames_n, out_p, spatial_flag in [
            (sequence, max_frames, in_scene_path, False),
            (sequence, long_horizon_frames, in_long_path, True),
            (eval_sequence, max_frames, unseen_path, False),
            (eval_sequence, long_horizon_frames, unseen_long_path, True),
        ]:
            eval_cmd = [
                "python",
                "/workspace/scripts/eval_tum_rgbd.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequence",
                seq_name,
                "--data-root",
                str(TUM_DIR),
                "--start-frame",
                "0",
                "--max-frames",
                str(frames_n),
                "--lora-adapter",
                str(adapter_path),
                "--lora-rank",
                str(rank),
                "--device",
                "cuda",
                "--output",
                str(out_p),
            ]
            if spatial_flag:
                eval_cmd.append("--use-spatial-rope")
            subprocess.run(eval_cmd, check=True)

        combined = {
            "lora_training": json.loads(lora_summary_path.read_text(encoding="utf-8")),
            "in_scene_heldout": json.loads(in_scene_path.read_text(encoding="utf-8")),
            "in_scene_long": json.loads(in_long_path.read_text(encoding="utf-8")),
            "unseen_scene_heldout": json.loads(unseen_path.read_text(encoding="utf-8")),
            "unseen_scene_long": json.loads(unseen_long_path.read_text(encoding="utf-8")),
        }
        out_path = CACHE_DIR / f"cross_scene_{sequence}_to_{eval_sequence}_s{steps}.json"
        rendered = json.dumps(combined, indent=2) + "\n"
        out_path.write_text(rendered, encoding="utf-8")
        cache_vol.commit()
        return rendered

    if mode == "multi-scene-se3":
        train_seqs = f"{sequence}:{max_frames + 100},freiburg1_room:0,freiburg1_desk:0"
        adapter_path = CACHE_DIR / f"lingbot_verified_lora_se3_r{rank}_s{steps}.pt"
        lora_summary_path = CACHE_DIR / f"lingbot_verified_lora_se3_r{rank}_s{steps}.json"
        in_scene_path = CACHE_DIR / f"tum_se3_in_{sequence}_{max_frames}.json"
        in_long_path = CACHE_DIR / f"tum_se3_in_long_{sequence}_{long_horizon_frames}.json"
        unseen_path = CACHE_DIR / f"tum_se3_unseen_{eval_sequence}_{max_frames}.json"
        unseen_long_path = (
            CACHE_DIR / f"tum_se3_unseen_long_{eval_sequence}_{long_horizon_frames}.json"
        )

        # 1. Multi-scene SE(3) (rotation + translation) stride-1 causal LoRA training
        subprocess.run(
            [
                "python",
                "/workspace/scripts/finetune_lingbot_lora.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequences",
                train_seqs,
                "--data-root",
                str(TUM_DIR),
                "--steps",
                str(steps),
                "--rank",
                str(rank),
                "--lr",
                "8e-5",
                "--weight-decay",
                "0.05",
                "--s-floor",
                "0.25",
                "--rot-weight",
                "1.0",
                "--window-frames",
                "10",
                "--scale-frames",
                "2",
                "--chunk-stride",
                "1",
                "--device",
                "cuda",
                "--output-adapter",
                str(adapter_path),
                "--output-summary",
                str(lora_summary_path),
            ],
            check=True,
        )

        # 2. Evaluate on held-out in-scene AND 100% unseen `freiburg2_pioneer_slam` (400 & 1040 fr)
        for seq_name, frames_n, out_p, spatial_flag in [
            (sequence, max_frames, in_scene_path, False),
            (sequence, long_horizon_frames, in_long_path, True),
            (eval_sequence, max_frames, unseen_path, False),
            (eval_sequence, long_horizon_frames, unseen_long_path, True),
        ]:
            eval_cmd = [
                "python",
                "/workspace/scripts/eval_tum_rgbd.py",
                "--lingbot-repo",
                str(LINGBOT_REPO),
                "--checkpoint",
                str(CKPT_PATH),
                "--sequence",
                seq_name,
                "--data-root",
                str(TUM_DIR),
                "--start-frame",
                "0",
                "--max-frames",
                str(frames_n),
                "--lora-adapter",
                str(adapter_path),
                "--lora-rank",
                str(rank),
                "--device",
                "cuda",
                "--output",
                str(out_p),
            ]
            if spatial_flag:
                eval_cmd.append("--use-spatial-rope")
            subprocess.run(eval_cmd, check=True)

        combined = {
            "lora_training": json.loads(lora_summary_path.read_text(encoding="utf-8")),
            "in_scene_heldout": json.loads(in_scene_path.read_text(encoding="utf-8")),
            "in_scene_long": json.loads(in_long_path.read_text(encoding="utf-8")),
            "unseen_scene_heldout": json.loads(unseen_path.read_text(encoding="utf-8")),
            "unseen_scene_long": json.loads(unseen_long_path.read_text(encoding="utf-8")),
        }
        out_path = CACHE_DIR / f"multi_scene_se3_{eval_sequence}_s{steps}.json"
        rendered = json.dumps(combined, indent=2) + "\n"
        out_path.write_text(rendered, encoding="utf-8")
        cache_vol.commit()
        return rendered

    raise ValueError(
        f"Unsupported mode {mode!r}; expected 'audit', 'eval-tum', "
        "'finetune-lora', 'full-benchmark', 'cross-scene', or 'multi-scene-se3'."
    )


@app.local_entrypoint()
def main(
    mode: str = "audit",
    sequence: str = "freiburg3_long_office_household",
    eval_sequence: str = "freiburg2_pioneer_slam",
    max_frames: int = 400,
    steps: int = 150,
    rank: int = 16,
    use_spatial_rope: bool = False,
    long_horizon_frames: int = 1040,
    chunk_stride: int = 4,
) -> None:
    result = run_lingbot_job.remote(
        mode=mode,
        sequence=sequence,
        eval_sequence=eval_sequence,
        max_frames=max_frames,
        steps=steps,
        rank=rank,
        use_spatial_rope=use_spatial_rope,
        long_horizon_frames=long_horizon_frames,
        chunk_stride=chunk_stride,
    )
    print(result, end="")
