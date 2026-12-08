"""1-command Modal CUDA GPU runner for `Robbyant/lingbot-map` audit, TUM-RGBD eval, and LoRA.

Runs `scripts/audit_lingbot_gpu.py`, `scripts/eval_tum_rgbd.py`, or
`scripts/finetune_lingbot_lora.py` on a Modal H100/A100 GPU with a persistent
Volume caching the 4.63 GB `Robbyant/lingbot-map` checkpoint and TUM-RGBD data.

Examples:
    modal run scripts/modal_lingbot_gpu.py --mode audit
    modal run scripts/modal_lingbot_gpu.py --mode eval-tum --max-frames 1500
    modal run scripts/modal_lingbot_gpu.py --mode finetune-lora --steps 2000
"""

from __future__ import annotations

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
    )
    .add_local_file(REPO_ROOT / "lingbot_verified_patch.py", "/workspace/lingbot_verified_patch.py")
    .add_local_dir(REPO_ROOT / "scripts", "/workspace/scripts")
)

CACHE_DIR = Path("/cache")
LINGBOT_REPO = CACHE_DIR / "lingbot-map"
CKPT_PATH = CACHE_DIR / "checkpoint.pt"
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
            filename="checkpoint.pt",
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
    max_frames: int = 1500,
    steps: int = 2000,
    rank: int = 16,
    use_spatial_rope: bool = False,
) -> str:
    """Execute audit, TUM-RGBD evaluation, or frozen-backbone LoRA fine-tuning on H100."""
    need_ckpt = mode in ("eval-tum", "finetune-lora")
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
        out_path = CACHE_DIR / f"tum_ab_{sequence}.json"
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
            "--steps",
            str(steps),
            "--rank",
            str(rank),
            "--device",
            "cuda",
            "--output-adapter",
            str(adapter_path),
        ]
        subprocess.run(cmd, check=True)
        cache_vol.commit()
        return f"Saved LoRA adapter to Modal volume at {adapter_path}\n"

    raise ValueError(
        f"Unsupported mode {mode!r}; expected 'audit', 'eval-tum', or 'finetune-lora'."
    )


@app.local_entrypoint()
def main(
    mode: str = "audit",
    sequence: str = "freiburg3_long_office_household",
    max_frames: int = 1500,
    steps: int = 2000,
    rank: int = 16,
    use_spatial_rope: bool = False,
) -> None:
    result = run_lingbot_job.remote(
        mode=mode,
        sequence=sequence,
        max_frames=max_frames,
        steps=steps,
        rank=rank,
        use_spatial_rope=use_spatial_rope,
    )
    print(result, end="")
