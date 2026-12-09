"""Batched multi-camera vision encoder and bounded-staleness embedding cache.

Implements the edge-inference optimizations formalized in `Axioms/InferenceCache.lean`:
  1. `batched_multicam_encoder_equiv`: stacks N independent camera views into a
     single `[N, ...]` forward pass with an explicit numerical parity check
     against sequential execution (catching cross-batch leakage bugs).
  2. `cached_embedding_staleness_bound` & `cached_embedding_max_skip_safe`:
     reuses cached per-camera embeddings on control ticks with no new camera
     frame while enforcing the Lean-certified Lipschitz staleness cap `K_skip`.
  3. `embedding_cache_amortized_latency`: micro-profiler comparing sequential,
     batched-every-tick, and batched-plus-cache execution modes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EmbeddingStalenessBudget:
    """Lipschitz staleness budget matching `InferenceCache.cached_embedding_max_skip_safe`."""

    lipschitz_enc: float
    v_max_mps: float
    dt_ctrl_s: float
    eps_stale: float

    def __post_init__(self) -> None:
        if self.lipschitz_enc < 0.0:
            raise ValueError("lipschitz_enc must be non-negative")
        if self.v_max_mps < 0.0:
            raise ValueError("v_max_mps must be non-negative")
        if self.dt_ctrl_s <= 0.0:
            raise ValueError("dt_ctrl_s must be strictly positive")
        if self.eps_stale < 0.0:
            raise ValueError("eps_stale must be non-negative")

    def staleness_bound(self, skip_ticks: int) -> float:
        if skip_ticks < 0:
            raise ValueError("skip_ticks must be non-negative")
        return self.lipschitz_enc * self.v_max_mps * (skip_ticks * self.dt_ctrl_s)

    def max_safe_skip_ticks(self) -> int:
        """Largest `K_skip` satisfying `L_enc * v_max * (K_skip * dt_ctrl) <= eps_stale`."""
        rate_per_tick = self.lipschitz_enc * self.v_max_mps * self.dt_ctrl_s
        if rate_per_tick <= 0.0:
            return 10**9
        return max(0, int(math.floor(self.eps_stale / rate_per_tick + 1e-12)))

    def is_skip_safe(self, skip_ticks: int) -> bool:
        return self.staleness_bound(skip_ticks) <= self.eps_stale + 1e-12


@dataclass(frozen=True)
class MultiCamCacheResult:
    """Per-tick result returned by `BatchedMultiCamEncoderCache.encode_views`."""

    embeddings: np.ndarray
    recomputed_mask: np.ndarray
    stale_ticks: np.ndarray
    stale_expired_mask: np.ndarray
    max_staleness_bound: float
    full_cache_hit: bool


def verify_batch_equivalence(
    encode_batch: Callable[[np.ndarray], np.ndarray],
    sample_frames: Sequence[np.ndarray],
    *,
    atol: float = 1e-4,
) -> float:
    """Verify `[N, ...]` batched execution matches N sequential calls within `atol`.

    Raises `ValueError` if cross-batch coupling (e.g., training-mode BatchNorm or
    wrong normalization axis) causes batched outputs to diverge from sequential ones.
    """
    if len(sample_frames) == 0:
        raise ValueError("sample_frames must be non-empty")
    stacked = np.stack([np.asarray(f) for f in sample_frames], axis=0)
    batched_out = np.asarray(encode_batch(stacked), dtype=np.float64)
    seq_outs = [
        np.asarray(encode_batch(np.asarray(f)[None, ...]), dtype=np.float64)[0]
        for f in sample_frames
    ]
    seq_stacked = np.stack(seq_outs, axis=0)
    if batched_out.shape != seq_stacked.shape:
        raise ValueError(
            f"Batched output shape {batched_out.shape} != sequential shape {seq_stacked.shape}"
        )
    max_abs_diff = float(np.max(np.abs(batched_out - seq_stacked)))
    if max_abs_diff > atol:
        raise ValueError(
            f"Batched encoder diverged from sequential: diff={max_abs_diff:.3e} > {atol:.3e}"
        )
    return max_abs_diff


class BatchedMultiCamEncoderCache:
    """Batches dirty camera views into one encoder pass and caches embeddings between frames."""

    def __init__(
        self,
        encode_batch: Callable[[np.ndarray], np.ndarray],
        *,
        n_cameras: int,
        staleness_budget: EmbeddingStalenessBudget | None = None,
    ) -> None:
        if n_cameras < 1:
            raise ValueError("n_cameras must be >= 1")
        self._encode_batch = encode_batch
        self.n_cameras = int(n_cameras)
        self.staleness_budget = staleness_budget
        self._max_skip = (
            None if staleness_budget is None else staleness_budget.max_safe_skip_ticks()
        )

        self._cached_seq_ids: list[int | None] = [None] * self.n_cameras
        self._cached_embs: list[np.ndarray | None] = [None] * self.n_cameras
        self._last_refresh_tick: list[int] = [-1] * self.n_cameras

        self.ticks_total: int = 0
        self.encoder_calls: int = 0
        self.frames_encoded: int = 0
        self.full_cache_hits: int = 0
        self.stale_expirations: int = 0

    @classmethod
    def from_onnx(
        cls,
        model_path: str | Path,
        *,
        n_cameras: int,
        staleness_budget: EmbeddingStalenessBudget | None = None,
        input_name: str | None = None,
        output_name: str | None = None,
        providers: list[str] | None = None,
    ) -> BatchedMultiCamEncoderCache:
        """Create a batched multi-camera cache backed by an ONNX Runtime / TensorRT session."""
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for BatchedMultiCamEncoderCache.from_onnx()"
            ) from exc
        sess = ort.InferenceSession(
            str(model_path), providers=providers or ["CPUExecutionProvider"]
        )
        in_name = input_name or sess.get_inputs()[0].name
        out_name = output_name or sess.get_outputs()[0].name

        def _run_batch(batch: np.ndarray) -> np.ndarray:
            out = sess.run([out_name], {in_name: np.asarray(batch, dtype=np.float32)})[0]
            return np.asarray(out, dtype=np.float32)

        return cls(_run_batch, n_cameras=n_cameras, staleness_budget=staleness_budget)

    def reset(self) -> None:
        self._cached_seq_ids = [None] * self.n_cameras
        self._cached_embs = [None] * self.n_cameras
        self._last_refresh_tick = [-1] * self.n_cameras
        self.ticks_total = 0
        self.encoder_calls = 0
        self.frames_encoded = 0
        self.full_cache_hits = 0
        self.stale_expirations = 0

    @property
    def cache_hit_rate(self) -> float:
        return self.full_cache_hits / max(1, self.ticks_total)

    def encode_views(
        self,
        frames: Sequence[np.ndarray],
        frame_seq_ids: Sequence[int],
        *,
        force_refresh: bool = False,
    ) -> MultiCamCacheResult:
        """Return `[N, ...]` camera embeddings, batching only dirty views in one forward pass."""
        if len(frames) != self.n_cameras or len(frame_seq_ids) != self.n_cameras:
            raise ValueError(f"Expected {self.n_cameras} camera frames and sequence IDs")

        tick = self.ticks_total
        self.ticks_total += 1

        dirty_indices: list[int] = []
        stale_expired = np.zeros(self.n_cameras, dtype=bool)
        for cam_i in range(self.n_cameras):
            seq_id = int(frame_seq_ids[cam_i])
            cached_emb = self._cached_embs[cam_i]
            cached_seq = self._cached_seq_ids[cam_i]
            age = (
                tick - self._last_refresh_tick[cam_i] if self._last_refresh_tick[cam_i] >= 0 else 0
            )
            expired = cached_emb is not None and self._max_skip is not None and age > self._max_skip
            if expired:
                stale_expired[cam_i] = True
                self.stale_expirations += 1
            if force_refresh or cached_emb is None or cached_seq != seq_id or expired:
                dirty_indices.append(cam_i)

        recomputed = np.zeros(self.n_cameras, dtype=bool)
        if dirty_indices:
            batch = np.stack([np.asarray(frames[i]) for i in dirty_indices], axis=0)
            batch_embs = np.asarray(self._encode_batch(batch))
            if batch_embs.shape[0] != len(dirty_indices):
                raise ValueError(
                    f"Encoder returned batch size {batch_embs.shape[0]} != {len(dirty_indices)}"
                )
            self.encoder_calls += 1
            self.frames_encoded += len(dirty_indices)
            for out_idx, cam_i in enumerate(dirty_indices):
                self._cached_embs[cam_i] = batch_embs[out_idx].copy()
                self._cached_seq_ids[cam_i] = int(frame_seq_ids[cam_i])
                self._last_refresh_tick[cam_i] = tick
                recomputed[cam_i] = True
        else:
            self.full_cache_hits += 1

        stale_ticks = np.array(
            [tick - self._last_refresh_tick[i] for i in range(self.n_cameras)], dtype=np.int64
        )
        max_bound = (
            0.0
            if self.staleness_budget is None
            else self.staleness_budget.staleness_bound(int(np.max(stale_ticks)))
        )
        stacked_embs = np.stack([emb for emb in self._cached_embs if emb is not None], axis=0)
        return MultiCamCacheResult(
            embeddings=stacked_embs,
            recomputed_mask=recomputed,
            stale_ticks=stale_ticks,
            stale_expired_mask=stale_expired,
            max_staleness_bound=max_bound,
            full_cache_hit=len(dirty_indices) == 0,
        )


@dataclass(frozen=True)
class MultiCamProfileReport:
    """Latency and compute comparison across sequential, batched, and batched+cached modes."""

    n_ticks: int
    n_cameras: int
    sequential_calls: int
    batched_calls: int
    cached_calls: int
    sequential_mean_ms: float
    batched_mean_ms: float
    cached_mean_ms: float
    batched_p95_ms: float
    cached_p95_ms: float
    cache_hit_rate: float
    batch_speedup_vs_seq: float
    cached_speedup_vs_seq: float
    cached_speedup_vs_batched: float
    batch_parity_max_diff: float
    peak_stale_ticks: int
    stale_expirations: int


def profile_multicam_cache(
    encode_batch: Callable[[np.ndarray], np.ndarray],
    frame_stream: Sequence[Sequence[np.ndarray]],
    seq_id_stream: Sequence[Sequence[int]],
    *,
    staleness_budget: EmbeddingStalenessBudget | None = None,
    parity_atol: float = 1e-4,
) -> MultiCamProfileReport:
    """Benchmark sequential vs. N-cam batched vs. batched + frame-reuse caching."""
    n_ticks = len(frame_stream)
    if n_ticks == 0 or len(seq_id_stream) != n_ticks:
        raise ValueError("frame_stream and seq_id_stream must have identical non-zero length")
    n_cameras = len(frame_stream[0])
    parity_diff = verify_batch_equivalence(encode_batch, frame_stream[0], atol=parity_atol)

    # 1. Sequential per-camera calls every tick.
    seq_ms: list[float] = []
    seq_calls = 0
    for frames in frame_stream:
        t0 = time.perf_counter()
        for f in frames:
            _ = encode_batch(np.asarray(f)[None, ...])
            seq_calls += 1
        seq_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Batched N-camera pass every tick (no frame reuse).
    batched_ms: list[float] = []
    batched_calls = 0
    for frames in frame_stream:
        t0 = time.perf_counter()
        _ = encode_batch(np.stack([np.asarray(f) for f in frames], axis=0))
        batched_calls += 1
        batched_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Batched + cached embedding reuse on ticks with no new camera frame.
    cache = BatchedMultiCamEncoderCache(
        encode_batch, n_cameras=n_cameras, staleness_budget=staleness_budget
    )
    cached_ms: list[float] = []
    peak_stale = 0
    for frames, seq_ids in zip(frame_stream, seq_id_stream, strict=True):
        t0 = time.perf_counter()
        res = cache.encode_views(frames, seq_ids)
        cached_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_stale = max(peak_stale, int(np.max(res.stale_ticks)))

    seq_mean = float(np.mean(seq_ms))
    bat_mean = float(np.mean(batched_ms))
    cac_mean = float(np.mean(cached_ms))
    return MultiCamProfileReport(
        n_ticks=n_ticks,
        n_cameras=n_cameras,
        sequential_calls=seq_calls,
        batched_calls=batched_calls,
        cached_calls=cache.encoder_calls,
        sequential_mean_ms=seq_mean,
        batched_mean_ms=bat_mean,
        cached_mean_ms=cac_mean,
        batched_p95_ms=float(np.percentile(batched_ms, 95)),
        cached_p95_ms=float(np.percentile(cached_ms, 95)),
        cache_hit_rate=cache.cache_hit_rate,
        batch_speedup_vs_seq=seq_mean / max(1e-9, bat_mean),
        cached_speedup_vs_seq=seq_mean / max(1e-9, cac_mean),
        cached_speedup_vs_batched=bat_mean / max(1e-9, cac_mean),
        batch_parity_max_diff=parity_diff,
        peak_stale_ticks=peak_stale,
        stale_expirations=cache.stale_expirations,
    )
