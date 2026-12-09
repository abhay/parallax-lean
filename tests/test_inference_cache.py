"""Contract tests for BatchedMultiCamEncoderCache and staleness bounds."""

from __future__ import annotations

import time

import numpy as np
import pytest

from multicam_inference_cache import (
    BatchedMultiCamEncoderCache,
    EmbeddingStalenessBudget,
    profile_multicam_cache,
    verify_batch_equivalence,
)


def _linear_encoder(w: np.ndarray) -> callable:
    def _encode(batch: np.ndarray) -> np.ndarray:
        flat = batch.reshape(batch.shape[0], -1)
        return np.tanh(flat @ w)

    return _encode


def test_verify_batch_equivalence_passes_clean_encoder_and_catches_cross_batch_leakage() -> None:
    """Protects `batched_multicam_encoder_equiv`: rejects buggy cross-batch normalization."""
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.25, size=(16, 8))
    frames = [rng.normal(0.0, 1.0, size=(4, 4)).astype(np.float32) for _ in range(3)]

    diff = verify_batch_equivalence(_linear_encoder(w), frames, atol=1e-6)
    assert diff < 1e-6

    # Buggy encoder that leaks batch mean across cameras must be rejected.
    def leaky_encoder(batch: np.ndarray) -> np.ndarray:
        flat = batch.reshape(batch.shape[0], -1)
        return np.tanh((flat - np.mean(flat, axis=0, keepdims=True)) @ w)

    with pytest.raises(ValueError, match="diverged from sequential"):
        verify_batch_equivalence(leaky_encoder, frames, atol=1e-4)


def test_embedding_cache_reuses_unchanged_frames_and_enforces_staleness_cap() -> None:
    """Protects `cached_embedding_max_skip_safe`: skips unchanged ticks, refreshes past K_skip."""
    rng = np.random.default_rng(11)
    w = rng.normal(0.0, 0.2, size=(16, 6))
    budget = EmbeddingStalenessBudget(
        lipschitz_enc=2.0,
        v_max_mps=1.0,
        dt_ctrl_s=0.02,
        eps_stale=0.10,  # K_skip = floor(0.10 / (2 * 1 * 0.02)) = 2
    )
    assert budget.max_safe_skip_ticks() == 2

    cache = BatchedMultiCamEncoderCache(_linear_encoder(w), n_cameras=3, staleness_budget=budget)
    f0 = [rng.normal(size=(4, 4)).astype(np.float32) for _ in range(3)]

    # Tick 0: cold cache -> all 3 cameras batched in 1 call.
    r0 = cache.encode_views(f0, [10, 10, 10])
    assert not r0.full_cache_hit
    assert cache.encoder_calls == 1
    assert np.all(r0.recomputed_mask)

    # Ticks 1 & 2: same seq IDs, age <= K_skip (2) -> pure cache hits (0 encoder calls).
    r1 = cache.encode_views(f0, [10, 10, 10])
    r2 = cache.encode_views(f0, [10, 10, 10])
    assert r1.full_cache_hit and r2.full_cache_hit
    assert cache.encoder_calls == 1
    assert r2.max_staleness_bound <= budget.eps_stale + 1e-12
    np.testing.assert_array_equal(r2.embeddings, r0.embeddings)

    # Tick 3: camera frames still stalled (age = 3 > K_skip = 2) -> staleness guard forces refresh.
    r3 = cache.encode_views(f0, [10, 10, 10])
    assert not r3.full_cache_hit
    assert np.all(r3.stale_expired_mask)
    assert cache.encoder_calls == 2
    assert cache.stale_expirations == 3


def test_multicam_profiler_measures_amortized_call_and_latency_reduction() -> None:
    """Protects `embedding_cache_amortized_latency`: batched+cache cuts calls and latency."""
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.2, size=(16, 8))
    enc = _linear_encoder(w)

    # Simulate fixed kernel launch overhead so batching + caching show real wall-clock savings.
    def timed_enc(batch: np.ndarray) -> np.ndarray:
        time.sleep(0.0004)
        return enc(batch)

    n_ticks = 16
    frames_pool = [[rng.normal(size=(4, 4)).astype(np.float32) for _ in range(3)] for _ in range(4)]
    # New depth frames arrive every 4th control tick (e.g., 12.5 Hz depth on 50 Hz control).
    frame_stream = [frames_pool[t // 4] for t in range(n_ticks)]
    seq_stream = [[t // 4, t // 4, t // 4] for t in range(n_ticks)]
    budget = EmbeddingStalenessBudget(
        lipschitz_enc=1.5, v_max_mps=1.0, dt_ctrl_s=0.02, eps_stale=0.15
    )

    report = profile_multicam_cache(timed_enc, frame_stream, seq_stream, staleness_budget=budget)
    assert report.sequential_calls == 3 * n_ticks
    assert report.batched_calls == n_ticks
    assert report.cached_calls == 4
    assert report.cache_hit_rate == pytest.approx(12 / 16)
    assert report.batch_parity_max_diff < 1e-6
    assert report.cached_mean_ms < report.batched_mean_ms < report.sequential_mean_ms
    assert report.stale_expirations == 0
