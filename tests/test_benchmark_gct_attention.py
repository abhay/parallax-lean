from benchmark_gct_attention import (
    benchmark_anchor_scale_gradients,
    benchmark_causal_window_shift,
    benchmark_kv_scaling,
    benchmark_video_rope_loop_revisit,
    format_benchmarks_markdown,
    run_all_benchmarks,
)


def test_kv_scaling_shows_linear_growth_vs_constant_capped_kv() -> None:
    rows = benchmark_kv_scaling(horizons=(320, 10_000))
    assert rows[0]["gca_kv_tokens"] < rows[1]["gca_kv_tokens"]
    assert rows[0]["capped_kv_tokens"] == rows[1]["capped_kv_tokens"]
    assert rows[1]["kv_reduction_ratio"] > 3.5


def test_anchor_scale_gradients_explode_unfloored_and_stay_bounded_floored() -> None:
    rows = benchmark_anchor_scale_gradients(scales=(0.05, 1.0))
    small = rows[0]
    unit = rows[1]

    assert small["gct_l2_grad_norm"] > 19.5
    assert small["gct_mse_grad_norm"] > 395.0
    assert small["floored_l2_grad_norm"] <= 1.001
    assert small["floored_mse_grad_norm"] <= 1.001
    assert unit["mse_amplification_factor"] == 1.0


def test_causal_window_shift_reveals_leakage_and_zero_shift_when_aligned() -> None:
    res = benchmark_causal_window_shift(k_window=32)
    assert res["gct_bidir_vs_causal_rel_l2_shift"] > 0.3
    assert res["gct_leaked_future_attention_mass"] > 0.35
    assert res["gct_kl_divergence_nats"] > 0.3
    assert res["aligned_causal_rel_l2_shift"] == 0.0
    assert res["aligned_leaked_future_attention_mass"] == 0.0


def test_video_rope_dephases_on_long_loops_while_spatial_rope_stays_invariant() -> None:
    rows = benchmark_video_rope_loop_revisit(gaps=(0, 9000))
    at_zero, at_loop = rows[0], rows[1]

    assert at_zero["temporal_rope_cosine"] > 0.9
    assert at_loop["temporal_rope_cosine"] < 0.35
    assert at_loop["temporal_rope_revisit_attn"] < 0.2
    assert at_loop["spatial_rope_cosine"] == at_zero["spatial_rope_cosine"]
    assert at_loop["spatial_rope_revisit_attn"] == at_zero["spatial_rope_revisit_attn"]
    assert at_loop["spatial_rope_revisit_attn"] > 0.9


def test_run_all_benchmarks_renders_markdown_sections() -> None:
    md = format_benchmarks_markdown(run_all_benchmarks())
    for heading in ("Bug 1:", "Bug 2:", "Bug 3:", "Bug 4:"):
        assert heading in md
