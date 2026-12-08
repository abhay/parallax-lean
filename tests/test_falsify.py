import pytest

from falsify_gct import run_adversarial_suite, simulate_gca_trajectory

FULL_FIX_CONFIG = {
    "use_spatial_rope": True,
    "use_anchor_refresh": True,
    "min_parallax_ctrl": True,
    "causal_window_align": True,
    "bounded_memory": True,
}


def test_baseline_gct_is_falsified() -> None:
    result = simulate_gca_trajectory({})
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert result["ate_meters"] > 1.5
    assert result["max_kv_tokens"] >= 60_000


def test_full_mechanism_composition_passes_nominal_and_adversarial() -> None:
    nominal = simulate_gca_trajectory(FULL_FIX_CONFIG)
    assert nominal["passed"] is True
    assert nominal["score"] > 0.0
    assert nominal["ate_meters"] < 1.5
    assert nominal["max_kv_tokens"] < 60_000

    adv = run_adversarial_suite(FULL_FIX_CONFIG)
    assert adv["passed"] is True
    assert all(s["passed"] for s in adv["scenarios"].values())


@pytest.mark.parametrize(
    "disabled_flag",
    [
        "bounded_memory",
        "use_anchor_refresh",
        "use_spatial_rope",
    ],
)
def test_ablating_critical_mechanism_falsifies_candidate(disabled_flag: str) -> None:
    ablated = {**FULL_FIX_CONFIG, disabled_flag: False}
    result = simulate_gca_trajectory(ablated)
    assert result["passed"] is False
    assert result["score"] == 0.0
