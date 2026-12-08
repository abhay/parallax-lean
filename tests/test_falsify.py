import json
import subprocess
import sys
from pathlib import Path

import pytest

from falsify_gct import (
    run_adversarial_suite,
    run_red_team_search,
    simulate_gca_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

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


def test_continuous_parameters_smoothly_affect_ate_kv_and_score() -> None:
    # compact_bank_cap: larger cap increases KV/FLOPs while reducing loop-memory ATE loss
    small_cap = simulate_gca_trajectory({**FULL_FIX_CONFIG, "compact_bank_cap": 16})
    mid_cap = simulate_gca_trajectory({**FULL_FIX_CONFIG, "compact_bank_cap": 256})
    huge_cap = simulate_gca_trajectory({**FULL_FIX_CONFIG, "compact_bank_cap": 3000})
    assert small_cap["max_kv_tokens"] < mid_cap["max_kv_tokens"] < huge_cap["max_kv_tokens"]
    assert small_cap["flops_giga"] <= mid_cap["flops_giga"] < huge_cap["flops_giga"]
    assert small_cap["ate_meters"] > mid_cap["ate_meters"] > huge_cap["ate_meters"]
    assert mid_cap["score"] > huge_cap["score"]

    # anchor_refresh_ratio: too tight adds refresh seam drift; loose amplifies scale drift
    tight_refresh = simulate_gca_trajectory({**FULL_FIX_CONFIG, "anchor_refresh_ratio": 1.1})
    balanced_refresh = simulate_gca_trajectory({**FULL_FIX_CONFIG, "anchor_refresh_ratio": 1.5})
    loose_refresh = simulate_gca_trajectory({**FULL_FIX_CONFIG, "anchor_refresh_ratio": 8.0})
    assert tight_refresh["ate_meters"] > balanced_refresh["ate_meters"]
    assert loose_refresh["ate_meters"] > balanced_refresh["ate_meters"]
    assert balanced_refresh["score"] > loose_refresh["score"]

    # spatial_grid_cell_m: coarse cells degrade loop closure and eventually violate safety tube
    fine_grid = simulate_gca_trajectory({**FULL_FIX_CONFIG, "spatial_grid_cell_m": 0.5})
    coarse_grid = simulate_gca_trajectory({**FULL_FIX_CONFIG, "spatial_grid_cell_m": 4.0})
    broken_grid = simulate_gca_trajectory({**FULL_FIX_CONFIG, "spatial_grid_cell_m": 8.0})
    assert fine_grid["ate_meters"] < coarse_grid["ate_meters"] < broken_grid["ate_meters"]
    assert fine_grid["score"] > coarse_grid["score"] > 0.0
    assert broken_grid["passed"] is False

    # min_parallax_ratio: improves conditioning up to active-gait motion overhead tradeoff
    low_parallax = simulate_gca_trajectory({**FULL_FIX_CONFIG, "min_parallax_ratio": 0.001})
    tuned_parallax = simulate_gca_trajectory({**FULL_FIX_CONFIG, "min_parallax_ratio": 0.008})
    excess_parallax = simulate_gca_trajectory({**FULL_FIX_CONFIG, "min_parallax_ratio": 0.03})
    assert tuned_parallax["ate_meters"] < low_parallax["ate_meters"]
    assert tuned_parallax["ate_meters"] < excess_parallax["ate_meters"]
    assert tuned_parallax["score"] > low_parallax["score"]
    assert tuned_parallax["score"] > excess_parallax["score"]

    # causal_lag_frames: continuous bias growth with window mismatch lag
    lag_0 = simulate_gca_trajectory({**FULL_FIX_CONFIG, "causal_lag_frames": 0})
    lag_16 = simulate_gca_trajectory({**FULL_FIX_CONFIG, "causal_lag_frames": 16})
    lag_32 = simulate_gca_trajectory({**FULL_FIX_CONFIG, "causal_lag_frames": 32})
    assert lag_0["ate_meters"] < lag_16["ate_meters"] < lag_32["ate_meters"]
    assert lag_0["score"] > lag_16["score"] > lag_32["score"]

    # Score is also sensitive to efficiency (lower KV tokens / FLOPs improves score)
    compact_win = simulate_gca_trajectory(
        {**FULL_FIX_CONFIG, "k_window": 32, "compact_bank_cap": 64}
    )
    wide_win = simulate_gca_trajectory({**FULL_FIX_CONFIG, "k_window": 96, "compact_bank_cap": 64})
    assert compact_win["max_kv_tokens"] < wide_win["max_kv_tokens"]
    assert compact_win["score"] > wide_win["score"]


def test_red_team_search_passes_robust_and_catches_brittle_counterexample() -> None:
    robust = run_red_team_search(FULL_FIX_CONFIG)
    assert robust["passed"] is True
    assert robust["score"] > 0.0
    assert robust["counterexamples_found"] == 0
    assert robust["ate_meters"] < 1.5
    assert robust["worst_case"]["near_wall_depth"] > 0.0
    assert robust["worst_case"]["courtyard_depth"] > 0.0
    assert robust["worst_case"]["velocity_scale"] > 0.0

    # Without active parallax control, candidate passes nominal yet fails Red-Team corners
    brittle_cfg = {**FULL_FIX_CONFIG, "min_parallax_ctrl": False}
    nominal = simulate_gca_trajectory(brittle_cfg)
    assert nominal["passed"] is True

    red_team = run_red_team_search(brittle_cfg)
    assert red_team["passed"] is False
    assert red_team["score"] == 0.0
    assert red_team["counterexamples_found"] > 0
    assert red_team["ate_meters"] >= 1.5

    # Feeding the discovered worst-case corner back into simulate_gca_trajectory reproduces failure
    replay = simulate_gca_trajectory({**brittle_cfg, **red_team["worst_case"]})
    assert replay["passed"] is False
    assert replay["ate_meters"] == pytest.approx(red_team["ate_meters"], abs=1e-3)


@pytest.mark.parametrize(
    ("flag", "expected_key"),
    [
        (None, "ate_meters"),
        ("--adversarial", "scenarios"),
        ("--red-team", "worst_case"),
    ],
)
def test_cli_flags_emit_valid_json(flag: str | None, expected_key: str) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "falsify_gct.py")]
    if flag is not None:
        cmd.append(flag)
    cmd.append(json.dumps(FULL_FIX_CONFIG))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout.strip())
    assert payload["passed"] is True
    assert expected_key in payload
