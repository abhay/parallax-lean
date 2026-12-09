from __future__ import annotations

from pathlib import Path

from archive import compute_niche, format_niche_key
from falsify_quadruped_parkour_mujoco import (
    benchmark_quadruped_parkour_ablation,
    simulate_quadruped_parkour_mujoco,
)
from gym_polish import CAMERA_SCREEN_HOOKS, POLISH_SPECS
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mujoco_quadruped_parkour_stone_ice_beats_blind_and_unpatched() -> None:
    rows = {r["config"]: r for r in benchmark_quadruped_parkour_ablation(n_episodes=8)}
    blind = rows["blind_fixed_trot_baseline"]
    unpatched = rows["unpatched_gct_no_ice_cone"]
    verified = rows["verified_parkour_seed"]

    assert blind["passed"] is False
    assert unpatched["passed"] is False
    assert verified["passed"] is True
    assert verified["canyon_clear_rate"] > blind["canyon_clear_rate"]
    assert verified["canyon_clear_rate"] > unpatched["canyon_clear_rate"]
    assert verified["mean_gap_drops"] < blind["mean_gap_drops"]
    assert verified["mean_gap_drops"] < unpatched["mean_gap_drops"]
    assert verified["mean_forward_x_m"] >= 3.20


def test_quadruped_parkour_extraction_niche_polish_camera_hooks_and_promotion() -> None:
    candidate_src = (REPO_ROOT / "QuadrupedParkourCandidate.lean").read_text(encoding="utf-8")
    cfg, mismatches = reconcile_sim_config(
        candidate_src,
        {
            "stone_margin": 0.0,
            "gap_reach_gain": 0.0,
            "mu_ice_floor": 0.65,
            "slip_cone_decay": 0.0,
            "ice_vel_scale": 1.0,
        },
        track="quadruped_parkour",
    )
    assert cfg["stone_margin"] > 0.02
    assert cfg["gap_reach_gain"] > 0.5
    assert cfg["mu_ice_floor"] <= 0.30
    assert cfg["slip_cone_decay"] >= 0.30
    assert any("stone_margin" in m for m in mismatches)
    assert any("mu_ice_floor" in m for m in mismatches)
    assert any("slip_cone_decay" in m for m in mismatches)

    res = simulate_quadruped_parkour_mujoco(cfg, n_episodes=8)
    assert res["passed"] is True
    niche = format_niche_key(
        compute_niche(cfg, res, track="quadruped_parkour"), track="quadruped_parkour"
    )
    assert niche.startswith("quadruped_parkour:")
    assert niche.endswith(":stone_ice")

    assert "quadruped_parkour" in POLISH_SPECS
    assert "quadruped_parkour" in CAMERA_SCREEN_HOOKS

    stripped = strip_candidate_wrapper(candidate_src)
    assert "namespace QuadrupedParkourCandidate" not in stripped
