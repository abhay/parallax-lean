from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from archive import MAPElitesArchive
from gym_polish import (
    apply_camera_screen_gate,
    patch_lean_real_defs,
    polish_verified_candidate,
    should_trigger_camera_screen,
)
from lean_extract import reconcile_sim_config
from orchestrator import parse_args

LEAN_FIXTURE = """\
import Axioms.Quadruped3D

namespace QuadrupedClimbCandidate
def stance_pd_scale : ℝ := 0.55 -- stance compliance
def k_climb_pitch : ℝ := 0.30
def edge_avoid_margin : ℝ := 0.032
def grf_fn_ratio : ℝ := 0.78
def kp_hip : ℝ := 76.0
theorem keep_me : (0 : ℝ) ≤ stance_pd_scale := by norm_num [stance_pd_scale]
end QuadrupedClimbCandidate
"""


def test_patch_lean_real_defs_preserves_theorems_and_reconciles() -> None:
    patched, names = patch_lean_real_defs(
        LEAN_FIXTURE,
        {
            "stance_pd_scale": 0.42,
            "edge_avoid_margin": 0.0005,
            "kp_hip": 80.0,
        },
    )
    assert names == ["edge_avoid_margin", "kp_hip", "stance_pd_scale"]
    assert "-- stance compliance" in patched
    assert "theorem keep_me" in patched
    assert "e-" not in patched.lower()

    reconciled, mismatches = reconcile_sim_config(
        patched,
        {"stance_pd_scale": 0.55, "edge_avoid_margin": 0.032, "kp_hip": 76.0},
        track="quadruped_climb",
    )
    assert reconciled["stance_pd_scale"] == 0.42
    assert reconciled["edge_avoid_margin"] == 0.0005
    assert reconciled["kp_hip"] == 80.0
    assert len(mismatches) == 3


def test_polish_verified_candidate_improves_and_enforces_lean_soundness() -> None:
    base_cfg = {
        "stance_pd_scale": 0.55,
        "k_climb_pitch": 0.30,
        "edge_avoid_margin": 0.032,
        "grf_fn_ratio": 0.78,
        "kp_hip": 76.0,
    }
    base_res = {"passed": True, "score": 180.0}

    async def quadratic_sim(cfg: dict[str, Any]) -> dict[str, Any]:
        # Unique optimum near stance_pd_scale=0.45, k_climb_pitch=0.42
        loss = (
            400.0 * (float(cfg["stance_pd_scale"]) - 0.45) ** 2
            + 200.0 * (float(cfg["k_climb_pitch"]) - 0.42) ** 2
        )
        return {"passed": True, "score": round(210.0 - loss, 2)}

    async def always_ok(_src: str) -> tuple[bool, str]:
        return True, ""

    async def reject_all(_src: str) -> tuple[bool, str]:
        return False, "norm_num failed"

    ok_res = asyncio.run(
        polish_verified_candidate(
            lean_code=LEAN_FIXTURE,
            sim_config=base_cfg,
            sim_result=base_res,
            track="quadruped_climb",
            sim_fn=quadratic_sim,
            lean_check_fn=always_ok,
            budget=10,
            seed=7,
        )
    )
    assert ok_res.improved is True
    assert ok_res.delta_score > 0.5
    assert ok_res.lean_rechecks == 1
    assert ok_res.evals <= 10
    extracted, _ = reconcile_sim_config(ok_res.lean_code, {}, track="quadruped_climb")
    for key, val in ok_res.patched_params.items():
        assert extracted[key] == val

    # TCB soundness: if Lean rejects every patched checkpoint, polish must roll back cleanly
    rolled_back = asyncio.run(
        polish_verified_candidate(
            lean_code=LEAN_FIXTURE,
            sim_config=base_cfg,
            sim_result=base_res,
            track="quadruped_climb",
            sim_fn=quadratic_sim,
            lean_check_fn=reject_all,
            budget=10,
            seed=7,
        )
    )
    assert rolled_back.improved is False
    assert rolled_back.lean_code == LEAN_FIXTURE
    assert rolled_back.sim_config == base_cfg
    assert rolled_back.sim_result == base_res
    assert rolled_back.lean_rechecks >= 1


def test_camera_screen_trigger_and_overfitter_gate(tmp_path: Path) -> None:
    archive = MAPElitesArchive(tmp_path / "archive.db")
    cfg = {
        "s_floor": 2.0,
        "use_spatial_rope": 1.0,
        "use_grf_cone_proj": 1.0,
        "h_trot_max": 0.09,
        "grf_mu_est": 0.44,
    }
    elite_res = {
        "passed": True,
        "score": 205.0,
        "survival_rate": 1.0,
        "ledge_climb_rate": 1.0,
        "mean_forward_x_m": 3.4,
        "mean_cot": 1.40,
        "mean_crawl_frac": 0.60,
    }

    # Unoccupied vision niche triggers; non-vision track does not
    run_unocc, niche = should_trigger_camera_screen(
        archive, cfg, elite_res, track="quadruped_climb"
    )
    assert run_unocc is True
    assert niche == "quadruped_climb:agile:climber:grf_crawl"
    run_gct, _ = should_trigger_camera_screen(
        archive, {}, {"passed": True, "score": 90.0}, track="gct"
    )
    assert run_gct is False

    # Seed archive elite, then verify sub-threshold candidates skip while contenders trigger
    archive.upsert(
        step_id=1,
        hypothesis="seed",
        lean_code=LEAN_FIXTURE,
        sim_config=cfg,
        sim_result=elite_res,
        track="quadruped_climb",
    )
    weak_res = {**elite_res, "score": 180.0}
    contender_res = {**elite_res, "score": 212.0}
    assert should_trigger_camera_screen(archive, cfg, weak_res, track="quadruped_climb")[0] is False
    assert (
        should_trigger_camera_screen(archive, cfg, contender_res, track="quadruped_climb")[0]
        is True
    )

    # Analytic overfitter failing live camera screen is blocked from displacing archive elite
    blocked_res, cam_ok = apply_camera_screen_gate(
        contender_res,
        {"passed": False, "survival_rate": 0.83, "ledge_climb_rate": 0.50, "mean_cot": 2.40},
    )
    assert cam_ok is False
    assert blocked_res["passed"] is False
    assert blocked_res["score"] == 45.0
    assert blocked_res["analytic_score"] == 212.0
    archived, _ = archive.upsert(
        step_id=2,
        hypothesis="overfitter",
        lean_code=LEAN_FIXTURE,
        sim_config=cfg,
        sim_result=blocked_res,
        track="quadruped_climb",
    )
    assert archived is False

    # Passing camera screen and graceful headless-skip preserve passing status
    passed_res, cam_pass = apply_camera_screen_gate(
        contender_res, {"passed": True, "survival_rate": 1.0, "ledge_climb_rate": 1.0}
    )
    assert cam_pass is True
    assert passed_res["passed"] is True
    assert passed_res["score"] == 212.0

    skipped_res, cam_skip_ok = apply_camera_screen_gate(
        contender_res, {"skipped": True, "error": "CGLError: invalid pixel format"}
    )
    assert cam_skip_ok is True
    assert skipped_res["passed"] is True


def test_orchestrator_cli_parses_polish_and_camera_screen_flags() -> None:
    args = parse_args(
        [
            "--track",
            "quadruped_climb",
            "--polish",
            "--polish-budget",
            "10",
            "--camera-screen",
            "--camera-episodes",
            "6",
        ]
    )
    assert args.polish is True
    assert args.polish_budget == 10
    assert args.camera_screen is True
    assert args.camera_episodes == 6
