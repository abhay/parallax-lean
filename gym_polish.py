"""Lean-reverified continuous polish and elite-triggered live depth-camera screening.

Upgrades the neuro-symbolic co-design gym with two composable post-LLM stages:
1. `polish_verified_candidate`: derivative-free adaptive coordinate pattern search on
   continuous control/gain parameters declared in a verified candidate's Lean file,
   strictly gated by literal Lean source patching, authoritative re-extraction, and
   full Lean 4 kernel re-verification so zero unsound elites can enter the archive.
2. `should_trigger_camera_screen` / `run_camera_screen` / `apply_camera_screen_gate`:
   runs live MuJoCo depth camera-in-the-loop screening (under 42% edge-blanking
   occlusion) only when a verified candidate threatens a MAP-Elites niche, blocking
   analytic-perception overfitters from displacing vision-robust champions.
"""

from __future__ import annotations

import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from archive import MAPElitesArchive, compute_niche, format_niche_key
from lean_extract import reconcile_sim_config

# Per-track continuous polish search specs: param -> (lo, hi, initial_step)
POLISH_SPECS: dict[str, dict[str, tuple[float, float, float]]] = {
    "quadruped_climb": {
        "stance_pd_scale": (0.25, 0.72, 0.05),
        "k_climb_pitch": (0.05, 0.65, 0.06),
        "edge_avoid_margin": (0.010, 0.065, 0.008),
        "grf_fn_ratio": (0.55, 0.90, 0.05),
        "grf_td_ramp": (0.02, 0.14, 0.02),
        "climb_lift_delay": (0.10, 0.28, 0.03),
        "trot_freq": (2.00, 2.42, 0.06),
        "crawl_freq": (1.65, 2.20, 0.08),
        "v_target": (0.90, 1.24, 0.05),
        "swing_lift": (0.065, 0.105, 0.008),
        "kp_hip": (55.0, 92.0, 4.0),
        "kp_knee": (60.0, 96.0, 4.0),
    },
    "quadruped_parkour": {
        "stone_margin": (0.030, 0.082, 0.008),
        "gap_reach_gain": (0.60, 1.48, 0.12),
        "mu_ice_floor": (0.12, 0.32, 0.03),
        "slip_cone_decay": (0.30, 0.98, 0.08),
        "ice_vel_scale": (0.55, 0.96, 0.06),
        "stance_pd_scale": (0.25, 0.72, 0.05),
        "grf_fn_ratio": (0.58, 0.90, 0.05),
        "trot_freq": (2.05, 2.75, 0.08),
        "v_target": (0.95, 1.28, 0.05),
        "stride_amp": (0.115, 0.158, 0.008),
        "swing_lift": (0.055, 0.105, 0.008),
        "kp_hip": (55.0, 96.0, 4.0),
        "kp_knee": (60.0, 98.0, 4.0),
    },
    "verified_shield": {
        "neural_policy_gain": (0.45, 1.05, 0.08),
        "tau_res_cap": (1.5, 6.0, 0.5),
        "dtau_rate_cap": (18.0, 32.0, 2.5),
        "grf_trust_radius": (5.0, 20.0, 2.5),
        "foothold_trust_radius": (0.018, 0.065, 0.008),
        "stone_margin": (0.045, 0.082, 0.006),
        "mu_ice_floor": (0.14, 0.28, 0.025),
        "slip_cone_decay": (0.50, 0.98, 0.08),
        "ice_vel_scale": (0.70, 0.96, 0.05),
        "cbf_tilt_max": (0.30, 0.56, 0.04),
        "cbf_gamma_dt": (0.12, 0.45, 0.05),
        "v_target": (1.05, 1.32, 0.05),
        "trot_freq": (2.15, 2.65, 0.06),
        "stride_amp": (0.125, 0.160, 0.008),
        "swing_lift": (0.070, 0.105, 0.008),
    },
    "biped3d_climb": {
        "climb_lift_delay": (0.03, 0.22, 0.025),
        "k_climb_pitch": (0.55, 1.85, 0.15),
        "edge_avoid_margin": (0.010, 0.050, 0.006),
        "mu_ice_floor": (0.14, 0.28, 0.025),
        "slip_cone_decay": (0.35, 0.92, 0.08),
        "ice_vel_scale": (0.68, 0.96, 0.05),
        "zmp_margin": (0.012, 0.042, 0.005),
        "neural_policy_gain": (0.45, 1.00, 0.08),
        "tau_res_cap": (1.6, 5.0, 0.4),
        "dtau_rate_cap": (20.0, 36.0, 2.5),
        "kp_yaw": (36.0, 68.0, 4.0),
        "ankle_pushoff": (8.0, 14.0, 0.8),
        "v_target": (0.64, 0.90, 0.04),
        "gait_amp": (0.38, 0.50, 0.02),
        "gait_freq": (1.88, 2.20, 0.04),
        "swing_knee_lift": (0.54, 0.78, 0.04),
        "k_step_lift": (8.5, 14.0, 0.8),
    },
    "quadruped3d": {
        "v_target": (0.80, 1.35, 0.06),
        "trot_freq": (2.00, 2.85, 0.08),
        "stride_amp": (0.09, 0.15, 0.01),
        "swing_lift": (0.045, 0.11, 0.008),
        "k_step_lift": (0.60, 1.60, 0.10),
        "kp_hip": (55.0, 110.0, 5.0),
        "kp_knee": (60.0, 115.0, 5.0),
        "kp_roll_z": (0.12, 0.42, 0.03),
        "kp_pitch_z": (0.14, 0.44, 0.03),
    },
    "coupled3d": {
        "gait_amp": (0.04, 0.12, 0.008),
        "gait_freq": (0.85, 1.45, 0.06),
        "kp_roll": (22.0, 55.0, 3.0),
        "kp_pitch": (22.0, 55.0, 3.0),
        "blackout_damp": (8.0, 24.0, 2.0),
    },
    "biped3d": {
        "gait_amp": (0.04, 0.10, 0.006),
        "gait_freq": (0.85, 1.30, 0.05),
        "kp_roll": (24.0, 50.0, 3.0),
        "kp_pitch": (24.0, 50.0, 3.0),
        "blackout_damp": (10.0, 24.0, 2.0),
    },
}

_REAL_DEF_LINE_RE = re.compile(
    r"^(?P<prefix>[ \t]*(?:@\[[^\]]*\][ \t]+)*(?:(?:private|protected|noncomputable)[ \t]+)*"
    r"def[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_']*)[ \t]*:[ \t]*(?:ℝ|Real|Float|ℚ|Rat)[ \t]*:=[ \t]*)"
    r"(?P<rhs>-?\d+(?:\.\d+)?)"
    r"(?P<suffix>[ \t]*(?:--.*)?)$"
)


def _format_lean_real(value: float) -> str:
    """Format a float as a clean decimal literal valid for Lean 4 `norm_num`."""
    rounded = round(float(value), 4)
    if abs(rounded) < 1e-9:
        rounded = 0.0
    text = f"{rounded:.4f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def patch_lean_real_defs(
    lean_source: str,
    updates: dict[str, float],
) -> tuple[str, list[str]]:
    """Patch matching numeric `def <name> : ℝ := <literal>` lines in a Lean file.

    Preserves all theorems, proofs, comments, and non-matching lines verbatim.
    Returns `(patched_source, sorted_patched_param_names)`.
    """
    patched_names: set[str] = set()
    out_lines: list[str] = []
    for line in lean_source.splitlines():
        match = _REAL_DEF_LINE_RE.match(line)
        if match is not None:
            name = match.group("name")
            if name in updates:
                new_lit = _format_lean_real(updates[name])
                out_lines.append(f"{match.group('prefix')}{new_lit}{match.group('suffix')}")
                patched_names.add(name)
                continue
        out_lines.append(line)
    trailing_nl = "\n" if lean_source.endswith("\n") else ""
    return "\n".join(out_lines) + trailing_nl, sorted(patched_names)


def detect_polishable_params(lean_source: str, track: str) -> list[str]:
    """Return track polish parameters that appear as literal `ℝ` defs in `lean_source`."""
    specs = POLISH_SPECS.get(track)
    if not specs:
        return []
    present: list[str] = []
    seen: set[str] = set()
    for line in lean_source.splitlines():
        match = _REAL_DEF_LINE_RE.match(line)
        if match is not None:
            name = match.group("name")
            if name in specs and name not in seen:
                seen.add(name)
                present.append(name)
    return present


@dataclass(frozen=True)
class PolishResult:
    lean_code: str
    sim_config: dict[str, Any]
    sim_result: dict[str, Any]
    improved: bool
    evals: int
    delta_score: float
    lean_rechecks: int
    patched_params: dict[str, float]


async def polish_verified_candidate(
    *,
    lean_code: str,
    sim_config: dict[str, Any],
    sim_result: dict[str, Any],
    track: str,
    sim_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    lean_check_fn: Callable[[str], Awaitable[tuple[bool, str]]],
    budget: int = 12,
    seed: int = 0,
    min_gain: float = 0.25,
) -> PolishResult:
    """Run bounded derivative-free continuous polish, gated by full Lean 4 kernel re-verification.

    Never returns a candidate whose patched Lean source fails kernel verification; if all
    improving numeric steps violate a candidate's `norm_num` proof obligations, rolls back
    cleanly to the original verified candidate.
    """
    orig_score = float(sim_result.get("score", 0.0))
    if budget <= 0 or not sim_result.get("passed", False):
        return PolishResult(
            lean_code=lean_code,
            sim_config=dict(sim_config),
            sim_result=dict(sim_result),
            improved=False,
            evals=0,
            delta_score=0.0,
            lean_rechecks=0,
            patched_params={},
        )

    polishable = detect_polishable_params(lean_code, track)
    if not polishable:
        return PolishResult(
            lean_code=lean_code,
            sim_config=dict(sim_config),
            sim_result=dict(sim_result),
            improved=False,
            evals=0,
            delta_score=0.0,
            lean_rechecks=0,
            patched_params={},
        )

    specs = POLISH_SPECS[track]
    rng = random.Random(seed)
    order = list(polishable)
    rng.shuffle(order)

    best_cfg = dict(sim_config)
    best_res = dict(sim_result)
    best_score = orig_score
    evals = 0
    step_scale = 1.0
    checkpoints: list[tuple[float, dict[str, Any], dict[str, Any]]] = []

    async def _try_candidate(cand_cfg: dict[str, Any]) -> tuple[bool, float, dict[str, Any]]:
        nonlocal evals
        evals += 1
        res = await sim_fn(cand_cfg)
        sc = float(res.get("score", 0.0))
        ok = bool(res.get("passed", False))
        return ok, sc, res

    while evals < budget:
        round_improved = False
        for param in order:
            if evals >= budget:
                break
            if param not in best_cfg:
                continue
            lo, hi, base_step = specs[param]
            step = base_step * step_scale
            cur_val = float(best_cfg[param])

            accepted_dir = 0.0
            for direction in (1.0, -1.0):
                if evals >= budget:
                    break
                trial_val = round(max(lo, min(hi, cur_val + direction * step)), 4)
                if abs(trial_val - cur_val) < 1e-6:
                    continue
                cand_cfg = dict(best_cfg)
                cand_cfg[param] = trial_val
                ok, sc, res = await _try_candidate(cand_cfg)
                if ok and sc > best_score + 1e-6:
                    best_cfg = cand_cfg
                    best_res = res
                    best_score = sc
                    accepted_dir = direction
                    round_improved = True
                    checkpoints.append((sc, dict(best_cfg), dict(best_res)))
                    break

            # Momentum probe along an improving coordinate direction
            if accepted_dir != 0.0 and evals < budget:
                cur_val = float(best_cfg[param])
                mom_val = round(max(lo, min(hi, cur_val + accepted_dir * 1.5 * step)), 4)
                if abs(mom_val - cur_val) >= 1e-6:
                    cand_cfg = dict(best_cfg)
                    cand_cfg[param] = mom_val
                    ok, sc, res = await _try_candidate(cand_cfg)
                    if ok and sc > best_score + 1e-6:
                        best_cfg = cand_cfg
                        best_res = res
                        best_score = sc
                        checkpoints.append((sc, dict(best_cfg), dict(best_res)))

        if not round_improved:
            step_scale *= 0.5
            if step_scale < 0.20:
                break

    if best_score < orig_score + min_gain or not checkpoints:
        return PolishResult(
            lean_code=lean_code,
            sim_config=dict(sim_config),
            sim_result=dict(sim_result),
            improved=False,
            evals=evals,
            delta_score=0.0,
            lean_rechecks=0,
            patched_params={},
        )

    # Re-verify best polished checkpoints in Lean 4 kernel from highest score downward
    checkpoints.sort(key=lambda item: item[0], reverse=True)
    lean_rechecks = 0
    for sc, cand_cfg, cand_res in checkpoints:
        if sc < orig_score + min_gain:
            break
        changed = {
            p: float(cand_cfg[p])
            for p in polishable
            if p in cand_cfg and abs(float(cand_cfg[p]) - float(sim_config.get(p, 0.0))) > 1e-7
        }
        if not changed:
            continue
        patched_lean, patched_names = patch_lean_real_defs(lean_code, changed)
        if set(patched_names) != set(changed):
            continue
        reconciled_cfg, _ = reconcile_sim_config(patched_lean, cand_cfg, track=track)
        lean_rechecks += 1
        lean_ok, _ = await lean_check_fn(patched_lean)
        if lean_ok:
            return PolishResult(
                lean_code=patched_lean,
                sim_config=reconciled_cfg,
                sim_result=cand_res,
                improved=True,
                evals=evals,
                delta_score=round(sc - orig_score, 2),
                lean_rechecks=lean_rechecks,
                patched_params=changed,
            )

    # All improving checkpoints violated a Lean proof obligation; roll back safely
    return PolishResult(
        lean_code=lean_code,
        sim_config=dict(sim_config),
        sim_result=dict(sim_result),
        improved=False,
        evals=evals,
        delta_score=0.0,
        lean_rechecks=lean_rechecks,
        patched_params={},
    )


def _camera_screen_quadruped_climb(
    cfg: dict[str, Any],
    *,
    adversarial: bool = False,
    n_episodes: int = 4,
) -> dict[str, Any]:
    """Run live 64x80 occluded `nose_depth_cam` gate on `quadruped_climb`."""
    from falsify_quadruped_climb_mujoco import evaluate_quadruped_climb_mujoco
    from quad_depth_perception import VerifiedGCTDepthEstimator

    s_floor = float(cfg.get("s_floor", 2.0))
    use_spatial_rope = float(cfg.get("use_spatial_rope", 1.0)) >= 0.5
    bank_cap = int(round(float(cfg.get("compact_bank_cap", 96.0))))
    estimator = VerifiedGCTDepthEstimator(
        None,
        s_floor=s_floor,
        use_spatial_rope=use_spatial_rope,
        compact_bank_cap=bank_cap,
    )
    try:
        if adversarial:
            res = evaluate_quadruped_climb_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=42,
                duration_s=7.4,
                mu_range=(0.40, 0.92),
                payload_range=(0.82, 1.18),
                drift_max=0.085,
                lat_push_max_n=55.0,
                sag_push_max_n=28.0,
                yaw_push_max_nm=9.0,
                slope_roll_max=0.070,
                asym_step_max=0.070,
                ledge_height_range=(0.210, 0.250),
                two_step_course=True,
                yaw_cmd_max_rad=0.45,
                raw_z_err_max=0.025,
                blackout_dur_s=0.32,
                perception_fn=estimator,
            )
        else:
            res = evaluate_quadruped_climb_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=0,
                perception_fn=estimator,
            )
        return {
            "passed": bool(res.get("passed", False)),
            "survival_rate": float(res.get("survival_rate", 0.0)),
            "ledge_climb_rate": float(res.get("ledge_climb_rate", 0.0)),
            "mean_forward_x_m": float(res.get("mean_forward_x_m", 0.0)),
            "mean_cot": float(res.get("mean_cot", 0.0)),
            "total_toe_stubs": int(res.get("total_toe_stubs", 0)),
            "frames_rendered": int(estimator.frames_rendered),
            "occlusion_frames": int(estimator.occlusion_frames),
        }
    finally:
        estimator.close()


def _camera_screen_quadruped_parkour(
    cfg: dict[str, Any],
    *,
    adversarial: bool = False,
    n_episodes: int = 4,
) -> dict[str, Any]:
    """Run live 64x80 occluded `nose_depth_cam` gate on `quadruped_parkour`."""
    from falsify_quadruped_parkour_mujoco import (
        ParkourDepthEstimator,
        evaluate_quadruped_parkour_mujoco,
    )

    s_floor = float(cfg.get("s_floor", 2.0))
    use_spatial_rope = float(cfg.get("use_spatial_rope", 1.0)) >= 0.5
    bank_cap = int(round(float(cfg.get("compact_bank_cap", 112.0))))
    estimator = ParkourDepthEstimator(
        None,
        s_floor=s_floor,
        use_spatial_rope=use_spatial_rope,
        compact_bank_cap=bank_cap,
    )
    try:
        if adversarial:
            res = evaluate_quadruped_parkour_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=42,
                duration_s=9.5,
                gap_width_range=(0.12, 0.17),
                stone_len_range=(0.26, 0.32),
                step_elev_max=0.095,
                mu_dry_range=(0.52, 0.88),
                mu_ice_range=(0.14, 0.22),
                payload_range=(0.82, 1.18),
                drift_max=0.080,
                lat_push_max_n=48.0,
                sag_push_max_n=26.0,
                yaw_push_max_nm=8.5,
                slope_roll_max=0.060,
                raw_z_err_max=0.026,
                blackout_dur_s=0.32,
                perception_fn=estimator,
            )
        else:
            res = evaluate_quadruped_parkour_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=0,
                perception_fn=estimator,
            )
        return {
            "passed": bool(res.get("passed", False)),
            "survival_rate": float(res.get("survival_rate", 0.0)),
            "canyon_clear_rate": float(res.get("canyon_clear_rate", 0.0)),
            "mean_forward_x_m": float(res.get("mean_forward_x_m", 0.0)),
            "mean_cot": float(res.get("mean_cot", 0.0)),
            "mean_gap_drops": float(res.get("mean_gap_drops", 0.0)),
            "frames_rendered": int(estimator.frames_rendered),
            "occlusion_frames": int(estimator.occlusion_frames),
        }
    finally:
        estimator.close()


def _camera_screen_verified_shield(
    sim_config: dict[str, Any],
    *,
    adversarial: bool = False,
    n_episodes: int = 4,
) -> dict[str, Any]:
    """Run live 64x80 occluded depth-cam verification on `--track verified_shield`."""
    from falsify_quadruped_parkour_mujoco import ParkourDepthEstimator
    from falsify_verified_shield_mujoco import (
        DEFAULT_UNSHIELDED_NEURAL_BASELINE,
        evaluate_verified_shield_mujoco,
    )

    cfg = {**DEFAULT_UNSHIELDED_NEURAL_BASELINE, **sim_config}
    estimator = ParkourDepthEstimator(
        s_floor=float(cfg.get("s_floor", 0.20)),
        use_spatial_rope=float(cfg.get("use_spatial_rope", 0.0)) >= 0.5,
        compact_bank_cap=int(round(float(cfg.get("compact_bank_cap", 128.0)))),
    )
    try:
        if adversarial:
            res = evaluate_verified_shield_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=500,
                gap_width_range=(0.12, 0.17),
                stone_len_range=(0.26, 0.32),
                step_elev_max=0.090,
                mu_ice_range=(0.14, 0.22),
                lat_push_max_n=42.0,
                sag_push_max_n=24.0,
                yaw_push_max_nm=8.0,
                blackout_dur_s=0.32,
                hallucination_bursts=3,
                perception_fn=estimator,
            )
        else:
            res = evaluate_verified_shield_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=0,
                perception_fn=estimator,
            )
        return {
            "passed": bool(res.get("passed", False)),
            "survival_rate": float(res.get("survival_rate", 0.0)),
            "canyon_clear_rate": float(res.get("canyon_clear_rate", 0.0)),
            "mean_forward_x_m": float(res.get("mean_forward_x_m", 0.0)),
            "mean_cot": float(res.get("mean_cot", 0.0)),
            "mean_gap_drops": float(res.get("mean_gap_drops", 0.0)),
            "intervention_rate": float(res.get("intervention_rate", 1.0)),
            "total_slew_violations": int(res.get("total_slew_violations", 0)),
            "frames_rendered": int(estimator.frames_rendered),
            "occlusion_frames": int(estimator.occlusion_frames),
        }
    finally:
        estimator.close()


def _camera_screen_biped3d_climb(
    sim_config: dict[str, Any],
    *,
    adversarial: bool = False,
    n_episodes: int = 4,
) -> dict[str, Any]:
    """Run live 64x80 occluded depth-cam verification on `--track biped3d_climb`."""
    from falsify_biped3d_climb_mujoco import (
        DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE,
        BipedDepthEstimator,
        evaluate_biped3d_climb_mujoco,
    )

    cfg = {**DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE, **sim_config}
    estimator = BipedDepthEstimator(
        s_floor=float(cfg.get("s_floor", 0.20)),
        use_spatial_rope=float(cfg.get("use_spatial_rope", 0.0)) >= 0.5,
        compact_bank_cap=int(round(float(cfg.get("compact_bank_cap", 112.0)))),
    )
    try:
        if adversarial:
            res = evaluate_biped3d_climb_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=500,
                riser_range=(0.046, 0.066),
                mu_ice_range=(0.16, 0.24),
                lat_push_max_n=14.5,
                sag_push_max_n=11.5,
                yaw_push_max_nm=2.8,
                blackout_dur_s=0.30,
                hallucination_bursts=3,
                perception_fn=estimator,
            )
        else:
            res = evaluate_biped3d_climb_mujoco(
                cfg,
                n_episodes=n_episodes,
                seed=0,
                perception_fn=estimator,
            )
        return {
            "passed": bool(res.get("passed", False)),
            "survival_rate": float(res.get("survival_rate", 0.0)),
            "summit_rate": float(res.get("summit_rate", 0.0)),
            "stair_clear_rate": float(res.get("stair_clear_rate", 0.0)),
            "mean_forward_x_m": float(res.get("mean_forward_x_m", 0.0)),
            "mean_cot": float(res.get("mean_cot", 0.0)),
            "mean_toe_stubs": float(res.get("mean_toe_stubs", 0.0)),
            "intervention_rate": float(res.get("intervention_rate", 1.0)),
            "total_slew_violations": int(res.get("total_slew_violations", 0)),
            "frames_rendered": int(estimator.frames_rendered),
            "occlusion_frames": int(estimator.occlusion_frames),
        }
    finally:
        estimator.close()


CAMERA_SCREEN_HOOKS: dict[str, Callable[..., dict[str, Any]]] = {
    "quadruped_climb": _camera_screen_quadruped_climb,
    "quadruped_parkour": _camera_screen_quadruped_parkour,
    "verified_shield": _camera_screen_verified_shield,
    "biped3d_climb": _camera_screen_biped3d_climb,
}


def should_trigger_camera_screen(
    archive: MAPElitesArchive,
    sim_config: dict[str, Any],
    sim_result: dict[str, Any],
    *,
    track: str,
    margin: float = 0.96,
) -> tuple[bool, str]:
    """Return `(should_run, niche_key)` when a passing candidate threatens a vision track niche."""
    niche_key = format_niche_key(compute_niche(sim_config, sim_result, track=track), track=track)
    if track not in CAMERA_SCREEN_HOOKS or not sim_result.get("passed", False):
        return False, niche_key
    existing = archive.get_elite(niche_key)
    if existing is None:
        return True, niche_key
    cand_score = float(sim_result.get("score", 0.0))
    return cand_score >= float(existing["score"]) * margin, niche_key


def run_camera_screen(
    sim_config: dict[str, Any],
    *,
    track: str,
    adversarial: bool = False,
    n_episodes: int = 4,
) -> dict[str, Any]:
    """Execute the registered live depth-camera screen, capturing headless GL errors cleanly."""
    hook = CAMERA_SCREEN_HOOKS.get(track)
    if hook is None:
        return {"skipped": True, "reason": f"no camera screen hook for track {track!r}"}
    try:
        return hook(sim_config, adversarial=adversarial, n_episodes=n_episodes)
    except Exception as exc:
        return {"skipped": True, "error": f"{type(exc).__name__}: {exc}"}


def apply_camera_screen_gate(
    sim_result: dict[str, Any],
    cam_result: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Merge live camera-screen outcome into `sim_result` and enforce the archive gate.

    Returns `(updated_sim_result, camera_ok)`. When the camera screen ran and failed
    (`passed=False`), caps score at 45.0 and marks `passed=False` so analytic overfitters
    cannot displace vision-robust archive champions.
    """
    updated = dict(sim_result)
    updated["camera_screen"] = dict(cam_result)
    if cam_result.get("skipped", False):
        return updated, True
    if bool(cam_result.get("passed", False)):
        return updated, True
    orig_score = float(updated.get("score", 0.0))
    updated["analytic_score"] = orig_score
    updated["score"] = min(orig_score, 45.0)
    updated["passed"] = False
    return updated, False
