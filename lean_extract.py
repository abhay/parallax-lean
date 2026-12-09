"""Extract concrete Lean 4 parameter definitions and reconcile simulation configs."""

from __future__ import annotations

import re
from typing import Any

from verify import strip_lean_comments

GCT_PARAM_SPECS: dict[str, str] = {
    "k_window": "int",
    "compact_bank_cap": "int",
    "anchor_refresh_ratio": "float",
    "spatial_grid_cell_m": "float",
    "min_parallax_ratio": "float",
    "causal_window_align": "bool",
    "bounded_memory": "bool",
    "use_anchor_refresh": "bool",
    "use_spatial_rope": "bool",
    "min_parallax_ctrl": "bool",
}

CODESIGN_PARAM_SPECS: dict[str, str] = {
    "mass": "float",
    "length": "float",
    "inertia": "float",
    "k_t": "float",
    "c_t": "float",
    "q0": "float",
    "tau_max": "float",
    "omega_max": "float",
    "mu": "float",
    "kp": "float",
    "kd": "float",
    "energy_shaping_gain": "float",
}

COUPLED_PARAM_SPECS: dict[str, str] = {
    **GCT_PARAM_SPECS,
    **CODESIGN_PARAM_SPECS,
}

MULTILINK_PARAM_SPECS: dict[str, str] = {
    "m1": "float",
    "m2": "float",
    "l1": "float",
    "l2": "float",
    "i1": "float",
    "i2": "float",
    "k_hip": "float",
    "k_knee": "float",
    "k_bi": "float",
    "k_cubic": "float",
    "c_hip": "float",
    "c_knee": "float",
    "kp1": "float",
    "kp2": "float",
    "kd1": "float",
    "kd2": "float",
    "adaptive_beta": "float",
    "tau_max": "float",
    "omega_max": "float",
}

BIPED_PARAM_SPECS: dict[str, str] = {
    "m_stance": "float",
    "m_swing": "float",
    "m_torso": "float",
    "l_leg": "float",
    "l_torso": "float",
    "i_stance": "float",
    "i_swing": "float",
    "i_torso": "float",
    "k_hip": "float",
    "k_knee": "float",
    "k_bi": "float",
    "c_pas": "float",
    "ankle_stiff": "float",
    "ankle_damp": "float",
    "kp_hip": "float",
    "kp_knee": "float",
    "kd_hip": "float",
    "kd_knee": "float",
    "adaptive_beta": "float",
    "gait_amp": "float",
    "gait_freq": "float",
}

BIPED3D_PARAM_SPECS: dict[str, str] = {
    "m_torso": "float",
    "m_leg": "float",
    "l_leg": "float",
    "l_torso": "float",
    "hip_half_width": "float",
    "foot_half_width": "float",
    "foot_half_length": "float",
    "i_roll": "float",
    "i_pitch": "float",
    "i_yaw": "float",
    "k_hip_roll": "float",
    "k_hip_pitch": "float",
    "k_knee": "float",
    "k_bi": "float",
    "c_pas": "float",
    "ankle_pitch_stiff": "float",
    "ankle_pitch_damp": "float",
    "ankle_roll_stiff": "float",
    "ankle_roll_damp": "float",
    "kp_roll": "float",
    "kd_roll": "float",
    "kp_pitch": "float",
    "kd_pitch": "float",
    "kp_knee": "float",
    "kd_knee": "float",
    "adaptive_beta_roll": "float",
    "adaptive_beta_pitch": "float",
    "blackout_damp": "float",
    "gait_amp": "float",
    "gait_freq": "float",
    "roll_sway_amp": "float",
    "k_cp_sag": "float",
    "k_cp_lat": "float",
    "swing_knee_lift": "float",
    "pitch_blackout_gain": "float",
    "kp_ankle_pitch": "float",
    "kd_ankle_pitch": "float",
    "kp_ankle_roll": "float",
    "kd_ankle_roll": "float",
    "k_retract": "float",
    "ankle_deadband": "float",
}

COUPLED3D_PARAM_SPECS: dict[str, str] = {
    **BIPED3D_PARAM_SPECS,
    "k_window": "float",
    "compact_bank_cap": "float",
    "s_floor": "float",
    "use_spatial_rope": "float",
    "k_hip_yaw": "float",
    "kp_yaw": "float",
    "kd_yaw": "float",
    "tau_yaw_cap": "float",
    "yaw_sw_align": "float",
    "k_yaw_steer": "float",
    "adaptive_beta_yaw": "float",
    "v_target": "float",
    "pitch_lean_ref": "float",
    "ankle_pushoff": "float",
    "k_step_lift": "float",
    "step_clear_margin": "float",
}

QUADRUPED3D_PARAM_SPECS: dict[str, str] = {
    "k_window": "float",
    "compact_bank_cap": "float",
    "s_floor": "float",
    "use_spatial_rope": "float",
    "m_trunk": "float",
    "m_leg": "float",
    "half_length": "float",
    "half_width": "float",
    "z_stand": "float",
    "k_abd_pas": "float",
    "k_hip_pas": "float",
    "k_knee_pas": "float",
    "c_pas": "float",
    "kp_abd": "float",
    "kd_abd": "float",
    "kp_hip": "float",
    "kd_hip": "float",
    "kp_knee": "float",
    "kd_knee": "float",
    "kp_roll_z": "float",
    "kd_roll_z": "float",
    "kp_pitch_z": "float",
    "kd_pitch_z": "float",
    "kp_yaw": "float",
    "kd_yaw": "float",
    "tau_yaw_cap": "float",
    "adaptive_beta_roll": "float",
    "adaptive_beta_pitch": "float",
    "adaptive_beta_yaw": "float",
    "blackout_damp": "float",
    "v_target": "float",
    "trot_freq": "float",
    "duty_factor": "float",
    "stride_amp": "float",
    "swing_lift": "float",
    "k_step_lift": "float",
    "step_clear_margin": "float",
    "k_cp_sag": "float",
    "k_cp_lat": "float",
    "k_yaw_steer": "float",
}

QUADRUPED_CLIMB_PARAM_SPECS: dict[str, str] = {
    **QUADRUPED3D_PARAM_SPECS,
    "l_thigh": "float",
    "l_shin": "float",
    "use_grf_cone_proj": "float",
    "grf_mu_est": "float",
    "grf_kp_z": "float",
    "grf_kd_z": "float",
    "grf_k_roll": "float",
    "grf_k_pitch": "float",
    "grf_kx": "float",
    "grf_ky": "float",
    "grf_k_yaw": "float",
    "stance_pd_scale": "float",
    "grf_td_ramp": "float",
    "climb_lift_delay": "float",
    "k_climb_pitch": "float",
    "edge_avoid_margin": "float",
    "grf_fn_ratio": "float",
    "h_trot_max": "float",
    "crawl_freq": "float",
    "crawl_duty": "float",
    "crawl_com_shift": "float",
}

QUADRUPED_PARKOUR_PARAM_SPECS: dict[str, str] = {
    **QUADRUPED3D_PARAM_SPECS,
    "l_thigh": "float",
    "l_shin": "float",
    "use_grf_cone_proj": "float",
    "grf_mu_est": "float",
    "grf_kp_z": "float",
    "grf_kd_z": "float",
    "grf_k_roll": "float",
    "grf_k_pitch": "float",
    "grf_kx": "float",
    "grf_ky": "float",
    "grf_k_yaw": "float",
    "stance_pd_scale": "float",
    "grf_td_ramp": "float",
    "grf_fn_ratio": "float",
    "stone_margin": "float",
    "gap_reach_gain": "float",
    "mu_ice_floor": "float",
    "slip_cone_decay": "float",
    "ice_vel_scale": "float",
}

VERIFIED_SHIELD_PARAM_SPECS: dict[str, str] = {
    **QUADRUPED_PARKOUR_PARAM_SPECS,
    "shield_enabled": "float",
    "neural_policy_gain": "float",
    "tau_max_shield": "float",
    "tau_res_cap": "float",
    "dtau_rate_cap": "float",
    "grf_trust_radius": "float",
    "foothold_trust_radius": "float",
    "cbf_tilt_max": "float",
    "cbf_gamma_dt": "float",
    "cbf_corr_gain": "float",
    "cov_min_gate": "float",
}

BIPED3D_CLIMB_PARAM_SPECS: dict[str, str] = {
    **COUPLED3D_PARAM_SPECS,
    "climb_lift_delay": "float",
    "k_climb_pitch": "float",
    "edge_avoid_margin": "float",
    "mu_ice_floor": "float",
    "slip_cone_decay": "float",
    "ice_vel_scale": "float",
    "zmp_margin": "float",
    "shield_enabled": "float",
    "neural_policy_gain": "float",
    "tau_max_shield": "float",
    "tau_res_cap": "float",
    "dtau_rate_cap": "float",
    "cbf_tilt_max": "float",
    "cbf_gamma_dt": "float",
    "cbf_corr_gain": "float",
    "cov_min_gate": "float",
}

FLOAT_MISMATCH_TOL = 1e-6

_ALLOWED_TYPE_NAMES = frozenset({"ℝ", "Real", "Float", "ℚ", "Rat", "ℕ", "Nat", "ℤ", "Int", "Bool"})

_DEF_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\]]*\][ \t]+)*(?:(?:private|protected|noncomputable)[ \t]+)*"
    r"def[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_']*)[ \t]*"
    r"(?::[ \t]*(?P<type>[^:=\n]+?))?[ \t]*:=[ \t]*"
    r"(?:\n[ \t]*)?(?P<rhs>[^\n]+)"
)

_TOKEN_PATTERN = re.compile(
    r"\s*(?:"
    r"(?P<number>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"|(?P<op>[()/:+\-])"
    r"|(?P<ident>[A-Za-z_ℝℚℕℤ][A-Za-z0-9_.']*)"
    r"|(?P<bad>\S)"
    r")"
)


def _tokenize_rhs(rhs: str) -> list[tuple[str, str]] | None:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(rhs)
    while pos < n:
        match = _TOKEN_PATTERN.match(rhs, pos)
        if match is None:
            break
        pos = match.end()
        if match.group("bad") is not None:
            return None
        if match.group("number") is not None:
            tokens.append(("number", match.group("number")))
        elif match.group("op") is not None:
            tokens.append(("op", match.group("op")))
        elif match.group("ident") is not None:
            tokens.append(("ident", match.group("ident")))
    return tokens


def _parse_bool_literal(rhs: str) -> bool | None:
    tokens = _tokenize_rhs(rhs.strip())
    if not tokens:
        return None

    idx = 0
    total = len(tokens)

    def parse_atom() -> bool | None:
        nonlocal idx
        if idx >= total:
            return None
        kind, val = tokens[idx]
        if kind == "ident" and val in ("true", "Bool.true"):
            idx += 1
            return True
        if kind == "ident" and val in ("false", "Bool.false"):
            idx += 1
            return False
        if kind == "op" and val == "(":
            idx += 1
            inner = parse_atom()
            if inner is None:
                return None
            if idx < total and tokens[idx] == ("op", ":"):
                idx += 1
                if idx >= total or tokens[idx][0] != "ident" or tokens[idx][1] != "Bool":
                    return None
                idx += 1
            if idx >= total or tokens[idx] != ("op", ")"):
                return None
            idx += 1
            return inner
        return None

    result = parse_atom()
    if result is None or idx != total:
        return None
    return result


def _parse_numeric_literal(rhs: str) -> float | None:
    tokens = _tokenize_rhs(rhs.strip())
    if not tokens:
        return None

    idx = 0
    total = len(tokens)

    def parse_expr() -> float | None:
        nonlocal idx
        value = parse_term()
        if value is None:
            return None
        while idx < total and tokens[idx] == ("op", "/"):
            idx += 1
            denom = parse_term()
            if denom is None or denom == 0.0:
                return None
            value = value / denom
        return value

    def parse_term() -> float | None:
        nonlocal idx
        if idx >= total:
            return None
        kind, val = tokens[idx]
        if kind == "op" and val == "+":
            idx += 1
            return parse_term()
        if kind == "op" and val == "-":
            idx += 1
            operand = parse_term()
            return None if operand is None else -operand
        return parse_atom()

    def parse_atom() -> float | None:
        nonlocal idx
        if idx >= total:
            return None
        kind, val = tokens[idx]
        if kind == "number":
            idx += 1
            return float(val)
        if kind == "op" and val == "(":
            idx += 1
            inner = parse_expr()
            if inner is None:
                return None
            if idx < total and tokens[idx] == ("op", ":"):
                idx += 1
                if (
                    idx >= total
                    or tokens[idx][0] != "ident"
                    or tokens[idx][1] not in _ALLOWED_TYPE_NAMES
                ):
                    return None
                idx += 1
            if idx >= total or tokens[idx] != ("op", ")"):
                return None
            idx += 1
            return inner
        return None

    result = parse_expr()
    if result is None or idx != total:
        return None
    return result


def _extract_params(lean_source: str, specs: dict[str, str]) -> dict[str, Any]:
    cleaned = strip_lean_comments(lean_source)
    extracted: dict[str, Any] = {}

    for match in _DEF_PATTERN.finditer(cleaned):
        name = match.group("name")
        target_type = specs.get(name)
        if target_type is None:
            continue

        rhs = match.group("rhs").strip()
        if target_type == "bool":
            parsed_bool = _parse_bool_literal(rhs)
            if parsed_bool is not None:
                extracted[name] = parsed_bool
        elif target_type == "int":
            parsed_num = _parse_numeric_literal(rhs)
            if parsed_num is not None and parsed_num.is_integer():
                extracted[name] = int(parsed_num)
        elif target_type == "float":
            parsed_num = _parse_numeric_literal(rhs)
            if parsed_num is not None:
                extracted[name] = float(parsed_num)

    return extracted


def extract_gct_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete GCT parameter `def` bindings from Lean 4 source."""
    return _extract_params(lean_source, GCT_PARAM_SPECS)


def extract_codesign_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete co-design parameter `def` bindings from Lean 4 source."""
    return _extract_params(lean_source, CODESIGN_PARAM_SPECS)


def extract_coupled_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete joint GCT + co-design parameter `def` bindings from Lean 4 source."""
    return _extract_params(lean_source, COUPLED_PARAM_SPECS)


def extract_multilink_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete 2-link hybrid-impact parameter `def` bindings from Lean 4 source."""
    return _extract_params(lean_source, MULTILINK_PARAM_SPECS)


def extract_biped_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete 3-link MuJoCo biped parameter `def` bindings from Lean 4 source."""
    return _extract_params(lean_source, BIPED_PARAM_SPECS)


def extract_biped3d_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete 6-DOF 3D MuJoCo biped parameter `def` bindings from Lean 4 source."""
    return _extract_params(lean_source, BIPED3D_PARAM_SPECS)


def extract_coupled3d_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete closed-loop 3D perception + 12-DOF walking parameter `def` bindings."""
    return _extract_params(lean_source, COUPLED3D_PARAM_SPECS)


def extract_quadruped3d_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete closed-loop 3D perception + 12-DOF quadruped parameter `def` bindings."""
    return _extract_params(lean_source, QUADRUPED3D_PARAM_SPECS)


def extract_quadruped_climb_params(lean_source: str) -> dict[str, Any]:
    """Extract concrete GRF friction-cone + Trot<->Crawl quadruped parameter `def` bindings."""
    return _extract_params(lean_source, QUADRUPED_CLIMB_PARAM_SPECS)


def extract_quadruped_parkour_params(lean_source: str) -> dict[str, Any]:
    """Extract stepping-stone, open-gap, and adaptive-ice quadruped parameter `def` bindings."""
    return _extract_params(lean_source, QUADRUPED_PARKOUR_PARAM_SPECS)


def extract_verified_shield_params(lean_source: str) -> dict[str, Any]:
    """Extract neural-policy + Lean runtime safety shield parameter `def` bindings."""
    return _extract_params(lean_source, VERIFIED_SHIELD_PARAM_SPECS)


def extract_biped3d_climb_params(lean_source: str) -> dict[str, Any]:
    """Extract 12-DOF 3D biped stair-climb, ice-ZMP, and safety-shield `def` bindings."""
    return _extract_params(lean_source, BIPED3D_CLIMB_PARAM_SPECS)


def _values_conflict(proposed: Any, lean_val: Any) -> bool:
    if isinstance(lean_val, bool):
        return (not isinstance(proposed, bool)) or (proposed != lean_val)
    if isinstance(lean_val, int):
        if isinstance(proposed, bool) or not isinstance(proposed, (int, float)):
            return True
        return abs(float(proposed) - float(lean_val)) > FLOAT_MISMATCH_TOL
    if isinstance(lean_val, float):
        if isinstance(proposed, bool) or not isinstance(proposed, (int, float)):
            return True
        return abs(float(proposed) - lean_val) > FLOAT_MISMATCH_TOL
    return proposed != lean_val


def reconcile_sim_config(
    lean_source: str,
    proposed_config: dict[str, Any],
    track: str = "gct",
) -> tuple[dict[str, Any], list[str]]:
    """Override proposed simulation config with Lean-verified parameter definitions.

    Lean bindings are authoritative. Any conflicting value in `proposed_config`
    (beyond 1e-6 for floats) is recorded in the returned `mismatches` list.
    """
    normalized_track = track.strip().lower()
    if normalized_track == "gct":
        lean_params = extract_gct_params(lean_source)
    elif normalized_track == "codesign":
        lean_params = extract_codesign_params(lean_source)
    elif normalized_track == "coupled":
        lean_params = extract_coupled_params(lean_source)
    elif normalized_track == "multilink":
        lean_params = extract_multilink_params(lean_source)
    elif normalized_track == "biped":
        lean_params = extract_biped_params(lean_source)
    elif normalized_track == "biped3d":
        lean_params = extract_biped3d_params(lean_source)
    elif normalized_track == "coupled3d":
        lean_params = extract_coupled3d_params(lean_source)
    elif normalized_track == "quadruped3d":
        lean_params = extract_quadruped3d_params(lean_source)
    elif normalized_track == "quadruped_climb":
        lean_params = extract_quadruped_climb_params(lean_source)
    elif normalized_track == "quadruped_parkour":
        lean_params = extract_quadruped_parkour_params(lean_source)
    elif normalized_track == "verified_shield":
        lean_params = extract_verified_shield_params(lean_source)
    elif normalized_track == "biped3d_climb":
        lean_params = extract_biped3d_climb_params(lean_source)
    else:
        raise ValueError(
            f"Unsupported track {track!r}; expected 'gct', 'codesign', 'coupled', "
            "'multilink', 'biped', 'biped3d', 'coupled3d', 'quadruped3d', "
            "'quadruped_climb', 'quadruped_parkour', 'verified_shield', or 'biped3d_climb'."
        )

    effective_config = dict(proposed_config)
    mismatches: list[str] = []

    for key, lean_val in lean_params.items():
        if key in proposed_config and proposed_config[key] is not None:
            proposed_val = proposed_config[key]
            if _values_conflict(proposed_val, lean_val):
                mismatches.append(
                    f"{key}: proposed={proposed_val!r} conflicts with Lean={lean_val!r}; "
                    f"using Lean value"
                )
        effective_config[key] = lean_val

    return effective_config, mismatches
