import json
import subprocess
import sys
from pathlib import Path

import pytest

from falsify_coupled import run_adversarial_suite, simulate_coupled_rollouts

REPO_ROOT = Path(__file__).resolve().parent.parent

TUNED_COUPLED_CONFIG = {
    "k_window": 48,
    "compact_bank_cap": 128,
    "anchor_refresh_ratio": 1.8,
    "spatial_grid_cell_m": 0.75,
    "min_parallax_ratio": 0.004,
    "causal_window_align": True,
    "bounded_memory": True,
    "use_anchor_refresh": True,
    "use_spatial_rope": True,
    "min_parallax_ctrl": True,
    "mass": 1.8,
    "length": 0.5,
    "inertia": 0.15,
    "k_t": 7.5,
    "c_t": 1.0,
    "q0": 0.0,
    "tau_max": 14.0,
    "omega_max": 12.0,
    "mu": 0.7,
    "kp": 9.5,
    "kd": 1.2,
    "energy_shaping_gain": 0.3,
}

RIGID_HIGH_KP_CONFIG = {
    **TUNED_COUPLED_CONFIG,
    "k_t": 0.0,
    "c_t": 0.0,
    "kp": 17.0,
    "kd": 2.2,
}

REQUIRED_RESULT_KEYS = {
    "passed",
    "score",
    "ate_meters",
    "max_kv_tokens",
    "flops_giga",
    "cost_of_transport",
    "recovery_rate",
    "max_torque_ratio",
    "friction_violations",
}


def test_uncontrolled_baseline_is_falsified() -> None:
    result = simulate_coupled_rollouts({})
    assert REQUIRED_RESULT_KEYS.issubset(result.keys())
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert result["ate_meters"] >= 1.0
    assert result["max_kv_tokens"] >= 60_000
    assert result["recovery_rate"] < 0.5


def test_tuned_coupled_candidate_passes_nominal_and_adversarial_suites() -> None:
    nominal = simulate_coupled_rollouts(TUNED_COUPLED_CONFIG)
    assert REQUIRED_RESULT_KEYS.issubset(nominal.keys())
    assert nominal["passed"] is True
    assert nominal["score"] > 0.0
    assert nominal["ate_meters"] < 1.0
    assert nominal["max_kv_tokens"] < 60_000
    assert nominal["recovery_rate"] >= 0.90
    assert nominal["cost_of_transport"] < 0.8
    assert nominal["friction_violations"] == 0

    adv = run_adversarial_suite(TUNED_COUPLED_CONFIG)
    assert REQUIRED_RESULT_KEYS.issubset(adv.keys())
    assert adv["passed"] is True
    assert set(adv["scenarios"].keys()) == {"nominal", "near_wall_heavy", "low_friction"}
    assert all(s["passed"] for s in adv["scenarios"].values())
    assert adv["score"] == min(s["score"] for s in adv["scenarios"].values())
    assert adv["ate_meters"] == max(s["ate_meters"] for s in adv["scenarios"].values())
    assert adv["max_kv_tokens"] == max(s["max_kv_tokens"] for s in adv["scenarios"].values())
    assert adv["cost_of_transport"] == max(
        s["cost_of_transport"] for s in adv["scenarios"].values()
    )
    assert adv["recovery_rate"] == min(s["recovery_rate"] for s in adv["scenarios"].values())
    assert adv["max_torque_ratio"] == max(s["max_torque_ratio"] for s in adv["scenarios"].values())
    assert adv["friction_violations"] == 0


@pytest.mark.parametrize(
    ("ablation", "failure_mode"),
    [
        ({"use_anchor_refresh": False}, "perception_drift"),
        ({"use_spatial_rope": False}, "perception_drift"),
        ({"bounded_memory": False}, "kv_budget"),
    ],
)
def test_disabling_gct_perception_fixes_falsifies_coupled_robot(
    ablation: dict[str, bool],
    failure_mode: str,
) -> None:
    result = simulate_coupled_rollouts({**TUNED_COUPLED_CONFIG, **ablation})
    assert result["passed"] is False
    assert result["score"] == 0.0

    if failure_mode == "perception_drift":
        assert result["ate_meters"] >= 1.0
        assert result["recovery_rate"] < 0.90
    elif failure_mode == "kv_budget":
        assert result["max_kv_tokens"] >= 60_000


def test_compliant_tendon_outperforms_rigid_high_kp_under_perception_drift() -> None:
    compliant = simulate_coupled_rollouts(TUNED_COUPLED_CONFIG)
    rigid = simulate_coupled_rollouts(RIGID_HIGH_KP_CONFIG)

    assert compliant["passed"] is True
    assert rigid["passed"] is True
    assert compliant["cost_of_transport"] < rigid["cost_of_transport"]
    assert compliant["max_torque_ratio"] < rigid["max_torque_ratio"]
    assert compliant["score"] > rigid["score"]


def test_cli_adversarial_emits_valid_json_with_required_keys() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "falsify_coupled.py"),
            "--adversarial",
            json.dumps(TUNED_COUPLED_CONFIG),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert REQUIRED_RESULT_KEYS.issubset(payload.keys())
    assert payload["passed"] is True
    assert set(payload["scenarios"].keys()) == {"nominal", "near_wall_heavy", "low_friction"}
