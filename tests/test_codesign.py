import json
import subprocess
import sys
from pathlib import Path

import pytest

from falsify_codesign import run_adversarial_suite, simulate_codesign_rollouts

REPO_ROOT = Path(__file__).resolve().parent.parent

TUNED_CODESIGN_CONFIG = {
    "mass": 2.0,
    "length": 0.5,
    "inertia": 0.15,
    "k_t": 7.5,
    "c_t": 1.0,
    "q0": 0.0,
    "tau_max": 12.0,
    "omega_max": 12.0,
    "mu": 0.7,
    "kp": 10.5,
    "kd": 1.0,
    "energy_shaping_gain": 0.3,
}

RIGID_JOINT_PD_CONFIG = {
    **TUNED_CODESIGN_CONFIG,
    "k_t": 0.0,
    "c_t": 0.0,
    "kp": 18.0,
    "kd": 2.0,
}

REQUIRED_RESULT_KEYS = {
    "passed",
    "score",
    "cost_of_transport",
    "recovery_rate",
    "max_torque_ratio",
    "friction_violations",
    "payload_shift_pct",
    "num_rollouts",
}


def test_uncontrolled_baseline_is_falsified() -> None:
    result = simulate_codesign_rollouts({})
    assert REQUIRED_RESULT_KEYS.issubset(result.keys())
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert result["recovery_rate"] < 0.5


def test_tuned_codesign_passes_nominal_and_adversarial_suites() -> None:
    nominal = simulate_codesign_rollouts(TUNED_CODESIGN_CONFIG)
    assert REQUIRED_RESULT_KEYS.issubset(nominal.keys())
    assert nominal["passed"] is True
    assert nominal["score"] > 0.0
    assert nominal["recovery_rate"] >= 0.90
    assert nominal["cost_of_transport"] < 0.8
    assert nominal["friction_violations"] == 0

    adv = run_adversarial_suite(TUNED_CODESIGN_CONFIG)
    assert adv["passed"] is True
    assert set(adv["scenarios"].keys()) == {"nominal", "heavy_payload", "low_friction"}
    assert all(s["passed"] for s in adv["scenarios"].values())
    assert adv["score"] == min(s["score"] for s in adv["scenarios"].values())
    assert adv["cost_of_transport"] == max(
        s["cost_of_transport"] for s in adv["scenarios"].values()
    )
    assert adv["recovery_rate"] == min(s["recovery_rate"] for s in adv["scenarios"].values())
    assert adv["max_torque_ratio"] == max(s["max_torque_ratio"] for s in adv["scenarios"].values())
    assert adv["friction_violations"] == 0


def test_parallel_elastic_tendon_reduces_cost_of_transport() -> None:
    codesign = simulate_codesign_rollouts(TUNED_CODESIGN_CONFIG)
    rigid_pd = simulate_codesign_rollouts(RIGID_JOINT_PD_CONFIG)

    assert codesign["passed"] is True
    assert rigid_pd["passed"] is True
    assert codesign["recovery_rate"] >= 0.90
    assert rigid_pd["recovery_rate"] >= 0.90
    assert codesign["cost_of_transport"] < rigid_pd["cost_of_transport"]
    assert codesign["max_torque_ratio"] < rigid_pd["max_torque_ratio"]
    assert codesign["score"] > rigid_pd["score"]


@pytest.mark.parametrize(
    ("overrides", "expected_failure_mode"),
    [
        ({"tau_max": 0.5}, "underpowered"),
        ({"mu": 0.05}, "slip"),
        ({"mass": -1.0}, "invalid_param"),
    ],
)
def test_hardware_and_contact_limits_falsify_candidate(
    overrides: dict[str, float],
    expected_failure_mode: str,
) -> None:
    result = simulate_codesign_rollouts({**TUNED_CODESIGN_CONFIG, **overrides})
    assert result["passed"] is False
    assert result["score"] == 0.0

    if expected_failure_mode == "underpowered":
        assert result["recovery_rate"] < 0.90
        assert result["max_torque_ratio"] > 1.0
    elif expected_failure_mode == "slip":
        assert result["friction_violations"] > 0
    elif expected_failure_mode == "invalid_param":
        assert result["recovery_rate"] == 0.0


def test_cli_outputs_valid_json_for_adversarial_suite() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "falsify_codesign.py"),
            "--adversarial",
            json.dumps(TUNED_CODESIGN_CONFIG),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload["passed"] is True
    assert set(payload["scenarios"].keys()) == {"nominal", "heavy_payload", "low_friction"}
