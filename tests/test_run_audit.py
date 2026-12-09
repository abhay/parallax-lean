"""Contract tests for the schema-configurable RunAuditSpec and audit_telemetry_stream."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from run_audit import (
    RunAuditSpec,
    TelemetrySample,
    audit_telemetry_stream,
    camera_occlusion_fraction,
)
from run_audit import (
    main as run_audit_main,
)


def _quad_spec() -> RunAuditSpec:
    return RunAuditSpec(
        joint_names=("hip_fl", "knee_fl"),
        tau_max_nm={"hip_fl": 20.0, "knee_fl": 24.0},
        headroom_warn_ratio=0.85,
        headroom_crit_ratio=0.90,
        sustained_sat_ticks=4,
        dtau_slew_max_nm=8.0,
        fall_tilt_rad=1.0,
        fall_hysteresis_ticks=3,
        camera_names=("front_depth",),
        camera_max_gap_s=0.15,
        camera_occlusion_warn_frac=0.30,
        policy_latency_warn_ms=15.0,
    )


def test_torque_headroom_monotonicity_sustained_saturation_and_slew_spikes() -> None:
    """Protects `torque_headroom_alert_monotone` and sustained near-limit hip climb detection."""
    spec = _quad_spec()
    # Ramp smoothly to 18.6 / 20.0 Nm (93.0%) for 5 ticks, then inject a 15 Nm slew drop.
    torques = [4.0, 10.0, 17.4, 18.2, 18.6, 18.4, 18.6, 18.2, 3.0]
    samples = [
        TelemetrySample(t_s=0.02 * i, joint_torques_nm={"hip_fl": tau, "knee_fl": 6.0})
        for i, tau in enumerate(torques)
    ]
    report = audit_telemetry_stream(samples, spec)

    assert not report.passed
    assert report.per_joint_peak_torque_nm["hip_fl"] == pytest.approx(18.6)
    assert report.per_joint_peak_headroom_ratio["hip_fl"] == pytest.approx(18.6 / 20.0)
    assert report.per_joint_min_margin_nm["hip_fl"] == pytest.approx(1.4)
    assert report.headroom_crit_ticks == 5
    assert report.headroom_warn_ticks >= report.headroom_crit_ticks  # monotonicity
    assert report.headroom_warn_ticks == 6  # includes 17.4 / 20.0 = 87.0%
    assert report.sustained_saturation_windows == 1
    assert report.slew_spike_count == 1


def test_fall_hysteresis_camera_occlusion_dropout_and_latency_overrun() -> None:
    """Protects fall hysteresis (no glitch false-positives), camera occlusion/gaps, and reports."""
    spec = _quad_spec()
    assert camera_occlusion_fraction(100, 100) == pytest.approx(0.0)
    assert camera_occlusion_fraction(0, 100) == pytest.approx(1.0)
    assert camera_occlusion_fraction(58, 100) == pytest.approx(0.42)

    samples = [
        # 2-tick tilt glitch (< 3-tick hysteresis) must NOT trigger a fall.
        TelemetrySample(
            t_s=0.00,
            joint_torques_nm={"hip_fl": 5.0, "knee_fl": 6.0},
            roll_rad=1.2,
            camera_valid_px={"front_depth": (100, 100)},
            camera_timestamps_s={"front_depth": 0.00},
            policy_latency_ms=8.0,
        ),
        TelemetrySample(
            t_s=0.02,
            joint_torques_nm={"hip_fl": 5.0, "knee_fl": 6.0},
            roll_rad=1.2,
            camera_valid_px={"front_depth": (58, 100)},  # 42% occluded
            camera_timestamps_s={"front_depth": 0.02},
            policy_latency_ms=22.5,  # latency overrun
        ),
        TelemetrySample(
            t_s=0.04,
            joint_torques_nm={"hip_fl": 5.0, "knee_fl": 6.0},
            roll_rad=0.1,  # recovers -> resets fall streak
            camera_valid_px={"front_depth": (100, 100)},
            camera_timestamps_s={"front_depth": 0.30},  # 0.28s > 0.15s dropout
            policy_latency_ms=9.0,
        ),
        # 3 consecutive inverted ticks -> triggers exactly 1 fall event.
        TelemetrySample(t_s=0.06, joint_torques_nm={"hip_fl": 4.0, "knee_fl": 4.0}, pitch_rad=1.3),
        TelemetrySample(t_s=0.08, joint_torques_nm={"hip_fl": 4.0, "knee_fl": 4.0}, pitch_rad=1.3),
        TelemetrySample(t_s=0.10, joint_torques_nm={"hip_fl": 4.0, "knee_fl": 4.0}, pitch_rad=1.3),
    ]
    report = audit_telemetry_stream(samples, spec)
    assert not report.passed
    assert report.fall_event_count == 1
    assert report.camera_occlusion_events == 1
    assert report.camera_dropout_count == 1
    assert report.policy_latency_overruns == 1

    md = report.to_markdown()
    assert "ATTENTION REQUIRED" in md
    assert "`hip_fl`" in md
    assert "fall_detected" in md


def test_nominal_run_passes_and_cli_round_trips_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Negative control: healthy run within all contracts passes CLI with exit code 0."""
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "joint_names": ["hip_fl", "knee_fl"],
                "tau_max_nm": {"hip_fl": 20.0, "knee_fl": 24.0},
                "camera_names": ["front_depth"],
            }
        ),
        encoding="utf-8",
    )
    run_path = tmp_path / "run.jsonl"
    rows = [
        {
            "t_s": 0.02 * i,
            "joint_torques_nm": {"hip_fl": 6.0 + 0.3 * i, "knee_fl": 8.0},
            "roll_rad": 0.05,
            "pitch_rad": 0.04,
            "camera_valid_px": {"front_depth": [95, 100]},
            "camera_timestamps_s": {"front_depth": 0.02 * i},
            "policy_latency_ms": 6.5,
        }
        for i in range(6)
    ]
    run_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    rc = run_audit_main(["--input", str(run_path), "--spec", str(spec_path), "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["events"] == []
    assert payload["per_joint_min_margin_nm"]["hip_fl"] == pytest.approx(20.0 - 7.5)
