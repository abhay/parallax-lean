"""Schema-configurable robot telemetry & run audit engine.

Implements the hardware-agnostic audit threshold contracts proven in
`Axioms/TelemetryAudit.lean`:
  - `torque_headroom_alert_monotone`: per-joint torque utilization ratio,
    positive hardware reserve (`tau_max - |tau|`), and sustained saturation windows.
  - `sustained_fall_hysteresis_sound`: hysteresis-gated tilt/fall detection
    rejecting single-tick IMU glitches while catching real inversions.
  - `camera_occlusion_fraction_bounds`: per-camera blanking/occlusion fractions
    and frame-gap dropout detection, plus policy latency overrun flags.

Downstream robot integrations (e.g., MCAP log readers) convert robot-specific
topics into `TelemetrySample` records and call `audit_telemetry_stream()`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunAuditSpec:
    """Hardware-agnostic audit thresholds for any legged robot."""

    joint_names: tuple[str, ...]
    tau_max_nm: Mapping[str, float]
    headroom_warn_ratio: float = 0.85
    headroom_crit_ratio: float = 0.90
    sustained_sat_ticks: int = 5
    dtau_slew_max_nm: float | Mapping[str, float] = 12.0
    fall_tilt_rad: float = 1.05
    fall_hysteresis_ticks: int = 4
    camera_names: tuple[str, ...] = ()
    camera_max_gap_s: float = 0.20
    camera_occlusion_warn_frac: float = 0.30
    policy_latency_warn_ms: float = 20.0

    def __post_init__(self) -> None:
        if not self.joint_names:
            raise ValueError("joint_names must be non-empty")
        for j in self.joint_names:
            if j not in self.tau_max_nm or float(self.tau_max_nm[j]) <= 0.0:
                raise ValueError(f"Joint {j!r} must have strictly positive tau_max_nm")
        if not (0.0 < self.headroom_warn_ratio <= self.headroom_crit_ratio <= 1.0):
            raise ValueError("Must satisfy 0 < headroom_warn_ratio <= headroom_crit_ratio <= 1.0")
        if self.sustained_sat_ticks < 1 or self.fall_hysteresis_ticks < 1:
            raise ValueError("Hysteresis and sustained tick counts must be >= 1")
        if self.camera_max_gap_s <= 0.0:
            raise ValueError("camera_max_gap_s must be strictly positive")
        if not (0.0 <= self.camera_occlusion_warn_frac <= 1.0):
            raise ValueError("camera_occlusion_warn_frac must lie in [0, 1]")

    def slew_limit(self, joint: str) -> float:
        if isinstance(self.dtau_slew_max_nm, Mapping):
            return float(self.dtau_slew_max_nm[joint])
        return float(self.dtau_slew_max_nm)


@dataclass(frozen=True)
class TelemetrySample:
    """Single timestamped telemetry tick from a real robot log or simulation."""

    t_s: float
    joint_torques_nm: Mapping[str, float]
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    fallen_latched: bool = False
    camera_valid_px: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    camera_timestamps_s: Mapping[str, float] = field(default_factory=dict)
    policy_latency_ms: float | None = None


@dataclass(frozen=True)
class AuditEvent:
    """Timestamped anomaly or near-miss mined from a telemetry run."""

    t_s: float
    severity: str
    category: str
    detail: str
    metrics: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditReport:
    """Structured run audit report with JSON & Markdown serialization."""

    n_samples: int
    duration_s: float
    per_joint_peak_torque_nm: dict[str, float]
    per_joint_peak_headroom_ratio: dict[str, float]
    per_joint_min_margin_nm: dict[str, float]
    headroom_warn_ticks: int
    headroom_crit_ticks: int
    sustained_saturation_windows: int
    slew_spike_count: int
    fall_event_count: int
    camera_dropout_count: int
    camera_occlusion_events: int
    policy_latency_overruns: int
    events: tuple[AuditEvent, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["events"] = [asdict(e) for e in self.events]
        return payload

    def to_markdown(self, title: str = "Robot Run Audit Report") -> str:
        status = "PASS" if self.passed else "ATTENTION REQUIRED"
        lines = [
            f"# {title} — {status}",
            "",
            f"- **Samples:** {self.n_samples} ({self.duration_s:.2f} s)",
            f"- **Torque Headroom Ticks:** {self.headroom_warn_ticks} warn, "
            f"{self.headroom_crit_ticks} crit, "
            f"{self.sustained_saturation_windows} sustained saturation windows",
            f"- **Slew Spikes:** {self.slew_spike_count} | "
            f"**Fall Events:** {self.fall_event_count}",
            f"- **Camera:** {self.camera_dropout_count} dropouts, "
            f"{self.camera_occlusion_events} occlusion alerts | "
            f"**Policy Latency Overruns:** {self.policy_latency_overruns}",
            "",
            "## Per-Joint Peak Torque Headroom",
            "",
            "| Joint | Peak Torque (Nm) | Peak Utilization | Min Reserve (Nm) |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for j, peak_tau in self.per_joint_peak_torque_nm.items():
            ratio = self.per_joint_peak_headroom_ratio[j]
            margin = self.per_joint_min_margin_nm[j]
            lines.append(f"| `{j}` | {peak_tau:.2f} | {ratio * 100.0:.1f}% | {margin:.2f} |")

        if self.events:
            lines.extend(["", "## Flagged Events", ""])
            for ev in self.events[:25]:
                lines.append(
                    f"- `t={ev.t_s:.3f}s` **[{ev.severity}]** `{ev.category}`: {ev.detail}"
                )
            if len(self.events) > 25:
                lines.append(f"- _... {len(self.events) - 25} additional events omitted_")
        return "\n".join(lines)


def camera_occlusion_fraction(valid_px: int, total_px: int) -> float:
    """Compute blanked/occluded fraction matching `TelemetryAudit.cameraOcclusionFraction`."""
    if total_px <= 0:
        raise ValueError("total_px must be strictly positive")
    if valid_px < 0 or valid_px > total_px:
        raise ValueError("valid_px must satisfy 0 <= valid_px <= total_px")
    return 1.0 - (float(valid_px) / float(total_px))


def audit_telemetry_stream(
    samples: Iterable[TelemetrySample],
    spec: RunAuditSpec,
) -> AuditReport:
    """Audit a chronological stream of `TelemetrySample` ticks against `spec`."""
    sample_list = list(samples)
    peak_tau = {j: 0.0 for j in spec.joint_names}
    peak_ratio = {j: 0.0 for j in spec.joint_names}
    min_margin = {j: float(spec.tau_max_nm[j]) for j in spec.joint_names}

    if not sample_list:
        return AuditReport(
            n_samples=0,
            duration_s=0.0,
            per_joint_peak_torque_nm=peak_tau,
            per_joint_peak_headroom_ratio=peak_ratio,
            per_joint_min_margin_nm=min_margin,
            headroom_warn_ticks=0,
            headroom_crit_ticks=0,
            sustained_saturation_windows=0,
            slew_spike_count=0,
            fall_event_count=0,
            camera_dropout_count=0,
            camera_occlusion_events=0,
            policy_latency_overruns=0,
            events=(),
            passed=True,
        )

    events: list[AuditEvent] = []
    warn_ticks = 0
    crit_ticks = 0
    sat_windows = 0
    slew_spikes = 0
    fall_events = 0
    cam_dropouts = 0
    cam_occlusions = 0
    latency_overruns = 0

    prev_tau: dict[str, float] = {}
    sat_streak = {j: 0 for j in spec.joint_names}
    sat_start_t: dict[str, float | None] = {j: None for j in spec.joint_names}
    fall_streak = 0
    in_fall_episode = False
    last_cam_t: dict[str, float] = {}

    for sample in sample_list:
        t = float(sample.t_s)
        tick_warn = False
        tick_crit = False

        for j in spec.joint_names:
            tau = float(sample.joint_torques_nm.get(j, 0.0))
            abs_tau = abs(tau)
            tmax = float(spec.tau_max_nm[j])
            ratio = abs_tau / tmax
            margin = tmax - abs_tau

            if abs_tau > peak_tau[j]:
                peak_tau[j] = abs_tau
            if ratio > peak_ratio[j]:
                peak_ratio[j] = ratio
            if margin < min_margin[j]:
                min_margin[j] = margin

            if ratio >= spec.headroom_crit_ratio:
                tick_crit = True
                tick_warn = True
                if sat_streak[j] == 0:
                    sat_start_t[j] = t
                sat_streak[j] += 1
                if sat_streak[j] == spec.sustained_sat_ticks:
                    sat_windows += 1
                    events.append(
                        AuditEvent(
                            t_s=sat_start_t[j] if sat_start_t[j] is not None else t,
                            severity="CRIT",
                            category="sustained_torque_saturation",
                            detail=(
                                f"Joint {j} exceeded {spec.headroom_crit_ratio * 100:.0f}% "
                                f"torque headroom ({abs_tau:.2f}/{tmax:.1f} Nm) for "
                                f">= {spec.sustained_sat_ticks} consecutive ticks"
                            ),
                            metrics={
                                "joint": j,
                                "torque_nm": round(abs_tau, 3),
                                "tau_max_nm": tmax,
                                "ratio": round(ratio, 4),
                            },
                        )
                    )
            else:
                if ratio >= spec.headroom_warn_ratio:
                    tick_warn = True
                sat_streak[j] = 0
                sat_start_t[j] = None

            if j in prev_tau:
                dtau = abs(tau - prev_tau[j])
                slew_lim = spec.slew_limit(j)
                if dtau > slew_lim:
                    slew_spikes += 1
                    events.append(
                        AuditEvent(
                            t_s=t,
                            severity="WARN",
                            category="torque_slew_spike",
                            detail=(
                                f"Joint {j} torque slew {dtau:.2f} Nm > limit {slew_lim:.2f} Nm"
                            ),
                            metrics={"joint": j, "dtau_nm": round(dtau, 3), "limit_nm": slew_lim},
                        )
                    )
            prev_tau[j] = tau

        if tick_warn:
            warn_ticks += 1
        if tick_crit:
            crit_ticks += 1

        # Fall hysteresis check (`sustained_fall_hysteresis_sound`)
        tilt_mag = math.hypot(float(sample.roll_rad), float(sample.pitch_rad))
        if tilt_mag > spec.fall_tilt_rad or sample.fallen_latched:
            fall_streak += 1
            if (
                fall_streak == spec.fall_hysteresis_ticks or sample.fallen_latched
            ) and not in_fall_episode:
                in_fall_episode = True
                fall_events += 1
                events.append(
                    AuditEvent(
                        t_s=t,
                        severity="CRIT",
                        category="fall_detected",
                        detail=(
                            f"Sustained tilt {math.degrees(tilt_mag):.1f} deg "
                            f"(latched={sample.fallen_latched})"
                        ),
                        metrics={
                            "tilt_deg": round(math.degrees(tilt_mag), 2),
                            "streak": fall_streak,
                        },
                    )
                )
        else:
            fall_streak = 0
            in_fall_episode = False

        # Camera occlusion & frame-gap checks
        cams_to_check = (
            set(spec.camera_names)
            | set(sample.camera_valid_px.keys())
            | set(sample.camera_timestamps_s.keys())
        )
        for cam in sorted(cams_to_check):
            if cam in sample.camera_valid_px:
                valid_px, total_px = sample.camera_valid_px[cam]
                occ_frac = camera_occlusion_fraction(valid_px, total_px)
                if occ_frac >= spec.camera_occlusion_warn_frac:
                    cam_occlusions += 1
                    events.append(
                        AuditEvent(
                            t_s=t,
                            severity="WARN",
                            category="camera_occlusion",
                            detail=(
                                f"Camera {cam} blanked/occluded fraction {occ_frac * 100:.1f}% "
                                f">= {spec.camera_occlusion_warn_frac * 100:.0f}%"
                            ),
                            metrics={"camera": cam, "occlusion_frac": round(occ_frac, 4)},
                        )
                    )
            if cam in sample.camera_timestamps_s:
                cam_t = float(sample.camera_timestamps_s[cam])
                if cam in last_cam_t:
                    gap = cam_t - last_cam_t[cam]
                    if gap > spec.camera_max_gap_s:
                        cam_dropouts += 1
                        events.append(
                            AuditEvent(
                                t_s=t,
                                severity="WARN",
                                category="camera_dropout",
                                detail=(
                                    f"Camera {cam} frame gap {gap * 1000.0:.1f} ms exceeds "
                                    f"{spec.camera_max_gap_s * 1000.0:.1f} ms"
                                ),
                                metrics={"camera": cam, "gap_s": round(gap, 4)},
                            )
                        )
                last_cam_t[cam] = cam_t

        if (
            sample.policy_latency_ms is not None
            and float(sample.policy_latency_ms) > spec.policy_latency_warn_ms
        ):
            latency_overruns += 1
            events.append(
                AuditEvent(
                    t_s=t,
                    severity="WARN",
                    category="policy_latency_overrun",
                    detail=(
                        f"Policy latency {sample.policy_latency_ms:.2f} ms > "
                        f"{spec.policy_latency_warn_ms:.1f} ms"
                    ),
                    metrics={"latency_ms": round(float(sample.policy_latency_ms), 3)},
                )
            )

    duration_s = max(0.0, float(sample_list[-1].t_s) - float(sample_list[0].t_s))
    has_crit = any(ev.severity == "CRIT" for ev in events)
    return AuditReport(
        n_samples=len(sample_list),
        duration_s=duration_s,
        per_joint_peak_torque_nm=peak_tau,
        per_joint_peak_headroom_ratio=peak_ratio,
        per_joint_min_margin_nm=min_margin,
        headroom_warn_ticks=warn_ticks,
        headroom_crit_ticks=crit_ticks,
        sustained_saturation_windows=sat_windows,
        slew_spike_count=slew_spikes,
        fall_event_count=fall_events,
        camera_dropout_count=cam_dropouts,
        camera_occlusion_events=cam_occlusions,
        policy_latency_overruns=latency_overruns,
        events=tuple(events),
        passed=not has_crit,
    )


def load_jsonl_telemetry(path: str | Path) -> list[TelemetrySample]:
    """Load generic JSONL telemetry records into `TelemetrySample` instances."""
    samples: list[TelemetrySample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        cam_px = {k: (int(v[0]), int(v[1])) for k, v in raw.get("camera_valid_px", {}).items()}
        samples.append(
            TelemetrySample(
                t_s=float(raw["t_s"]),
                joint_torques_nm={k: float(v) for k, v in raw.get("joint_torques_nm", {}).items()},
                roll_rad=float(raw.get("roll_rad", 0.0)),
                pitch_rad=float(raw.get("pitch_rad", 0.0)),
                fallen_latched=bool(raw.get("fallen_latched", False)),
                camera_valid_px=cam_px,
                camera_timestamps_s={
                    k: float(v) for k, v in raw.get("camera_timestamps_s", {}).items()
                },
                policy_latency_ms=(
                    None
                    if raw.get("policy_latency_ms") is None
                    else float(raw["policy_latency_ms"])
                ),
            )
        )
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a JSONL robot telemetry run.")
    parser.add_argument("--input", required=True, help="Path to JSONL telemetry stream")
    parser.add_argument("--spec", required=True, help="Path to JSON RunAuditSpec file")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)

    raw_spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    spec = RunAuditSpec(
        joint_names=tuple(raw_spec["joint_names"]),
        tau_max_nm=raw_spec["tau_max_nm"],
        headroom_warn_ratio=float(raw_spec.get("headroom_warn_ratio", 0.85)),
        headroom_crit_ratio=float(raw_spec.get("headroom_crit_ratio", 0.90)),
        sustained_sat_ticks=int(raw_spec.get("sustained_sat_ticks", 5)),
        dtau_slew_max_nm=raw_spec.get("dtau_slew_max_nm", 12.0),
        fall_tilt_rad=float(raw_spec.get("fall_tilt_rad", 1.05)),
        fall_hysteresis_ticks=int(raw_spec.get("fall_hysteresis_ticks", 4)),
        camera_names=tuple(raw_spec.get("camera_names", ())),
        camera_max_gap_s=float(raw_spec.get("camera_max_gap_s", 0.20)),
        camera_occlusion_warn_frac=float(raw_spec.get("camera_occlusion_warn_frac", 0.30)),
        policy_latency_warn_ms=float(raw_spec.get("policy_latency_warn_ms", 20.0)),
    )
    samples = load_jsonl_telemetry(args.input)
    report = audit_telemetry_stream(samples, spec)
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.to_markdown())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
