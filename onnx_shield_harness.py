"""Fixed-PD joint-target torque-headroom shield and closed-loop ONNX policy harness.

Implements the policy-agnostic runtime safety envelopes proven in
`Axioms/VerifiedShield.lean` (`fixed_pd_qdes_torque_headroom`,
`fixed_pd_qdes_rate_slew_safe`, `latched_fallen_passive_safe`, and
`nav_velocity_envelope_from_map_uncertainty`).

Key guarantees for end-to-end RL policies trained at fixed PD gains:
  1. Never mutates `(kp, kd)` at runtime; projects only `q_des` into the exact
     closed-form headroom + slew interval.
  2. Policy-agnostic across daily `policy.onnx` retrains: safety bounds hold
     for any arbitrary neural command `q_des`, and commands already inside safe
     headroom pass through unmodified (`q_des_safe == q_des`).
  3. Monotone latched-fallen protection zeroes neural actuation and applies
     pure passive damping once sustained inversion is detected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FixedPDShieldConfig:
    """Immutable per-joint fixed-PD and safety-envelope parameters."""

    kp: np.ndarray
    kd: np.ndarray
    tau_max: np.ndarray
    tau_margin: np.ndarray | float = 0.0
    dtau_max: np.ndarray | float = float("inf")
    fall_tilt_rad: float = 1.05
    fall_hysteresis_ticks: int = 4
    passive_damp: np.ndarray | float = 2.5

    def __post_init__(self) -> None:
        kp = np.asarray(self.kp, dtype=np.float64)
        kd = np.asarray(self.kd, dtype=np.float64)
        tau_max = np.asarray(self.tau_max, dtype=np.float64)
        if kp.ndim != 1 or kp.size == 0:
            raise ValueError("kp must be a non-empty 1D array")
        if kd.shape != kp.shape or tau_max.shape != kp.shape:
            raise ValueError("kp, kd, and tau_max must share identical 1D shape")
        if np.any(kp <= 0.0):
            raise ValueError("all kp gains must be strictly positive")
        if np.any(kd < 0.0):
            raise ValueError("all kd gains must be non-negative")
        if np.any(tau_max <= 0.0):
            raise ValueError("all tau_max limits must be strictly positive")

        tau_margin = np.broadcast_to(np.asarray(self.tau_margin, dtype=np.float64), kp.shape).copy()
        dtau_max = np.broadcast_to(np.asarray(self.dtau_max, dtype=np.float64), kp.shape).copy()
        passive_damp = np.broadcast_to(
            np.asarray(self.passive_damp, dtype=np.float64), kp.shape
        ).copy()

        if np.any(tau_margin < 0.0) or np.any(tau_margin > tau_max):
            raise ValueError("tau_margin must satisfy 0 <= tau_margin <= tau_max")
        if np.any(dtau_max < 0.0):
            raise ValueError("dtau_max must be non-negative")
        if np.any(passive_damp < 0.0):
            raise ValueError("passive_damp must be non-negative")
        if self.fall_hysteresis_ticks < 1:
            raise ValueError("fall_hysteresis_ticks must be >= 1")

        object.__setattr__(self, "kp", kp.copy())
        object.__setattr__(self, "kd", kd.copy())
        object.__setattr__(self, "tau_max", tau_max.copy())
        object.__setattr__(self, "tau_margin", tau_margin)
        object.__setattr__(self, "dtau_max", dtau_max)
        object.__setattr__(self, "passive_damp", passive_damp)

    @property
    def n_joints(self) -> int:
        return int(self.kp.size)

    @property
    def tau_limit(self) -> np.ndarray:
        return self.tau_max - self.tau_margin


@dataclass(frozen=True)
class ShieldStepResult:
    """Output and telemetry from one fixed-PD joint-target shield tick."""

    q_des_safe: np.ndarray
    tau_out: np.ndarray
    tau_raw: np.ndarray
    intervened: bool
    intervened_joints: np.ndarray
    peak_headroom_ratio: float
    min_headroom_margin_nm: float
    max_slew_delta_nm: float
    fallen_latched: bool


def fixed_pd_torque(
    kp: np.ndarray,
    kd: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    q_des: np.ndarray,
) -> np.ndarray:
    """Compute fixed-PD joint torques `kp * (q_des - q) - kd * dq`."""
    return kp * (q_des - q) - kd * dq


def nav_velocity_envelope(
    v_cmd: float,
    w_cmd: float,
    *,
    v_max: float,
    w_max: float,
    map_confidence: float,
) -> tuple[float, float]:
    """Scale high-level `(v_cmd, w_cmd)` by map/perception confidence in `[0, 1]`.

    Matches `VerifiedShield.nav_velocity_envelope_from_map_uncertainty` without
    touching inner-loop PD gains.
    """
    if v_max < 0.0 or w_max < 0.0:
        raise ValueError("v_max and w_max must be non-negative")
    conf = float(np.clip(map_confidence, 0.0, 1.0))
    v_bound = v_max * conf
    w_bound = w_max * conf
    v_safe = float(np.clip(v_cmd, -v_bound, v_bound))
    w_safe = float(np.clip(w_cmd, -w_bound, w_bound))
    return v_safe, w_safe


class FixedPDJointTargetShield:
    """Runtime torque-headroom, slew, and latched-fallen shield at strictly fixed `(kp, kd)`."""

    def __init__(self, config: FixedPDShieldConfig) -> None:
        self.config = config
        self._tau_prev: np.ndarray | None = None
        self._fall_streak: int = 0
        self._fallen_latched: bool = False
        self.total_ticks: int = 0
        self.intervened_ticks: int = 0
        self.peak_headroom_ratio_seen: float = 0.0

    @property
    def fallen_latched(self) -> bool:
        return self._fallen_latched

    def reset(self) -> None:
        """Reset per-episode latch, previous torque state, and counters."""
        self._tau_prev = None
        self._fall_streak = 0
        self._fallen_latched = False
        self.total_ticks = 0
        self.intervened_ticks = 0
        self.peak_headroom_ratio_seen = 0.0

    def filter_q_des(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_des: np.ndarray,
        *,
        tilt_rad: float = 0.0,
        force_fall_trigger: bool = False,
        tol: float = 1e-12,
    ) -> ShieldStepResult:
        """Project neural joint target `q_des` into the Lean-certified fixed-PD safe set."""
        cfg = self.config
        q_arr = np.asarray(q, dtype=np.float64)
        dq_arr = np.asarray(dq, dtype=np.float64)
        q_des_arr = np.asarray(q_des, dtype=np.float64)
        if (
            q_arr.shape != cfg.kp.shape
            or dq_arr.shape != cfg.kp.shape
            or q_des_arr.shape != cfg.kp.shape
        ):
            raise ValueError(f"Expected 1D arrays of shape {cfg.kp.shape}")

        self.total_ticks += 1
        tau_raw = fixed_pd_torque(cfg.kp, cfg.kd, q_arr, dq_arr, q_des_arr)

        if force_fall_trigger or abs(float(tilt_rad)) > cfg.fall_tilt_rad:
            self._fall_streak += 1
        else:
            self._fall_streak = 0

        if self._fall_streak >= cfg.fall_hysteresis_ticks or force_fall_trigger:
            self._fallen_latched = True

        if self._fallen_latched:
            tau_passive = -cfg.passive_damp * dq_arr
            q_safe = q_arr + (cfg.kd * dq_arr + tau_passive) / cfg.kp
            slew_delta = (
                float(np.max(np.abs(tau_passive - self._tau_prev)))
                if self._tau_prev is not None
                else 0.0
            )
            self._tau_prev = tau_passive.copy()
            self.intervened_ticks += 1
            peak_ratio = float(np.max(np.abs(tau_passive) / cfg.tau_max))
            min_margin = float(np.min(cfg.tau_max - np.abs(tau_passive)))
            self.peak_headroom_ratio_seen = max(self.peak_headroom_ratio_seen, peak_ratio)
            return ShieldStepResult(
                q_des_safe=q_safe,
                tau_out=tau_passive,
                tau_raw=tau_raw,
                intervened=True,
                intervened_joints=np.ones(cfg.n_joints, dtype=bool),
                peak_headroom_ratio=peak_ratio,
                min_headroom_margin_nm=min_margin,
                max_slew_delta_nm=slew_delta,
                fallen_latched=True,
            )

        tau_limit = cfg.tau_limit
        if self._tau_prev is None or np.all(np.isinf(cfg.dtau_max)):
            tau_lo = -tau_limit
            tau_hi = tau_limit
        else:
            prev_clamped = np.clip(self._tau_prev, -tau_limit, tau_limit)
            tau_lo = np.maximum(-tau_limit, prev_clamped - cfg.dtau_max)
            tau_hi = np.minimum(tau_limit, prev_clamped + cfg.dtau_max)

        q_lo = q_arr + (cfg.kd * dq_arr + tau_lo) / cfg.kp
        q_hi = q_arr + (cfg.kd * dq_arr + tau_hi) / cfg.kp
        q_safe = np.clip(q_des_arr, q_lo, q_hi)
        tau_out = fixed_pd_torque(cfg.kp, cfg.kd, q_arr, dq_arr, q_safe)

        intervened_joints = np.abs(q_safe - q_des_arr) > tol
        intervened = bool(np.any(intervened_joints))
        if intervened:
            self.intervened_ticks += 1

        slew_delta = (
            float(np.max(np.abs(tau_out - self._tau_prev))) if self._tau_prev is not None else 0.0
        )
        self._tau_prev = tau_out.copy()

        peak_ratio = float(np.max(np.abs(tau_out) / cfg.tau_max))
        min_margin = float(np.min(cfg.tau_max - np.abs(tau_out)))
        self.peak_headroom_ratio_seen = max(self.peak_headroom_ratio_seen, peak_ratio)

        return ShieldStepResult(
            q_des_safe=q_safe,
            tau_out=tau_out,
            tau_raw=tau_raw,
            intervened=intervened,
            intervened_joints=intervened_joints,
            peak_headroom_ratio=peak_ratio,
            min_headroom_margin_nm=min_margin,
            max_slew_delta_nm=slew_delta,
            fallen_latched=False,
        )


class ONNXClosedLoopPolicyWrapper:
    """Policy adapter wrapping an ONNX Runtime session or callable neural policy.

    Supports both stateless `fn(obs) -> q_des` policies and recurrent/memory
    policies `fn(obs, hidden) -> (q_des, next_hidden)` so downstream robots can
    plug in their production `policy.onnx` without touching inner-loop PD gains.
    """

    def __init__(
        self,
        policy: Callable[..., Any] | str | Path,
        *,
        input_name: str | None = None,
        output_name: str | None = None,
        hidden_input_name: str | None = None,
        hidden_output_name: str | None = None,
        initial_hidden: np.ndarray | None = None,
        providers: list[str] | None = None,
    ) -> None:
        self._callable: Callable[..., Any] | None = None
        self._session: Any = None
        self._input_name = input_name
        self._output_name = output_name
        self._hidden_input_name = hidden_input_name
        self._hidden_output_name = hidden_output_name
        self._initial_hidden = (
            None if initial_hidden is None else np.asarray(initial_hidden, dtype=np.float32).copy()
        )
        self._hidden = None if self._initial_hidden is None else self._initial_hidden.copy()

        if callable(policy):
            self._callable = policy
        else:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    "onnxruntime is required to load an .onnx model path; install onnxruntime "
                    "or pass a callable policy."
                ) from exc
            sess_providers = providers or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(policy), providers=sess_providers)
            if self._input_name is None:
                self._input_name = self._session.get_inputs()[0].name
            if self._output_name is None:
                self._output_name = self._session.get_outputs()[0].name

    def reset(self) -> None:
        self._hidden = None if self._initial_hidden is None else self._initial_hidden.copy()

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Compute raw neural joint targets `q_des` for observation `obs`."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        if self._callable is not None:
            if self._hidden is not None:
                out = self._callable(obs_arr, self._hidden)
                if not isinstance(out, tuple) or len(out) != 2:
                    raise ValueError("Stateful callable policy must return (q_des, next_hidden)")
                q_des, next_h = out
                self._hidden = np.asarray(next_h, dtype=np.float32)
                return np.asarray(q_des, dtype=np.float64).reshape(-1)
            return np.asarray(self._callable(obs_arr), dtype=np.float64).reshape(-1)

        assert self._session is not None and self._input_name is not None
        feed: dict[str, np.ndarray] = {self._input_name: obs_arr}
        out_names = [self._output_name] if self._output_name is not None else None
        if self._hidden is not None and self._hidden_input_name is not None:
            feed[self._hidden_input_name] = self._hidden
            if self._hidden_output_name is not None and out_names is not None:
                out_names.append(self._hidden_output_name)
        outputs = self._session.run(out_names, feed)
        if self._hidden is not None and len(outputs) >= 2:
            self._hidden = np.asarray(outputs[1], dtype=np.float32)
        return np.asarray(outputs[0], dtype=np.float64).reshape(-1)


@dataclass
class ClosedLoopComparisonMetrics:
    """Paired unshielded vs. fixed-PD shielded rollout metrics."""

    unshielded_peak_headroom_ratio: float
    shielded_peak_headroom_ratio: float
    unshielded_torque_violations: int
    shielded_torque_violations: int
    unshielded_slew_violations: int
    shielded_slew_violations: int
    tracking_rmse_unshielded: float
    tracking_rmse_shielded: float
    intervention_rate: float
    kp_unchanged: bool
    fallen_latched: bool
    extra: dict[str, Any] = field(default_factory=dict)


def evaluate_fixed_pd_closed_loop(
    policy: ONNXClosedLoopPolicyWrapper,
    shield_cfg: FixedPDShieldConfig,
    *,
    n_steps: int,
    step_env: Callable[
        [np.ndarray, int], tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]
    ],
    reset_env: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray, float]],
) -> ClosedLoopComparisonMetrics:
    """Compare an arbitrary neural policy unshielded vs. wrapped by `FixedPDJointTargetShield`.

    `reset_env()` returns `(obs, q, dq, tilt_rad)`.
    `step_env(q_des_applied, step_idx)` advances one control tick at the environment's
    fixed `(kp, kd)` and returns `(next_obs, next_q, next_dq, next_tilt_rad, q_ref)`.
    """

    def _rollout(use_shield: bool) -> dict[str, Any]:
        policy.reset()
        shield = FixedPDJointTargetShield(shield_cfg)
        kp_before = shield.config.kp.copy()
        obs, q, dq, tilt = reset_env()
        tau_prev: np.ndarray | None = None
        peak_ratio = 0.0
        torque_viols = 0
        slew_viols = 0
        sq_err_sum = 0.0
        n_err = 0

        for t in range(n_steps):
            q_des_raw = policy.act(obs)
            if use_shield:
                res = shield.filter_q_des(q, dq, q_des_raw, tilt_rad=tilt)
                q_cmd = res.q_des_safe
                tau_applied = res.tau_out
            else:
                q_cmd = q_des_raw
                tau_applied = fixed_pd_torque(shield_cfg.kp, shield_cfg.kd, q, dq, q_cmd)

            ratio = float(np.max(np.abs(tau_applied) / shield_cfg.tau_max))
            peak_ratio = max(peak_ratio, ratio)
            if np.any(np.abs(tau_applied) > shield_cfg.tau_limit + 1e-6):
                torque_viols += 1
            if tau_prev is not None and np.any(
                np.abs(tau_applied - tau_prev) > shield_cfg.dtau_max + 1e-6
            ):
                slew_viols += 1
            tau_prev = tau_applied.copy()

            obs, q, dq, tilt, q_ref = step_env(q_cmd, t)
            diff = q - np.asarray(q_ref, dtype=np.float64)
            sq_err_sum += float(np.mean(diff * diff))
            n_err += 1

        return {
            "peak_ratio": peak_ratio,
            "torque_viols": torque_viols,
            "slew_viols": slew_viols,
            "rmse": float(np.sqrt(sq_err_sum / max(1, n_err))),
            "intervention_rate": shield.intervened_ticks / max(1, shield.total_ticks),
            "kp_unchanged": bool(np.array_equal(kp_before, shield.config.kp)),
            "fallen_latched": shield.fallen_latched,
        }

    unsh = _rollout(use_shield=False)
    shld = _rollout(use_shield=True)
    return ClosedLoopComparisonMetrics(
        unshielded_peak_headroom_ratio=unsh["peak_ratio"],
        shielded_peak_headroom_ratio=shld["peak_ratio"],
        unshielded_torque_violations=unsh["torque_viols"],
        shielded_torque_violations=shld["torque_viols"],
        unshielded_slew_violations=unsh["slew_viols"],
        shielded_slew_violations=shld["slew_viols"],
        tracking_rmse_unshielded=unsh["rmse"],
        tracking_rmse_shielded=shld["rmse"],
        intervention_rate=shld["intervention_rate"],
        kp_unchanged=shld["kp_unchanged"],
        fallen_latched=shld["fallen_latched"],
    )
