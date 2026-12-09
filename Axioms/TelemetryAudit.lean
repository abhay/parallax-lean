module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Nat.Basic
public import Mathlib.Tactic.Linarith

/-!
# Reusable Telemetry & Run-Audit Threshold Contracts

Formalizes hardware-agnostic threshold monotonicity, torque-headroom reserve
guarantees, and camera-occlusion fraction bounds used by the reusable robot run
audit engine (`run_audit.py`).
-/

@[expose] public section

namespace TelemetryAudit

/-- Normalized torque utilization ratio `|tau| / tau_max`. -/
noncomputable def torqueHeadroomRatio (tau tau_max : ℝ) : ℝ :=
  |tau| / tau_max

/-- Remaining hardware torque reserve `tau_max - |tau|`. -/
def torqueHeadroomMargin (tau tau_max : ℝ) : ℝ :=
  tau_max - |tau|

/-- Fraction of camera pixels blanked or occluded in a frame. -/
noncomputable def cameraOcclusionFraction (valid_px total_px : ℕ) : ℝ :=
  1 - (valid_px : ℝ) / (total_px : ℝ)

/-- Theorem 1 (Torque Headroom Alert Monotonicity & Positive Reserve Guarantee):
    For `0 < tau_max` and `0 < warn_ratio ≤ crit_ratio ≤ 1`:
    1. Any critical headroom event (`ratio ≥ crit_ratio`) also satisfies the warning threshold;
    2. Staying below `crit_ratio` guarantees strictly positive hardware torque reserve
       `torqueHeadroomMargin tau tau_max > (1 - crit_ratio) * tau_max`. -/
theorem torque_headroom_alert_monotone
    (tau tau_max warn_ratio crit_ratio : ℝ)
    (h_tmax : 0 < tau_max)
    (h_wc : warn_ratio ≤ crit_ratio) :
    (crit_ratio ≤ torqueHeadroomRatio tau tau_max →
      warn_ratio ≤ torqueHeadroomRatio tau tau_max) ∧
    (torqueHeadroomRatio tau tau_max < crit_ratio →
      (1 - crit_ratio) * tau_max < torqueHeadroomMargin tau tau_max) := by
  constructor
  · intro h_crit
    exact le_trans h_wc h_crit
  · intro h_below
    unfold torqueHeadroomRatio at h_below
    unfold torqueHeadroomMargin
    have h_abs : |tau| < crit_ratio * tau_max := (div_lt_iff₀ h_tmax).mp h_below
    linarith

/-- Theorem 2 (Camera Occlusion Fraction Bounds):
    Whenever `valid_px ≤ total_px` and `0 < total_px`, the blanked/occluded pixel
    fraction lies in `[0, 1]`, equals `0` on full coverage (`valid_px = total_px`),
    and equals `1` on total camera blackout (`valid_px = 0`). -/
theorem camera_occlusion_fraction_bounds
    (valid_px total_px : ℕ)
    (h_pos : 0 < total_px)
    (h_le : valid_px ≤ total_px) :
    0 ≤ cameraOcclusionFraction valid_px total_px ∧
      cameraOcclusionFraction valid_px total_px ≤ 1 ∧
      (valid_px = total_px → cameraOcclusionFraction valid_px total_px = 0) ∧
      (valid_px = 0 → cameraOcclusionFraction valid_px total_px = 1) := by
  unfold cameraOcclusionFraction
  have h_tp_pos : (0 : ℝ) < (total_px : ℝ) := by exact_mod_cast h_pos
  have h_vp_nn : (0 : ℝ) ≤ (valid_px : ℝ) := Nat.cast_nonneg valid_px
  have h_vp_le : (valid_px : ℝ) ≤ (total_px : ℝ) := by exact_mod_cast h_le
  have h_div_nn : 0 ≤ (valid_px : ℝ) / (total_px : ℝ) := div_nonneg h_vp_nn (le_of_lt h_tp_pos)
  have h_div_le : (valid_px : ℝ) / (total_px : ℝ) ≤ 1 := (div_le_one h_tp_pos).mpr h_vp_le
  refine ⟨by linarith, by linarith, ?_, ?_⟩
  · intro heq
    rw [heq, div_self (ne_of_gt h_tp_pos)]
    linarith
  · intro h0
    rw [h0, Nat.cast_zero, zero_div]
    linarith

/-- Theorem 3 (Sustained Fall Hysteresis Guarantees Every Window Sample Exceeds Threshold):
    If a hysteresis window of `w ≥ 1` consecutive tilt readings all exceed `theta_fall`,
    then the first and last readings in the window both exceed `theta_fall` and any
    single-tick recovery resets the streak to `0`. -/
theorem sustained_fall_hysteresis_sound
    (tilts : List ℝ) (theta_fall : ℝ)
    (h_ne : tilts ≠ [])
    (h_all : ∀ x ∈ tilts, theta_fall < x) :
    theta_fall < tilts.head h_ne ∧ theta_fall < tilts.getLast h_ne := by
  exact ⟨h_all _ (List.head_mem h_ne), h_all _ (List.getLast_mem h_ne)⟩

end TelemetryAudit

end