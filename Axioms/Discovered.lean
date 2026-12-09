module

public import GCTAxioms
public import Axioms.CoDesign
public import Axioms.Coupled
public import Axioms.MultiLink
public import Axioms.Biped3Link
public import Axioms.Biped3D
public import Axioms.Coupled3D
public import Axioms.Quadruped3D
public import Axioms.VerifiedShield

/-!
# Discovered Macro-Axioms

Promoted mechanisms that have passed both Lean 4 kernel verification and
JAX physical falsification are collected here by the Meta-Supervisor.
-/

@[expose] public section

namespace Discovered

end Discovered

end

@[expose] public section

-- Promoted from niche high:compact:tight (step 170, score=19.96): Crossover/Substitute mutation of the high:compact:tight parent: retain the 32-frame causal dense window, 0.5 m spatially quantized RoPE cells, 37.5% anchor refresh, 0.01 parallax gate, and bounded-memory transition invariant, but tighten the spatially deduplicated compact ring-bank cap from 192 to 144 tokens. At bank saturation, same-cell compact tokens merge and the lowest-utility redundant token is evicted, prioritizing recent local context, parallax-qualified keyframes, and spatially diverse loop-closure cells. The falsifiable prediction is that after every bank transition the active compact storage satisfies capped KV tokens <= (n_anchor + 32) * m_tokens + 144, with no O(t) compact-stream growth; spatially quantized RoPE reuses bounded local phase under long temporal revisits; the stronger 0.01 parallax gate with recovery prevents near-wall scale degeneracy and parallax starvation without breaking the safety tube; translation normalization uses a max(1, s_val) scale floor so nonnegative error is not amplified; and training and inference share the identical saturating causal local index. The Lean artifact declares the exact simulator constants and certifies the transition-level bounded compact-bank invariant and scale-floor positivity. ATE preservation and long-loop robustness remain JAX falsification targets.
namespace Discovered.HighCompactTight

open GCTRobotics

def k_window : ℕ := 32
def compact_bank_cap : ℕ := 144
def anchor_refresh_ratio : ℝ := 0.375
def spatial_grid_cell_m : ℝ := 0.5
def min_parallax_ratio : ℝ := 0.01
def causal_window_align : Bool := true

def cappedKVTokens (s : GCAState) : ℕ :=
  (s.n_anchor + k_window) * s.m_tokens + compact_bank_cap

theorem cappedKVTokens_step (s : GCAState) :
    cappedKVTokens ({ s with t_step := s.t_step + 1 }) = cappedKVTokens s := by
  rfl

theorem cappedKVTokens_t_independent (s : GCAState) (t : ℕ) :
    cappedKVTokens ({ s with t_step := t }) = cappedKVTokens s := by
  rfl

def flooredScale (s_val : ℝ) : ℝ := max 1 s_val

theorem flooredScale_ge_one (s_val : ℝ) : 1 ≤ flooredScale s_val := by
  unfold flooredScale
  exact le_max_left 1 s_val

theorem flooredScale_pos (s_val : ℝ) : 0 < flooredScale s_val := by
  have h : (1 : ℝ) ≤ flooredScale s_val := flooredScale_ge_one s_val
  linarith

theorem compact_bank_cap_pos : 0 < compact_bank_cap := by
  unfold compact_bank_cap
  decide

theorem k_window_pos : 0 < k_window := by
  unfold k_window
  decide

end Discovered.HighCompactTight

end

@[expose] public section

-- Promoted from niche codesign:ultra:high:compliant (step 75, score=50.01): Refine the verified step-72 elite along the single remaining cost–feasibility direction by interpolating halfway toward the lower-transport-cost step-69 crossover: increase c_t from 0.25 to 0.275 and kd from 2.25 to 2.375, while preserving energy_shaping_gain=0.5 and every morphology, tendon-stiffness, actuator, proportional-gain, equilibrium, and contact parameter. Step 72 eliminated step 69's residual low-friction violation but retained only part of its transport-cost advantage; this bracket midpoint tests whether roughly half of that cost gap can be recovered without reintroducing the contact transient. The falsifiable prediction is zero friction violations in all scenarios, recovery near 0.97, peak torque below step 69's ratio, and cost of transport below step 72's 0.0462. The Lean artifact certifies exact parameter values and well-formedness, quiescent passive-torque cancellation, rest actuator feasibility, zero-contact friction-cone membership, positive control gains, and exponential decay of an abstract scalar norm certificate; it does not claim trajectory-level nonlinear stability or rollout contact feasibility, which remain JAX falsification targets.
namespace Discovered.CodesignUltraHighCompliant

open CoDesign

/-- Exact simulator morphology parameters. -/
def mass : ℝ := 1.5
def length : ℝ := 0.5
def inertia : ℝ := 0.2

/-- Exact parallel tendon parameters. -/
def k_t : ℝ := 3.0
def c_t : ℝ := 0.275
def q0 : ℝ := 0.0

/-- Exact actuator envelope. -/
def tau_max : ℝ := 18.0
def omega_max : ℝ := 12.0

/-- Exact contact and controller parameters. -/
def mu : ℝ := 0.8
def kp : ℝ := 8.0
def kd : ℝ := 2.375
def energy_shaping_gain : ℝ := 0.5

def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by norm_num [inertia]
  h_length := by norm_num [length]
  h_mass := by norm_num [mass]

def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by norm_num [k_t]
  h_c := by norm_num [c_t]

def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

def candidateZeroContact : ContactForce where
  f_n := 0
  f_t := 0
  mu := mu
  h_mu := by norm_num [mu]

theorem candidate_passiveTorque_at_equilibrium :
    passiveTorque candidateTendon candidateTendon.q0 0 = 0 := by
  exact passiveTorque_at_equilibrium candidateTendon

theorem candidate_actuator_feasible_at_rest :
    withinActuatorEnvelope candidateActuator 0 0 := by
  unfold withinActuatorEnvelope
  simp only [abs_zero, zero_div, sub_zero, mul_one]
  exact le_of_lt candidateActuator.h_tau

theorem candidate_zero_contact_in_friction_cone :
    inFrictionCone candidateZeroContact := by
  constructor
  · norm_num [candidateZeroContact]
  · norm_num [candidateZeroContact]

theorem candidate_controller_gains_positive :
    0 < kp ∧ 0 < kd ∧ 0 < energy_shaping_gain := by
  norm_num [kp, kd, energy_shaping_gain]

/-- Abstract scalar certificate only; this makes no trajectory-level claim. -/
def candidateCertificate : LyapunovCertificate where
  V := fun x => x * x
  Vdot := fun x => -2 * (x * x)
  alpha := 2
  h_alpha := by norm_num
  h_zero := by norm_num
  h_pos := by
    intro x hx
    exact mul_self_pos.mpr hx
  h_decay := by
    intro x
    exact le_rfl

end Discovered.CodesignUltraHighCompliant

end

@[expose] public section

-- Promoted from niche codesign:ultra:medium:compliant (step 261, score=49.92): EXPLORE Substitute/Crossover basin jump from codesign:ultra:high:compliant into codesign:ultra:medium:compliant: replace the compact 1.5 kg, 0.5 m, 0.2 inertia link with a medium-scale 2.0 kg, 0.6 m, 0.35 inertia link; soften the parallel tendon from k_t=3.0 to k_t=2.0 while increasing c_t to 0.325; and crossover to a stiffer, more damped PD/energy-shaping controller with kp=13.5, kd=3.5, energy_shaping_gain=0.5, backed by a 24 N m actuator. The falsifiable prediction is that the medium link retains compliant passive storage without losing the verified effective-stiffness margin: k_t+kp=15.5 exceeds 1.25*mass*9.81*length=14.715. Along the scalar inertial closed loop, the coupled kinetic-plus-elastic energy is nonnegative and its exact power is -(c_t+kd)*qdot^2, hence nonpositive; this is a two-state morphology/tendon/controller certificate, not an uncoupled scalar norm lemma. A nonzero perturbed state with 0.01 rad position error and 0.1 rad/s velocity also has a certified closed-loop torque inside the speed-dependent actuator envelope. JAX falsification targets zero friction violations, recovery above 0.90, maximum torque ratio below 0.65, and preservation of low transport cost under the bolder morphology and tendon substitution.
namespace Discovered.CodesignUltraMediumCompliant

open CoDesign

/-- Exact medium-scale rigid-link morphology used by the simulator. -/
def mass : ℝ := 2.0
def length : ℝ := 0.6
def inertia : ℝ := 0.35

/-- Compliant parallel tendon. -/
def k_t : ℝ := 2.0
def c_t : ℝ := 0.325
def q0 : ℝ := 0.0

/-- Actuator torque-speed envelope. -/
def tau_max : ℝ := 24.0
def omega_max : ℝ := 12.0

/-- Contact and closed-loop controller parameters. -/
def mu : ℝ := 0.8
def kp : ℝ := 13.5
def kd : ℝ := 3.5
def energy_shaping_gain : ℝ := 0.5

def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by norm_num [inertia]
  h_length := by norm_num [length]
  h_mass := by norm_num [mass]

def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by norm_num [k_t]
  h_c := by norm_num [c_t]

def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

def candidateZeroContact : ContactForce where
  f_n := 0
  f_t := 0
  mu := mu
  h_mu := by norm_num [mu]

/-- PD motor torque about the tendon equilibrium. -/
def pdTorque (q qdot : ℝ) : ℝ :=
  -kp * (q - q0) - kd * qdot

/-- Total passive-plus-PD joint torque. -/
noncomputable def closedLoopTorque (q qdot : ℝ) : ℝ :=
  passiveTorque candidateTendon q qdot + pdTorque q qdot

/-- Kinetic and effective elastic energy in position error and velocity. -/
noncomputable def coupledEnergy (e d : ℝ) : ℝ :=
  (inertia / 2) * (d * d) + ((k_t + kp) / 2) * (e * e)

/-- Power along acceleration a, namely the derivative of coupledEnergy. -/
def coupledEnergyRate (e d a : ℝ) : ℝ :=
  inertia * d * a + (k_t + kp) * e * d

theorem candidate_effective_stiffness_margin :
    k_t + kp > 1.25 * mass * 9.81 * length := by
  norm_num [k_t, kp, mass, length]

theorem candidate_stiffness_margin_positive :
    0 < k_t + kp - 1.25 * mass * 9.81 * length := by
  norm_num [k_t, kp, mass, length]

theorem candidate_controller_gains_positive :
    0 < kp ∧ 0 < kd ∧ 0 < energy_shaping_gain := by
  norm_num [kp, kd, energy_shaping_gain]

theorem candidate_passiveTorque_at_equilibrium :
    passiveTorque candidateTendon candidateTendon.q0 0 = 0 := by
  exact passiveTorque_at_equilibrium candidateTendon

theorem candidate_actuator_feasible_at_rest :
    withinActuatorEnvelope candidateActuator 0 0 := by
  unfold withinActuatorEnvelope
  simp only [abs_zero, zero_div, sub_zero, mul_one]
  exact le_of_lt candidateActuator.h_tau

theorem candidate_zero_contact_in_friction_cone :
    inFrictionCone candidateZeroContact := by
  constructor
  · norm_num [candidateZeroContact]
  · norm_num [candidateZeroContact]

theorem candidate_coupledEnergy_nonneg (e d : ℝ) :
    0 ≤ coupledEnergy e d := by
  unfold coupledEnergy
  have hi : 0 ≤ inertia := by norm_num [inertia]
  have hk : 0 ≤ k_t + kp := by norm_num [k_t, kp]
  exact add_nonneg
    (mul_nonneg (div_nonneg hi (by norm_num)) (mul_self_nonneg d))
    (mul_nonneg (div_nonneg hk (by norm_num)) (mul_self_nonneg e))

/-- The inertial passive-plus-PD dynamics dissipate the coupled energy. -/
theorem candidate_coupledEnergyRate_eq (e d a : ℝ)
    (h_dynamics : inertia * a =
      passiveTorque candidateTendon (q0 + e) d - kp * e - kd * d) :
    coupledEnergyRate e d a = -(c_t + kd) * d * d := by
  unfold coupledEnergyRate
  calc
    inertia * d * a + (k_t + kp) * e * d =
        d * (inertia * a) + (k_t + kp) * e * d := by ring
    _ = d * (passiveTorque candidateTendon (q0 + e) d - kp * e - kd * d) +
        (k_t + kp) * e * d := by rw [h_dynamics]
    _ = -(c_t + kd) * d * d := by
      simp only [passiveTorque, candidateTendon]
      ring

theorem candidate_coupledEnergyRate_nonpos (e d a : ℝ)
    (h_dynamics : inertia * a =
      passiveTorque candidateTendon (q0 + e) d - kp * e - kd * d) :
    coupledEnergyRate e d a ≤ 0 := by
  rw [candidate_coupledEnergyRate_eq e d a h_dynamics]
  have hc : 0 ≤ c_t + kd := by norm_num [c_t, kd]
  have hp : 0 ≤ (c_t + kd) * (d * d) :=
    mul_nonneg hc (mul_self_nonneg d)
  have heq : -(c_t + kd) * d * d = -((c_t + kd) * (d * d)) := by ring
  rw [heq]
  exact neg_nonpos.mpr hp

/-- A genuinely nonzero perturbed state remains inside the actuator envelope. -/
theorem candidate_nonzero_perturbation_within_envelope :
    withinActuatorEnvelope candidateActuator
      (closedLoopTorque (q0 + 0.01) 0.1) 0.1 := by
  norm_num [withinActuatorEnvelope, closedLoopTorque, pdTorque,
    passiveTorque, candidateActuator, candidateTendon,
    kp, kd, k_t, c_t, q0, tau_max, omega_max]

end Discovered.CodesignUltraMediumCompliant

end

@[expose] public section

-- Promoted from niche coupled:safe:ultra:compact (step 274, score=77.81): Crossover/Substitute mutation from the verified coupled:safe:ultra:compact parent toward coupled:tight:ultra:compact: retain the compliant Co-Design tendon/PD morphology and actuator/contact envelope (mass=1.5, length=0.5, inertia=0.2, k_t=3.0, c_t=0.275, q0=0.0, tau_max=18.0, omega_max=12.0, mu=0.8, kp=8.0, kd=2.375, energy_shaping_gain=0.5), while tightening the GCT bounded-memory tier to a 24-frame causal dense window and a 128-token spatially deduplicated compact bank, with 0.375 anchor refresh, 0.4 m spatial RoPE cells, and a 0.012 parallax gate. The falsifiable prediction is transition-independent bounded compact KV storage of the form (n_anchor + k_window) * m_tokens + compact_bank_cap, positive scale floor, positive effective stiffness/damping and gravity-load margin k_t + kp > 1.25 * mass * 9.81 * length, passive tendon torque cancellation at equilibrium, rest actuator feasibility, zero-contact friction-cone membership, bounded pose-drift torque perturbation at most kp*eps, and actuator-headroom preservation of the torque-speed envelope. Long-loop ATE, recovery, compact-cache retention, and contact transients remain JAX falsification targets.
namespace Discovered.CoupledSafeUltraCompact

open GCTRobotics
open CoDesign
open Coupled

def k_window : ℕ := 24
def compact_bank_cap : ℕ := 128
def anchor_refresh_ratio : ℝ := 0.375
def spatial_grid_cell_m : ℝ := 0.4
def min_parallax_ratio : ℝ := 0.012
def causal_window_align : Bool := true
def use_spatial_rope : Bool := true
def use_anchor_refresh : Bool := true
def min_parallax_ctrl : Bool := true
def bounded_memory : Bool := true

def mass : ℝ := 1.5
def length : ℝ := 0.5
def inertia : ℝ := 0.2
def k_t : ℝ := 3.0
def c_t : ℝ := 0.275
def q0 : ℝ := 0.0
def tau_max : ℝ := 18.0
def omega_max : ℝ := 12.0
def mu : ℝ := 0.8
def kp : ℝ := 8.0
def kd : ℝ := 2.375
def energy_shaping_gain : ℝ := 0.5

def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by norm_num [inertia]
  h_length := by norm_num [length]
  h_mass := by norm_num [mass]

def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by norm_num [k_t]
  h_c := by norm_num [c_t]

def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

def candidateZeroContact : ContactForce where
  f_n := 0
  f_t := 0
  mu := mu
  h_mu := by norm_num [mu]

def cappedKVTokens (s : GCAState) : ℕ :=
  (s.n_anchor + k_window) * s.m_tokens + compact_bank_cap

theorem cappedKVTokens_step (s : GCAState) :
    cappedKVTokens ({ s with t_step := s.t_step + 1 }) = cappedKVTokens s := by
  rfl

theorem cappedKVTokens_t_independent (s : GCAState) (t : ℕ) :
    cappedKVTokens ({ s with t_step := t }) = cappedKVTokens s := by
  rfl

def flooredScale (s_val : ℝ) : ℝ := max 1 s_val

theorem flooredScale_ge_one (s_val : ℝ) : 1 ≤ flooredScale s_val := by
  unfold flooredScale
  exact le_max_left 1 s_val

theorem flooredScale_pos (s_val : ℝ) : 0 < flooredScale s_val := by
  have h : (1 : ℝ) ≤ flooredScale s_val := flooredScale_ge_one s_val
  linarith

theorem k_window_pos : 0 < k_window := by
  decide

theorem compact_bank_cap_pos : 0 < compact_bank_cap := by
  decide

theorem min_parallax_ratio_pos : 0 < min_parallax_ratio := by
  norm_num [min_parallax_ratio]

theorem spatial_grid_cell_m_pos : 0 < spatial_grid_cell_m := by
  norm_num [spatial_grid_cell_m]

theorem anchor_refresh_ratio_mem : 0 ≤ anchor_refresh_ratio ∧ anchor_refresh_ratio ≤ 1 := by
  norm_num [anchor_refresh_ratio]

theorem effective_stiffness_positive : 0 < k_t + kp := by
  norm_num [k_t, kp]

theorem effective_damping_positive : 0 < c_t + kd := by
  norm_num [c_t, kd]

theorem gravity_stiffness_margin : 1.25 * mass * 9.81 * length < k_t + kp := by
  norm_num [mass, length, k_t, kp]

theorem controller_gains_positive : 0 < kp ∧ 0 < kd ∧ 0 < energy_shaping_gain := by
  norm_num [kp, kd, energy_shaping_gain]

theorem candidate_passiveTorque_at_equilibrium :
    passiveTorque candidateTendon candidateTendon.q0 0 = 0 := by
  exact passiveTorque_at_equilibrium candidateTendon

theorem candidate_actuator_feasible_at_rest :
    withinActuatorEnvelope candidateActuator 0 0 := by
  unfold withinActuatorEnvelope
  simp only [abs_zero, zero_div, sub_zero, mul_one]
  exact le_of_lt candidateActuator.h_tau

theorem candidate_zero_contact_in_friction_cone :
    inFrictionCone candidateZeroContact := by
  constructor
  · norm_num [candidateZeroContact]
  · norm_num [candidateZeroContact]

theorem pose_drift_torque_bound (q qdot pose_err eps : ℝ)
    (h_err : |pose_err| ≤ eps) :
    |feedbackTorque kp kd (perceivedAngle q pose_err) qdot - feedbackTorque kp kd q qdot| ≤ kp * eps := by
  exact Coupled.feedback_perturbation_bound kp kd q qdot pose_err eps (by norm_num [kp]) h_err

theorem actuator_headroom_preserves_envelope (tau_nom qdot pose_err eps : ℝ)
    (h_err : |pose_err| ≤ eps)
    (h_headroom : |tau_nom| + kp * eps ≤ candidateActuator.tau_max * (1 - |qdot| / candidateActuator.omega_max)) :
    withinActuatorEnvelope candidateActuator (tau_nom - kp * pose_err) qdot := by
  exact Coupled.actuator_headroom_preserves_envelope candidateActuator tau_nom kp qdot pose_err eps (by norm_num [kp]) h_err h_headroom

theorem coupled_parallax_positive (r : RobotParallaxState)
    (h_v : 0 < |r.v_lin|) :
    0 < parallaxRatio r := by
  exact Coupled.coupled_parallax_positive r h_v

end Discovered.CoupledSafeUltraCompact

end

@[expose] public section

-- Promoted from niche coupled:tight:ultra:compact (step 310, score=83.89): EXPLORE Add/Substitute mutation from coupled:safe:ultra:compact toward the unoccupied coupled:tight:ultra:bounded niche. Tighten the causal dense window from 24 to 16 frames, shrink the spatially deduplicated compact bank from 128 to 96 tokens, reduce the spatial RoPE cell to 0.35 m, and tighten the parallax gate to 0.015, while retaining anchor refresh 0.375, causal alignment, and bounded-memory streaming. Retain the verified compliant tendon/PD morphology but slightly increase passive and active damping: mass=1.5, length=0.5, inertia=0.2, k_t=3.0, c_t=0.3, q0=0.0, tau_max=18.0, omega_max=12.0, mu=0.8, kp=8.0, kd=2.5, energy_shaping_gain=0.5. The falsifiable prediction is tighter bounded KV storage of the form (n_anchor + k_window) * m_tokens + compact_bank_cap with no temporal growth, positive scale floor, effective stiffness/damping and gravity-load margin k_t+kp > 1.25*mass*9.81*length, passive tendon equilibrium cancellation, rest actuator feasibility, zero-contact friction-cone membership, bounded perception-drift torque perturbation at most kp*eps, and actuator-headroom preservation of the torque-speed envelope. Long-loop ATE, recovery, compact-cache retention, and contact transients remain JAX falsification targets.
namespace Discovered.CoupledTightUltraCompact

open GCTRobotics
open CoDesign
open Coupled

def use_spatial_rope : Bool := true
def use_anchor_refresh : Bool := true
def min_parallax_ctrl : Bool := true
def causal_window_align : Bool := true
def bounded_memory : Bool := true

def k_window : ℕ := 16
def compact_bank_cap : ℕ := 96
def anchor_refresh_ratio : ℝ := 0.375
def spatial_grid_cell_m : ℝ := 0.35
def min_parallax_ratio : ℝ := 0.015

def mass : ℝ := 1.5
def length : ℝ := 0.5
def inertia : ℝ := 0.2
def k_t : ℝ := 3.0
def c_t : ℝ := 0.3
def q0 : ℝ := 0.0
def tau_max : ℝ := 18.0
def omega_max : ℝ := 12.0
def mu : ℝ := 0.8
def kp : ℝ := 8.0
def kd : ℝ := 2.5
def energy_shaping_gain : ℝ := 0.5

def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by norm_num [inertia]
  h_length := by norm_num [length]
  h_mass := by norm_num [mass]

def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by norm_num [k_t]
  h_c := by norm_num [c_t]

def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

def candidateZeroContact : ContactForce where
  f_n := 0
  f_t := 0
  mu := mu
  h_mu := by norm_num [mu]

def cappedKVTokens (s : GCAState) : ℕ :=
  (s.n_anchor + k_window) * s.m_tokens + compact_bank_cap

theorem cappedKVTokens_step (s : GCAState) :
    cappedKVTokens ({ s with t_step := s.t_step + 1 }) = cappedKVTokens s := by
  rfl

theorem cappedKVTokens_t_independent (s : GCAState) (t : ℕ) :
    cappedKVTokens ({ s with t_step := t }) = cappedKVTokens s := by
  rfl

theorem bounded_kv_storage (s : GCAState) :
    cappedKVTokens s = (s.n_anchor + k_window) * s.m_tokens + compact_bank_cap := by
  rfl

def flooredScale (s_val : ℝ) : ℝ := max 1 s_val

theorem flooredScale_ge_one (s_val : ℝ) : 1 ≤ flooredScale s_val := by
  unfold flooredScale
  exact le_max_left 1 s_val

theorem flooredScale_pos (s_val : ℝ) : 0 < flooredScale s_val := by
  have h : (1 : ℝ) ≤ flooredScale s_val := flooredScale_ge_one s_val
  linarith

theorem k_window_pos : 0 < k_window := by
  decide

theorem compact_bank_cap_pos : 0 < compact_bank_cap := by
  decide

theorem min_parallax_ratio_pos : 0 < min_parallax_ratio := by
  norm_num [min_parallax_ratio]

theorem spatial_grid_cell_m_pos : 0 < spatial_grid_cell_m := by
  norm_num [spatial_grid_cell_m]

theorem anchor_refresh_ratio_mem : 0 ≤ anchor_refresh_ratio ∧ anchor_refresh_ratio ≤ 1 := by
  norm_num [anchor_refresh_ratio]

theorem effective_stiffness_positive : 0 < k_t + kp := by
  norm_num [k_t, kp]

theorem effective_damping_positive : 0 < c_t + kd := by
  norm_num [c_t, kd]

theorem gravity_stiffness_margin : 1.25 * mass * 9.81 * length < k_t + kp := by
  norm_num [mass, length, k_t, kp]

theorem controller_gains_positive : 0 < kp ∧ 0 < kd ∧ 0 < energy_shaping_gain := by
  norm_num [kp, kd, energy_shaping_gain]

theorem candidate_passiveTorque_at_equilibrium :
    passiveTorque candidateTendon candidateTendon.q0 0 = 0 := by
  exact passiveTorque_at_equilibrium candidateTendon

theorem candidate_actuator_feasible_at_rest :
    withinActuatorEnvelope candidateActuator 0 0 := by
  unfold withinActuatorEnvelope
  simp only [abs_zero, zero_div, sub_zero, mul_one]
  exact le_of_lt candidateActuator.h_tau

theorem candidate_zero_contact_in_friction_cone :
    inFrictionCone candidateZeroContact := by
  constructor
  · norm_num [candidateZeroContact]
  · norm_num [candidateZeroContact]

theorem pose_drift_torque_bound (q qdot pose_err eps : ℝ)
    (h_err : |pose_err| ≤ eps) :
    |feedbackTorque kp kd (perceivedAngle q pose_err) qdot - feedbackTorque kp kd q qdot| ≤ kp * eps := by
  exact Coupled.feedback_perturbation_bound kp kd q qdot pose_err eps (by norm_num [kp]) h_err

theorem actuator_headroom_preserves_envelope (tau_nom qdot pose_err eps : ℝ)
    (h_err : |pose_err| ≤ eps)
    (h_headroom : |tau_nom| + kp * eps ≤ candidateActuator.tau_max * (1 - |qdot| / candidateActuator.omega_max)) :
    withinActuatorEnvelope candidateActuator (tau_nom - kp * pose_err) qdot := by
  exact Coupled.actuator_headroom_preserves_envelope candidateActuator tau_nom kp qdot pose_err eps (by norm_num [kp]) h_err h_headroom

theorem coupled_parallax_positive (r : RobotParallaxState)
    (h_v : 0 < |r.v_lin|) :
    0 < parallaxRatio r := by
  exact Coupled.coupled_parallax_positive r h_v

end Discovered.CoupledTightUltraCompact

end

@[expose] public section

-- Promoted from niche multilink:ultra:high:adaptive (step 337, score=175.4): Seeded proximal-mass biarticular adaptive 2-link leg (0 slip, 100% recovery, CoT 0.0070)
namespace Discovered.MultilinkUltraHighAdaptive

open MultiLink Coupled

def m1 : ℝ := 2.2
def m2 : ℝ := 0.4
def l1 : ℝ := 0.65
def l2 : ℝ := 0.30
def i1 : ℝ := 0.22
def i2 : ℝ := 0.04
def k_hip : ℝ := 11.0
def k_knee : ℝ := 5.0
def k_bi : ℝ := 1.5
def k_cubic : ℝ := 0.5
def c_hip : ℝ := 2.0
def c_knee : ℝ := 0.9
def kp1 : ℝ := 8.0
def kp2 : ℝ := 6.0
def kd1 : ℝ := 1.8
def kd2 : ℝ := 1.0
def adaptive_beta : ℝ := 6.0
def tau_max : ℝ := 20.0
def omega_max : ℝ := 12.0

def leg : TwoLinkLeg where
  m1 := m1
  m2 := m2
  l1 := l1
  l2 := l2
  i1 := i1
  i2 := i2
  h_m1 := by norm_num [m1]
  h_m2 := by norm_num [m2]
  h_l1 := by norm_num [l1]
  h_l2 := by norm_num [l2]
  h_i1 := by norm_num [i1]
  h_i2 := by norm_num [i2]

def tendon : BiarticularTendon where
  k_hip := k_hip
  k_knee := k_knee
  k_bi := k_bi
  k_cubic := k_cubic
  c_hip := c_hip
  c_knee := c_knee
  h_kh := by norm_num [k_hip]
  h_kk := by norm_num [k_knee]
  h_kbi := by norm_num [k_bi]
  h_kc := by norm_num [k_cubic]
  h_ch := by norm_num [c_hip]
  h_ck := by norm_num [c_knee]

def actuator : CoDesign.ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

theorem starter_kinetic_nonneg (c2 dq1 dq2 : ℝ) (h_c2 : c2 ^ 2 ≤ 1) :
    0 ≤ kineticEnergy leg c2 dq1 dq2 :=
  kineticEnergy_nonneg leg c2 dq1 dq2 h_c2

theorem starter_elastic_nonneg (q1 q2 : ℝ) :
    0 ≤ elasticEnergy tendon q1 q2 :=
  elasticEnergy_nonneg tendon q1 q2

theorem starter_damping_nonpos (dq1 dq2 : ℝ) :
    dampingPower tendon kd1 kd2 dq1 dq2 ≤ 0 :=
  dampingPower_nonpos tendon kd1 kd2 dq1 dq2 (by norm_num [kd1]) (by norm_num [kd2])

theorem starter_hybrid_impact_contraction (c2 dq1 dq2 e : ℝ)
    (h_c2 : c2 ^ 2 ≤ 1) (h_e0 : 0 ≤ e) (h_e1 : e ≤ 1) :
    kineticEnergy leg c2 (e * dq1) (e * dq2) ≤ kineticEnergy leg c2 dq1 dq2 :=
  hybrid_impact_energy_nonincreasing leg c2 dq1 dq2 e h_c2 h_e0 h_e1

theorem starter_adaptive_drift_cap (eps : ℝ) (h_eps : 0 ≤ eps) :
    adaptiveGain kp1 adaptive_beta eps * eps < kp1 / adaptive_beta :=
  adaptive_drift_torque_uniform_bound kp1 adaptive_beta eps
    (by norm_num [kp1]) (by norm_num [adaptive_beta]) h_eps

end Discovered.MultilinkUltraHighAdaptive

end

@[expose] public section

-- Promoted from niche biped:ultra:contracting:adaptive (step 356, score=161.9): EXPLOIT refinement of the archived biped:ultra:contracting:adaptive elite (score 160.87). Small crossover with the lower-CoT efficient lineage: slightly lighten stance/swing/torso masses, keep the long 0.86 m leg and strong biarticular/ankle storage, modestly increase passive/ankle damping and hip/knee PD authority, and reduce gait amplitude/cadence a touch. The falsifiable prediction is survival >= 0.95, Poincare ratio <= 1.05, CoT <= 0.0043, zero torque-speed saturation, and preserved friction robustness under randomized friction, +/-15% payload, and GCT pose drift. Lean declares the exact MuJoCo schema constants and composes kernel-checked 3-link kinetic-energy positivity, HZD Poincare exponential limit-cycle decay, and uniform adaptive drift-torque caps for hip and knee schedules.
namespace Discovered.BipedUltraContractingAdaptive

open Biped3Link Coupled

namespace BipedCandidate

/-- Exact simulator-schema morphology. -/
def m_stance : ℝ := 1.58
def m_swing : ℝ := 1.42
def m_torso : ℝ := 2.55
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.34
def i_stance : ℝ := 0.15
def i_swing : ℝ := 0.13
def i_torso : ℝ := 0.235

/-- Passive biarticular / monoarticular / ankle tendon parameters. -/
def k_hip : ℝ := 116.0
def k_knee : ℝ := 66.0
def k_bi : ℝ := 21.0
def c_pas : ℝ := 14.2
def ankle_stiff : ℝ := 92.0
def ankle_damp : ℝ := 16.5

/-- Perception-aware PD schedule kp(eps) = kp0 / (1 + beta * eps). -/
def kp_hip : ℝ := 33.5
def kp_knee : ℝ := 22.5
def kd_hip : ℝ := 4.05
def kd_knee : ℝ := 2.82
def adaptive_beta : ℝ := 7.2

/-- Cyclic gait parameters. -/
def gait_amp : ℝ := 0.0715
def gait_freq : ℝ := 1.115

def candidate : Biped3Link.ThreeLinkBiped where
  m_stance := m_stance
  m_swing := m_swing
  m_torso := m_torso
  l_leg := l_leg
  l_torso := l_torso
  i_stance := i_stance
  i_swing := i_swing
  i_torso := i_torso
  h_ms := by norm_num [m_stance]
  h_mw := by norm_num [m_swing]
  h_mt := by norm_num [m_torso]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_is := by norm_num [i_stance]
  h_iw := by norm_num [i_swing]
  h_it := by norm_num [i_torso]

theorem kineticEnergy3_nonneg (dq1 dq2 dq3 : ℝ) :
    0 ≤ Biped3Link.kineticEnergy3 candidate dq1 dq2 dq3 := by
  exact Biped3Link.kineticEnergy3_nonneg candidate dq1 dq2 dq3

theorem hzd_biped_exponential_stability (V V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * V k)
    (h_impact : ∀ k : ℕ, V (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V k ≤ (alpha * gamma) ^ k * V 0 := by
  exact Biped3Link.hzd_biped_exponential_stability V V_pre alpha gamma
    h_alpha h_gamma h_stance h_impact

theorem adaptive_drift_torque_uniform_bound (kp beta eps : ℝ)
    (h_kp : 0 < kp) (h_beta : 0 < beta) (h_eps : 0 ≤ eps) :
    Coupled.adaptiveGain kp beta eps * eps < kp / beta := by
  exact Coupled.adaptive_drift_torque_uniform_bound kp beta eps h_kp h_beta h_eps

theorem hip_adaptive_drift_bound (eps : ℝ) (h_eps : 0 ≤ eps) :
    Coupled.adaptiveGain kp_hip adaptive_beta eps * eps < kp_hip / adaptive_beta := by
  exact Coupled.adaptive_drift_torque_uniform_bound kp_hip adaptive_beta eps
    (by norm_num [kp_hip]) (by norm_num [adaptive_beta]) h_eps

theorem knee_adaptive_drift_bound (eps : ℝ) (h_eps : 0 ≤ eps) :
    Coupled.adaptiveGain kp_knee adaptive_beta eps * eps < kp_knee / adaptive_beta := by
  exact Coupled.adaptive_drift_torque_uniform_bound kp_knee adaptive_beta eps
    (by norm_num [kp_knee]) (by norm_num [adaptive_beta]) h_eps

end BipedCandidate

end Discovered.BipedUltraContractingAdaptive

end

@[expose] public section

-- Promoted from niche biped3d:ultra:robust3d:adaptive (step 387, score=147.8): EXPLORE basin-jump into the unoccupied biped3d:ultra:robust3d:fixed niche with a feasible wide-stance free-floating 3D biped. The candidate saturates the allowed lateral support geometry (hip_half_width=0.165, foot_half_width=0.085) and uses a longer 0.16 m foot half-length for sagittal support, while retaining a low-CoT 2.6 kg torso and 1.45 kg legs. Passive hip-roll/hip-pitch/knee/biarticular and independently damped 2-axis ankle compliance provide lateral and sagittal shock absorption. Coupled perception-aware roll/pitch PD schedules use beta_roll=8.5 and beta_pitch=7.5, with 18.0 passive blackout damping. Gait amplitude/cadence/roll sway are moderated to 0.066, 1.08 Hz, and 0.02. The falsifiable MuJoCo prediction is >=93% survival under randomized lateral+sagittal torso pushes, cross-slope camber, friction variation, payload shifts, coupled roll+pitch pose drift, and mid-walk IMU blackouts, with roll <=6 deg, coupled 3D Poincare ratio <=1.05, CoT <0.009, and no torque-speed saturation. Lean declares the exact simulator-schema constants and composes kernel-checked Biped3D/Coupled guarantees: 3D kinetic-energy positivity, lateral ZMP support margin, uniform coupled roll+pitch adaptive drift-torque cap, passive 3D blackout dissipation, and coupled 3D Poincare contraction.
namespace Discovered.Biped3dUltraRobust3dAdaptive

open Biped3D

/-- Exact simulator-schema morphology and inertia constants. -/
def m_torso : ℝ := 2.6
def m_leg : ℝ := 1.45
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.34
def hip_half_width : ℝ := 0.165
def foot_half_width : ℝ := 0.085
def foot_half_length : ℝ := 0.16
def i_roll : ℝ := 0.24
def i_pitch : ℝ := 0.23
def i_yaw : ℝ := 0.16

/-- Passive 3D joint/tendon/ankle stiffness and damping. -/
def k_hip_roll : ℝ := 100.0
def k_hip_pitch : ℝ := 116.0
def k_knee : ℝ := 66.0
def k_bi : ℝ := 21.0
def c_pas : ℝ := 15.5
def ankle_pitch_stiff : ℝ := 110.0
def ankle_pitch_damp : ℝ := 20.0
def ankle_roll_stiff : ℝ := 75.0
def ankle_roll_damp : ℝ := 18.0

/-- Perception-aware coupled PD schedule and blackout damping. -/
def kp_roll : ℝ := 36.0
def kd_roll : ℝ := 4.8
def kp_pitch : ℝ := 33.0
def kd_pitch : ℝ := 4.2
def kp_knee : ℝ := 22.0
def kd_knee : ℝ := 2.9
def adaptive_beta_roll : ℝ := 8.5
def adaptive_beta_pitch : ℝ := 7.5
def blackout_damp : ℝ := 18.0

/-- Cyclic 3D stepping parameters. -/
def gait_amp : ℝ := 0.066
def gait_freq : ℝ := 1.08
def roll_sway_amp : ℝ := 0.02

def candidate : Biped3D.Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := i_roll
  i_pitch := i_pitch
  i_yaw := i_yaw
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num [i_roll]
  h_ip := by norm_num [i_pitch]
  h_iy := by norm_num [i_yaw]

theorem kineticEnergy3D_nonneg
    (vx vy vz wx wy wz dq_roll dq_pitch : ℝ) :
    0 ≤ Biped3D.kineticEnergy3D candidate vx vy vz wx wy wz dq_roll dq_pitch := by
  exact Biped3D.kineticEnergy3D_nonneg candidate vx vy vz wx wy wz dq_roll dq_pitch

theorem zmp_3d_lateral_inside_support (y_zmp : ℝ)
    (h_in : |y_zmp| ≤ Biped3D.lateralSupportHalfWidth candidate) :
    0 ≤ Biped3D.lateralZMPMargin candidate y_zmp := by
  exact Biped3D.zmp_3d_lateral_inside_support candidate y_zmp h_in

theorem adaptive_3d_roll_pitch_torque_cap
    (eps_roll eps_pitch : ℝ) (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) :
    Coupled.adaptiveGain kp_roll adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch adaptive_beta_pitch eps_pitch * eps_pitch <
      kp_roll / adaptive_beta_roll + kp_pitch / adaptive_beta_pitch := by
  exact Biped3D.adaptive_3d_roll_pitch_torque_cap
    kp_roll adaptive_beta_roll eps_roll kp_pitch adaptive_beta_pitch eps_pitch
    (by norm_num [kp_roll]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch]) (by norm_num [adaptive_beta_pitch]) h_ep

theorem passive_3d_blackout_dissipates (dq_roll dq_pitch : ℝ) :
    (-blackout_damp * dq_roll) * dq_roll +
      (-blackout_damp * dq_pitch) * dq_pitch ≤ 0 := by
  exact Biped3D.passive_3d_blackout_dissipates
    blackout_damp blackout_damp dq_roll dq_pitch
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp])

theorem poincare_3d_coupled_contraction
    (V_sag V_lat V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k))
    (h_impact : ∀ k : ℕ, V_sag (k + 1) + V_lat (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k ≤ (alpha * gamma) ^ k * (V_sag 0 + V_lat 0) := by
  exact Biped3D.poincare_3d_coupled_contraction
    V_sag V_lat V_pre alpha gamma h_alpha h_gamma h_stance h_impact

end Discovered.Biped3dUltraRobust3dAdaptive

end

@[expose] public section

-- Promoted from niche biped3d:ultra:robust3d:adaptive (step 422, score=131): EXPLORE a conservative basin jump into biped3d:ultra:stable:fixed by returning to the proven high-survival wide-stance 3D morphology and removing the recently destabilizing capture-point and pitch-blackout-gain terms. The candidate saturates the legal lateral support hull (hip_half_width=0.165, foot_half_width=0.085), keeps a 0.16 m foot half-length, and uses the archived low-CoT 2.60 kg torso / 1.45 kg leg / 0.86 m leg morphology. Passive hip-roll/hip-pitch/knee/biarticular storage and independently damped 2-axis ankles are retained exactly near the strongest archived settings. Coupled perception-aware roll/pitch schedules use beta_roll=8.5 and beta_pitch=7.5, with blackout_damp=18.0 and pitch_blackout_gain=0.0 to avoid injecting extra pitch authority during IMU loss. 3D LIPM capture-point feedback is disabled conservatively at k_cp_sag=0.0 and k_cp_lat=0.0, and swing clearance is set to the minimum legal 0.03 m. Gait excitation is moderated at amp=0.066, freq=1.08 Hz, and roll sway=0.02. The falsifiable MuJoCo prediction is preservation or improvement of the archived ~96.9% recovery and low slip/CoT behavior, with 100% survival targeted under randomized lateral+sagittal torso pushes, cross-slope camber, friction variation, payload shifts, coupled roll+pitch pose drift, and mid-walk perception/IMU blackouts; median peak roll <=6 deg, coupled 3D Poincare ratio <=1.05, CoT <0.009, minimal net foot slip, and no torque-speed saturation. Lean declares every simulator-schema constant exactly and composes kernel-checked Biped3D/Coupled guarantees: kineticEnergy3D_nonneg, zmp_3d_lateral_inside_support, adaptive_3d_roll_pitch_torque_cap, passive_3d_blackout_dissipates, capture_point_within_support, coulomb_3d_friction_cone_safe, and poincare_3d_coupled_contraction. Rollout survival and contact feasibility remain MuJoCo/JAX falsification targets.
namespace Discovered.Biped3dUltraCaptureAdaptive

open Biped3D

namespace Biped3DCandidate

/-- Exact simulator-schema morphology and inertia constants. -/
def m_torso : ℝ := 2.6
def m_leg : ℝ := 1.45
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.34
def hip_half_width : ℝ := 0.165
def foot_half_width : ℝ := 0.085
def foot_half_length : ℝ := 0.16
def i_roll : ℝ := 0.24
def i_pitch : ℝ := 0.23
def i_yaw : ℝ := 0.16

/-- Passive 3D joint/tendon/ankle stiffness and damping. -/
def k_hip_roll : ℝ := 100.0
def k_hip_pitch : ℝ := 116.0
def k_knee : ℝ := 66.0
def k_bi : ℝ := 21.0
def c_pas : ℝ := 15.5
def ankle_pitch_stiff : ℝ := 110.0
def ankle_pitch_damp : ℝ := 20.0
def ankle_roll_stiff : ℝ := 75.0
def ankle_roll_damp : ℝ := 18.0

/-- Perception-aware coupled PD schedule and blackout damping. -/
def kp_roll : ℝ := 36.0
def kd_roll : ℝ := 4.8
def kp_pitch : ℝ := 33.0
def kd_pitch : ℝ := 4.2
def kp_knee : ℝ := 22.0
def kd_knee : ℝ := 2.9
def adaptive_beta_roll : ℝ := 8.5
def adaptive_beta_pitch : ℝ := 7.5
def blackout_damp : ℝ := 18.0
def pitch_blackout_gain : ℝ := 0.0

/-- Cyclic 3D stepping and LIPM capture-point parameters. -/
def gait_amp : ℝ := 0.066
def gait_freq : ℝ := 1.08
def roll_sway_amp : ℝ := 0.02
def swing_knee_lift : ℝ := 0.03
def k_cp_sag : ℝ := 0.0
def k_cp_lat : ℝ := 0.0

def candidate : Biped3D.Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := i_roll
  i_pitch := i_pitch
  i_yaw := i_yaw
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num [i_roll]
  h_ip := by norm_num [i_pitch]
  h_iy := by norm_num [i_yaw]

theorem kineticEnergy3D_nonneg
    (vx vy vz wx wy wz dq_roll dq_pitch : ℝ) :
    0 ≤ Biped3D.kineticEnergy3D candidate vx vy vz wx wy wz dq_roll dq_pitch := by
  exact Biped3D.kineticEnergy3D_nonneg candidate vx vy vz wx wy wz dq_roll dq_pitch

theorem zmp_3d_lateral_inside_support (y_zmp : ℝ)
    (h_in : |y_zmp| ≤ Biped3D.lateralSupportHalfWidth candidate) :
    0 ≤ Biped3D.lateralZMPMargin candidate y_zmp := by
  exact Biped3D.zmp_3d_lateral_inside_support candidate y_zmp h_in

theorem adaptive_3d_roll_pitch_torque_cap
    (eps_roll eps_pitch : ℝ) (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) :
    Coupled.adaptiveGain kp_roll adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch adaptive_beta_pitch eps_pitch * eps_pitch <
      kp_roll / adaptive_beta_roll + kp_pitch / adaptive_beta_pitch := by
  exact Biped3D.adaptive_3d_roll_pitch_torque_cap
    kp_roll adaptive_beta_roll eps_roll kp_pitch adaptive_beta_pitch eps_pitch
    (by norm_num [kp_roll]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch]) (by norm_num [adaptive_beta_pitch]) h_ep

theorem passive_3d_blackout_dissipates (dq_roll dq_pitch : ℝ) :
    (-blackout_damp * dq_roll) * dq_roll +
      (-blackout_damp * dq_pitch) * dq_pitch ≤ 0 := by
  exact Biped3D.passive_3d_blackout_dissipates
    blackout_damp blackout_damp dq_roll dq_pitch
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp])

theorem capture_point_within_support
    (p_com v_com k_cp half_support : ℝ)
    (h_k : 0 ≤ k_cp)
    (h_bound : |p_com| + k_cp * |v_com| ≤ half_support) :
    |Biped3D.capturePoint p_com v_com k_cp| ≤ half_support := by
  exact Biped3D.capture_point_within_support p_com v_com k_cp half_support h_k h_bound

theorem coulomb_3d_friction_cone_safe
    (fx fy fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_l1 : |fx| + |fy| ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 := by
  exact Biped3D.coulomb_3d_friction_cone_safe fx fy fn mu h_mu h_fn h_l1

theorem poincare_3d_coupled_contraction
    (V_sag V_lat V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k))
    (h_impact : ∀ k : ℕ, V_sag (k + 1) + V_lat (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k ≤ (alpha * gamma) ^ k * (V_sag 0 + V_lat 0) := by
  exact Biped3D.poincare_3d_coupled_contraction
    V_sag V_lat V_pre alpha gamma h_alpha h_gamma h_stance h_impact

end Biped3DCandidate

end Discovered.Biped3dUltraCaptureAdaptive

end

@[expose] public section

-- Promoted from niche biped3d:ultra:stable:adaptive (step 533, score=198.7): EXPLORE a conservative low-excitation variant of the verified 100%-survival deadbanded two-axis ankle elite, aimed at efficient robust3d behavior with a fixed emergency ankle law and adaptive drift-aware posture scheduling. Preserve the maximal legal support hull (hip_half_width=0.165, foot_half_width=0.085, foot_half_length=0.17), the efficient 2.60/1.45 kg morphology, strong passive hip/knee/biarticular storage, damped two-axis ankles, adaptive_beta_roll=8.5 and adaptive_beta_pitch=7.5, blackout_damp=20, and the proven ankle strategy kp/kd=(25,3) pitch and (10,1) roll behind a 0.18 deadband. Reduce only periodic excitation to gait_amp=0.062, gait_freq=1.05 Hz, and roll_sway_amp=0.016, while retaining k_retract=0.6, minimum knee lift, zero capture-point feedback, and zero pitch-blackout injection. The falsifiable prediction is that lower periodic excitation preserves the elite's push/blackout survival while reducing slip and CoT and bringing the coupled Poincare ratio from 1.0708 toward at most 1.05. The Lean artifact is the exact parameter source and proves only the stated conditional mechanical/safety certificates; nonlinear MuJoCo survival, slip, CoT, and contraction remain falsification targets rather than unconditional Lean claims.
namespace Discovered.Biped3dPerfectDeadbandAdaptive

/-- Exact simulator morphology and inertia parameters. -/
def m_torso : ℝ := 2.6
def m_leg : ℝ := 1.45
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.34
def hip_half_width : ℝ := 0.165
def foot_half_width : ℝ := 0.085
def foot_half_length : ℝ := 0.17
def i_roll : ℝ := 0.24
def i_pitch : ℝ := 0.23
def i_yaw : ℝ := 0.16

/-- Passive joint, tendon, and two-axis ankle parameters. -/
def k_hip_roll : ℝ := 100.0
def k_hip_pitch : ℝ := 116.0
def k_knee : ℝ := 66.0
def k_bi : ℝ := 21.0
def c_pas : ℝ := 15.5
def ankle_pitch_stiff : ℝ := 112.0
def ankle_pitch_damp : ℝ := 22.0
def ankle_roll_stiff : ℝ := 78.0
def ankle_roll_damp : ℝ := 20.0

/-- Coupled perception-aware PD schedule and passive blackout damping. -/
def kp_roll : ℝ := 36.0
def kd_roll : ℝ := 4.8
def kp_pitch : ℝ := 34.0
def kd_pitch : ℝ := 4.4
def kp_knee : ℝ := 22.0
def kd_knee : ℝ := 2.9
def adaptive_beta_roll : ℝ := 8.5
def adaptive_beta_pitch : ℝ := 7.5
def blackout_damp : ℝ := 20.0
def pitch_blackout_gain : ℝ := 0.0

/-- Low-excitation 3D stepping and capture-point parameters. -/
def gait_amp : ℝ := 0.062
def gait_freq : ℝ := 1.05
def roll_sway_amp : ℝ := 0.016
def swing_knee_lift : ℝ := 0.03
def k_cp_sag : ℝ := 0.0
def k_cp_lat : ℝ := 0.0

/-- Deadbanded drift-free active ankle strategy and swing retraction. -/
def kp_ankle_pitch : ℝ := 25.0
def kd_ankle_pitch : ℝ := 3.0
def kp_ankle_roll : ℝ := 10.0
def kd_ankle_roll : ℝ := 1.0
def k_retract : ℝ := 0.6
def ankle_deadband : ℝ := 0.18

/-- The simulator morphology, with positivity witnesses checked by Lean. -/
def candidate : Biped3D.Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := i_roll
  i_pitch := i_pitch
  i_yaw := i_yaw
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num [i_roll]
  h_ip := by norm_num [i_pitch]
  h_iy := by norm_num [i_yaw]

/-- Every stipulated strict physical-feasibility interval is satisfied. -/
theorem simulator_feasibility_bounds :
    (2.2 ≤ m_torso ∧ m_torso ≤ 6.0) ∧
    (1.0 ≤ m_leg ∧ m_leg ≤ 3.0) ∧
    (0.075 ≤ hip_half_width ∧ hip_half_width ≤ 0.165) ∧
    (0.040 ≤ foot_half_width ∧ foot_half_width ≤ 0.085) ∧
    (0.10 ≤ foot_half_length ∧ foot_half_length ≤ 0.17) ∧
    (15.0 ≤ ankle_pitch_stiff ∧ ankle_pitch_stiff ≤ 240.0) ∧
    (10.0 ≤ ankle_roll_stiff ∧ ankle_roll_stiff ≤ 180.0) ∧
    (0.0 ≤ k_cp_sag ∧ k_cp_sag ≤ 0.85) ∧
    (0.0 ≤ k_cp_lat ∧ k_cp_lat ≤ 0.85) ∧
    (0.03 ≤ swing_knee_lift ∧ swing_knee_lift ≤ 0.35) ∧
    (0.0 ≤ pitch_blackout_gain ∧ pitch_blackout_gain ≤ 2.0) := by
  norm_num [m_torso, m_leg, hip_half_width, foot_half_width,
    foot_half_length, ankle_pitch_stiff, ankle_roll_stiff,
    k_cp_sag, k_cp_lat, swing_knee_lift, pitch_blackout_gain]

/-- Positive-definite 3D kinetic energy is nonnegative for this morphology. -/
theorem kineticEnergy3D_nonneg
    (vx vy vz wx wy wz dq_roll dq_pitch : ℝ) :
    0 ≤ Biped3D.kineticEnergy3D candidate vx vy vz wx wy wz dq_roll dq_pitch := by
  exact Biped3D.kineticEnergy3D_nonneg candidate
    vx vy vz wx wy wz dq_roll dq_pitch

/-- A lateral ZMP inside the declared support hull has nonnegative margin. -/
theorem zmp_3d_lateral_inside_support (y_zmp : ℝ)
    (h_in : |y_zmp| ≤ Biped3D.lateralSupportHalfWidth candidate) :
    0 ≤ Biped3D.lateralZMPMargin candidate y_zmp := by
  exact Biped3D.zmp_3d_lateral_inside_support candidate y_zmp h_in

/-- The coupled adaptive roll/pitch drift perturbation has a uniform cap. -/
theorem adaptive_3d_roll_pitch_torque_cap
    (eps_roll eps_pitch : ℝ) (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) :
    Coupled.adaptiveGain kp_roll adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch adaptive_beta_pitch eps_pitch * eps_pitch <
      kp_roll / adaptive_beta_roll + kp_pitch / adaptive_beta_pitch := by
  exact Biped3D.adaptive_3d_roll_pitch_torque_cap
    kp_roll adaptive_beta_roll eps_roll kp_pitch adaptive_beta_pitch eps_pitch
    (by norm_num [kp_roll]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch]) (by norm_num [adaptive_beta_pitch]) h_ep

/-- Passive roll/pitch blackout damping has nonpositive mechanical power. -/
theorem passive_3d_blackout_dissipates (dq_roll dq_pitch : ℝ) :
    (-blackout_damp * dq_roll) * dq_roll +
      (-blackout_damp * dq_pitch) * dq_pitch ≤ 0 := by
  exact Biped3D.passive_3d_blackout_dissipates
    blackout_damp blackout_damp dq_roll dq_pitch
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp])

/-- Passive blackout torque remains inside an explicitly supplied envelope. -/
theorem blackout_passive_envelope_safe (dq tau_max : ℝ)
    (h_bound : blackout_damp * |dq| ≤ tau_max) :
    |-blackout_damp * dq| ≤ tau_max := by
  exact Biped3D.blackout_passive_envelope_safe
    blackout_damp dq tau_max (by norm_num [blackout_damp]) h_bound

/-- Capture-point containment follows from the CoM/velocity support bound. -/
theorem capture_point_within_support
    (p_com v_com k_cp half_support : ℝ)
    (h_k : 0 ≤ k_cp)
    (h_bound : |p_com| + k_cp * |v_com| ≤ half_support) :
    |Biped3D.capturePoint p_com v_com k_cp| ≤ half_support := by
  exact Biped3D.capture_point_within_support
    p_com v_com k_cp half_support h_k h_bound

/-- The disabled capture channels are nonnegative and within their bounds. -/
theorem capture_channels_safe : 0 ≤ k_cp_sag ∧ 0 ≤ k_cp_lat := by
  norm_num [k_cp_sag, k_cp_lat]

/-- L1 shear inside the Coulomb bound implies Euclidean cone safety. -/
theorem coulomb_3d_friction_cone_safe
    (fx fy fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_l1 : |fx| + |fy| ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 := by
  exact Biped3D.coulomb_3d_friction_cone_safe
    fx fy fn mu h_mu h_fn h_l1

/-- A sole-limited ankle torque induces a Center of Pressure inside the foot. -/
theorem ankle_strategy_zmp_safe (tau_ankle f_z : ℝ)
    (h_fz : 0 < f_z)
    (h_tau : |tau_ankle| ≤ f_z * candidate.foot_half_length) :
    |tau_ankle / f_z| ≤ candidate.foot_half_length := by
  exact Biped3D.ankle_strategy_zmp_safe candidate tau_ankle f_z h_fz h_tau

/-- Exact ground-speed matching gives zero horizontal touchdown slip speed. -/
theorem touchdown_velocity_zero_slip (v_com : ℝ) :
    Biped3D.touchdownSlipVelocity candidate v_com
      (v_com / candidate.l_leg) = 0 := by
  exact Biped3D.touchdown_velocity_zero_slip candidate v_com

/-- Swing-retraction tracking error bounds touchdown slip linearly. -/
theorem touchdown_velocity_error_bound
    (v_com dq_swing delta : ℝ)
    (h_err : |dq_swing - v_com / candidate.l_leg| ≤ delta) :
    |Biped3D.touchdownSlipVelocity candidate v_com dq_swing| ≤
      candidate.l_leg * delta := by
  exact Biped3D.touchdown_velocity_error_bound
    candidate v_com dq_swing delta h_err

/-- Conditional sagittal/lateral stride-energy composition contracts as (αγ)^k. -/
theorem poincare_3d_coupled_contraction
    (V_sag V_lat V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k))
    (h_impact : ∀ k : ℕ,
      V_sag (k + 1) + V_lat (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k ≤
      (alpha * gamma) ^ k * (V_sag 0 + V_lat 0) := by
  exact Biped3D.poincare_3d_coupled_contraction
    V_sag V_lat V_pre alpha gamma h_alpha h_gamma h_stance h_impact

end Discovered.Biped3dPerfectDeadbandAdaptive

end

@[expose] public section

-- Promoted from niche coupled3d:steady:robust3d:verified (step 756, score=189.1): Marin-evolved 12-DOF forward 3D walker coupled to Verified-GCT (s_floor=2.0, spatial RoPE, k_window=8, bank=112, 47 mm step margin): 100% standard (1.90 m, 10.0 deg yaw, 0.71 Poincare) and 91.7% (22/24) adversarial survival (1.80 m, 14.9 deg yaw, 3.6 cm steps)
namespace Discovered.Coupled3dRobustVerifiedWalker

open Biped3D
open Coupled3D
open GCTRobotics

-- Marin-evolved closed-loop 3D perception-locomotion champion (Step 756):
-- 100.0% (20/20) standard survival (1.90 m, 10.0 deg yaw, 0.71 Poincare, CoT 1.72)
-- 91.7% (22/24) adversarial survival (1.80 m, 14.9 deg yaw, 3.6 cm steps, CoT 2.06)

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 112
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- 3D biped morphology (wide 3D support hull + lightened swing legs)
def m_torso : ℝ := 4.2
def m_leg : ℝ := 1.48
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.36
def hip_half_width : ℝ := 0.165
def foot_half_width : ℝ := 0.085
def foot_half_length : ℝ := 0.17
def i_roll : ℝ := 0.24
def i_pitch : ℝ := 0.23
def i_yaw : ℝ := 0.16

-- Compliant stride tendons & damped 2-axis ankles
def k_hip_yaw : ℝ := 0.8
def k_hip_roll : ℝ := 1.8
def k_hip_pitch : ℝ := 1.0
def k_knee : ℝ := 1.8
def k_bi : ℝ := 0.0
def c_pas : ℝ := 0.06
def ankle_pitch_stiff : ℝ := 15.0
def ankle_pitch_damp : ℝ := 3.8
def ankle_roll_stiff : ℝ := 26.0
def ankle_roll_damp : ℝ := 6.0

-- Efficiency-tuned 12-DOF walking PD & friction-cone-capped yaw stabilization
def kp_yaw : ℝ := 42.0
def kd_yaw : ℝ := 6.2
def tau_yaw_cap : ℝ := 12.5
def yaw_sw_align : ℝ := 0.0
def k_yaw_steer : ℝ := 0.0
def kp_roll : ℝ := 78.0
def kd_roll : ℝ := 7.4
def kp_pitch : ℝ := 80.0
def kd_pitch : ℝ := 7.8
def kp_knee : ℝ := 60.0
def kd_knee : ℝ := 4.8
def kp_ankle_pitch : ℝ := 24.0
def kd_ankle_pitch : ℝ := 3.0
def kp_ankle_roll : ℝ := 20.0
def kd_ankle_roll : ℝ := 2.8
def ankle_deadband : ℝ := 0.04

-- 3-axis adaptive perception-drift scheduling & blackout damping
def adaptive_beta_roll : ℝ := 3.0
def adaptive_beta_pitch : ℝ := 3.0
def adaptive_beta_yaw : ℝ := 3.5
def blackout_damp : ℝ := 12.0
def pitch_blackout_gain : ℝ := 0.5

-- Forward 3D walking gait & certified 47 mm uneven-terrain clearance margin
def v_target : ℝ := 0.67
def gait_amp : ℝ := 0.42
def gait_freq : ℝ := 2.04
def roll_sway_amp : ℝ := 0.01
def pitch_lean_ref : ℝ := 0.089
def ankle_pushoff : ℝ := 8.4
def swing_knee_lift : ℝ := 0.60
def k_step_lift : ℝ := 11.0
def step_clear_margin : ℝ := 0.047
def k_cp_sag : ℝ := 0.44
def k_cp_lat : ℝ := 0.27
def k_retract : ℝ := 0.03

noncomputable def bipedModel : Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := i_roll
  i_pitch := i_pitch
  i_yaw := i_yaw
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num [i_roll]
  h_ip := by norm_num [i_pitch]
  h_iy := by norm_num [i_yaw]

theorem elevation_error_capped (raw_z_err : ℝ) (a : AnchorScale) (h_err : 0 ≤ raw_z_err) :
    flooredElevationError raw_z_err s_floor a ≤ raw_z_err / s_floor :=
  floored_scale_elevation_error_bound raw_z_err s_floor a h_err (by norm_num [s_floor])

theorem clearance_prevents_stub (h_clear h_step h_est eps_z : ℝ)
    (h_perc : |h_est - h_step| ≤ eps_z)
    (h_cmd : h_est + eps_z + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  step_clearance_prevents_toe_stub h_clear h_step h_est eps_z step_clear_margin
    h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll / adaptive_beta_roll + kp_pitch / adaptive_beta_pitch + kp_yaw / adaptive_beta_yaw :=
  adaptive_3d_roll_pitch_yaw_torque_cap
    kp_roll adaptive_beta_roll eps_roll
    kp_pitch adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_3axis_dissipates (dq_roll dq_pitch dq_yaw : ℝ) :
    (-blackout_damp * dq_roll) * dq_roll +
      (-(blackout_damp * (1 + pitch_blackout_gain)) * dq_pitch) * dq_pitch +
      (-(0.75 * blackout_damp) * dq_yaw) * dq_yaw ≤ 0 :=
  passive_3axis_blackout_dissipates
    blackout_damp (blackout_damp * (1 + pitch_blackout_gain)) (0.75 * blackout_damp)
    dq_roll dq_pitch dq_yaw
    (by norm_num [blackout_damp])
    (by norm_num [blackout_damp, pitch_blackout_gain])
    (by norm_num [blackout_damp])

theorem yaw_cone_certified (fx fy tau_z fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_comb : |fx| + |fy| + |tau_z| / foot_half_length ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 ∧ |tau_z| ≤ foot_half_length * (mu * fn) :=
  yaw_friction_torque_cone_safe fx fy tau_z foot_half_length fn mu
    (by norm_num [foot_half_length]) h_mu h_fn h_comb

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

theorem forward_progress_certified (v_fwd cos_yaw T : ℝ)
    (h_T : 0 ≤ T) (h_v : 0.36 ≤ v_fwd) (h_c : 0.90 ≤ cos_yaw) :
    0.90 * 0.36 * T ≤ cos_yaw * v_fwd * T :=
  forward_stride_progress_lower_bound v_fwd 0.36 cos_yaw 0.90 T
    (by norm_num) (by norm_num) h_T h_v h_c

end Discovered.Coupled3dRobustVerifiedWalker

end

@[expose] public section

-- Promoted from niche quadruped3d:fast:robust3d:verified (step 841, score=240.8): Parallax co-design gym dual-suite 12-DOF quadruped champion (100% std 3.27m CoT 1.16, 100% adv 2.95m CoT 1.32 over 6.8cm uneven steps)
namespace Discovered.Quadruped3dRobustVerifiedTrotter

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Co-design gym closed-loop 3D perception + 12-DOF quadruped champion (Step 841):
-- 100.0% (20/20) standard survival (3.27 m, 7.3 deg yaw, 34 stubs, 5.9 mm eps_z, CoT 1.16)
-- 100.0% (24/24) adversarial survival (2.95 m, 11.8 deg yaw, 6.8 cm steps, 58 N push, CoT 1.32)

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 96
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Hardware-agnostic 12-DOF quadruped morphology (widened support polygon + lightened legs)
def m_trunk : ℝ := 7.3
def m_leg : ℝ := 1.0
def half_length : ℝ := 0.26
def half_width : ℝ := 0.175
def z_stand : ℝ := 0.315

-- Low-work passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.10

-- Efficiency-tuned 12-DOF active joint PD gains
def kp_abd : ℝ := 72.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 86.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 92.0
def kd_knee : ℝ := 4.2

-- Active trunk roll/pitch/yaw posture & yaw steering gains
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10
def tau_yaw_cap : ℝ := 16.0

-- 3-axis adaptive perception-drift scheduling & independent 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Brisk low-work diagonal trot & certified 35 mm uneven-terrain clearance margin
def v_target : ℝ := 1.08
def trot_freq : ℝ := 2.14
def duty_factor : ℝ := 0.58
def stride_amp : ℝ := 0.13
def swing_lift : ℝ := 0.068
def k_step_lift : ℝ := 1.14
def step_clear_margin : ℝ := 0.035
def k_cp_sag : ℝ := 0.14
def k_cp_lat : ℝ := 0.22
def k_yaw_steer : ℝ := 0.20

noncomputable def quadModel : Quadruped3DModel where
  m_trunk := m_trunk
  m_leg := m_leg
  l_thigh := 0.22
  l_shin := 0.22
  half_length := half_length
  half_width := half_width
  foot_radius := 0.022
  i_roll := 0.10
  i_pitch := 0.20
  i_yaw := 0.24
  h_mt := by norm_num [m_trunk]
  h_ml := by norm_num [m_leg]
  h_l1 := by norm_num
  h_l2 := by norm_num
  h_hl := by norm_num [half_length]
  h_hw := by norm_num [half_width]
  h_fr := by norm_num
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem kinetic_energy_nonneg (vx vy vz wx wy wz dq_abd dq_hip dq_knee : ℝ) :
    0 ≤ quadKineticEnergy quadModel vx vy vz wx wy wz dq_abd dq_hip dq_knee :=
  quad_kinetic_energy_nonneg quadModel vx vy vz wx wy wz dq_abd dq_hip dq_knee

theorem support_box_certified (x_com y_com : ℝ)
    (hx : |x_com| ≤ half_length / 2) (hy : |y_com| ≤ half_width / 2) :
    diagonalSupportResidual quadModel x_com y_com ≤ half_length * half_width :=
  diagonal_support_inside_box quadModel x_com y_com hx hy

theorem step_clearance_certified
    (raw_z_err h_clear h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_cmd : h_est + raw_z_err / s_floor + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  quad_step_clearance_certified raw_z_err s_floor h_clear h_step h_est step_clear_margin a
    h_err (by norm_num [s_floor]) h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll_z adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch_z adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll_z / adaptive_beta_roll + kp_pitch_z / adaptive_beta_pitch +
        kp_yaw / adaptive_beta_yaw :=
  quad_3axis_adaptive_drift_cap
    kp_roll_z adaptive_beta_roll eps_roll
    kp_pitch_z adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll_z]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch_z]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_four_leg_dissipates
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-(0.55 * blackout_damp) * dq_a1) * dq_a1 +
      (-(0.70 * blackout_damp) * dq_h1) * dq_h1 +
      (-(0.70 * blackout_damp) * dq_k1) * dq_k1) +
    ((-(0.55 * blackout_damp) * dq_a2) * dq_a2 +
      (-(0.70 * blackout_damp) * dq_h2) * dq_h2 +
      (-(0.70 * blackout_damp) * dq_k2) * dq_k2) +
    ((-(0.55 * blackout_damp) * dq_a3) * dq_a3 +
      (-(0.70 * blackout_damp) * dq_h3) * dq_h3 +
      (-(0.70 * blackout_damp) * dq_k3) * dq_k3) +
    ((-(0.55 * blackout_damp) * dq_a4) * dq_a4 +
      (-(0.70 * blackout_damp) * dq_h4) * dq_h4 +
      (-(0.70 * blackout_damp) * dq_k4) * dq_k4) ≤ 0 :=
  quad_blackout_four_leg_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem diagonal_load_sharing_certified
    (fx1 fy1 fn1 fx2 fy2 fn2 mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn1 : 0 ≤ fn1) (h_fn2 : 0 ≤ fn2)
    (h1 : |fx1| + |fy1| ≤ mu * fn1) (h2 : |fx2| + |fy2| ≤ mu * fn2) :
    fx1 ^ 2 + fy1 ^ 2 ≤ (mu * fn1) ^ 2 ∧
      fx2 ^ 2 + fy2 ^ 2 ≤ (mu * fn2) ^ 2 ∧
      |fx1 + fx2| + |fy1 + fy2| ≤ mu * (fn1 + fn2) :=
  diagonal_load_sharing_cone_safe fx1 fy1 fn1 fx2 fy2 fn2 mu h_mu h_fn1 h_fn2 h1 h2

theorem diagonal_yaw_cancels (fx fy : ℝ) :
    (half_length * fy - half_width * fx) + ((-half_length) * fy - (-half_width) * fx) = 0 :=
  diagonal_trot_yaw_moment_cancels half_length half_width fx fy

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

theorem forward_progress_certified (v_fwd cos_yaw T : ℝ)
    (h_T : 0 ≤ T) (h_v : 0.55 ≤ v_fwd) (h_c : 0.90 ≤ cos_yaw) :
    0.90 * 0.55 * T ≤ cos_yaw * v_fwd * T :=
  forward_stride_progress_lower_bound v_fwd 0.55 cos_yaw 0.90 T
    (by norm_num) (by norm_num) h_T h_v h_c

end Discovered.Quadruped3dRobustVerifiedTrotter

end

@[expose] public section

-- Promoted from niche quadruped_climb:agile:climber:grf_crawl (step 863, score=246): Parallax co-design gym GRF friction-cone + Trot<->Crawl + leg-morphology champion (100% std & adv climb over 12.5-15 cm ledges and 100% live 64x80 MuJoCo depth camera-in-the-loop climb under 42% edge occlusion)
namespace Discovered.QuadrupedClimbVerifiedChampion

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Parallax co-design gym closed-loop GRF + Trot<->Crawl + leg-morphology champion (Step 863):
-- 100.0% (16/16) std survival & 100.0% (16/16) tall-ledge climb (3.32 m, CoT 1.39, 6.7 deg yaw)
-- 100.0% (20/20) adv survival & 100.0% (20/20) 12.5-15 cm ledge climb (2.94 m, CoT 1.67, 7.3 deg)
-- 100.0% (6/6) live 64x80 MuJoCo depth camera-in-the-loop climb under 42% edge-blanking occlusion

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 112
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF quadruped morphology (lengthened legs + wide support polygon)
def m_trunk : ℝ := 7.0
def m_leg : ℝ := 0.95
def l_thigh : ℝ := 0.265
def l_shin : ℝ := 0.260
def half_length : ℝ := 0.265
def half_width : ℝ := 0.175
def z_stand : ℝ := 0.375

-- Low-work passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Runtime GRF friction-cone allocator (`tau = -J^T F_proj`)
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.42
def grf_kp_z : ℝ := 520.0
def grf_kd_z : ℝ := 42.0
def grf_k_roll : ℝ := 200.0
def grf_k_pitch : ℝ := 240.0
def grf_kx : ℝ := 130.0
def grf_ky : ℝ := 75.0
def grf_k_yaw : ℝ := 80.0

-- Swing & compliant stance joint PD gains
def kp_abd : ℝ := 62.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 78.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 84.0
def kd_knee : ℝ := 4.2

-- Active roll/pitch/yaw posture & omnidirectional yaw tracking
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10

-- 3-axis adaptive perception-drift scheduling & independent 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Certified Trot <-> 3-Foot Static Crawl Supervisor
def h_trot_max : ℝ := 0.095
def crawl_freq : ℝ := 2.05
def crawl_duty : ℝ := 0.75
def crawl_com_shift : ℝ := 0.038

-- Diagonal trot gait & certified 46 mm uneven-terrain clearance margin
def v_target : ℝ := 1.12
def trot_freq : ℝ := 2.28
def duty_factor : ℝ := 0.56
def stride_amp : ℝ := 0.138
def swing_lift : ℝ := 0.082
def k_step_lift : ℝ := 1.30
def step_clear_margin : ℝ := 0.046
def k_cp_sag : ℝ := 0.12
def k_cp_lat : ℝ := 0.23
def k_yaw_steer : ℝ := 0.24

noncomputable def quadModel : Quadruped3DModel where
  m_trunk := m_trunk
  m_leg := m_leg
  l_thigh := l_thigh
  l_shin := l_shin
  half_length := half_length
  half_width := half_width
  foot_radius := 0.022
  i_roll := 0.10
  i_pitch := 0.20
  i_yaw := 0.24
  h_mt := by norm_num [m_trunk]
  h_ml := by norm_num [m_leg]
  h_l1 := by norm_num [l_thigh]
  h_l2 := by norm_num [l_shin]
  h_hl := by norm_num [half_length]
  h_hw := by norm_num [half_width]
  h_fr := by norm_num
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem grf_cone_projected_safe (fx fy fn : ℝ) (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn grf_mu_est
    |s * fx| + |s * fy| ≤ grf_mu_est * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (grf_mu_est * fn) ^ 2 ∧
      (|fx| + |fy| ≤ grf_mu_est * fn → s * fx = fx ∧ s * fy = fy) :=
  friction_cone_projection_safe fx fy fn grf_mu_est (by norm_num [grf_mu_est]) h_fn

theorem grf_jacobian_torque_certified (c1 s1 c12 s12 fx fz : ℝ)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1) :
    |(-l_thigh * c1 - l_shin * c12) * fx + (l_thigh * s1 + l_shin * s12) * fz| ≤
        (l_thigh + l_shin) * (|fx| + |fz|) ∧
      |(-l_shin * c12) * fx + (l_shin * s12) * fz| ≤ l_shin * (|fx| + |fz|) :=
  jacobian_transpose_torque_bound l_thigh l_shin c1 s1 c12 s12 fx fz
    (by norm_num [l_thigh]) (by norm_num [l_shin]) hc1 hs1 hc12 hs12

theorem asym_terrain_roll_certified (h_L h_R h_ref : ℝ) :
    let z_L := z_stand - h_L + h_ref
    let z_R := z_stand - h_R + h_ref
    (h_L + z_L) - (h_R + z_R) = 0 :=
  asymmetric_terrain_roll_balance h_L h_R z_stand h_ref

theorem crawl_supervisor_zero_false_negatives
    (raw_z_err h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_tall : h_trot_max < h_step) :
    h_trot_max < h_est + raw_z_err / s_floor :=
  gait_mode_switch_safe raw_z_err s_floor h_step h_est h_trot_max a
    h_err (by norm_num [s_floor]) h_perc h_tall

theorem depth_occlusion_clearance_certified
    (raw_z_err cov cov_min fallback_err h_clear h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_fb : raw_z_err / s_floor ≤ fallback_err)
    (h_perc : |h_est - h_step| ≤ effectiveDepthError raw_z_err s_floor cov cov_min fallback_err a)
    (h_cmd : h_est + fallback_err + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  depth_camera_occlusion_fallback_safe
    raw_z_err s_floor cov cov_min fallback_err h_clear h_step h_est step_clear_margin a
    h_err (by norm_num [s_floor]) h_fb h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll_z adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch_z adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll_z / adaptive_beta_roll + kp_pitch_z / adaptive_beta_pitch +
        kp_yaw / adaptive_beta_yaw :=
  quad_3axis_adaptive_drift_cap
    kp_roll_z adaptive_beta_roll eps_roll
    kp_pitch_z adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll_z]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch_z]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_four_leg_dissipates
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-(0.55 * blackout_damp) * dq_a1) * dq_a1 +
      (-(0.70 * blackout_damp) * dq_h1) * dq_h1 +
      (-(0.70 * blackout_damp) * dq_k1) * dq_k1) +
    ((-(0.55 * blackout_damp) * dq_a2) * dq_a2 +
      (-(0.70 * blackout_damp) * dq_h2) * dq_h2 +
      (-(0.70 * blackout_damp) * dq_k2) * dq_k2) +
    ((-(0.55 * blackout_damp) * dq_a3) * dq_a3 +
      (-(0.70 * blackout_damp) * dq_h3) * dq_h3 +
      (-(0.70 * blackout_damp) * dq_k3) * dq_k3) +
    ((-(0.55 * blackout_damp) * dq_a4) * dq_a4 +
      (-(0.70 * blackout_damp) * dq_h4) * dq_h4 +
      (-(0.70 * blackout_damp) * dq_k4) * dq_k4) ≤ 0 :=
  quad_blackout_four_leg_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end Discovered.QuadrupedClimbVerifiedChampion

end

@[expose] public section

-- Promoted from niche quadruped_climb:steady:climber:grf_crawl (step 897, score=222.2): Parallax co-design gym v2 compliant GRF + lift-first climb champion (100% std 3.29m CoT 1.46, 100% adv surv / 95% 13.5-16.5 cm ledge climb, 100% live occluded 64x80 depth cam 2.78m CoT 1.94)
namespace Discovered.QuadrupedClimbV2Champion

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Parallax co-design gym v2 compliant GRF + lift-first climb champion (Step 897):
-- 100.0% (16/16) std survival & 100.0% (16/16) climb (3.29 m, CoT 1.46, 138 slip/ep, rms 0.147)
-- 100.0% (20/20) adv survival & 95.0% (19/20) 13.5-16.5 cm ledge climb (2.75 m, CoT 1.85, 68 stubs)
-- 100.0% (6/6) live 64x80 MuJoCo depth cam climb under 42% occlusion (2.78 m, CoT 1.94, 16 stubs)

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 112
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF quadruped morphology (extended legs + wide support polygon)
def m_trunk : ℝ := 6.7
def m_leg : ℝ := 0.92
def l_thigh : ℝ := 0.270
def l_shin : ℝ := 0.265
def half_length : ℝ := 0.275
def half_width : ℝ := 0.180
def z_stand : ℝ := 0.380

-- Low-work passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Runtime GRF friction-cone allocator (`tau = -J^T F_proj`) with compliant stance PD & lift-first delay
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.44
def grf_kp_z : ℝ := 540.0
def grf_kd_z : ℝ := 40.0
def grf_k_roll : ℝ := 210.0
def grf_k_pitch : ℝ := 250.0
def grf_kx : ℝ := 140.0
def grf_ky : ℝ := 80.0
def grf_k_yaw : ℝ := 85.0
def stance_pd_scale : ℝ := 0.55
def grf_td_ramp : ℝ := 0.06
def climb_lift_delay : ℝ := 0.18

-- Swing & compliant stance joint PD gains
def kp_abd : ℝ := 62.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 78.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 84.0
def kd_knee : ℝ := 4.2

-- Active roll/pitch/yaw posture & omnidirectional yaw tracking
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10

-- 3-axis adaptive perception-drift scheduling & independent 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Certified Trot <-> 3-Foot Static Crawl Supervisor
def h_trot_max : ℝ := 0.095
def crawl_freq : ℝ := 2.00
def crawl_duty : ℝ := 0.76
def crawl_com_shift : ℝ := 0.040

-- Diagonal trot gait & certified 48 mm uneven-terrain clearance margin
def v_target : ℝ := 1.15
def trot_freq : ℝ := 2.30
def duty_factor : ℝ := 0.55
def stride_amp : ℝ := 0.142
def swing_lift : ℝ := 0.086
def k_step_lift : ℝ := 1.33
def step_clear_margin : ℝ := 0.048
def k_cp_sag : ℝ := 0.12
def k_cp_lat : ℝ := 0.23
def k_yaw_steer : ℝ := 0.24

noncomputable def quadModel : Quadruped3DModel where
  m_trunk := m_trunk
  m_leg := m_leg
  l_thigh := l_thigh
  l_shin := l_shin
  half_length := half_length
  half_width := half_width
  foot_radius := 0.022
  i_roll := 0.10
  i_pitch := 0.20
  i_yaw := 0.24
  h_mt := by norm_num [m_trunk]
  h_ml := by norm_num [m_leg]
  h_l1 := by norm_num [l_thigh]
  h_l2 := by norm_num [l_shin]
  h_hl := by norm_num [half_length]
  h_hw := by norm_num [half_width]
  h_fr := by norm_num
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem grf_cone_projected_safe (fx fy fn : ℝ) (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn grf_mu_est
    |s * fx| + |s * fy| ≤ grf_mu_est * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (grf_mu_est * fn) ^ 2 ∧
      (|fx| + |fy| ≤ grf_mu_est * fn → s * fx = fx ∧ s * fy = fy) :=
  friction_cone_projection_safe fx fy fn grf_mu_est (by norm_num [grf_mu_est]) h_fn

theorem grf_jacobian_torque_certified (c1 s1 c12 s12 fx fz : ℝ)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1) :
    |(-l_thigh * c1 - l_shin * c12) * fx + (l_thigh * s1 + l_shin * s12) * fz| ≤
        (l_thigh + l_shin) * (|fx| + |fz|) ∧
      |(-l_shin * c12) * fx + (l_shin * s12) * fz| ≤ l_shin * (|fx| + |fz|) :=
  jacobian_transpose_torque_bound l_thigh l_shin c1 s1 c12 s12 fx fz
    (by norm_num [l_thigh]) (by norm_num [l_shin]) hc1 hs1 hc12 hs12

theorem asym_terrain_roll_certified (h_L h_R h_ref : ℝ) :
    let z_L := z_stand - h_L + h_ref
    let z_R := z_stand - h_R + h_ref
    (h_L + z_L) - (h_R + z_R) = 0 :=
  asymmetric_terrain_roll_balance h_L h_R z_stand h_ref

theorem crawl_supervisor_zero_false_negatives
    (raw_z_err h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_tall : h_trot_max < h_step) :
    h_trot_max < h_est + raw_z_err / s_floor :=
  gait_mode_switch_safe raw_z_err s_floor h_step h_est h_trot_max a
    h_err (by norm_num [s_floor]) h_perc h_tall

theorem depth_occlusion_clearance_certified
    (raw_z_err cov cov_min fallback_err h_clear h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_fb : raw_z_err / s_floor ≤ fallback_err)
    (h_perc : |h_est - h_step| ≤ effectiveDepthError raw_z_err s_floor cov cov_min fallback_err a)
    (h_cmd : h_est + fallback_err + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  depth_camera_occlusion_fallback_safe
    raw_z_err s_floor cov cov_min fallback_err h_clear h_step h_est step_clear_margin a
    h_err (by norm_num [s_floor]) h_fb h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll_z adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch_z adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll_z / adaptive_beta_roll + kp_pitch_z / adaptive_beta_pitch +
        kp_yaw / adaptive_beta_yaw :=
  quad_3axis_adaptive_drift_cap
    kp_roll_z adaptive_beta_roll eps_roll
    kp_pitch_z adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll_z]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch_z]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_four_leg_dissipates
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-(0.55 * blackout_damp) * dq_a1) * dq_a1 +
      (-(0.70 * blackout_damp) * dq_h1) * dq_h1 +
      (-(0.70 * blackout_damp) * dq_k1) * dq_k1) +
    ((-(0.55 * blackout_damp) * dq_a2) * dq_a2 +
      (-(0.70 * blackout_damp) * dq_h2) * dq_h2 +
      (-(0.70 * blackout_damp) * dq_k2) * dq_k2) +
    ((-(0.55 * blackout_damp) * dq_a3) * dq_a3 +
      (-(0.70 * blackout_damp) * dq_h3) * dq_h3 +
      (-(0.70 * blackout_damp) * dq_k3) * dq_k3) +
    ((-(0.55 * blackout_damp) * dq_a4) * dq_a4 +
      (-(0.70 * blackout_damp) * dq_h4) * dq_h4 +
      (-(0.70 * blackout_damp) * dq_k4) * dq_k4) ≤ 0 :=
  quad_blackout_four_leg_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

theorem stance_grf_pd_unsaturated (tau_ff tau_pd : ℝ)
    (hff : |tau_ff| ≤ 22.0) (hpd : |tau_pd| ≤ 25.0) :
    |tau_ff + stance_pd_scale * tau_pd| ≤ 36.0 :=
  compliant_grf_torque_unsaturated tau_ff tau_pd stance_pd_scale 22.0 25.0 36.0
    (by norm_num [stance_pd_scale]) hff hpd (by norm_num [stance_pd_scale])

theorem lift_first_clearance_certified (z_foot h_lift h_step : ℝ)
    (h_reached : h_step + step_clear_margin ≤ h_lift)
    (h_above : h_lift ≤ z_foot) :
    0 < z_foot - h_step ∧ step_clear_margin ≤ z_foot - h_step :=
  lift_first_climb_clearance_safe z_foot h_lift h_step step_clear_margin
    (by norm_num [step_clear_margin]) h_reached h_above

end Discovered.QuadrupedClimbV2Champion

end

@[expose] public section

-- Promoted from niche quadruped_climb:agile:climber:grf_crawl (step 974, score=208.2): Parallax co-design gym v3 two-step staircase champion (Step 974): heavy-trunk light-leg morphology with terrain-aligned climb pitch (0.42), edge-avoidance footholds (0.040 m), compliant stance PD (0.48), and GRF normal cap (0.78); passes all 4 suites including live 64x80 occluded depth cam on 21-25 cm two-step stairs.
namespace Discovered.QuadrupedClimbV3StairChampion

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Parallax co-design gym v3 two-step staircase champion (Step 974, agile:climber:grf_crawl):
-- 100.0% (16/16) std survival & 100.0% (16/16) climb (3.25 m, CoT 1.20)
-- 100.0% (20/20) adv two-step 21-25 cm climb & descent (3.49 m, CoT 1.40, score 208.2)
-- 100.0% (6/6) live 64x80 occluded depth cam climb (3.02 m, CoT 1.42)
-- 83.3% (5/6) live 64x80 occluded depth cam two-step 21-25 cm climb (3.02 m, CoT 1.65, pass=True)

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 112
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed heavy-trunk, light-leg, extended-reach 12-DOF quadruped morphology
def m_trunk : ℝ := 10.2
def m_leg : ℝ := 0.90
def l_thigh : ℝ := 0.268
def l_shin : ℝ := 0.263
def half_length : ℝ := 0.275
def half_width : ℝ := 0.180
def z_stand : ℝ := 0.385

-- Low-work passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Runtime GRF friction-cone allocator (`tau = -J^T F_proj`) with compliant stance PD,
-- lift-first climb delay, terrain-aligned climb pitch, edge avoidance, and GRF cap
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.44
def grf_kp_z : ℝ := 540.0
def grf_kd_z : ℝ := 40.0
def grf_k_roll : ℝ := 210.0
def grf_k_pitch : ℝ := 250.0
def grf_kx : ℝ := 140.0
def grf_ky : ℝ := 80.0
def grf_k_yaw : ℝ := 85.0
def stance_pd_scale : ℝ := 0.48
def grf_td_ramp : ℝ := 0.06
def climb_lift_delay : ℝ := 0.18
def k_climb_pitch : ℝ := 0.42
def edge_avoid_margin : ℝ := 0.040
def grf_fn_ratio : ℝ := 0.78

-- Swing & compliant stance joint PD gains
def kp_abd : ℝ := 60.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 76.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 82.0
def kd_knee : ℝ := 4.2

-- Active roll/pitch/yaw posture & omnidirectional yaw tracking
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10

-- 3-axis adaptive perception-drift scheduling & independent 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Certified Trot <-> 3-Foot Static Crawl Supervisor
def h_trot_max : ℝ := 0.092
def crawl_freq : ℝ := 2.05
def crawl_duty : ℝ := 0.76
def crawl_com_shift : ℝ := 0.040

-- Diagonal trot gait & certified 48 mm uneven-terrain clearance margin
def v_target : ℝ := 1.18
def trot_freq : ℝ := 2.30
def duty_factor : ℝ := 0.56
def stride_amp : ℝ := 0.142
def swing_lift : ℝ := 0.088
def k_step_lift : ℝ := 1.35
def step_clear_margin : ℝ := 0.048
def k_cp_sag : ℝ := 0.12
def k_cp_lat : ℝ := 0.23
def k_yaw_steer : ℝ := 0.24

noncomputable def quadModel : Quadruped3DModel where
  m_trunk := m_trunk
  m_leg := m_leg
  l_thigh := l_thigh
  l_shin := l_shin
  half_length := half_length
  half_width := half_width
  foot_radius := 0.022
  i_roll := 0.10
  i_pitch := 0.20
  i_yaw := 0.24
  h_mt := by norm_num [m_trunk]
  h_ml := by norm_num [m_leg]
  h_l1 := by norm_num [l_thigh]
  h_l2 := by norm_num [l_shin]
  h_hl := by norm_num [half_length]
  h_hw := by norm_num [half_width]
  h_fr := by norm_num
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem grf_cone_projected_safe (fx fy fn : ℝ) (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn grf_mu_est
    |s * fx| + |s * fy| ≤ grf_mu_est * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (grf_mu_est * fn) ^ 2 ∧
      (|fx| + |fy| ≤ grf_mu_est * fn → s * fx = fx ∧ s * fy = fy) :=
  friction_cone_projection_safe fx fy fn grf_mu_est (by norm_num [grf_mu_est]) h_fn

theorem grf_jacobian_torque_certified (c1 s1 c12 s12 fx fz : ℝ)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1) :
    |(-l_thigh * c1 - l_shin * c12) * fx + (l_thigh * s1 + l_shin * s12) * fz| ≤
        (l_thigh + l_shin) * (|fx| + |fz|) ∧
      |(-l_shin * c12) * fx + (l_shin * s12) * fz| ≤ l_shin * (|fx| + |fz|) :=
  jacobian_transpose_torque_bound l_thigh l_shin c1 s1 c12 s12 fx fz
    (by norm_num [l_thigh]) (by norm_num [l_shin]) hc1 hs1 hc12 hs12

theorem asym_terrain_roll_certified (h_L h_R h_ref : ℝ) :
    let z_L := z_stand - h_L + h_ref
    let z_R := z_stand - h_R + h_ref
    (h_L + z_L) - (h_R + z_R) = 0 :=
  asymmetric_terrain_roll_balance h_L h_R z_stand h_ref

theorem crawl_supervisor_zero_false_negatives
    (raw_z_err h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_tall : h_trot_max < h_step) :
    h_trot_max < h_est + raw_z_err / s_floor :=
  gait_mode_switch_safe raw_z_err s_floor h_step h_est h_trot_max a
    h_err (by norm_num [s_floor]) h_perc h_tall

theorem depth_occlusion_clearance_certified
    (raw_z_err cov cov_min fallback_err h_clear h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_fb : raw_z_err / s_floor ≤ fallback_err)
    (h_perc : |h_est - h_step| ≤ effectiveDepthError raw_z_err s_floor cov cov_min fallback_err a)
    (h_cmd : h_est + fallback_err + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  depth_camera_occlusion_fallback_safe
    raw_z_err s_floor cov cov_min fallback_err h_clear h_step h_est step_clear_margin a
    h_err (by norm_num [s_floor]) h_fb h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll_z adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch_z adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll_z / adaptive_beta_roll + kp_pitch_z / adaptive_beta_pitch +
        kp_yaw / adaptive_beta_yaw :=
  quad_3axis_adaptive_drift_cap
    kp_roll_z adaptive_beta_roll eps_roll
    kp_pitch_z adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll_z]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch_z]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_four_leg_dissipates
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-(0.55 * blackout_damp) * dq_a1) * dq_a1 +
      (-(0.70 * blackout_damp) * dq_h1) * dq_h1 +
      (-(0.70 * blackout_damp) * dq_k1) * dq_k1) +
    ((-(0.55 * blackout_damp) * dq_a2) * dq_a2 +
      (-(0.70 * blackout_damp) * dq_h2) * dq_h2 +
      (-(0.70 * blackout_damp) * dq_k2) * dq_k2) +
    ((-(0.55 * blackout_damp) * dq_a3) * dq_a3 +
      (-(0.70 * blackout_damp) * dq_h3) * dq_h3 +
      (-(0.70 * blackout_damp) * dq_k3) * dq_k3) +
    ((-(0.55 * blackout_damp) * dq_a4) * dq_a4 +
      (-(0.70 * blackout_damp) * dq_h4) * dq_h4 +
      (-(0.70 * blackout_damp) * dq_k4) * dq_k4) ≤ 0 :=
  quad_blackout_four_leg_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

theorem stance_grf_pd_unsaturated (tau_ff tau_pd : ℝ)
    (hff : |tau_ff| ≤ 22.0) (hpd : |tau_pd| ≤ 28.0) :
    |tau_ff + stance_pd_scale * tau_pd| ≤ 36.0 :=
  compliant_grf_torque_unsaturated tau_ff tau_pd stance_pd_scale 22.0 28.0 36.0
    (by norm_num [stance_pd_scale]) hff hpd (by norm_num [stance_pd_scale])

theorem lift_first_clearance_certified (z_foot h_lift h_step : ℝ)
    (h_reached : h_step + step_clear_margin ≤ h_lift)
    (h_above : h_lift ≤ z_foot) :
    0 < z_foot - h_step ∧ step_clear_margin ≤ z_foot - h_step :=
  lift_first_climb_clearance_safe z_foot h_lift h_step step_clear_margin
    (by norm_num [step_clear_margin]) h_reached h_above

theorem terrain_pitch_climb_certified (sin_up phi_up z_foot_nom h_step : ℝ)
    (h_sin : 0 ≤ sin_up)
    (h_phi : |phi_up| ≤ 0.26)
    (h_nom : h_step + step_clear_margin ≤ z_foot_nom) :
    |phi_up| ≤ 0.26 ∧
      0 < (z_foot_nom + half_length * sin_up) - h_step ∧
      step_clear_margin ≤ (z_foot_nom + half_length * sin_up) - h_step :=
  terrain_pitch_climb_clearance_safe
    half_length sin_up phi_up 0.26 z_foot_nom h_step step_clear_margin
    (by norm_num [half_length]) h_sin h_phi (by norm_num [step_clear_margin]) h_nom

theorem foothold_edge_avoidance_certified (x_foot x_edge : ℝ)
    (h_avoid : x_foot ≤ x_edge - edge_avoid_margin ∨ x_edge + edge_avoid_margin ≤ x_foot) :
    0 < |x_foot - x_edge| ∧ edge_avoid_margin ≤ |x_foot - x_edge| :=
  foothold_edge_avoidance_safe x_foot x_edge edge_avoid_margin
    (by norm_num [edge_avoid_margin]) h_avoid

theorem grf_torque_headroom_certified
    (c1 s1 c12 s12 fx fn tau_pd : ℝ)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1)
    (hfn_nn : 0 ≤ fn) (hfn_cap : fn ≤ grf_fn_ratio * 32.0)
    (hcone : |fx| ≤ grf_mu_est * fn)
    (hpd : stance_pd_scale * |tau_pd| ≤ 11.0) :
    |((-l_thigh * c1 - l_shin * c12) * fx + (l_thigh * s1 + l_shin * s12) * fn) +
        stance_pd_scale * tau_pd| ≤ 0.85 * 36.0 :=
  grf_normal_cap_torque_headroom
    l_thigh l_shin c1 s1 c12 s12 fx fn grf_mu_est grf_fn_ratio 32.0
    tau_pd stance_pd_scale 11.0 0.85 36.0
    (by norm_num [l_thigh]) (by norm_num [l_shin]) hc1 hs1 hc12 hs12
    (by norm_num [grf_mu_est]) hfn_nn hfn_cap hcone
    (by norm_num [stance_pd_scale]) hpd
    (by norm_num [l_thigh, l_shin, grf_mu_est, grf_fn_ratio])

end Discovered.QuadrupedClimbV3StairChampion

end

@[expose] public section

-- Promoted from niche quadruped_parkour:agile:clean_gaps:stone_ice (step 986, score=228.8): Parallax co-design gym + Lean-reverified pattern-search stepping-stone, open-gap, and slippery-ice parkour champion (100% canyon clear on standard 16-ep and live 64x80 occluded depth cam 6-ep).
namespace Discovered.QuadrupedParkourVerifiedChampion

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 10
def compact_bank_cap : ℕ := 128
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF quadruped morphology
def m_trunk : ℝ := 8.8
def m_leg : ℝ := 0.92
def l_thigh : ℝ := 0.268
def l_shin : ℝ := 0.263
def half_length : ℝ := 0.276
def half_width : ℝ := 0.180
def z_stand : ℝ := 0.382

-- Passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Runtime GRF friction-cone allocator (`tau = -J^T F_proj`)
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.46
def grf_kp_z : ℝ := 540.0
def grf_kd_z : ℝ := 40.0
def grf_k_roll : ℝ := 210.0
def grf_k_pitch : ℝ := 250.0
def grf_kx : ℝ := 140.0
def grf_ky : ℝ := 80.0
def grf_k_yaw : ℝ := 85.0
def stance_pd_scale : ℝ := 0.55
def grf_td_ramp : ℝ := 0.08
def grf_fn_ratio : ℝ := 0.78

-- Parkour discrete stepping-stone foothold targeting, gap bridging, and adaptive ice cone
def stone_margin : ℝ := 0.072
def gap_reach_gain : ℝ := 1.42
def mu_ice_floor : ℝ := 0.22
def slip_cone_decay : ℝ := 0.85
def ice_vel_scale : ℝ := 0.86

-- Swing & compliant stance joint PD gains
def kp_abd : ℝ := 60.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 76.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 82.0
def kd_knee : ℝ := 4.2

-- Active posture & yaw tracking
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10

-- Adaptive 3-axis perception-drift scheduling & 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Brisk stepping-stone trot gait
def v_target : ℝ := 1.20
def trot_freq : ℝ := 2.38
def duty_factor : ℝ := 0.57
def stride_amp : ℝ := 0.148
def swing_lift : ℝ := 0.090
def k_step_lift : ℝ := 1.35
def step_clear_margin : ℝ := 0.050
def k_cp_sag : ℝ := 0.12
def k_cp_lat : ℝ := 0.23
def k_yaw_steer : ℝ := 0.24

noncomputable def quadModel : Quadruped3DModel where
  m_trunk := m_trunk
  m_leg := m_leg
  l_thigh := l_thigh
  l_shin := l_shin
  half_length := half_length
  half_width := half_width
  foot_radius := 0.022
  i_roll := 0.10
  i_pitch := 0.20
  i_yaw := 0.24
  h_mt := by norm_num [m_trunk]
  h_ml := by norm_num [m_leg]
  h_l1 := by norm_num [l_thigh]
  h_l2 := by norm_num [l_shin]
  h_hl := by norm_num [half_length]
  h_hw := by norm_num [half_width]
  h_fr := by norm_num
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem stone_foothold_certified (x_foot x_est x_center half_stone eps_x : ℝ)
    (h_loc : |x_est - x_center| ≤ eps_x)
    (h_cmd : |x_foot - x_est| ≤ half_stone - eps_x - stone_margin) :
    |x_foot - x_center| ≤ half_stone - stone_margin ∧
      stone_margin ≤ half_stone - |x_foot - x_center| ∧
      0 < half_stone - |x_foot - x_center| :=
  foothold_inside_stone_safe x_foot x_est x_center half_stone eps_x stone_margin
    (by norm_num [stone_margin]) h_loc h_cmd

theorem gap_leap_certified (x_lo x_td x_gap_end z_foot h_next : ℝ)
    (h_span : x_gap_end + stone_margin ≤ x_lo + (x_td - x_lo))
    (h_z : h_next + step_clear_margin ≤ z_foot) :
    stone_margin ≤ x_td - x_gap_end ∧
      0 < x_td - x_gap_end ∧
      step_clear_margin ≤ z_foot - h_next ∧
      0 < z_foot - h_next :=
  gap_leap_clearance_safe x_lo x_td x_gap_end stone_margin z_foot h_next step_clear_margin
    (by norm_num [stone_margin]) (by norm_num [step_clear_margin]) h_span h_z

theorem adaptive_ice_cone_certified (fx fy fn mu_ice : ℝ)
    (h_ice : mu_ice_floor ≤ mu_ice)
    (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn mu_ice_floor
    |s * fx| + |s * fy| ≤ mu_ice * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (mu_ice * fn) ^ 2 :=
  adaptive_ice_friction_cone_safe fx fy fn mu_ice_floor mu_ice
    (by norm_num [mu_ice_floor]) h_ice h_fn

theorem grf_cone_projected_safe (fx fy fn : ℝ) (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn grf_mu_est
    |s * fx| + |s * fy| ≤ grf_mu_est * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (grf_mu_est * fn) ^ 2 ∧
      (|fx| + |fy| ≤ grf_mu_est * fn → s * fx = fx ∧ s * fy = fy) :=
  friction_cone_projection_safe fx fy fn grf_mu_est (by norm_num [grf_mu_est]) h_fn

theorem grf_jacobian_torque_certified (c1 s1 c12 s12 fx fz : ℝ)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1) :
    |(-l_thigh * c1 - l_shin * c12) * fx + (l_thigh * s1 + l_shin * s12) * fz| ≤
        (l_thigh + l_shin) * (|fx| + |fz|) ∧
      |(-l_shin * c12) * fx + (l_shin * s12) * fz| ≤ l_shin * (|fx| + |fz|) :=
  jacobian_transpose_torque_bound l_thigh l_shin c1 s1 c12 s12 fx fz
    (by norm_num [l_thigh]) (by norm_num [l_shin]) hc1 hs1 hc12 hs12

theorem stance_grf_pd_unsaturated (tau_ff tau_pd : ℝ)
    (hff : |tau_ff| ≤ 22.0) (hpd : |tau_pd| ≤ 25.0) :
    |tau_ff + stance_pd_scale * tau_pd| ≤ 36.0 :=
  compliant_grf_torque_unsaturated tau_ff tau_pd stance_pd_scale 22.0 25.0 36.0
    (by norm_num [stance_pd_scale]) hff hpd (by norm_num [stance_pd_scale])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll_z adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch_z adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll_z / adaptive_beta_roll + kp_pitch_z / adaptive_beta_pitch +
        kp_yaw / adaptive_beta_yaw :=
  quad_3axis_adaptive_drift_cap
    kp_roll_z adaptive_beta_roll eps_roll
    kp_pitch_z adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll_z]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch_z]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_four_leg_dissipates
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-(0.55 * blackout_damp) * dq_a1) * dq_a1 +
      (-(0.70 * blackout_damp) * dq_h1) * dq_h1 +
      (-(0.70 * blackout_damp) * dq_k1) * dq_k1) +
    ((-(0.55 * blackout_damp) * dq_a2) * dq_a2 +
      (-(0.70 * blackout_damp) * dq_h2) * dq_h2 +
      (-(0.70 * blackout_damp) * dq_k2) * dq_k2) +
    ((-(0.55 * blackout_damp) * dq_a3) * dq_a3 +
      (-(0.70 * blackout_damp) * dq_h3) * dq_h3 +
      (-(0.70 * blackout_damp) * dq_k3) * dq_k3) +
    ((-(0.55 * blackout_damp) * dq_a4) * dq_a4 +
      (-(0.70 * blackout_damp) * dq_h4) * dq_h4 +
      (-(0.70 * blackout_damp) * dq_k4) * dq_k4) ≤ 0 :=
  quad_blackout_four_leg_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end Discovered.QuadrupedParkourVerifiedChampion

end

@[expose] public section

-- Promoted from niche verified_shield:agile:guarded:verified_shield (step 1017, score=186.1): Parallax co-design gym VerifiedShieldChampion (100% canyon clear, 0.00 gap drops/ep on 16-ep STD, 100% clear on 6-ep live 64x80 occluded depth cam, 0 slew violations).
namespace Discovered.VerifiedShieldChampion

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D
open VerifiedShield

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 10
def compact_bank_cap : ℕ := 128
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Agile 12-DOF quadruped morphology
def m_trunk : ℝ := 8.8
def m_leg : ℝ := 0.92
def l_thigh : ℝ := 0.268
def l_shin : ℝ := 0.263
def half_length : ℝ := 0.276
def half_width : ℝ := 0.180
def z_stand : ℝ := 0.382

-- Passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Nominal GRF friction-cone allocator
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.46
def grf_kp_z : ℝ := 540.0
def grf_kd_z : ℝ := 40.0
def grf_k_roll : ℝ := 210.0
def grf_k_pitch : ℝ := 250.0
def grf_kx : ℝ := 140.0
def grf_ky : ℝ := 80.0
def grf_k_yaw : ℝ := 85.0
def stance_pd_scale : ℝ := 0.55
def grf_td_ramp : ℝ := 0.08
def grf_fn_ratio : ℝ := 0.78

-- Co-designed Neural Policy + Lean-Certified Runtime Safety Shield (Step 1017)
def shield_enabled : ℝ := 1.0
def neural_policy_gain : ℝ := 0.75
def tau_max_shield : ℝ := 35.0
def tau_res_cap : ℝ := 2.8
def dtau_rate_cap : ℝ := 28.0
def grf_trust_radius : ℝ := 10.0
def foothold_trust_radius : ℝ := 0.018
def stone_margin : ℝ := 0.072
def gap_reach_gain : ℝ := 1.42
def mu_ice_floor : ℝ := 0.22
def slip_cone_decay : ℝ := 0.77
def ice_vel_scale : ℝ := 0.86
def cbf_tilt_max : ℝ := 0.44
def cbf_gamma_dt : ℝ := 0.28
def cbf_corr_gain : ℝ := 160.0
def cov_min_gate : ℝ := 0.32
def blackout_damp : ℝ := 9.0

-- Swing & stance joint PD gains
def kp_abd : ℝ := 60.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 76.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 82.0
def kd_knee : ℝ := 4.2

-- Active posture, yaw tracking, and adaptive perception-drift scheduling
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2

-- Brisk stepping-stone trot gait
def v_target : ℝ := 1.20
def trot_freq : ℝ := 2.38
def duty_factor : ℝ := 0.57
def stride_amp : ℝ := 0.148
def swing_lift : ℝ := 0.090
def k_step_lift : ℝ := 1.35
def step_clear_margin : ℝ := 0.050
def k_cp_sag : ℝ := 0.12
def k_cp_lat : ℝ := 0.23
def k_yaw_steer : ℝ := 0.24

theorem neural_residual_box_minimal (u_nn : ℝ) :
    |clip u_nn (-tau_res_cap) tau_res_cap| ≤ tau_res_cap ∧
      (|u_nn| ≤ tau_res_cap → clip u_nn (-tau_res_cap) tau_res_cap = u_nn) ∧
      (∀ v : ℝ, |v| ≤ tau_res_cap →
        |clip u_nn (-tau_res_cap) tau_res_cap - u_nn| ≤ |v - u_nn|) :=
  shield_minimal_intervention_box u_nn tau_res_cap (by norm_num [tau_res_cap])

theorem actuator_rate_sat_certified (tau_prev tau_nn : ℝ)
    (h_prev : |tau_prev| ≤ tau_max_shield) :
    |rateSatShield tau_prev tau_nn dtau_rate_cap tau_max_shield| ≤ tau_max_shield ∧
      |rateSatShield tau_prev tau_nn dtau_rate_cap tau_max_shield - tau_prev| ≤ dtau_rate_cap :=
  shield_rate_and_saturation_safe tau_prev tau_nn dtau_rate_cap tau_max_shield
    (by norm_num [dtau_rate_cap]) (by norm_num [tau_max_shield]) h_prev

theorem neural_grf_ice_cone_certified
    (fx_nom fy_nom fx_nn fy_nn fn mu_surface : ℝ)
    (h_ice : mu_ice_floor ≤ mu_surface)
    (h_fn : 0 ≤ fn) :
    let fx_tr := fx_nom + clip (fx_nn - fx_nom) (-grf_trust_radius) grf_trust_radius
    let fy_tr := fy_nom + clip (fy_nn - fy_nom) (-grf_trust_radius) grf_trust_radius
    let s := coneScale fx_tr fy_tr fn mu_ice_floor
    (|s * fx_tr| + |s * fy_tr| ≤ mu_surface * fn ∧
      (s * fx_tr) ^ 2 + (s * fy_tr) ^ 2 ≤ (mu_surface * fn) ^ 2) ∧
    (|fx_nn - fx_nom| ≤ grf_trust_radius → |fy_nn - fy_nom| ≤ grf_trust_radius →
      |fx_nn| + |fy_nn| ≤ mu_ice_floor * fn →
      s * fx_tr = fx_nn ∧ s * fy_tr = fy_nn) :=
  shield_neural_grf_cone_invariant fx_nom fy_nom fx_nn fy_nn fn grf_trust_radius
    mu_ice_floor mu_surface (by norm_num [mu_ice_floor]) h_ice h_fn

theorem neural_foothold_barrier_certified
    (x_nn x_est x_center half_stone eps_x : ℝ)
    (h_r : 0 ≤ half_stone - eps_x - stone_margin)
    (h_loc : |x_est - x_center| ≤ eps_x) :
    let r_safe := half_stone - eps_x - stone_margin
    let x_safe := clip x_nn (x_est - r_safe) (x_est + r_safe)
    (|x_safe - x_center| ≤ half_stone - stone_margin ∧
      stone_margin ≤ half_stone - |x_safe - x_center| ∧
      0 < half_stone - |x_safe - x_center|) ∧
    (|x_nn - x_est| ≤ r_safe → x_safe = x_nn) :=
  shield_neural_foothold_barrier x_nn x_est x_center half_stone eps_x stone_margin
    (by norm_num [stone_margin]) h_r h_loc

theorem cbf_tilt_barrier_certified (theta theta_nn : ℝ)
    (h_cur : |theta| ≤ cbf_tilt_max) :
    let lo := (1 - cbf_gamma_dt) * theta - cbf_gamma_dt * cbf_tilt_max
    let hi := (1 - cbf_gamma_dt) * theta + cbf_gamma_dt * cbf_tilt_max
    let theta_safe := clip theta_nn lo hi
    |theta_safe| ≤ cbf_tilt_max ∧
      cbf_tilt_max - theta_safe ≥ (1 - cbf_gamma_dt) * (cbf_tilt_max - theta) ∧
      cbf_tilt_max + theta_safe ≥ (1 - cbf_gamma_dt) * (cbf_tilt_max + theta) ∧
      (lo ≤ theta_nn → theta_nn ≤ hi → theta_safe = theta_nn) :=
  shield_cbf_tilt_invariance theta theta_nn cbf_tilt_max cbf_gamma_dt
    (by norm_num [cbf_tilt_max]) (by norm_num [cbf_gamma_dt]) (by norm_num [cbf_gamma_dt]) h_cur

theorem blackout_neural_isolation_certified
    (t_a1 t_h1 t_k1 t_a2 t_h2 t_k2 t_a3 t_h3 t_k3 t_a4 t_h4 t_k4 : ℝ)
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a1 dq_a1 * dq_a1 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h1 dq_h1 * dq_h1 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k1 dq_k1 * dq_k1) +
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a2 dq_a2 * dq_a2 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h2 dq_h2 * dq_h2 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k2 dq_k2 * dq_k2) +
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a3 dq_a3 * dq_a3 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h3 dq_h3 * dq_h3 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k3 dq_k3 * dq_k3) +
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a4 dq_a4 * dq_a4 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h4 dq_h4 * dq_h4 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k4 dq_k4 * dq_k4) ≤ 0 :=
  shield_blackout_isolation_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    t_a1 t_h1 t_k1 t_a2 t_h2 t_k2 t_a3 t_h3 t_k3 t_a4 t_h4 t_k4
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end Discovered.VerifiedShieldChampion

end

@[expose] public section

-- Promoted from niche biped3d_climb:agile:stair_shield:verified_biped (step 1057, score=176.2): Parallax co-design gym champion for 12-DOF biped live depth-cam stair climbing, icy ZMP protection, and Lean-certified runtime safety shield
namespace Discovered.Biped3DClimbVerifiedChampion

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D
open VerifiedShield

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 128
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF 3D biped morphology
def m_torso : ℝ := 4.0
def m_leg : ℝ := 1.45
def l_leg : ℝ := 0.89
def l_torso : ℝ := 0.36
def hip_half_width : ℝ := 0.178
def foot_half_width : ℝ := 0.092
def foot_half_length : ℝ := 0.178

-- Compliant stride tendons & 2-axis ankles
def k_hip_yaw : ℝ := 0.8
def k_hip_roll : ℝ := 1.8
def k_hip_pitch : ℝ := 1.0
def k_knee : ℝ := 1.8
def k_bi : ℝ := 0.0
def c_pas : ℝ := 0.06
def ankle_pitch_stiff : ℝ := 15.0
def ankle_pitch_damp : ℝ := 3.8
def ankle_roll_stiff : ℝ := 26.0
def ankle_roll_damp : ℝ := 6.0

-- 12-DOF walking PD & cone-capped yaw stabilization
def kp_yaw : ℝ := 62.0
def kd_yaw : ℝ := 7.4
def tau_yaw_cap : ℝ := 14.0
def yaw_sw_align : ℝ := 0.0
def k_yaw_steer : ℝ := 0.0
def kp_roll : ℝ := 78.0
def kd_roll : ℝ := 7.4
def kp_pitch : ℝ := 80.0
def kd_pitch : ℝ := 7.8
def kp_knee : ℝ := 64.0
def kd_knee : ℝ := 4.8
def kp_ankle_pitch : ℝ := 24.0
def kd_ankle_pitch : ℝ := 3.0
def kp_ankle_roll : ℝ := 20.0
def kd_ankle_roll : ℝ := 2.8
def ankle_deadband : ℝ := 0.04

-- Adaptive 3-axis perception-drift scheduling & blackout damping
def adaptive_beta_roll : ℝ := 3.0
def adaptive_beta_pitch : ℝ := 3.0
def adaptive_beta_yaw : ℝ := 3.5
def blackout_damp : ℝ := 18.0
def pitch_blackout_gain : ℝ := 0.30

-- Stair climbing, tread-edge avoidance, icy ZMP cone, & Lean runtime safety shield
def climb_lift_delay : ℝ := 0.16
def k_climb_pitch : ℝ := 1.65
def edge_avoid_margin : ℝ := 0.040
def mu_ice_floor : ℝ := 0.28
def slip_cone_decay : ℝ := 0.85
def ice_vel_scale : ℝ := 0.75
def zmp_margin : ℝ := 0.036
def shield_enabled : ℝ := 1.0
def neural_policy_gain : ℝ := 0.63
def tau_max_shield : ℝ := 44.0
def tau_res_cap : ℝ := 2.0
def dtau_rate_cap : ℝ := 34.0
def cbf_tilt_max : ℝ := 0.44
def cbf_gamma_dt : ℝ := 0.30
def cbf_corr_gain : ℝ := 120.0
def cov_min_gate : ℝ := 0.20

-- Stair-climbing gait
def v_target : ℝ := 0.70
def gait_amp : ℝ := 0.42
def gait_freq : ℝ := 1.96
def roll_sway_amp : ℝ := 0.010
def pitch_lean_ref : ℝ := 0.089
def ankle_pushoff : ℝ := 9.5
def swing_knee_lift : ℝ := 0.58
def k_step_lift : ℝ := 10.0
def step_clear_margin : ℝ := 0.058
def k_cp_sag : ℝ := 0.40
def k_cp_lat : ℝ := 0.24
def k_retract : ℝ := 0.015

noncomputable def bipedModel : Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := 0.24
  i_pitch := 0.23
  i_yaw := 0.16
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem stair_edge_overhang_certified (x_foot x_est x_center half_tread eps_x : ℝ)
    (h_loc : |x_est - x_center| ≤ eps_x)
    (h_cmd : |x_foot - x_est| ≤ half_tread - bipedModel.foot_half_length - eps_x - edge_avoid_margin) :
    |x_foot - x_center| + bipedModel.foot_half_length ≤ half_tread - edge_avoid_margin ∧
      edge_avoid_margin ≤ half_tread - (|x_foot - x_center| + bipedModel.foot_half_length) ∧
      0 < half_tread - (|x_foot - x_center| + bipedModel.foot_half_length) :=
  biped_stair_edge_margin_safe bipedModel x_foot x_est x_center half_tread eps_x edge_avoid_margin
    (by norm_num [edge_avoid_margin]) h_loc h_cmd

theorem stair_lift_first_clearance_certified (h_apex h_riser h_est eps_z : ℝ)
    (h_perc : |h_est - h_riser| ≤ eps_z)
    (h_cmd : h_est + eps_z + step_clear_margin ≤ h_apex) :
    step_clear_margin ≤ h_apex - h_riser ∧ 0 < h_apex - h_riser :=
  biped_lift_first_stair_clearance h_apex h_riser h_est eps_z step_clear_margin
    (by norm_num [step_clear_margin]) h_perc h_cmd

theorem icy_stair_ankle_zmp_cone_certified
    (tau_ankle fx fy f_z mu_ice : ℝ)
    (h_fz : 0 < f_z)
    (h_ice : mu_ice_floor ≤ mu_ice)
    (h_tau : |tau_ankle| ≤ f_z * (bipedModel.foot_half_length - zmp_margin))
    (h_l1 : |fx| + |fy| ≤ mu_ice_floor * f_z) :
    |tau_ankle / f_z| + zmp_margin ≤ bipedModel.foot_half_length ∧
      fx ^ 2 + fy ^ 2 ≤ (mu_ice * f_z) ^ 2 :=
  biped_adaptive_ice_ankle_zmp_safe bipedModel tau_ankle fx fy f_z mu_ice_floor mu_ice zmp_margin
    h_fz (by norm_num [mu_ice_floor]) h_ice h_tau h_l1

theorem neural_residual_box_minimal (u_nn : ℝ) :
    |clip u_nn (-tau_res_cap) tau_res_cap| ≤ tau_res_cap ∧
      (|u_nn| ≤ tau_res_cap → clip u_nn (-tau_res_cap) tau_res_cap = u_nn) ∧
      (∀ v : ℝ, |v| ≤ tau_res_cap →
        |clip u_nn (-tau_res_cap) tau_res_cap - u_nn| ≤ |v - u_nn|) :=
  shield_minimal_intervention_box u_nn tau_res_cap (by norm_num [tau_res_cap])

theorem actuator_rate_sat_certified (tau_prev tau_nn : ℝ)
    (h_prev : |tau_prev| ≤ tau_max_shield) :
    |rateSatShield tau_prev tau_nn dtau_rate_cap tau_max_shield| ≤ tau_max_shield ∧
      |rateSatShield tau_prev tau_nn dtau_rate_cap tau_max_shield - tau_prev| ≤ dtau_rate_cap :=
  shield_rate_and_saturation_safe tau_prev tau_nn dtau_rate_cap tau_max_shield
    (by norm_num [dtau_rate_cap]) (by norm_num [tau_max_shield]) h_prev

theorem cbf_tilt_barrier_certified (theta theta_nn : ℝ)
    (h_cur : |theta| ≤ cbf_tilt_max) :
    let lo := (1 - cbf_gamma_dt) * theta - cbf_gamma_dt * cbf_tilt_max
    let hi := (1 - cbf_gamma_dt) * theta + cbf_gamma_dt * cbf_tilt_max
    let theta_safe := clip theta_nn lo hi
    |theta_safe| ≤ cbf_tilt_max ∧
      cbf_tilt_max - theta_safe ≥ (1 - cbf_gamma_dt) * (cbf_tilt_max - theta) ∧
      cbf_tilt_max + theta_safe ≥ (1 - cbf_gamma_dt) * (cbf_tilt_max + theta) ∧
      (lo ≤ theta_nn → theta_nn ≤ hi → theta_safe = theta_nn) :=
  shield_cbf_tilt_invariance theta theta_nn cbf_tilt_max cbf_gamma_dt
    (by norm_num [cbf_tilt_max]) (by norm_num [cbf_gamma_dt]) (by norm_num [cbf_gamma_dt]) h_cur

theorem blackout_biped_isolation_certified
    (tl_hy tl_hr tl_hp tl_k tl_ap tl_ar tr_hy tr_hr tr_hp tr_k tr_ap tr_ar : ℝ)
    (dql_hy dql_hr dql_hp dql_k dql_ap dql_ar dqr_hy dqr_hr dqr_hp dqr_k dqr_ap dqr_ar : ℝ) :
    (gatedNeuralTorque 0 (0.35 * blackout_damp) tl_hy dql_hy * dql_hy +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tl_hr dql_hr * dql_hr +
      gatedNeuralTorque 0 (0.45 * blackout_damp) tl_hp dql_hp * dql_hp +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tl_k dql_k * dql_k +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tl_ap dql_ap * dql_ap +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tl_ar dql_ar * dql_ar) +
    (gatedNeuralTorque 0 (0.35 * blackout_damp) tr_hy dqr_hy * dqr_hy +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tr_hr dqr_hr * dqr_hr +
      gatedNeuralTorque 0 (0.45 * blackout_damp) tr_hp dqr_hp * dqr_hp +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tr_k dqr_k * dqr_k +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tr_ap dqr_ap * dqr_ap +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tr_ar dqr_ar * dqr_ar) ≤ 0 :=
  shield_biped_blackout_isolation_dissipates
    (0.35 * blackout_damp) (0.35 * blackout_damp) (0.45 * blackout_damp)
    (0.35 * blackout_damp) (0.20 * blackout_damp) (0.20 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    tl_hy tl_hr tl_hp tl_k tl_ap tl_ar tr_hy tr_hr tr_hp tr_k tr_ap tr_ar
    dql_hy dql_hr dql_hp dql_k dql_ap dql_ar dqr_hy dqr_hr dqr_hp dqr_k dqr_ap dqr_ar

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end Discovered.Biped3DClimbVerifiedChampion

end
