module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

namespace CoDesign

/-- Rigid-body Lagrangian link parameters -/
structure RigidBodyLink where
  inertia : ℝ
  length : ℝ
  mass : ℝ
  h_inertia : 0 < inertia
  h_length : 0 < length
  h_mass : 0 < mass

/-- Parallel elastic tendon and viscous damper across a joint -/
structure ElasticTendon where
  k_t : ℝ
  c_t : ℝ
  q0 : ℝ
  h_k : 0 ≤ k_t
  h_c : 0 ≤ c_t

/-- Passive joint torque produced by an elastic tendon and damper -/
def passiveTorque (tendon : ElasticTendon) (q qdot : ℝ) : ℝ :=
  -tendon.k_t * (q - tendon.q0) - tendon.c_t * qdot

/-- Actuator torque-speed envelope defined by stall torque and no-load speed -/
structure ActuatorEnvelope where
  tau_max : ℝ
  omega_max : ℝ
  h_tau : 0 < tau_max
  h_omega : 0 < omega_max

/-- Actuator feasibility predicate: |tau_m| <= tau_max * (1 - |qdot| / omega_max) -/
def withinActuatorEnvelope (env : ActuatorEnvelope) (tau_m qdot : ℝ) : Prop :=
  |tau_m| ≤ env.tau_max * (1 - |qdot| / env.omega_max)

/-- Contact reaction forces and Coulomb friction coefficient -/
structure ContactForce where
  f_n : ℝ
  f_t : ℝ
  mu : ℝ
  h_mu : 0 ≤ mu

/-- Unilateral normal contact and Coulomb friction cone predicate -/
def inFrictionCone (c : ContactForce) : Prop :=
  0 ≤ c.f_n ∧ |c.f_t| ≤ c.mu * c.f_n

/-- Exponential Lyapunov stability certificate on a scalar state abstraction -/
structure LyapunovCertificate where
  V : ℝ → ℝ
  Vdot : ℝ → ℝ
  alpha : ℝ
  h_alpha : 0 < alpha
  h_zero : V 0 = 0
  h_pos : ∀ x : ℝ, x ≠ 0 → 0 < V x
  h_decay : ∀ x : ℝ, Vdot x ≤ -alpha * V x

theorem passiveTorque_at_equilibrium (tendon : ElasticTendon) :
    passiveTorque tendon tendon.q0 0 = 0 := by
  simp [passiveTorque]

theorem actuator_zero_torque_at_no_load (env : ActuatorEnvelope) (tau_m qdot : ℝ)
    (h_speed : |qdot| = env.omega_max)
    (h_env : withinActuatorEnvelope env tau_m qdot) :
    tau_m = 0 := by
  unfold withinActuatorEnvelope at h_env
  rw [h_speed, div_self (ne_of_gt env.h_omega)] at h_env
  have h_le : |tau_m| ≤ 0 := by linarith
  exact abs_nonpos_iff.mp h_le

theorem frictionCone_zero_normal_implies_zero_tangent (c : ContactForce)
    (h_cone : inFrictionCone c) (h_fn : c.f_n = 0) :
    c.f_t = 0 := by
  have h_le : |c.f_t| ≤ 0 := by
    simpa [inFrictionCone, h_fn] using h_cone.2
  exact abs_nonpos_iff.mp h_le

end CoDesign

end
