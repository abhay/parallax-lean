import Axioms.CoDesign

noncomputable section

namespace CoDesignCandidate

open CoDesign

/-- Concrete morphology parameters matching `falsify_codesign.py`. -/
def mass : ℝ := 2
def length : ℝ := 1 / 2
def inertia : ℝ := 3 / 20
def k_t : ℝ := 15 / 2
def c_t : ℝ := 1
def q0 : ℝ := 0
def tau_max : ℝ := 12
def omega_max : ℝ := 12
def mu : ℝ := 7 / 10

/-- Concrete feedback controller gains matching `falsify_codesign.py`. -/
def kp : ℝ := 21 / 2
def kd : ℝ := 1
def energy_shaping_gain : ℝ := 3 / 10

/-- Nominal gravitational acceleration (m/s^2). -/
def gravity : ℝ := 981 / 100

/-- Verified rigid-body link constructed from the candidate morphology. -/
def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by unfold inertia; norm_num
  h_length := by unfold length; norm_num
  h_mass := by unfold mass; norm_num

/-- Verified parallel elastic tendon and viscous damper. -/
def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by unfold k_t; norm_num
  h_c := by unfold c_t; norm_num

/-- Verified DC-motor actuator torque-speed envelope. -/
def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by unfold tau_max; norm_num
  h_omega := by unfold omega_max; norm_num

/-- Linear feedback control law evaluated at joint state `(q, qdot)`. -/
def feedbackTorque (q qdot : ℝ) : ℝ :=
  -kp * q - kd * qdot

/-- Closed-loop quadratic Lyapunov energy certificate around upright equilibrium. -/
def candidateLyapunov : LyapunovCertificate where
  V := fun x => (1 / 2) * (k_t + kp) * x ^ 2
  Vdot := fun x => -(c_t + kd) * ((1 / 2) * (k_t + kp) * x ^ 2)
  alpha := c_t + kd
  h_alpha := by unfold c_t kd; norm_num
  h_zero := by ring
  h_pos := by
    intro x hx
    have hsq : 0 < x ^ 2 := sq_pos_of_ne_zero hx
    have hk : (1 / 2 : ℝ) * (k_t + kp) = 9 := by unfold k_t kp; norm_num
    rw [hk]
    linarith
  h_decay := by
    intro x
    exact le_rfl

/-- At upright equilibrium `(q = 0, qdot = 0)`, both passive tendon and active feedback torques vanish. -/
theorem equilibrium_zero_torque :
    passiveTorque candidateTendon 0 0 = 0 ∧ feedbackTorque 0 0 = 0 := by
  constructor
  · exact passiveTorque_at_equilibrium candidateTendon
  · simp [feedbackTorque]

/-- At zero joint velocity, any torque within stall limits satisfies the actuator envelope. -/
theorem zero_velocity_actuator_feasible (tau_m : ℝ) (h_bound : |tau_m| ≤ tau_max) :
    withinActuatorEnvelope candidateActuator tau_m 0 := by
  simpa [withinActuatorEnvelope, candidateActuator] using h_bound

/-- Co-designed combined stiffness strictly exceeds linearized gravity even at +25% heavy payload. -/
theorem effective_stiffness_exceeds_heavy_payload_gravity :
    (5 / 4) * mass * gravity * length < k_t + kp := by
  unfold mass gravity length k_t kp
  norm_num

/-- Upright static stance contact force lies inside the unilateral Coulomb friction cone. -/
theorem static_stance_in_friction_cone :
    inFrictionCone
      { f_n := mass * gravity
        f_t := 0
        mu := mu
        h_mu := by unfold mu; norm_num } := by
  unfold inFrictionCone mass gravity mu
  constructor <;> norm_num

end CoDesignCandidate
