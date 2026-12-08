import Axioms.Coupled

namespace CoupledCandidate
open Coupled
open CoDesign
open GCTRobotics

noncomputable section

-- GCT perception parameters
def k_window : ℕ := 48
def compact_bank_cap : ℕ := 128
def anchor_refresh_ratio : ℝ := 9 / 5
def spatial_grid_cell_m : ℝ := 3 / 4
def min_parallax_ratio : ℝ := 1 / 250
def causal_window_align : Bool := true
def bounded_memory : Bool := true
def use_anchor_refresh : Bool := true
def use_spatial_rope : Bool := true
def min_parallax_ctrl : Bool := true

-- Co-Design morphology & control parameters
def mass : ℝ := 9 / 5
def length : ℝ := 1 / 2
def inertia : ℝ := 3 / 20
def k_t : ℝ := 15 / 2
def c_t : ℝ := 1
def q0 : ℝ := 0
def tau_max : ℝ := 14
def omega_max : ℝ := 12
def mu : ℝ := 7 / 10
def kp : ℝ := 19 / 2
def kd : ℝ := 6 / 5
def energy_shaping_gain : ℝ := 3 / 10

theorem mass_pos : 0 < mass := by
  unfold mass
  linarith

theorem length_pos : 0 < length := by
  unfold length
  linarith

theorem inertia_pos : 0 < inertia := by
  unfold inertia
  linarith

theorem k_t_nonneg : 0 ≤ k_t := by
  unfold k_t
  linarith

theorem c_t_nonneg : 0 ≤ c_t := by
  unfold c_t
  linarith

theorem tau_max_pos : 0 < tau_max := by
  unfold tau_max
  linarith

theorem omega_max_pos : 0 < omega_max := by
  unfold omega_max
  linarith

theorem kp_nonneg : 0 ≤ kp := by
  unfold kp
  linarith

theorem kd_nonneg : 0 ≤ kd := by
  unfold kd
  linarith

def gcaState : GCAState where
  n_anchor := 8
  k_window := k_window
  m_tokens := 500
  c_compact := 6
  t_step := compact_bank_cap

def link : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := inertia_pos
  h_length := length_pos
  h_mass := mass_pos

def tendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := k_t_nonneg
  h_c := c_t_nonneg

def actuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := tau_max_pos
  h_omega := omega_max_pos

def system : CoupledSystem where
  gca := gcaState
  link := link
  tendon := tendon
  actuator := actuator
  kp := kp
  kd := kd
  h_kp := kp_nonneg
  h_kd := kd_nonneg

/-- Bounded compact bank caps active KV tokens strictly below the 60,000-token budget. -/
theorem bounded_kv_under_budget : activeKVTokens gcaState < 60000 := by
  simp [activeKVTokens, gcaState, k_window, compact_bank_cap]

/-- Combined passive tendon + active PD stiffness strictly exceeds gravity torque
    even under a +25% heavy payload shift (`g = 9.81 m/s^2`). -/
theorem stiffness_margin_exceeds_gravity :
    (5 / 4 : ℝ) * mass * (981 / 100) * length < k_t + kp := by
  unfold mass length k_t kp
  linarith

/-- Nominal torque up to 7 N*m at joint speed up to 3 rad/s retains sufficient
    actuator headroom to absorb up to 0.2 rad of GCT perception error. -/
theorem coupled_actuator_headroom (tau_nom qdot pose_err : ℝ)
    (h_tau : |tau_nom| ≤ 7)
    (h_qdot : |qdot| ≤ 3)
    (h_err : |pose_err| ≤ 1 / 5) :
    withinActuatorEnvelope actuator (tau_nom - kp * pose_err) qdot := by
  apply actuator_headroom_preserves_envelope actuator tau_nom kp qdot pose_err (1 / 5)
  · exact kp_nonneg
  · exact h_err
  · dsimp [actuator]
    unfold tau_max omega_max kp
    linarith

/-- Passive tendon torque vanishes at equilibrium regardless of perception drift. -/
theorem passive_equilibrium_zero : passiveTorque tendon q0 0 = 0 :=
  passiveTorque_at_equilibrium tendon

/-- Any positive camera sway velocity yields strictly positive parallax ratio. -/
theorem coupled_sway_parallax_pos (r : RobotParallaxState) (h_v : 0 < r.v_lin) :
    0 < parallaxRatio r :=
  coupled_parallax_positive_of_pos r h_v

end

end CoupledCandidate
