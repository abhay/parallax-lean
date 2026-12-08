module

public import GCTAxioms
public import Axioms.CoDesign

@[expose] public section

namespace Coupled

/-- Unified perception-to-control system bundling GCT streaming state,
    rigid-body link morphology, parallel elastic tendon, actuator envelope,
    and active PD feedback gains. -/
structure CoupledSystem where
  gca : GCTRobotics.GCAState
  link : CoDesign.RigidBodyLink
  tendon : CoDesign.ElasticTendon
  actuator : CoDesign.ActuatorEnvelope
  kp : ℝ
  kd : ℝ
  h_kp : 0 ≤ kp
  h_kd : 0 ≤ kd

/-- Joint angle observed by the controller under GCT pose estimation error. -/
def perceivedAngle (q pose_err : ℝ) : ℝ :=
  q + pose_err

/-- Active PD feedback torque applied from observed joint state. -/
def feedbackTorque (kp kd q qdot : ℝ) : ℝ :=
  -kp * q - kd * qdot

/-- Feedback torque disturbance induced by a pure pose estimation error. -/
def torqueDisturbance (kp pose_err : ℝ) : ℝ :=
  feedbackTorque kp 0 (perceivedAngle 0 pose_err) 0

theorem torqueDisturbance_eq (kp pose_err : ℝ) :
    torqueDisturbance kp pose_err = -kp * pose_err := by
  unfold torqueDisturbance feedbackTorque perceivedAngle
  ring

/-- Perception error perturbs active PD feedback torque linearly by `-kp * pose_err`. -/
theorem feedback_perturbation_eq (kp kd q qdot pose_err : ℝ) :
    feedbackTorque kp kd (perceivedAngle q pose_err) qdot - feedbackTorque kp kd q qdot =
      -kp * pose_err := by
  unfold feedbackTorque perceivedAngle
  ring

/-- Bounded pose estimation error induces a bounded active torque perturbation
    proportional to the active proportional gain `kp`. -/
theorem feedback_perturbation_bound (kp kd q qdot pose_err eps : ℝ)
    (h_kp : 0 ≤ kp) (h_err : |pose_err| ≤ eps) :
    |feedbackTorque kp kd (perceivedAngle q pose_err) qdot - feedbackTorque kp kd q qdot| ≤
      kp * eps := by
  rw [feedback_perturbation_eq, abs_mul, abs_neg, abs_of_nonneg h_kp]
  exact mul_le_mul_of_nonneg_left h_err h_kp

/-- Actuator headroom of `kp * eps` guarantees that perception-perturbed torque
    remains inside the motor torque-speed envelope. -/
theorem actuator_headroom_preserves_envelope (env : CoDesign.ActuatorEnvelope)
    (tau_nom kp qdot pose_err eps : ℝ)
    (h_kp : 0 ≤ kp)
    (h_err : |pose_err| ≤ eps)
    (h_headroom : |tau_nom| + kp * eps ≤ env.tau_max * (1 - |qdot| / env.omega_max)) :
    CoDesign.withinActuatorEnvelope env (tau_nom - kp * pose_err) qdot := by
  unfold CoDesign.withinActuatorEnvelope
  have h_tri : |tau_nom - kp * pose_err| ≤ |tau_nom| + kp * |pose_err| := by
    rw [sub_eq_add_neg]
    calc
      |tau_nom + -(kp * pose_err)| ≤ |tau_nom| + |-(kp * pose_err)| :=
        abs_add_le tau_nom (-(kp * pose_err))
      _ = |tau_nom| + kp * |pose_err| := by
        rw [abs_neg, abs_mul, abs_of_nonneg h_kp]
  have h_mul : kp * |pose_err| ≤ kp * eps := mul_le_mul_of_nonneg_left h_err h_kp
  linarith

/-- Nonzero robot linear velocity guarantees strictly positive instantaneous parallax ratio `b / Z`. -/
theorem coupled_parallax_positive (r : GCTRobotics.RobotParallaxState)
    (h_v : 0 < |r.v_lin|) :
    0 < GCTRobotics.parallaxRatio r := by
  unfold GCTRobotics.parallaxRatio
  exact div_pos (mul_pos h_v r.h_dt) r.h_depth

/-- Positive forward velocity is a sufficient condition for positive parallax ratio. -/
theorem coupled_parallax_positive_of_pos (r : GCTRobotics.RobotParallaxState)
    (h_v : 0 < r.v_lin) :
    0 < GCTRobotics.parallaxRatio r :=
  coupled_parallax_positive r (by simpa [abs_of_pos h_v] using h_v)

end Coupled

end
