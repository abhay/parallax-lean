import Axioms.MultiLink
import Axioms.Coupled

open MultiLink Coupled

namespace MultiLinkCandidate

/-- Exact simulator morphology parameters. -/
def m1 : ℝ := 2.0
def m2 : ℝ := 0.6
def l1 : ℝ := 0.60
def l2 : ℝ := 0.35
def i1 : ℝ := 0.22
def i2 : ℝ := 0.05

/-- Exact biarticular / monoarticular / cubic tendon parameters. -/
def k_hip : ℝ := 10.0
def k_knee : ℝ := 5.0
def k_bi : ℝ := 1.5
def k_cubic : ℝ := 0.5
def c_hip : ℝ := 2.0
def c_knee : ℝ := 0.9

/-- Exact perception-aware adaptive PD schedule parameters. -/
def kp1 : ℝ := 8.0
def kp2 : ℝ := 6.0
def kd1 : ℝ := 1.8
def kd2 : ℝ := 1.0
def adaptive_beta : ℝ := 6.0

/-- Exact actuator torque-speed envelope. -/
def tau_max : ℝ := 20.0
def omega_max : ℝ := 12.0

/-- Candidate 2-link leg instantiated from the exact simulator schema. -/
def candidateLeg : TwoLinkLeg where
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

/-- Candidate tendon/spring/damping instantiated from the exact simulator schema. -/
def candidateTendon : BiarticularTendon where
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

/-- Scheduled adaptive gain `kp(eps) = kp0 / (1 + beta * eps)`. -/
noncomputable def scheduledGain (kp0 beta eps : ℝ) : ℝ := kp0 / (1 + beta * eps)

theorem adaptive_beta_nonneg : 0 ≤ adaptive_beta := by norm_num [adaptive_beta]

theorem kd1_nonneg : 0 ≤ kd1 := by norm_num [kd1]
theorem kd2_nonneg : 0 ≤ kd2 := by norm_num [kd2]

theorem candidate_kinetic_energy_nonneg (c2 dq1 dq2 : ℝ) (h_c2 : c2 ^ 2 ≤ 1) :
    0 ≤ kineticEnergy candidateLeg c2 dq1 dq2 := by
  exact kineticEnergy_nonneg candidateLeg c2 dq1 dq2 h_c2

theorem candidate_elastic_energy_nonneg (q1 q2 : ℝ) :
    0 ≤ elasticEnergy candidateTendon q1 q2 := by
  exact elasticEnergy_nonneg candidateTendon q1 q2

theorem candidate_total_energy_nonneg (c2 q1 q2 dq1 dq2 : ℝ) (h_c2 : c2 ^ 2 ≤ 1) :
    0 ≤ kineticEnergy candidateLeg c2 dq1 dq2 + elasticEnergy candidateTendon q1 q2 := by
  have hk := candidate_kinetic_energy_nonneg c2 dq1 dq2 h_c2
  have he := candidate_elastic_energy_nonneg q1 q2
  linarith

theorem candidate_damping_dissipation (dq1 dq2 : ℝ) :
    dampingPower candidateTendon kd1 kd2 dq1 dq2 ≤ 0 := by
  exact dampingPower_nonpos candidateTendon kd1 kd2 dq1 dq2 kd1_nonneg kd2_nonneg

theorem candidate_hybrid_impact_energy_nonincreasing
    (c2 dq1 dq2 e : ℝ) (h_c2 : c2 ^ 2 ≤ 1) (h_e0 : 0 ≤ e) (h_e1 : e ≤ 1) :
    kineticEnergy candidateLeg c2 (e * dq1) (e * dq2) ≤ kineticEnergy candidateLeg c2 dq1 dq2 := by
  exact hybrid_impact_energy_nonincreasing candidateLeg c2 dq1 dq2 e h_c2 h_e0 h_e1

theorem scheduledGain_pos (kp0 beta eps : ℝ) (hkp : 0 < kp0) (hbeta : 0 ≤ beta) (heps : 0 ≤ eps) :
    0 < scheduledGain kp0 beta eps := by
  have hmul : 0 ≤ beta * eps := mul_nonneg hbeta heps
  have hden : 0 < 1 + beta * eps := by linarith
  unfold scheduledGain
  exact div_pos hkp hden

theorem scheduledGain_le_nominal (kp0 beta eps : ℝ) (hkp : 0 ≤ kp0) (hbeta : 0 ≤ beta) (heps : 0 ≤ eps) :
    scheduledGain kp0 beta eps ≤ kp0 := by
  have hmul : 0 ≤ beta * eps := mul_nonneg hbeta heps
  have hden : (1 : ℝ) ≤ 1 + beta * eps := by linarith
  unfold scheduledGain
  exact div_le_self hkp hden

theorem candidate_adaptive_hip_drift_torque_bound
    (q qdot pose_err eps : ℝ) (h_eps : 0 ≤ eps) (h_err : |pose_err| ≤ eps) :
    |feedbackTorque (scheduledGain kp1 adaptive_beta eps) kd1 (perceivedAngle q pose_err) qdot
      - feedbackTorque (scheduledGain kp1 adaptive_beta eps) kd1 q qdot| ≤ kp1 * eps := by
  have hgpos : 0 ≤ scheduledGain kp1 adaptive_beta eps :=
    le_of_lt (scheduledGain_pos kp1 adaptive_beta eps (by norm_num [kp1]) adaptive_beta_nonneg h_eps)
  have hbound :
      |feedbackTorque (scheduledGain kp1 adaptive_beta eps) kd1 (perceivedAngle q pose_err) qdot
        - feedbackTorque (scheduledGain kp1 adaptive_beta eps) kd1 q qdot|
      ≤ scheduledGain kp1 adaptive_beta eps * eps := by
    exact Coupled.feedback_perturbation_bound (scheduledGain kp1 adaptive_beta eps) kd1 q qdot pose_err eps hgpos h_err
  have hle : scheduledGain kp1 adaptive_beta eps ≤ kp1 :=
    scheduledGain_le_nominal kp1 adaptive_beta eps (by norm_num [kp1]) adaptive_beta_nonneg h_eps
  have hmul : scheduledGain kp1 adaptive_beta eps * eps ≤ kp1 * eps :=
    mul_le_mul_of_nonneg_right hle h_eps
  linarith

theorem candidate_adaptive_knee_drift_torque_bound
    (q qdot pose_err eps : ℝ) (h_eps : 0 ≤ eps) (h_err : |pose_err| ≤ eps) :
    |feedbackTorque (scheduledGain kp2 adaptive_beta eps) kd2 (perceivedAngle q pose_err) qdot
      - feedbackTorque (scheduledGain kp2 adaptive_beta eps) kd2 q qdot| ≤ kp2 * eps := by
  have hgpos : 0 ≤ scheduledGain kp2 adaptive_beta eps :=
    le_of_lt (scheduledGain_pos kp2 adaptive_beta eps (by norm_num [kp2]) adaptive_beta_nonneg h_eps)
  have hbound :
      |feedbackTorque (scheduledGain kp2 adaptive_beta eps) kd2 (perceivedAngle q pose_err) qdot
        - feedbackTorque (scheduledGain kp2 adaptive_beta eps) kd2 q qdot|
      ≤ scheduledGain kp2 adaptive_beta eps * eps := by
    exact Coupled.feedback_perturbation_bound (scheduledGain kp2 adaptive_beta eps) kd2 q qdot pose_err eps hgpos h_err
  have hle : scheduledGain kp2 adaptive_beta eps ≤ kp2 :=
    scheduledGain_le_nominal kp2 adaptive_beta eps (by norm_num [kp2]) adaptive_beta_nonneg h_eps
  have hmul : scheduledGain kp2 adaptive_beta eps * eps ≤ kp2 * eps :=
    mul_le_mul_of_nonneg_right hle h_eps
  linarith

end MultiLinkCandidate
