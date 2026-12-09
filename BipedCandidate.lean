import Axioms.Biped3Link
import Axioms.Coupled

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
