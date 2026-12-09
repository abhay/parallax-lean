module

public import GCTAxioms

/-!
# Edge-Budgeted World-Frame Metric Mapping Axioms

Formalizes hardware-agnostic memory, spatial-RoPE phase, and metric elevation
error bounds for streaming 3D world-frame mapping on memory-constrained edge
accelerators (e.g., 8 GB shared RAM/VRAM alongside multi-camera streams and an
RL locomotion policy).
-/

@[expose] public section

namespace EdgeMapping

open GCTRobotics

/-- Bounded compact ring-bank KV token count at frame `t`. -/
def ringBankKVTokens (n_anchor k_win m_tokens c_compact bank_cap t : ℕ) : ℕ :=
  (n_anchor + k_win) * m_tokens + min (c_compact * t) bank_cap

/-- Static + streaming edge memory budget (in bytes or megabytes, unit-agnostic). -/
structure EdgeMemoryConfig where
  m_model : ℝ
  m_policy : ℝ
  m_sensors : ℝ
  mem_per_kv_token : ℝ
  m_budget : ℝ
  n_anchor : ℕ
  k_window : ℕ
  m_tokens : ℕ
  c_compact : ℕ
  compact_bank_cap : ℕ
  h_tok_nn : 0 ≤ mem_per_kv_token

/-- Total edge memory consumption at streaming frame index `t`. -/
noncomputable def totalEdgeMemory (cfg : EdgeMemoryConfig) (t : ℕ) : ℝ :=
  cfg.m_model + cfg.m_policy + cfg.m_sensors +
    cfg.mem_per_kv_token *
      (ringBankKVTokens cfg.n_anchor cfg.k_window cfg.m_tokens cfg.c_compact cfg.compact_bank_cap t : ℝ)

/-- Peak O(1) steady-state edge memory upper bound independent of `t`. -/
noncomputable def maxEdgeMemory (cfg : EdgeMemoryConfig) : ℝ :=
  cfg.m_model + cfg.m_policy + cfg.m_sensors +
    cfg.mem_per_kv_token *
      (((cfg.n_anchor + cfg.k_window) * cfg.m_tokens + cfg.compact_bank_cap : ℕ) : ℝ)

/-- Theorem 1 (Hard Edge VRAM/RAM Budget Invariant for Infinite-Horizon Mapping):
    Whenever the static footprint plus peak ring-bank KV cache fits within `m_budget`,
    total edge memory stays strictly within `m_budget` for ALL timesteps `t : ℕ`,
    preventing O(t) KV growth from starving co-resident depth streams or RL policies. -/
theorem edge_vram_budget_invariant
    (cfg : EdgeMemoryConfig)
    (h_fits : maxEdgeMemory cfg ≤ cfg.m_budget) :
    ∀ t : ℕ, totalEdgeMemory cfg t ≤ cfg.m_budget := by
  intro t
  unfold totalEdgeMemory
  have h_nat :
      ringBankKVTokens cfg.n_anchor cfg.k_window cfg.m_tokens cfg.c_compact cfg.compact_bank_cap t ≤
        (cfg.n_anchor + cfg.k_window) * cfg.m_tokens + cfg.compact_bank_cap := by
    unfold ringBankKVTokens
    exact Nat.add_le_add_left (Nat.min_le_right _ _) _
  have h_real :
      (ringBankKVTokens cfg.n_anchor cfg.k_window cfg.m_tokens cfg.c_compact cfg.compact_bank_cap t : ℝ) ≤
        (((cfg.n_anchor + cfg.k_window) * cfg.m_tokens + cfg.compact_bank_cap : ℕ) : ℝ) := by
    exact_mod_cast h_nat
  have h_mul := mul_le_mul_of_nonneg_left h_real cfg.h_tok_nn
  unfold maxEdgeMemory at h_fits
  linarith

/-- Clamped integer spatial phase index used for time-invariant 360° / multi-view spatial RoPE. -/
def clampedSpatialPhase (cell_idx max_phase : ℤ) : ℤ :=
  max (-max_phase) (min max_phase cell_idx)

/-- Theorem 2 (Time-Invariant Bounded Spatial Phase for 360° / Multi-Camera Revisits):
    Mapping any world-grid cell index through `clampedSpatialPhase` is independent of
    frame timestamp `t` (so loop closures at `t₂ ≥ t₁` reuse identical phase) and
    never exceeds `[-max_phase, max_phase]`, eliminating temporal RoPE overflow. -/
theorem spatial_grid_360_rope_phase_bounded
    (cell_idx max_phase : ℤ)
    (h_max : 0 ≤ max_phase) :
    -max_phase ≤ clampedSpatialPhase cell_idx max_phase ∧
      clampedSpatialPhase cell_idx max_phase ≤ max_phase := by
  unfold clampedSpatialPhase
  constructor
  · exact le_max_left _ _
  · exact max_le (by omega) (min_le_left _ _)

/-- Theorem 3 (World-Frame 2.5D Elevation Error Bound Under Floored Metric Scale):
    With metric scale floor `s_floor ≥ 1`, positive raw scale `s_val > 0`, raw
    depth/pointmap residual `eps_z ≥ 0`, and pose height drift `eps_pose_z ≥ 0`,
    any world-frame map cell estimate `z_hat` whose error splits into scale-normalized
    depth residual plus pose drift obeys a tight, singularity-free error bound
    `|z_hat - z_true| ≤ eps_z / s_floor + eps_pose_z`. -/
theorem world_frame_grid_elevation_error_bound
    (z_hat z_true eps_z eps_pose_z s_floor s_val : ℝ)
    (h_sf : 1 ≤ s_floor)
    (h_ez : 0 ≤ eps_z)
    (h_err : |z_hat - z_true| ≤ eps_z / max s_floor s_val + eps_pose_z) :
    |z_hat - z_true| ≤ eps_z / s_floor + eps_pose_z ∧
      |z_hat - z_true| ≤ eps_z + eps_pose_z := by
  have h_sf_pos : 0 < s_floor := by linarith
  have h_max_ge : s_floor ≤ max s_floor s_val := le_max_left s_floor s_val
  have h_div1 : eps_z / max s_floor s_val ≤ eps_z / s_floor :=
    div_le_div_of_nonneg_left h_ez h_sf_pos h_max_ge
  have h_div2 : eps_z / s_floor ≤ eps_z := by
    have h1 : eps_z / s_floor ≤ eps_z / 1 :=
      div_le_div_of_nonneg_left h_ez (by norm_num) h_sf
    simpa using h1
  exact ⟨by linarith, by linarith⟩

end EdgeMapping

end