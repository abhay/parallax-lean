import GCTAxioms

namespace Candidate

open GCTRobotics

/-- Bounded-memory context state capping retained compact trajectory history at k_window frames -/
def boundedActiveKVTokens (s : GCAState) : ℕ :=
  (s.n_anchor + s.k_window) * s.m_tokens + s.c_compact * min s.t_step s.k_window

/-- Baseline candidate theorem: capping retained compact tokens bounds per-frame KV size
    independently of the current time step t_step. -/
theorem bounded_kv_independent_of_time (s : GCAState) :
    boundedActiveKVTokens s ≤ (s.n_anchor + s.k_window) * s.m_tokens + s.c_compact * s.k_window := by
  unfold boundedActiveKVTokens
  have h : min s.t_step s.k_window ≤ s.k_window := min_le_right s.t_step s.k_window
  exact Nat.add_le_add_left (Nat.mul_le_mul_left s.c_compact h) _

end Candidate
