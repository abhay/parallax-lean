module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.List.Basic
public import Mathlib.Data.Nat.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

/-!
# Multi-Camera Batching & Bounded Embedding-Staleness Cache Axioms

Formalizes two edge-inference optimizations for multi-camera robotic policies:
1. Exact functional equivalence and latency reduction when batching `N` independent
   camera views into a single vision-encoder forward pass.
2. Exact Lipschitz staleness bounds and maximum safe skip count `K_skip` when
   reusing cached camera embeddings on control ticks with no new camera frame.
-/

@[expose] public section

namespace InferenceCache

/-- Theorem 1 (Batched Multi-Camera Encoder Exact Equivalence):
    Running a view-independent vision encoder `enc` across a batch of `N` camera frames
    produces the exact same per-camera embedding as invoking `enc` sequentially on each
    camera view `i`. -/
theorem batched_multicam_encoder_equiv
    {View Emb : Type*} (enc : View → Emb) (views : List View) (i : ℕ)
    (hi : i < views.length) :
    (views.map enc)[i]'(by simpa using hi) = enc (views[i]'hi) := by
  simp

/-- Theorem 2 (Cached Camera-Embedding Lipschitz Staleness Bound):
    On any control tick `k` since the last camera frame (`k * dt_ctrl ≤ dt_cam`),
    if camera displacement obeys `|dx| ≤ v_max * (k * dt_ctrl)` and the vision encoder
    is `L_enc`-Lipschitz in pose/scene displacement, then the stale-embedding error
    `|z_now - z_cached|` is strictly bounded by `L_enc * v_max * dt_cam`. -/
theorem cached_embedding_staleness_bound
    (z_now z_cached dx L_enc v_max dt_ctrl dt_cam : ℝ)
    (k : ℕ)
    (h_L : 0 ≤ L_enc)
    (h_v : 0 ≤ v_max)
    (h_k_le : (k : ℝ) * dt_ctrl ≤ dt_cam)
    (h_disp : |dx| ≤ v_max * ((k : ℝ) * dt_ctrl))
    (h_lip : |z_now - z_cached| ≤ L_enc * |dx|) :
    |z_now - z_cached| ≤ L_enc * v_max * dt_cam := by
  have h1 : L_enc * |dx| ≤ L_enc * (v_max * ((k : ℝ) * dt_ctrl)) :=
    mul_le_mul_of_nonneg_left h_disp h_L
  have h2 : v_max * ((k : ℝ) * dt_ctrl) ≤ v_max * dt_cam :=
    mul_le_mul_of_nonneg_left h_k_le h_v
  have h3 : L_enc * (v_max * ((k : ℝ) * dt_ctrl)) ≤ L_enc * (v_max * dt_cam) :=
    mul_le_mul_of_nonneg_left h2 h_L
  have h4 : L_enc * (v_max * dt_cam) = L_enc * v_max * dt_cam := by ring
  linarith

/-- Theorem 3 (Provably Safe Maximum Embedding Reuse Ticks `K_skip`):
    Whenever `L_enc * v_max * (K_skip * dt_ctrl) ≤ eps_stale`, reusing the cached camera
    embedding for ANY tick count `k ≤ K_skip` guarantees `|z_now - z_cached| ≤ eps_stale`. -/
theorem cached_embedding_max_skip_safe
    (z_now z_cached dx L_enc v_max dt_ctrl eps_stale : ℝ)
    (k K_skip : ℕ)
    (h_L : 0 ≤ L_enc)
    (h_v : 0 ≤ v_max)
    (h_dt : 0 ≤ dt_ctrl)
    (h_k : k ≤ K_skip)
    (h_disp : |dx| ≤ v_max * ((k : ℝ) * dt_ctrl))
    (h_lip : |z_now - z_cached| ≤ L_enc * |dx|)
    (h_budget : L_enc * v_max * ((K_skip : ℝ) * dt_ctrl) ≤ eps_stale) :
    |z_now - z_cached| ≤ eps_stale := by
  have hk_real : (k : ℝ) ≤ (K_skip : ℝ) := by exact_mod_cast h_k
  have hk_dt : (k : ℝ) * dt_ctrl ≤ (K_skip : ℝ) * dt_ctrl :=
    mul_le_mul_of_nonneg_right hk_real h_dt
  have h_stale :=
    cached_embedding_staleness_bound z_now z_cached dx L_enc v_max dt_ctrl
      ((K_skip : ℝ) * dt_ctrl) k h_L h_v hk_dt h_disp h_lip
  linarith

/-- Theorem 4 (Amortized Inference Latency Savings from Embedding Reuse):
    Refreshing a batched encoder (cost `T_enc`) once every `R ≥ 1` control ticks and
    reusing cached embeddings (cost `T_hit ≤ T_enc`) on the remaining `R - 1` ticks
    reduces total window compute relative to running the encoder every tick, with strict
    savings whenever `R ≥ 2` and `T_hit < T_enc`. -/
theorem embedding_cache_amortized_latency
    (T_enc T_hit : ℝ) (R : ℕ)
    (h_R : 1 ≤ R)
    (h_hit : T_hit ≤ T_enc) :
    T_enc + ((R - 1 : ℕ) : ℝ) * T_hit ≤ (R : ℝ) * T_enc ∧
      (2 ≤ R → T_hit < T_enc → T_enc + ((R - 1 : ℕ) : ℝ) * T_hit < (R : ℝ) * T_enc) := by
  have h_cast : ((R - 1 : ℕ) : ℝ) = (R : ℝ) - 1 := by
    rw [Nat.cast_sub h_R, Nat.cast_one]
  rw [h_cast]
  have h_r1_nn : (0 : ℝ) ≤ (R : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (R : ℝ) := by exact_mod_cast h_R
    linarith
  constructor
  · have hm : ((R : ℝ) - 1) * T_hit ≤ ((R : ℝ) - 1) * T_enc :=
      mul_le_mul_of_nonneg_left h_hit h_r1_nn
    linarith
  · intro h_r2 h_lt
    have h_r1_pos : (0 : ℝ) < (R : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (R : ℝ) := by exact_mod_cast h_r2
      linarith
    have hm : ((R : ℝ) - 1) * T_hit < ((R : ℝ) - 1) * T_enc :=
      mul_lt_mul_of_pos_left h_lt h_r1_pos
    linarith

end InferenceCache

end