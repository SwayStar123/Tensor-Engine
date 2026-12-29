/- Deterministic softmax cores of the head-score claims (`claims/head_scores.py`): a causal row's weights against its
   score gaps and the attainment of the tied bound. -/
import Mathlib.Analysis.SpecialFunctions.Exp
import TensorEngine.Proofs.Attention

open Finset Filter Topology

namespace TensorEngine.HeadScores

open Ops

/-- Two unmasked weights of a causal row differ by the exponential of their score gap. -/
theorem weight_ratio {T : ℕ} (q : Fin T) (s : Fin T → ℝ) {j k : Fin T} (hj : j ≤ q) (hk : k ≤ q) :
    causalSoftmaxRow q s k = causalSoftmaxRow q s j * Real.exp (s k - s j) := by
  rw [causalSoftmaxRow_eq, causalSoftmaxRow_eq]
  simp only [hj, hk, ↓reduceIte]
  rw [div_mul_eq_mul_div, ← Real.exp_add, show s j + (s k - s j) = s k by ring]

/-- An unmasked weight is at most e^{-(s_j - s_k)} for every unmasked key j. -/
theorem weight_le_exp_gap {T : ℕ} (q : Fin T) (s : Fin T → ℝ) {j k : Fin T} (hj : j ≤ q) (hk : k ≤ q) :
    causalSoftmaxRow q s k ≤ Real.exp (-(s j - s k)) := by
  rw [weight_ratio q s hj hk, neg_sub]
  calc causalSoftmaxRow q s j * Real.exp (s k - s j) ≤ 1 * Real.exp (s k - s j) :=
        mul_le_mul_of_nonneg_right (softmax_uniform_init_identity_holds.2.1 T q s j).2 (Real.exp_pos _).le
    _ = Real.exp (s k - s j) := one_mul _

/-- A group G of unmasked keys at score c, the other keys at 0: each key of G has weight e^c / (|G| e^c + K - |G|). -/
theorem group_weight {T : ℕ} (q : Fin T) (G : Finset (Fin T)) (hG : ∀ j ∈ G, j ≤ q) (c : ℝ) {k : Fin T}
    (hk : k ∈ G) :
    causalSoftmaxRow q (fun j => if j ∈ G then c else 0) k
      = Real.exp c / (G.card * Real.exp c + ((((q : ℕ) : ℝ) + 1) - G.card)) := by
  have hpt : ∀ j : Fin T, (if j ≤ q then Real.exp (if j ∈ G then c else 0) else 0)
      = (if j ≤ q then (1 : ℝ) else 0) + (if j ∈ G then Real.exp c - 1 else 0) := by
    intro j
    by_cases hjG : j ∈ G
    · simp [hG j hjG, hjG]
    · by_cases hj : j ≤ q <;> simp [hj, hjG]
  have hsum : ∑ j : Fin T, (if j ≤ q then Real.exp (if j ∈ G then c else 0) else 0)
      = G.card * Real.exp c + ((((q : ℕ) : ℝ) + 1) - G.card) := by
    rw [Finset.sum_congr rfl fun j _ => hpt j, Finset.sum_add_distrib, sum_ite_le_one q, Finset.sum_ite_mem,
      Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
    ring
  rw [causalSoftmaxRow_eq, hsum]
  simp [hG k hk, hk]

/-- The group's size is at most the row's K = q + 1 unmasked keys. -/
theorem group_card_le {T : ℕ} (q : Fin T) (G : Finset (Fin T)) (hG : ∀ j ∈ G, j ≤ q) :
    (G.card : ℝ) ≤ ((q : ℕ) : ℝ) + 1 := by
  have h := Finset.card_le_card (show G ⊆ univ.filter (· ≤ q) from fun j hj => by simp [hG j hj])
  rw [Finset.filter_ge_eq_Iic, Fin.card_Iic] at h
  exact_mod_cast h

/-- Attainment: as the group's score c → ∞ each of its keys' weight tends to 1 / |G|. -/
theorem group_weight_tendsto {T : ℕ} (q : Fin T) (G : Finset (Fin T)) (hG : ∀ j ∈ G, j ≤ q) {k : Fin T}
    (hk : k ∈ G) :
    Tendsto (fun c => causalSoftmaxRow q (fun j => if j ∈ G then c else 0) k) atTop (𝓝 (1 / (G.card : ℝ))) := by
  have hr : (0 : ℝ) < G.card := by exact_mod_cast Finset.card_pos.mpr ⟨k, hk⟩
  have ha : 0 ≤ (((q : ℕ) : ℝ) + 1) - G.card := sub_nonneg.mpr (group_card_le q G hG)
  have h1 : Tendsto (fun c => (G.card : ℝ) + ((((q : ℕ) : ℝ) + 1) - G.card) * Real.exp (-c)) atTop
      (𝓝 ((G.card : ℝ) + ((((q : ℕ) : ℝ) + 1) - G.card) * 0)) :=
    tendsto_const_nhds.add (tendsto_const_nhds.mul Real.tendsto_exp_neg_atTop_nhds_zero)
  rw [mul_zero, add_zero] at h1
  refine (tendsto_const_nhds.div h1 hr.ne').congr fun c => ?_
  rw [Pi.div_apply, group_weight q G hG c hk, Real.exp_neg]
  have he := Real.exp_pos c
  have hd : 0 < (G.card : ℝ) * Real.exp c + ((((q : ℕ) : ℝ) + 1) - G.card) := by positivity
  field_simp

/-- Witness: tokens A A B B (scores 0, 0, 1, 1 in row q = 3), a row of range 1: the low key's weight is e^{-1} times
    the high key's, so at most e^{-1}. -/
theorem tied_witness :
    let s : Fin 4 → ℝ := fun j => (((![0, 0, 1, 1] : Fin 4 → ℕ) j : ℕ) : ℝ)
    causalSoftmaxRow 3 s 0 = causalSoftmaxRow 3 s 3 * Real.exp (-1) ∧ causalSoftmaxRow 3 s 0 ≤ Real.exp (-1) := by
  intro s
  have h31 : s 3 - s 0 = 1 := by simp [s]
  have hr := weight_ratio (3 : Fin 4) s (j := 3) (k := 0) le_rfl (Fin.zero_le _)
  have h := weight_le_exp_gap (3 : Fin 4) s (j := 3) (k := 0) le_rfl (Fin.zero_le _)
  rw [h31] at h
  rw [show s 0 - s 3 = -1 by linarith] at hr
  exact ⟨hr, h⟩

end TensorEngine.HeadScores
