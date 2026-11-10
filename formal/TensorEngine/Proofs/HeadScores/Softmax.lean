/- Deterministic softmax cores of P43 (`claims/head_scores.py`): a causal row's weights against its score gaps,
   tied keys (identical tokens) and the row-wise extremes they allow. -/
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

/-- A row of score range R (attained by keys j, k): the smallest weight is in [e^{-R} / K, e^{-R}], K = q + 1. -/
theorem min_weight_range {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (R : ℝ)
    (hR : ∀ a b, a ≤ q → b ≤ q → s a - s b ≤ R) {j k : Fin T} (hj : j ≤ q) (hk : k ≤ q) (hjk : s j - s k = R) :
    Real.exp (-R) / (((q : ℕ) : ℝ) + 1) ≤ causalSoftmaxRow q s k ∧ causalSoftmaxRow q s k ≤ Real.exp (-R) := by
  refine ⟨?_, hjk ▸ weight_le_exp_gap q s hj hk⟩
  have h := (causalSoftmaxRow_spread q s (R / 2) (fun a b ha hb => by linarith [hR a b ha hb]) k hk).1
  rwa [show 2 * (R / 2) = R by ring] at h

/-- Tied unmasked keys (equal scores) have equal weights. -/
theorem tied_eq {T : ℕ} (q : Fin T) (s : Fin T → ℝ) {j k : Fin T} (hj : j ≤ q) (hk : k ≤ q) (h : s j = s k) :
    causalSoftmaxRow q s j = causalSoftmaxRow q s k := by
  rw [weight_ratio q s hj hk, h, sub_self, Real.exp_zero, mul_one]

/-- A key tied with a group G of unmasked keys has weight at most 1 / |G|. -/
theorem group_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (G : Finset (Fin T)) {k : Fin T} (hk : k ∈ G)
    (hG : ∀ j ∈ G, j ≤ q ∧ s j = s k) : causalSoftmaxRow q s k ≤ 1 / (G.card : ℝ) := by
  have hcard : (0 : ℝ) < G.card := by exact_mod_cast Finset.card_pos.mpr ⟨k, hk⟩
  have hsum : ∑ j ∈ G, causalSoftmaxRow q s j = G.card * causalSoftmaxRow q s k := by
    rw [Finset.sum_congr rfl fun j hj => tied_eq q s (hG j hj).1 (hG k hk).1 (hG j hj).2, Finset.sum_const,
      nsmul_eq_mul]
  have hle : ∑ j ∈ G, causalSoftmaxRow q s j ≤ 1 := causalSoftmaxRow_sum q s ▸
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ G) fun j _ _ => causalSoftmaxRow_nonneg q s j
  rw [le_div_iff₀ hcard]
  linarith

/-- Every unmasked key tied with at least r unmasked keys (itself included): Σ_k P_k² ≤ 1 / r, so K_eff ≥ r. -/
theorem sumSq_le_of_groups {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (r : ℕ) (hr : 0 < r)
    (hG : ∀ k, k ≤ q → r ≤ (univ.filter fun j => j ≤ q ∧ s j = s k).card) :
    ∑ k, causalSoftmaxRow q s k ^ 2 ≤ 1 / (r : ℝ) := by
  have hP : ∀ k, causalSoftmaxRow q s k ≤ 1 / r := by
    intro k
    by_cases hk : k ≤ q
    · refine (group_le q s (univ.filter fun j => j ≤ q ∧ s j = s k) (by simp [hk])
        fun j hj => by simpa using hj).trans ?_
      exact one_div_le_one_div_of_le (by exact_mod_cast hr) (by exact_mod_cast hG k hk)
    · rw [causalSoftmaxRow_masked q s k hk]
      positivity
  calc ∑ k, causalSoftmaxRow q s k ^ 2 ≤ ∑ k, 1 / (r : ℝ) * causalSoftmaxRow q s k :=
        Finset.sum_le_sum fun k _ => by
          rw [sq]
          exact mul_le_mul_of_nonneg_right (hP k) (causalSoftmaxRow_nonneg q s k)
    _ = 1 / r := by rw [← Finset.mul_sum, causalSoftmaxRow_sum, mul_one]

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

/-- Nondegenerate witness: tokens A A B B (scores 0, 0, 1, 1 in row q = 3) tie every key with two (r = 2) at a
    nonconstant row of range R = 1. -/
theorem tied_witness :
    let s : Fin 4 → ℝ := fun j => (((![0, 0, 1, 1] : Fin 4 → ℕ) j : ℕ) : ℝ)
    (∀ k, k ≤ (3 : Fin 4) → 2 ≤ (univ.filter fun j => j ≤ (3 : Fin 4) ∧ s j = s k).card) ∧
      (∀ a b, a ≤ (3 : Fin 4) → b ≤ (3 : Fin 4) → s a - s b ≤ 1) ∧ s 3 - s 0 = 1 := by
  intro s
  have hs : ∀ j k, s j = s k ↔ (![0, 0, 1, 1] : Fin 4 → ℕ) j = (![0, 0, 1, 1] : Fin 4 → ℕ) k :=
    fun j k => Nat.cast_inj
  refine ⟨fun k _ => ?_, fun a b _ _ => ?_, by simp [s]⟩
  · simp_rw [hs]
    fin_cases k <;> decide
  · fin_cases a <;> fin_cases b <;> norm_num [s]

end TensorEngine.HeadScores
