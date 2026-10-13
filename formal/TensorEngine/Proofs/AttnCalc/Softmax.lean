/- The executed causal softmax's backward map (`Ops.causalSoftmaxBackRow`, also its Jacobian-vector product) for
   ANY scores: the bounds of `AttnCalc/SoftmaxBound.lean` applied to row q's weights, with the gradient restricted
   to the K = q + 1 unmasked keys (masked keys have weight 0, so the map ignores the gradient there). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal.Attention
import TensorEngine.Proofs.AttnCalc.SoftmaxBound

open Finset

namespace TensorEngine.AttnCalc

open Ops

lemma row_nonneg {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k : Fin T) : 0 ≤ causalSoftmaxRow q s k := by
  rw [causalSoftmaxRow_eq]
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity)
  · exact le_rfl

lemma row_masked {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k : Fin T) (hk : ¬ k ≤ q) :
    causalSoftmaxRow q s k = 0 := by
  rw [causalSoftmaxRow_eq]; simp only [hk, ↓reduceIte]

/-- The gradient restricted to the unmasked keys. -/
noncomputable def masked {T : ℕ} (q : Fin T) (dP : Fin T → ℝ) (k : Fin T) : ℝ := if k ≤ q then dP k else 0

lemma masked_sq {T : ℕ} (q : Fin T) (dP : Fin T → ℝ) :
    ∑ k, masked q dP k ^ 2 = ∑ k, (if k ≤ q then dP k ^ 2 else 0) :=
  Finset.sum_congr rfl fun k _ => by unfold masked; split_ifs <;> simp

lemma wmean_masked {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) :
    wmean (causalSoftmaxRow q s) (masked q dP) = ∑ j, dP j * causalSoftmaxRow q s j := by
  unfold wmean masked
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs with h
  · rfl
  · rw [row_masked q s j h]; simp

lemma back_eq {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) (k : Fin T) :
    causalSoftmaxBackRow q s dP k = smBack (causalSoftmaxRow q s) (masked q dP) k := by
  rw [causalSoftmaxBackRow_apply]
  unfold smBack
  rw [wmean_masked]
  by_cases hk : k ≤ q
  · simp [masked, hk]
  · simp [row_masked q s k hk]

lemma back_sq {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) :
    ∑ k, causalSoftmaxBackRow q s dP k ^ 2 = ∑ k, smBack (causalSoftmaxRow q s) (masked q dP) k ^ 2 :=
  Finset.sum_congr rfl fun k _ => by rw [back_eq]

/-- Exact, any scores: Σ_k dS_k² = Σ_k P_k² (dP_k - Σ_j dP_j P_j)². -/
theorem softmax_back_sq_exact {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) :
    ∑ k, causalSoftmaxBackRow q s dP k ^ 2
      = ∑ k, causalSoftmaxRow q s k ^ 2 * (dP k - ∑ j, dP j * causalSoftmaxRow q s j) ^ 2 :=
  Finset.sum_congr rfl fun k _ => by rw [causalSoftmaxBackRow_apply]; ring

/-- Any scores: Σ_k dS_k² ≤ ¼ Σ_{k≤q} dP_k² (the derivative's operator norm is at most ½). -/
theorem softmax_back_quarter {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) :
    ∑ k, causalSoftmaxBackRow q s dP k ^ 2 ≤ 1 / 4 * ∑ k, (if k ≤ q then dP k ^ 2 else 0) := by
  rw [back_sq, ← masked_sq]
  exact smBack_le_quarter _ _ (row_nonneg q s) (causalSoftmaxRow_sum q s)

/-- Any scores, any key k0: Σ_k dS_k² ≤ 8 (1 - P_k0)² Σ_{k≤q} dP_k² (a saturated row is O(1 - P_k0)). -/
theorem softmax_back_saturated {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) (k0 : Fin T) :
    ∑ k, causalSoftmaxBackRow q s dP k ^ 2
      ≤ 8 * (1 - causalSoftmaxRow q s k0) ^ 2 * ∑ k, (if k ≤ q then dP k ^ 2 else 0) := by
  rw [back_sq, ← masked_sq]
  exact smBack_le_saturated _ _ (row_nonneg q s) (causalSoftmaxRow_sum q s) k0

/-- Top key k0 (every unmasked weight ≤ P_k0): Σ_k dS_k² ≤ 32 (P_k0 (1 - P_k0))² Σ_{k≤q} dP_k². -/
theorem softmax_back_top {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) (k0 : Fin T)
    (htop : ∀ k, k ≤ q → causalSoftmaxRow q s k ≤ causalSoftmaxRow q s k0) :
    ∑ k, causalSoftmaxBackRow q s dP k ^ 2
      ≤ 32 * (causalSoftmaxRow q s k0 * (1 - causalSoftmaxRow q s k0)) ^ 2
          * ∑ k, (if k ≤ q then dP k ^ 2 else 0) := by
  rw [back_sq, ← masked_sq]
  refine smBack_le_top _ _ (row_nonneg q s) (causalSoftmaxRow_sum q s) k0 fun k => ?_
  by_cases hk : k ≤ q
  · exact htop k hk
  · rw [row_masked q s k hk]; exact row_nonneg q s k0

/-- Lower bound, any scores: a unit gradient on an unmasked key k0 gives Σ_k dS_k² ≥ (P_k0 (1 - P_k0))². -/
theorem softmax_back_single {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k0 : Fin T) (hk0 : k0 ≤ q) :
    (causalSoftmaxRow q s k0 * (1 - causalSoftmaxRow q s k0)) ^ 2
      ≤ ∑ k, causalSoftmaxBackRow q s (fun j => if j = k0 then 1 else 0) k ^ 2 := by
  rw [back_sq]
  have hm : masked q (fun j => if j = k0 then (1 : ℝ) else 0) = fun j => if j = k0 then 1 else 0 := by
    funext j
    unfold masked
    by_cases hj : j = k0
    · subst hj; simp [hk0]
    · simp [hj]
  rw [hm]
  exact smBack_ge_single _ k0

/-- Attainment, any scores: if dP vanishes on every unmasked key whose weight is not c, and Σ_j dP_j P_j = 0,
    then Σ_k dS_k² = c² Σ_{k≤q} dP_k². -/
theorem softmax_back_attain {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) (c : ℝ)
    (hsupp : ∀ k, k ≤ q → causalSoftmaxRow q s k = c ∨ dP k = 0)
    (hmean : ∑ j, dP j * causalSoftmaxRow q s j = 0) :
    ∑ k, causalSoftmaxBackRow q s dP k ^ 2 = c ^ 2 * ∑ k, (if k ≤ q then dP k ^ 2 else 0) := by
  rw [back_sq, ← masked_sq]
  refine smBack_attain _ _ c (fun k => ?_) ?_
  · by_cases hk : k ≤ q
    · rcases hsupp k hk with h | h
      · exact Or.inl h
      · right; simp [masked, hk, h]
    · right; simp [masked, hk]
  · have := wmean_masked q s dP
    unfold wmean at this
    rw [this, hmean]

end TensorEngine.AttnCalc
