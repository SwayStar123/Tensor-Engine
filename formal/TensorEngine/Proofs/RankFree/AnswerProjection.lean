-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerDefs

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

lemma projection_coefficient_tail (hX : GenX.Meas X) {s t r : ℕ} (ht : t < s) (hs : s < K)
    (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E |
      (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  sorry

/-- Common deterministic bound for both the masked and unmasked projections. -/
lemma step_answer_moments {s r : ℕ} (G : Fin n → Row s) (e : Row n) (hr : 0 < r) :
    max (mom (2 * r) (GenX.ansStepS mat tr X G e))
        (mom (2 * r) (GenX.projOut mat tr X G (oppClass mat tr s) s e)) ≤
      ((s : ℝ) + 1) ^ (2 * r) * (mom (2 * r) e +
        ∑ t ∈ Finset.range s, dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n) := by
  apply max_le (StableDeg.mom_ansStepS_le mat tr X G e hr)
  unfold GenX.projOut
  refine (StableDeg.mom_sub_sum_le e Finset.univ _ hr).trans ?_
  rw [Finset.card_univ, Fintype.card_fin, Finset.sum_range]
  refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (Finset.sum_le_sum fun t _ => ?_)) (by positivity)
  split_ifs
  · exact StableDeg.mom_dot_qd_le mat tr X G e t hr
  · rw [StableDeg.mom_zero_of_ne (by omega)]
    exact div_nonneg ((even_two_mul r).pow_nonneg _) (Nat.cast_nonneg n)

lemma unit_direction_spike {q : Row n} (hq : ip q q ≤ 1) (hn : 0 < n) {r : ℕ} (hr : 0 < r) :
    ‖q‖ ≤ √(n : ℝ) ∧ mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) ∧
      (mom (2 * r) q) ^ ((2 * (r : ℝ))⁻¹) ≤ (n : ℝ) ^ (1 / 2 - 1 / (2 * (r : ℝ))) ∧
      (mom (2 * r) q) / (n : ℝ) ^ r ≤ 1 / n := by
  sorry

end TensorEngine.Programs.RankFree
