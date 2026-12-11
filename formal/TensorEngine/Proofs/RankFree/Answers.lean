-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerTransport
import TensorEngine.Proofs.RankFree.AnswerInnovation
import TensorEngine.Proofs.RankFree.AnswerProjection

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

lemma unmasked_bad_subset {s r : ℕ} (hr : 0 < r) (hn : 0 < n) :
    unmaskedEvent (n := n) (K := K) mat tr X s r ⊆
      {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 < mom (2 * r) (GenX.colOf E s)} ∪
      ⋃ t ∈ Finset.range s, {E | (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} := by
  have hdet (E : Fin n → Row K) := (le_max_right _ _).trans
    (step_answer_moments mat tr X
      (GenX.resGen mat tr X s (fun i j => eg (E i) j)) (GenX.colOf E s) hr)
  sorry

lemma unmasked_union_tail {s r : ℕ} (hn : 0 < n) (p : ℕ)
    (hLLN : ∀ j < K, Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E j)} ≤
      (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
        (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p)
    (hProj : ∀ t < s, Limits.weightLaw n K {E |
      (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p) :
    Limits.weightLaw n K ({E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 < mom (2 * r) (GenX.colOf E s)} ∪
      ⋃ t ∈ Finset.range s, {E | (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)}) ≤ answerTail s r p / (n : ℝ≥0∞) ^ p := by
  sorry

lemma unmasked_answer_tail (hX : GenX.Meas X) {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K (unmaskedEvent mat tr X s r) ≤ answerTail s r p / (n : ℝ≥0∞) ^ p :=
  (measure_mono (unmasked_bad_subset mat tr X hr hn)).trans
    (unmasked_union_tail mat tr X hn p
      (fun _ hj => innovation_moment_tail hj hr hn p)
      (fun _ ht => projection_coefficient_tail mat tr X hX ht hs hr hn p))

/-- P449 T2.1 with zero-based answer index and the repository’s larger ceiling factor. -/
theorem answer_moment_bound (hX : GenX.Meas X) {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    matsLaw M n (answerEvent (K := K) mat tr X s r) ≤
        Limits.weightLaw n K (unmaskedEvent mat tr X s r) ∧
      Limits.weightLaw n K (unmaskedEvent mat tr X s r) ≤ answerTail s r p / (n : ℝ≥0∞) ^ p ∧
      ∀ q : Row n, ip q q ≤ 1 →
        ‖q‖ ≤ √(n : ℝ) ∧ mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) ∧
        (mom (2 * r) q) ^ ((2 * (r : ℝ))⁻¹) ≤ (n : ℝ) ^ (1 / 2 - 1 / (2 * (r : ℝ))) ∧
        (mom (2 * r) q) / (n : ℝ) ^ r ≤ 1 / n :=
  ⟨answer_masked_le mat tr X hX hs r,
    unmasked_answer_tail mat tr X hX hs hr hn p,
    fun _ hq => unit_direction_spike hq hn hr⟩

end TensorEngine.Programs.RankFree
