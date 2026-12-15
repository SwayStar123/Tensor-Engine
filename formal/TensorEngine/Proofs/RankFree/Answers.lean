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
      ⋃ t ∈ Finset.range s, {E | (n : ℝ) < |dotProduct (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} := by
  have hdet (E : Fin n → Row K) := step_unmasked_answer_moments mat tr X
    (GenX.resGen mat tr X s (fun i j => eg (E i) j)) (GenX.colOf E s) hr
  intro E hE
  by_contra hbad
  simp only [Set.mem_union, Set.mem_setOf_eq, Set.mem_iUnion, not_or, not_exists, not_lt] at hbad
  let G := GenX.resGen mat tr X s (fun i j => eg (E i) j)
  let e := GenX.colOf E s
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hterm (t : ℕ) (ht : t ∈ range s) :
      dotProduct (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / (n : ℝ) ≤ 1 := by
    apply (div_le_iff₀ hnR).2
    simpa only [G, e, one_mul, (even_two_mul r).pow_abs] using hbad.2 t ht
  have hsum : (∑ t ∈ range s, dotProduct (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / (n : ℝ)) ≤ s := by
    simpa using (Finset.sum_le_sum hterm)
  have hbound := (hdet E).trans (mul_le_mul_of_nonneg_left
    (add_le_add hbad.1 hsum) (by positivity : 0 ≤ ((s : ℝ) + 1) ^ (2 * r - 1)))
  change answerBound s r < mom (2 * r) (unmaskedAnswer mat tr X s E) at hE
  exact (not_lt_of_ge (by simpa only [answerBound, unmaskedAnswer, add_assoc, add_left_comm, add_comm] using hbound)) hE

lemma unmasked_union_tail {s r : ℕ} (hn : 0 < n) (p : ℕ)
    (hLLN : Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E s)} ≤
      (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
        (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p)
    (hProj : ∀ t < s, Limits.weightLaw n K {E |
      (n : ℝ) < |dotProduct (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p) :
    Limits.weightLaw n K ({E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 < mom (2 * r) (GenX.colOf E s)} ∪
      ⋃ t ∈ Finset.range s, {E | (n : ℝ) < |dotProduct (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)}) ≤
      answerTail s r p / (n : ℝ≥0∞) ^ p := by
  rcases Nat.eq_zero_or_pos p with rfl | hp
  · simpa [answerTail] using (prob_le_one (μ := Limits.weightLaw n K))
  let B := {E : Fin n → Row K | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 < mom (2 * r) (GenX.colOf E s)}
  let C (t : ℕ) := {E : Fin n → Row K | (n : ℝ) < |dotProduct (GenX.qd (cls mat tr) X
    (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)}
  let ν := Limits.weightLaw n K
  have hC : ν (⋃ t ∈ range s, C t) ≤
      (s : ℝ≥0∞) * ((2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p) := by
    calc
      _ ≤ ∑ t ∈ range s, ν (C t) := measure_biUnion_finset_le _ _
      _ ≤ ∑ _t ∈ range s, (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p :=
        Finset.sum_le_sum fun t ht => hProj t (mem_range.mp ht)
      _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]
  change ν (B ∪ ⋃ t ∈ range s, C t) ≤ _
  rw [answerTail, ite_eq_right hp.ne', ENNReal.add_div]
  refine (measure_union_le _ _).trans (add_le_add ?_ ?_)
  · simpa only [ite_eq_right hp.ne'] using hLLN
  · convert hC using 1
    simp only [div_eq_mul_inv]
    ac_rfl

lemma unmasked_answer_tail (hX : GenX.Meas X) {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K (unmaskedEvent mat tr X s r) ≤ answerTail s r p / (n : ℝ≥0∞) ^ p :=
  (measure_mono (unmasked_bad_subset mat tr X hr hn)).trans
    (unmasked_union_tail mat tr X hn p
      (innovation_moment_tail hs hr hn p)
      (fun _ ht => projection_coefficient_tail mat tr X hX ht hs hr hn p))

/-- Rank-free answer moment bounds at the finite-sum ceiling, with zero-based indices. -/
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
