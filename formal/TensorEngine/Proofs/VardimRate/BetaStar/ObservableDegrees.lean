import TensorEngine.Proofs.VardimRate.BetaStar.Rows

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} (P : Program C)

abbrev gramDegree (p : ℕ) := 2 * (p+1)^(P.depth/2)

abbrev outputDegree (p q : ℕ) := (P.outDegree p q+1)*(p+1)^((P.depth-1)/2)

abbrev envelopeDegree (p q : ℕ) := max (P.gramDegree p) (P.outputDegree p q)

/-- β* is admissible for each envelope and hence for the larger degree. -/
theorem envelope_exponents (p q : ℕ) :
    let β := exponent P.depth p (P.outDegree p q)
    β ≤ min 1 (2 / (P.gramDegree p : ℝ)) ∧
    β ≤ min 1 (2 / (P.outputDegree p q : ℝ)) ∧
    β ≤ min 1 (2 / (P.envelopeDegree p q : ℝ)) := by
  let β := exponent P.depth p (P.outDegree p q)
  have hg : β ≤ min 1 (2 / (P.gramDegree p : ℝ)) := by
    refine le_min (min_le_left _ _) ?_
    have he : (P.gramDegree p : ℝ) = 2*((p:ℝ)+1)^(P.depth/2) := by simp [gramDegree]
    rw [he, div_mul_eq_div_div, div_self (by norm_num : (2:ℝ) ≠ 0)]
    exact (min_le_right _ _).trans (min_le_left _ _)
  have ho : β ≤ min 1 (2 / (P.outputDegree p q : ℝ)) := by
    refine le_min (min_le_left _ _) ?_
    have he : (P.outputDegree p q:ℝ) = ((P.outDegree p q:ℝ)+1)*((p:ℝ)+1)^((P.depth-1)/2) := by
      simp [outputDegree]
    rw [he]
    exact (min_le_right _ _).trans (min_le_right _ _)
  refine ⟨hg,ho,?_⟩
  rcases le_total (P.gramDegree p) (P.outputDegree p q) with h|h
  · simpa only [envelopeDegree,max_eq_right h] using ho
  · simpa only [envelopeDegree,max_eq_left h] using hg

theorem degree_mul_exponent_le (p q : ℕ) {d : ℕ} (hd : d ≤ P.envelopeDegree p q) :
    (d:ℝ) * exponent P.depth p (P.outDegree p q) ≤ 2 := by
  have hg : 0 < P.gramDegree p := by
    unfold gramDegree
    positivity
  have hm : (0:ℝ) < P.envelopeDegree p q :=
    Nat.cast_pos.mpr (hg.trans_le (le_max_left _ _))
  have h := (P.envelope_exponents p q).2.2.trans (min_le_right _ _)
  rw [mul_comm]
  exact (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hd) (by
    unfold exponent
    positivity)).trans
    ((le_div_iff₀ hm).mp h)

variable [DecidableEq C]

/-- A real query's compact rank is strictly less than the real depth. -/
theorem rank_lt_depth (p q : ℕ) (hp : P.Valid p q) {t : ℕ} (ht : t ∈ P.steps) :
    P.rank t < P.depth := by
  have h := P.rank_lt t P.T ht (hp.steps_lt t ht)
  simpa only [rank, depth, filter_true_of_mem (fun _ hs => hp.steps_lt _ hs)] using h

/-- The output-label adjustment never lowers the test's PL degree. -/
theorem testDegree_le_outDegree (p q : ℕ) : q ≤ P.outDegree p q := by
  classical
  unfold outDegree
  split
  · exact le_max_left _ _
  · exact le_rfl

/-- Every vector input to a kept moment is covered by one of the two row envelopes. -/
theorem kept_moment_degree_le (p q : ℕ) (hp : P.Valid p q) {j t : ℕ}
    (hj : j < P.T) (hlive : P.keptMoment j) (ht : t ∈ (P.momentReads j).vec) :
    (p+1)*(p+1)^(P.rank t/2) ≤ P.envelopeDegree p q := by
  obtain ⟨hts,htj,_⟩ := hp.moment_vec j hj t ht
  by_cases hlast : ∀ s ∈ P.steps, s ≤ t
  · have hkeep : j ∈ P.liveMoments := by
      rcases hlive with h | ⟨s,hs,hjs⟩
      · exact h
      · exact (not_lt_of_ge (hlast s hs) (htj.trans hjs)).elim
    have hout : P.outDegree p q = max q p := by
      unfold outDegree
      rw [if_pos ⟨j,hkeep,t,hts,hlast,ht⟩]
    have hrt := P.rank_lt_depth p q hp hts
    have hpow : (p+1)^(P.rank t/2) ≤ (p+1)^((P.depth-1)/2) :=
      Nat.pow_le_pow_right (Nat.succ_pos _) (by omega)
    have hp' : p+1 ≤ P.outDegree p q+1 := by
      rw [hout]
      exact Nat.add_le_add_right (le_max_right _ _) _
    exact (Nat.mul_le_mul hp' hpow).trans (le_max_right _ _)
  · push_neg at hlast
    obtain ⟨s,hs,hts'⟩ := hlast
    have h₁ := P.rank_lt t s hts hts'
    have h₂ := P.rank_lt_depth p q hp hs
    have he : P.rank t/2+1 ≤ P.depth/2 := by omega
    rw [← pow_succ']
    exact (Nat.pow_le_pow_right (Nat.succ_pos _) he).trans
      ((le_mul_of_one_le_left (Nat.zero_le _) (by decide : 1 ≤ (2:ℕ))).trans (le_max_left _ _))

/-- Test-read polynomials are covered by the output envelope. -/
theorem test_degree_le (p q : ℕ) (hp : P.Valid p q) {t : ℕ} (ht : t ∈ P.testReads.vec) :
    (q+1)*(p+1)^(P.rank t/2) ≤ (P.outDegree p q+1)*(p+1)^((P.depth-1)/2) := by
  have hrt := P.rank_lt_depth p q hp (hp.test_vec t ht).1
  exact Nat.mul_le_mul (Nat.add_le_add_right (P.testDegree_le_outDegree p q) _)
    (Nat.pow_le_pow_right (Nat.succ_pos _) (by omega))

end TensorEngine.VardimReal.BetaStar.Program
