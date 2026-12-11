-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessValidity
import TensorEngine.Proofs.VardimRate.StretchedWitness

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The last query in the padded linear witness has the same deviation tail as the repo's onesSpec. -/
theorem linear_tail_eq (c : C) (D : ℕ) (hD : 1 ≤ D) (terminal : Bool)
    (n : C → ℕ) (hn : 0 < n c) (ε : ℝ) :
    (linear c D terminal).tail ε n =
      law (onesSpec c) n {W | ε ≤
        |empiricalAverage (onesSpec c) n (execute (onesSpec c) n W 1) c (fun u => u 0) -
          (onesSpec c).realLimit (T := 1) (fun _ => 1) c (fun u => u 0)|} := by
  sorry

/-- A fixed finite profile already prevents convergence for the linear witness. -/
theorem bounded_witness (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
    ∀ M : ℕ, ∃ δ > (0 : ℝ), ∀ n, 0 < n c → n c ≤ M → ENNReal.ofReal δ ≤ P.tail 1 n := by
  obtain ⟨hv, hd, ho⟩ := linear_valid c D p q out hD hout
  refine ⟨hv, hd, ho, fun M => ?_⟩
  obtain ⟨δ, hδ, h⟩ := onesSpec_bounded_lower c M
  refine ⟨δ, hδ, fun n hn hnc => ?_⟩
  rw [linear_tail_eq c D hD (out != q) n hn]
  exact h n hn hnc

/-- Family A via the repo's linear Gaussian readout, with tolerance truncated to one. -/
theorem linear_lower (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {a : ℝ} (ha : 0 < a) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧ LocalLower P 1 a ε := by
  obtain ⟨hv, hd, ho⟩ := linear_valid c D p q out hD hout
  obtain ⟨ε, hε, N, h⟩ := onesSpec_linear_lower c ha
  refine ⟨hv, hd, ho, min ε 1, lt_min hε zero_lt_one, min_le_right _ _,
    1, zero_lt_one, N, fun n hn hnc => ?_⟩
  change N ≤ n c at hnc
  rw [linear_tail_eq c D hD (out != q) n (hn c)]
  rw [one_mul, Real.rpow_one]
  change ENNReal.ofReal (Real.exp (-(a * n c))) ≤ _
  refine (h n hn hnc).trans (measure_mono ?_)
  intro W hW
  exact (min_le_left ε 1).trans hW

end TensorEngine.VardimReal.BetaStar
