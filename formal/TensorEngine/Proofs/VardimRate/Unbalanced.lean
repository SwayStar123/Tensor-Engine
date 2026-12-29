import TensorEngine.Proofs.ProgramsAS.Witness
import TensorEngine.Proofs.VardimRate.BalancedProfile
import TensorEngine.Proofs.VardimRate.SlowMin

/-! The unbalanced counterexample tests the transpose rule when the original row-to-column ratio grows like N. -/

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

/-- The raw matrix has N columns in class false and N² rows in class true. -/
def unbalancedProfile (N : ℕ) (c : Bool) : ℕ :=
  if c then N ^ 2 else N

/-- The TP expectation uses the current normalized profile (1, N) at each positive N. -/
def unbalancedPrediction (N : ℕ) : ℝ :=
  (onesMatmulSpec true).realLimit (T := 1) (minimumRatios (unbalancedProfile N))
    false (fun u => u 0)

/-- The original fan-in N leaves variance one in the mean of the N transposed outputs. -/
theorem unbalanced_transpose_average_law (N : ℕ) (hN : 0 < N) :
    MeasurePreserving (onesMatmulAverage true (unbalancedProfile N))
      (law (onesMatmulSpec true) (unbalancedProfile N)) (gaussianReal 0 1) := by
  have hn (c : Bool) : 0 < unbalancedProfile N c := by
    cases c
    · exact hN
    · exact pow_pos hN 2
  have hNr : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  simpa [unbalancedProfile, hNr] using onesMatmulAverage_law true (unbalancedProfile N) hn

theorem unbalancedPrediction_zero (N : ℕ) : unbalancedPrediction N = 0 :=
  first_output_realLimit_coord (onesMatmulSpec true) (minimumRatios (unbalancedProfile N))

/-- The unbalanced counterexample rules out dropping the ratio hypothesis of TP3 [A:311] and [A:356-364] even for
    tracking in probability. -/
theorem vardim_unbalanced_transpose_not_prob :
    (∀ N, 0 < N → MeasurePreserving (onesMatmulAverage true (unbalancedProfile N))
      (law (onesMatmulSpec true) (unbalancedProfile N)) (gaussianReal 0 1) ∧ unbalancedPrediction N = 0) ∧
    ¬ Programs.CvP (fun k => law (onesMatmulSpec true) (unbalancedProfile (k + 1)))
      (fun k W => onesMatmulAverage true (unbalancedProfile (k + 1)) W - unbalancedPrediction (k + 1)) 0 := by
  refine ⟨fun N hN => ⟨unbalanced_transpose_average_law N hN, unbalancedPrediction_zero N⟩, ?_⟩
  intro h
  let B : Set ℝ := {z | 1 ≤ |z|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  have hpos : 0 < gaussianReal 0 1 B := by
    refine lt_of_lt_of_le ProgramsAS.Witness.gauss_Ioo_pos (measure_mono ?_)
    intro z hz
    exact hz.1.le.trans (le_abs_self z)
  have heq (k : ℕ) : law (onesMatmulSpec true) (unbalancedProfile (k + 1))
      {W | 1 ≤ |onesMatmulAverage true (unbalancedProfile (k + 1)) W - unbalancedPrediction (k + 1) - 0|} =
        gaussianReal 0 1 B := by
    simp only [unbalancedPrediction_zero, sub_zero]
    exact (unbalanced_transpose_average_law (k + 1) (Nat.zero_lt_succ k)).measure_preimage hB.nullMeasurableSet
  have hlim : Tendsto (fun _ : ℕ => gaussianReal 0 1 B) atTop (𝓝 0) := (h 1 zero_lt_one).congr heq
  exact hpos.ne' (tendsto_nhds_unique tendsto_const_nhds hlim)

#print axioms vardim_unbalanced_transpose_not_prob

end TensorEngine.VardimRate
