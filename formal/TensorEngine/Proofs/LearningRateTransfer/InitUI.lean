/- Empirical squared-tail control for the Gaussian initialization columns. -/
import TensorEngine.Proofs.LearningRateTransfer.Init
import TensorEngine.Proofs.Programs.Stability.Inputs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Stab

/-- A Gaussian initialization column is empirically uniformly integrable. -/
theorem gaussianColumn_empUI {M : ℕ} (w : Fin M) :
    EmpUI (fun n (Ws : Idx M n → ℝ) => gaussianColumn Ws w) := by
  have hp : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
    exact (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun x => by
      dsimp only
      rw [show 4 = 2 * 2 from rfl, pow_mul, sq_abs])
  have hi : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 1) :=
    (Limits.integrable_abs_pow_gaussian 2 1).congr (ae_of_all _ fun x => by simp [sq_abs])
  apply empUI_of_tendsto _ (fun R => ∫ x : ℝ, max (x ^ 2 - R ^ 2) 0 ∂gaussianReal 0 1)
  · intro R ε hε
    have hcut : MemLp (fun x : ℝ => max (x ^ 2 - R ^ 2) 0) 2 (gaussianReal 0 1) := by
      apply hp.mono' (by fun_prop)
      filter_upwards [] with x
      rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
      exact max_le (by nlinarith [sq_nonneg R]) (sq_nonneg x)
    have h := CvP.pi_mean (gaussianReal 0 1) hcut ε hε
    refine h.congr fun n => ?_
    have hm : MeasurableSet {x : Fin n → ℝ | ε ≤ |(∑ i, max (x i ^ 2 - R ^ 2) 0) / n -
        ∫ x : ℝ, max (x ^ 2 - R ^ 2) 0 ∂gaussianReal 0 1|} := by measurability
    change stdPi n {x : Fin n → ℝ | ε ≤ |(∑ i, max (x i ^ 2 - R ^ 2) 0) / n -
      ∫ x : ℝ, max (x ^ 2 - R ^ 2) 0 ∂gaussianReal 0 1|} = _
    rw [← matsLaw_map_gaussianColumn w, Measure.map_apply (measurable_gaussianColumn w) hm]
    rfl
  · exact exists_cutoff_integral_lt hi

end TensorEngine.Programs.GenX

#print axioms TensorEngine.Programs.GenX.gaussianColumn_empUI
