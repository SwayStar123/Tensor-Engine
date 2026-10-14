/- The Gaussian sign model of claims.SIGN_UPDATE_COHERENCE satisfies the hypotheses of `integral_sq_sum_coherent`
   with b = 1 and P = (π/2)(c² + v)/c², so the general coherence lemma (bounded entries, weak correlation, pairs
   independent across inputs) contains the model the engine's sign gain was derived from. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.SignCoherence
import TensorEngine.Proofs.UpdatesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

/-- **The Gaussian sign model is a case of the coherence lemma**: x_j ~ N(0, 1) and R_j ~ N(0, v) (v > 0), the pairs
    (x_j, R_j) independent across j with x_j independent of R_j, W_j = sign(c x_j + R_j) (c ≠ 0):
    E (Σ_j W_j x_j)² ≤ (1 + n/P) n with P = (π/2)(c² + v)/c² (the engine's P_eff = (c² + v)/c² up to the constant
    π/2): the exact value n² μ² + n (1 - μ²) of `sign_update_coherence` is below it. -/
theorem sign_gaussian_row_action {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    {c : ℝ} (hc : c ≠ 0) {v : NNReal} (hv : v ≠ 0) (X R : Fin n → Ω → ℝ)
    (hind : iIndepFun (fun j ω => (X j ω, R j ω))) (hXR : ∀ j, IndepFun (X j) (R j))
    (hX : ∀ j, HasLaw (X j) (gaussianReal 0 1)) (hR : ∀ j, HasLaw (R j) (gaussianReal 0 v)) :
    ∫ ω, (∑ j, Real.sign (c * X j ω + R j ω) * X j ω) ^ 2
      ≤ 1 ^ 2 * (1 + n / (Real.pi / 2 * (c ^ 2 + v) / c ^ 2)) * ∑ j, ∫ ω, X j ω ^ 2 := by
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
  have hc2 : 0 < c ^ 2 := by positivity
  have hw : (0 : ℝ) < c ^ 2 + v := by positivity
  have hP : 0 < Real.pi / 2 * (c ^ 2 + v) / c ^ 2 := by positivity
  refine integral_sq_sum_coherent X (fun j ω => Real.sign (c * X j ω + R j ω)) hP
    (fun j => Updates.memLp_two_of_gaussian (hX j)) (fun j => ?_) (fun j ω => Updates.abs_real_sign_le_one _)
    ?_ (fun j => ?_)
  · have hm : AEMeasurable (fun ω => c * X j ω + R j ω) volume :=
      ((hX j).aemeasurable.const_mul c).add (hR j).aemeasurable
    exact (Updates.measurable_real_sign.comp_aemeasurable hm).aestronglyMeasurable
  · exact hind.comp (fun j p => (p.1, Real.sign (c * p.1 + p.2))) fun j =>
      measurable_fst.prodMk (Updates.measurable_real_sign.comp (measurable_const.mul measurable_fst |>.add measurable_snd))
      |> fun h => h
  · have hs := sign_stein_identity c v (X j) (R j) hv (hXR j) (hX j) (hR j)
    have hI : ∫ ω, Real.sign (c * X j ω + R j ω) * X j ω = Real.sqrt (2 / Real.pi) * c / Real.sqrt (c ^ 2 + v) := by
      rw [← hs]
      exact integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
    rw [hI, Updates.integral_sq_of_std_gaussian (hX j)]
    have hpi : 0 < Real.pi := Real.pi_pos
    have e1 : (Real.sqrt (2 / Real.pi) * c / Real.sqrt (c ^ 2 + v)) ^ 2 = 2 / Real.pi * c ^ 2 / (c ^ 2 + v) := by
      rw [div_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hw.le]
    rw [e1]
    apply le_of_eq
    field_simp

end TensorEngine.Rules.Actions
