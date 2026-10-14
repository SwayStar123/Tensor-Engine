/- Round 3 (area Steps, item "the spectral gain for every input change"): general lemmas.

   * `gram_quad_sq_le`: for EVERY matrix W and vector u, ‖W u‖⁴ ≤ ‖WᵀW‖_F² ‖u‖⁴ (two Cauchy–Schwarz steps; the
     Frobenius norm of the Gram matrix bounds the squared operator norm);
   * `sq_sum_le_sqrt_frob`: the same, square-rooted: ‖W u‖² ≤ √(‖WᵀW‖_F²) ‖u‖²;
   * `integral_le_sqrt_mul_sqrt`: E[c √F G] ≤ c √(E F) √(E G²) (Cauchy–Schwarz in L², via Hölder 2, 2);
   * `mixed_cross_zero`: E[f(W) e_b] = 0 when e_b is mean zero and independent of W (the cross term between the
     backprop-correlated part and an independent part of an input change). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Composition3.Layer

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

/-- ‖W u‖⁴ ≤ ‖WᵀW‖_F² ‖u‖⁴ for every matrix and every vector. -/
theorem gram_quad_sq_le {m p : ℕ} (W : Fin p → Fin m → ℝ) (u : Fin m → ℝ) :
    (∑ i, (∑ j, W i j * u j) ^ 2) ^ 2
      ≤ (∑ j, ∑ j', (∑ i, W i j * W i j') ^ 2) * (∑ j, u j ^ 2) ^ 2 := by
  set A : Fin m → Fin m → ℝ := fun j j' => ∑ i, W i j * W i j' with hA
  have hquad : ∑ i, (∑ j, W i j * u j) ^ 2 = ∑ j, u j * ∑ j', A j j' * u j' := by
    simp only [hA, sq, Finset.sum_mul_sum, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j' _ => ?_
    exact Finset.sum_congr rfl fun i _ => by ring
  have h1 : (∑ j, u j * ∑ j', A j j' * u j') ^ 2 ≤ (∑ j, u j ^ 2) * ∑ j, (∑ j', A j j' * u j') ^ 2 :=
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have h2 : ∀ j, (∑ j', A j j' * u j') ^ 2 ≤ (∑ j', A j j' ^ 2) * ∑ j', u j' ^ 2 := fun j =>
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have h3 : ∑ j, (∑ j', A j j' * u j') ^ 2 ≤ (∑ j, ∑ j', A j j' ^ 2) * ∑ j', u j' ^ 2 := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => h2 j
  rw [hquad]
  have hu : 0 ≤ ∑ j, u j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  calc (∑ j, u j * ∑ j', A j j' * u j') ^ 2 ≤ (∑ j, u j ^ 2) * ∑ j, (∑ j', A j j' * u j') ^ 2 := h1
    _ ≤ (∑ j, u j ^ 2) * ((∑ j, ∑ j', A j j' ^ 2) * ∑ j', u j' ^ 2) := mul_le_mul_of_nonneg_left h3 hu
    _ = (∑ j, ∑ j', A j j' ^ 2) * (∑ j, u j ^ 2) ^ 2 := by ring

/-- ‖W u‖² ≤ √(‖WᵀW‖_F²) ‖u‖². -/
theorem sq_sum_le_sqrt_frob {m p : ℕ} (W : Fin p → Fin m → ℝ) (u : Fin m → ℝ) :
    ∑ i, (∑ j, W i j * u j) ^ 2 ≤ Real.sqrt (∑ j, ∑ j', (∑ i, W i j * W i j') ^ 2) * ∑ j, u j ^ 2 := by
  have h := Real.sqrt_le_sqrt (gram_quad_sq_le W u)
  have hl : 0 ≤ ∑ i, (∑ j, W i j * u j) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hu : 0 ≤ ∑ j, u j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  rwa [Real.sqrt_sq hl, Real.sqrt_mul (Finset.sum_nonneg fun j _ => Finset.sum_nonneg fun j' _ => sq_nonneg _),
    Real.sqrt_sq hu] at h

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- Cauchy–Schwarz: E[√F G] ≤ √(E F) √(E G²) for F ≥ 0 integrable and G ≥ 0 square-integrable. -/
theorem integral_sqrt_mul_le (F G : Ω → ℝ) (hF : Integrable F) (hF0 : ∀ ω, 0 ≤ F ω) (hG : MemLp G 2)
    (hG0 : ∀ ω, 0 ≤ G ω) :
    ∫ ω, Real.sqrt (F ω) * G ω ≤ Real.sqrt (∫ ω, F ω) * Real.sqrt (∫ ω, G ω ^ 2) := by
  have hsF : MemLp (fun ω => Real.sqrt (F ω)) 2 := by
    have hm : AEStronglyMeasurable (fun ω => Real.sqrt (F ω)) :=
      (Real.continuous_sqrt.measurable.comp_aemeasurable hF.aemeasurable).aestronglyMeasurable
    refine (memLp_two_iff_integrable_sq hm).mpr ?_
    exact hF.congr (Filter.Eventually.of_forall fun ω => (Real.sq_sqrt (hF0 ω)).symm)
  have h := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (Filter.Eventually.of_forall fun ω => Real.sqrt_nonneg (F ω)) (Filter.Eventually.of_forall hG0)
    (by rw [show ENNReal.ofReal 2 = 2 by norm_num]; exact hsF)
    (by rw [show ENNReal.ofReal 2 = 2 by norm_num]; exact hG)
  have e1 : ∫ ω, Real.sqrt (F ω) ^ (2 : ℝ) = ∫ ω, F ω := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.rpow_two, Real.sq_sqrt (hF0 ω)]
  have e2 : ∫ ω, G ω ^ (2 : ℝ) = ∫ ω, G ω ^ 2 := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.rpow_two]
  rw [e1, e2, ← Real.sqrt_eq_rpow, ← Real.sqrt_eq_rpow] at h
  exact h

/-- The cross term between a function of W and an independent mean-zero variable vanishes. -/
theorem mixed_cross_zero {β : Type*} [MeasurableSpace β] (Wv : Ω → β) (e : Ω → ℝ) (g : β → ℝ)
    (hg : Measurable g) (hgi : Integrable (fun ω => g (Wv ω))) (he : Integrable e)
    (hind : IndepFun Wv e) (hmean : ∫ ω, e ω = 0) :
    Integrable (fun ω => g (Wv ω) * e ω) ∧ ∫ ω, g (Wv ω) * e ω = 0 := by
  have hI : IndepFun (fun ω => g (Wv ω)) e := hind.comp hg measurable_id
  refine ⟨hI.integrable_mul hgi he, ?_⟩
  rw [hI.integral_fun_mul_eq_mul_integral hgi.aestronglyMeasurable he.aestronglyMeasurable, hmean, mul_zero]

end Comp3
end TensorEngine
