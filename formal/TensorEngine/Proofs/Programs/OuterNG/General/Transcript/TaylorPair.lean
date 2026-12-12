import Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum

/-! Two-moment Taylor cancellation with an explicit third-order remainder. -/

open MeasureTheory Set

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

/-- The uncentred remainder retains the cubic term and the noise prefactor. -/
lemma taylor_pairing {H : ℝ → ℝ} (hH : ContDiff ℝ 2 H) (a b u : ℝ) :
    let x := a * u
    b * (u * H x - a * deriv H x) =
      b * (u * H 0 + a * (u^2 - 1) * deriv H 0) +
        b * ∫ r in (0 : ℝ)..1, (u * x^2 * (1 - r) - a * x) * iteratedDeriv 2 H (r * x) := by
  dsimp only
  let x := a*u
  let J := fun r : ℝ => iteratedDeriv 2 H (r*x)
  let g := fun r : ℝ => deriv H (r*x)
  let f := fun r : ℝ => H (r*x)
  have hJ : Continuous J := (hH.continuous_iteratedDeriv 2 (by norm_num)).comp (by fun_prop)
  have hD : Differentiable ℝ (deriv H) := by
    simpa only [iteratedDeriv_one] using hH.differentiable_iteratedDeriv 1 (by norm_num)
  have hg : ∀ r, HasDerivAt g (x * J r) r := by
    intro r
    have h := (hD (r*x)).hasDerivAt.comp r ((hasDerivAt_id r).mul_const x)
    convert h using 1
    · rfl
    · simp [J, show (2 : ℕ) = 1+1 from rfl, iteratedDeriv_succ,iteratedDeriv_one,mul_comm]
  have hf : ∀ r, HasDerivAt f (x * g r) r := by
    intro r
    have h := ((hH.differentiable (by norm_num)) (r*x)).hasDerivAt.comp r
      ((hasDerivAt_id r).mul_const x)
    simpa [f,g,Function.comp_def,mul_comm] using h
  have hgc : Continuous g := continuous_iff_continuousAt.2 fun r => (hg r).continuousAt
  have hv := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun r _ => hg r)
    ((continuous_const.mul hJ).intervalIntegrable (0:ℝ) 1)
  have hw := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun r _ => hf r)
    ((continuous_const.mul hgc).intervalIntegrable (0:ℝ) 1)
  have hp := intervalIntegral.integral_mul_deriv_eq_deriv_mul_of_hasDerivAt
    (u := fun r : ℝ => 1-r) (u' := fun _ => -1) (v := g) (v' := fun r => x*J r)
    (a := 0) (b := 1) (by fun_prop) hgc.continuousOn
    (fun r _ => (hasDerivAt_id r).const_sub 1) (fun r _ => hg r)
    (continuous_const.intervalIntegrable _ _) ((continuous_const.mul hJ).intervalIntegrable _ _)
  have hInt : (∫ r in (0:ℝ)..1, (1-r)*(x*J r)) = -g 0 + ∫ r in (0:ℝ)..1, g r := by
    simpa [intervalIntegral.integral_neg] using hp
  have hR : (∫ r in (0:ℝ)..1, (u*x^2*(1-r)-a*x)*J r) =
      (u*x)*(∫ r in (0:ℝ)..1, (1-r)*(x*J r)) -
        a*(∫ r in (0:ℝ)..1, x*J r) := by
    rw [←intervalIntegral.integral_const_mul,←intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
        (by apply Continuous.intervalIntegrable; fun_prop)]
    apply intervalIntegral.integral_congr
    intro r _
    ring
  have hf₀ : f 0 = H 0 := by simp [f]
  have hf₁ : f 1 = H x := by simp [f]
  have hg₀ : g 0 = deriv H 0 := by simp [g]
  have hg₁ : g 1 = deriv H x := by simp [g]
  rw [← hf₀,← hf₁,← hg₀,← hg₁]
  change _ = b * (u * f 0 + a*(u^2-1)*g 0) +
    b*(∫ r in (0:ℝ)..1, (u*x^2*(1-r)-a*x)*J r)
  rw [hR,hInt,hv]
  rw [intervalIntegral.integral_const_mul] at hw
  dsimp only [x] at hw ⊢
  linear_combination -b*u*hw

end TensorEngine.Programs.OuterNG.Transcript
