/- tanh is PolySmooth (task 41): the derivatives of tanh are polynomials in tanh, hence bounded, and a smooth function
   with bounded derivatives of a coordinate is PolySmooth. -/
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import TensorEngine.Proofs.Programs.Univ.Backprop.Defs

open Polynomial
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

theorem hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
  have e : Real.tanh = fun x => Real.sinh x / Real.cosh x := funext Real.tanh_eq_sinh_div_cosh
  rw [e]
  convert h using 1
  show 1 - (Real.sinh x / Real.cosh x) ^ 2 = _
  have := Real.cosh_pos x
  field_simp

theorem contDiff_tanh : ContDiff ℝ ∞ Real.tanh := by
  have e : Real.tanh = fun x => Real.sinh x / Real.cosh x := funext Real.tanh_eq_sinh_div_cosh
  rw [e]
  exact Real.contDiff_sinh.div Real.contDiff_cosh fun x => (Real.cosh_pos x).ne'

/-- Every derivative of tanh is a polynomial in tanh. -/
theorem iteratedDeriv_tanh (r : ℕ) : ∃ P : ℝ[X], iteratedDeriv r Real.tanh = fun x => P.eval (Real.tanh x) := by
  induction r with
  | zero => exact ⟨X, by simp⟩
  | succ r ih =>
    obtain ⟨P, hP⟩ := ih
    refine ⟨derivative P * (1 - X ^ 2), ?_⟩
    rw [iteratedDeriv_succ, hP]
    funext x
    exact (((P.hasDerivAt (Real.tanh x)).comp x (hasDerivAt_tanh x)).deriv).trans (by simp)

theorem iteratedDeriv_tanh_bound (r : ℕ) : ∃ C : ℝ, ∀ x, |iteratedDeriv r Real.tanh x| ≤ C := by
  obtain ⟨P, hP⟩ := iteratedDeriv_tanh r
  obtain ⟨C, hC⟩ := isCompact_Icc.exists_bound_of_continuousOn (P.continuous.continuousOn) (s := Set.Icc (-1 : ℝ) 1)
  exact ⟨C, fun x => by
    rw [hP]
    simpa using hC _ ⟨(Real.neg_one_lt_tanh x).le, (Real.tanh_lt_one x).le⟩⟩

/-- A smooth function of one coordinate with bounded derivatives is PolySmooth. -/
theorem polySmooth_comp_coord {f : ℝ → ℝ} (hf : ContDiff ℝ ∞ f) (hb : ∀ r, ∃ C : ℝ, ∀ x, |iteratedDeriv r f x| ≤ C)
    {k : ℕ} (a : Fin k) : PolySmooth (fun u : Fin k → ℝ => f (u a)) := by
  refine ⟨hf.comp (contDiff_apply ℝ ℝ a), fun r => ?_⟩
  obtain ⟨C, hC⟩ := hb r
  refine ⟨C, 0, fun u => ?_⟩
  let L : (Fin k → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj a
  have hcomp : iteratedFDeriv ℝ r (fun u : Fin k → ℝ => f (u a)) u
      = (iteratedFDeriv ℝ r f (L u)).compContinuousLinearMap fun _ => L :=
    L.iteratedFDeriv_comp_right hf u (by simp)
  calc ‖iteratedFDeriv ℝ r (fun u : Fin k → ℝ => f (u a)) u‖
      = ‖(iteratedFDeriv ℝ r f (L u)).compContinuousLinearMap fun _ => L‖ := by rw [hcomp]
    _ ≤ ‖iteratedFDeriv ℝ r f (L u)‖ * ∏ _ : Fin r, ‖L‖ :=
        ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _
    _ ≤ ‖iteratedFDeriv ℝ r f (L u)‖ * 1 := by
        gcongr
        rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
        exact pow_le_one₀ (norm_nonneg _) (L.opNorm_le_bound zero_le_one fun u => by
          rw [one_mul]
          exact norm_le_pi_norm u a)
    _ ≤ C * (1 + ‖u‖) ^ 0 := by
        rw [mul_one, pow_zero, mul_one, norm_iteratedFDeriv_eq_norm_iteratedDeriv, Real.norm_eq_abs]
        exact hC _

end TensorEngine.Programs.Univ
