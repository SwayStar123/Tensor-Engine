/- Gaussian Poincare inequality for `C¹` functions with `L²` function and partials:
   Efron-Stein, then the one-dimensional inequality on a.e. coordinate slice. -/
import Mathlib.Analysis.Calculus.Deriv.Pi
import TensorEngine.Proofs.Poincare.Hoeffding
import TensorEngine.Proofs.Poincare.EfronStein

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Poincare

/-- Coordinate partials of a `C¹` function are continuous. -/
theorem continuous_coordPartial {n : ℕ} {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ 1 G) (i : Fin n) :
    Continuous fun x => coordPartial G i x :=
  (hG.continuous_fderiv one_ne_zero).clm_apply continuous_const

private lemma ae_slice_memLp_snd {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ν : Measure β} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {G : α × β → ℝ} (hG : MemLp G 2 (μ.prod ν)) : ∀ᵐ y ∂ν, MemLp (fun x => G (x, y)) 2 μ := by
  simpa using ae_slice_memLp (hG.comp_measurePreserving Measure.measurePreserving_swap)

private lemma hasDerivAt_slice {m : ℕ} {F : (Fin m → ℝ) → ℝ} (hF : ContDiff ℝ 1 F)
    (x : Fin m → ℝ) (i : Fin m) (t : ℝ) :
    HasDerivAt (fun s => F (Function.update x i s)) (coordPartial F i (Function.update x i t)) t :=
  (hF.differentiable one_ne_zero _).hasFDerivAt.comp_hasDerivAt t (hasDerivAt_update x i t)

private lemma slice_bound {m : ℕ} {F : (Fin (m + 1) → ℝ) → ℝ} (hF : ContDiff ℝ 1 F)
    (h2 : MemLp F 2 (gaussPi (m + 1))) (i : Fin (m + 1))
    (hd : MemLp (coordPartial F i) 2 (gaussPi (m + 1))) :
    ∫ x, gvar (gaussianReal 0 1) (fun t => F (Function.update x i t)) ∂gaussPi (m + 1)
      ≤ ∫ x, coordPartial F i x ^ 2 ∂gaussPi (m + 1) := by
  set e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (m + 1) => ℝ) i
  have hmp : MeasurePreserving e (gaussPi (m + 1)) ((gaussianReal 0 1).prod (gaussPi m)) :=
    measurePreserving_piFinSuccAbove (fun _ => gaussianReal 0 1) i
  have hmp' := hmp.symm e
  have hG : MemLp (fun q => F (e.symm q)) 2 ((gaussianReal 0 1).prod (gaussPi m)) :=
    h2.comp_measurePreserving hmp'
  have hD : MemLp (fun q => coordPartial F i (e.symm q)) 2 ((gaussianReal 0 1).prod (gaussPi m)) :=
    hd.comp_measurePreserving hmp'
  have hes : ∀ (y : Fin m → ℝ) t, e.symm (t, y) = Function.update (i.insertNth 0 y) i t := by
    simp [e, Fin.insertNthEquiv]
  calc _ = ∫ y, gvar (gaussianReal 0 1) (fun t => F (e.symm (t, y))) ∂gaussPi m :=
        (integral_sliceVar (μ := gaussianReal 0 1) h2 i).2
    _ ≤ ∫ y, ∫ t, coordPartial F i (e.symm (t, y)) ^ 2 ∂gaussianReal 0 1 ∂gaussPi m := by
        refine integral_mono_ae (integrable_col_var hG) hD.integrable_sq.integral_prod_right ?_
        filter_upwards [ae_slice_memLp_snd hG, ae_slice_memLp_snd hD] with y h1 h2'
        simp_rw [hes] at h1 h2' ⊢
        exact gaussian_poincare_one (hasDerivAt_slice hF _ i)
          (((continuous_coordPartial hF i).comp (continuous_iff_continuousAt.2 fun t =>
            (hasDerivAt_update _ i t).continuousAt))) h1 h2'
    _ = ∫ q, coordPartial F i (e.symm q) ^ 2 ∂(gaussianReal 0 1).prod (gaussPi m) :=
        (integral_prod_symm _ hD.integrable_sq).symm
    _ = _ := hmp'.integral_comp' (fun x => coordPartial F i x ^ 2)

/-- Gaussian Poincare inequality for `C¹` functions in `L²` with `L²` partials. -/
theorem poincare_smooth {n : ℕ} {F : (Fin n → ℝ) → ℝ} (hF : ContDiff ℝ 1 F)
    (h2 : MemLp F 2 (gaussPi n)) (hd : ∀ i, MemLp (coordPartial F i) 2 (gaussPi n)) :
    gvar (gaussPi n) F ≤ ∑ i, ∫ x, (coordPartial F i x) ^ 2 ∂gaussPi n := by
  refine (efron_stein h2).trans (Finset.sum_le_sum fun i _ => ?_)
  cases n with
  | zero => exact i.elim0
  | succ m => exact slice_bound hF h2 i (hd i)

end TensorEngine.Poincare
