/- Differentiate a smooth function of parameters and bounded measurable data on a finite
   measure space. Only derivatives in the parameters enter the limit. -/
import Mathlib.Analysis.Calculus.ParametricIntegral
import TensorEngine.Proofs.DyckTracking.PathJet

open MeasureTheory Filter Metric
open scoped ContDiff Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

variable {E A X : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup A] [NormedSpace ℝ A]

lemma mixed_congr {f g : E → ℝ} {x : E} (h : f =ᶠ[𝓝 x] g) (vs : List E) :
    mixed vs f x = mixed vs g x := by
  induction vs generalizing f g with
  | nil => exact h.eq_of_nhds
  | cons v vs ih =>
    rw [mixed, mixed]
    exact ih (h.eventuallyEq_nhds.mono fun _ hy => hy.lineDeriv_eq)

lemma mixed_mul_const {f : E → ℝ} (hf : ContDiff ℝ ∞ f) (vs : List E) (c : ℝ) (x : E) :
    mixed vs (fun z => f z * c) x = mixed vs f x * c := by
  induction vs generalizing f with
  | nil => rfl
  | cons v vs ih =>
    rw [mixed, D_mul hf contDiff_const, mixed]
    simp only [show D v (fun _ => c) = fun _ => 0 by
      ext
      simp [D, lineDeriv], mul_zero, zero_add]
    exact ih (smooth_D hf _)

lemma mixed_data (f : E × A → ℝ) (vs : List E) (p : E) (y : A) :
    mixed vs (fun q => f (q,y)) p = mixed (vs.map fun v => (v,(0 : A))) f (p,y) := by
  induction vs generalizing f with
  | nil => rfl
  | cons v vs ih =>
    have he : D v (fun q => f (q,y)) = fun q => D (v,0) f (q,y) := by
      funext q
      simp [D, lineDeriv, Prod.mk_add_mk, Prod.smul_mk]
    rw [List.map_cons, mixed, mixed, he, ih]

variable [MeasurableSpace A] [BorelSpace A] [FiniteDimensional ℝ A]
  [MeasurableSpace X] {μ : Measure X} [IsFiniteMeasure μ] {a : X → A} {b : ℝ}

private lemma D_integral {f : E × A → ℝ} (hf : ContDiff ℝ ∞ f) (ha : Measurable a)
    (hb : ∀ᵐ x ∂μ, ‖a x‖ ≤ b) (v p : E) :
    D v (fun q => ∫ x, f (q,a x) ∂μ) p = ∫ x, D (v,0) f (p,a x) ∂μ := by
  let g := D (v,(0 : A)) f
  have hc : Continuous g := (smooth_D hf _).continuous
  have hm (r : ℝ) : AEStronglyMeasurable (fun x => f (p + r • v, a x)) μ := by
    have hu : Continuous (fun y : A => f (p + r • v,y)) :=
      hf.continuous.comp (continuous_const.prodMk continuous_id)
    exact (hu.measurable.comp ha).aestronglyMeasurable
  have hm' : AEStronglyMeasurable (fun x => g (p,a x)) μ := by
    have hu : Continuous (fun y : A => g (p,y)) := hc.comp (continuous_const.prodMk continuous_id)
    exact (hu.measurable.comp ha).aestronglyMeasurable
  have hd (x : X) (r : ℝ) : HasDerivAt (fun t : ℝ => f (p+t • v,a x)) (g (p+r • v,a x)) r := by
    have hu : HasDerivAt (fun t : ℝ => (p+t • v, a x)) (v,0) r := by
      simpa using (((hasDerivAt_id' r).smul_const v).const_add p).prodMk (hasDerivAt_const r (a x))
    rw [show g (p+r • v,a x) = _ from D_eq hf (v,0) _]
    exact (hf.differentiable (by simp) _).hasFDerivAt.comp_hasDerivAt r hu
  obtain ⟨C,hC⟩ := (isCompact_closedBall (0 : A) b).exists_bound_of_continuousOn
    (f := fun y => f (p + (0:ℝ) • v, y)) (hf.continuous.comp (continuous_const.prodMk continuous_id)).continuousOn
  have hi : Integrable (fun x => f (p + (0:ℝ) • v, a x)) μ :=
    Integrable.mono' (integrable_const C) (hm 0) (hb.mono fun x hx => hC (a x) (by simpa using hx))
  obtain ⟨C',hC'⟩ := ((isCompact_closedBall (0 : ℝ) 1).prod (isCompact_closedBall (0 : A) b))
    |>.exists_bound_of_continuousOn
    (f := fun w => g (p + w.1 • v, w.2)) (hc.comp (by fun_prop)).continuousOn
  have hd' := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (F := fun r x => f (p+r • v, a x)) (F' := fun r x => g (p+r • v,a x))
    (μ := μ) (closedBall_mem_nhds (0 : ℝ) one_pos) (Eventually.of_forall hm) hi
    (by simpa using hm') (hb.mono fun x hx r hr => hC' (r,a x) ⟨hr,by simpa using hx⟩)
    (integrable_const C') (ae_of_all _ fun x r _ => hd x r)
  simpa [D, lineDeriv, g] using hd'.2.deriv

/-- Differentiate with the data frozen. No derivative bounds are needed beyond compactness. -/
lemma mixed_integral {f : E × A → ℝ} (hf : ContDiff ℝ ∞ f) (ha : Measurable a)
    (hb : ∀ᵐ x ∂μ, ‖a x‖ ≤ b) (vs : List E) (p : E) :
    mixed vs (fun q => ∫ x, f (q,a x) ∂μ) p =
      ∫ x, mixed (vs.map fun v => (v,(0 : A))) f (p,a x) ∂μ := by
  induction vs generalizing f with
  | nil => rfl
  | cons v vs ih =>
    rw [mixed, show D v (fun q => ∫ x, f (q,a x) ∂μ) = _ from funext (D_integral hf ha hb v)]
    exact ih (smooth_D hf _)

/-- Convergence of mixed parameter derivatives from a.e. convergence of the data alone. -/
lemma mixed_tendsto {a' : ℕ → X → A} {f : E × A → ℝ} (hf : ContDiff ℝ ∞ f) (ha : Measurable a)
    (ha' : ∀ m, Measurable (a' m)) (hb : ∀ᵐ x ∂μ, ‖a x‖ ≤ b) (hb' : ∀ m, ∀ᵐ x ∂μ, ‖a' m x‖ ≤ b)
    (ht : ∀ᵐ x ∂μ, Tendsto (fun m => a' m x) atTop (𝓝 (a x))) (vs : List E) (p : E) :
    Tendsto (fun m => mixed vs (fun q => ∫ x, f (q,a' m x) ∂μ) p) atTop
      (𝓝 (mixed vs (fun q => ∫ x, f (q,a x) ∂μ) p)) := by
  simp_rw [mixed_integral hf ha hb, fun m => mixed_integral hf (ha' m) (hb' m) vs p]
  let g := fun y : A => mixed (vs.map fun v => (v,(0 : A))) f (p,y)
  have hc : Continuous g := (smooth_mixed hf _).continuous.comp (continuous_const.prodMk continuous_id)
  obtain ⟨C,hC⟩ := (isCompact_closedBall (0 : A) b).exists_bound_of_continuousOn hc.continuousOn
  exact tendsto_integral_of_dominated_convergence (fun _ => C)
    (fun m => (hc.measurable.comp (ha' m)).aestronglyMeasurable)
    (integrable_const C) (fun m => (hb' m).mono fun x hx => hC (a' m x) (by simpa using hx))
    (ht.mono fun x hx => (hc.tendsto _).comp hx)

end TensorEngine.DyckTracking.PathJet
