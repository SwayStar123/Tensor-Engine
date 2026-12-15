/- A common strictly positive density minorant gives uniform floors for positive tests on a bounded Gaussian
transition. -/
import TensorEngine.Proofs.DyckTracking.PTransition

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k p d : ℕ} {V S l : ℝ} {Vi li Si : ι → ℝ} {μ : ι → Param p → Measure (Row k)}
  {ν : ι → Param p → Measure (Row (k+1))} {M : ι → Row k → Jet p} {Sj : ι → Jet p} {b : ι → ℕ → ℝ} {x : Param p}

local notation "γ" => gaussianReal 0 1

/-- Uniform separation of non-null positive tests. -/
def Lower {ι : Type} (μ : ι → Measure (Row k)) : Prop :=
  ∀ f : Row k → ℝ, Measurable f → PolyBounded f → 0 ≤ f →
    (∃ i, 0 < ∫ u, f u ∂μ i) → ∃ δ : ℝ, 0 < δ ∧ ∀ i, δ ≤ ∫ u, f u ∂μ i

private def minor (V : ℝ) (d : ℕ) (l S : ℝ) (u : Row k) (y : ℝ) : ℝ :=
  (√(2 * π) * S)⁻¹ * exp (-(|y| + V * (1 + ‖u‖)^d)^2 / (2 * l^2))

private lemma minor_le {m : Row k → ℝ} {s : ℝ} {b : ℕ → ℝ} (h : Osc V d b m) (hl : 0 < l) (hls : l ≤ s)
    (hsS : s ≤ S) (u : Row k) (y : ℝ) : minor V d l S u y ≤ gaussDens (m u) s y := by
  have hs0 : 0 < s := hl.trans_le hls
  have hS := hs0.trans_le hsS
  unfold minor gaussDens
  refine mul_le_mul ((inv_le_inv₀ (by positivity) (by positivity)).mpr ?_) (exp_le_exp.mpr ?_)
    (exp_pos _).le (by positivity)
  · exact mul_le_mul_of_nonneg_left hsS (sqrt_nonneg _)
  · rw [neg_div, neg_div, neg_le_neg_iff]
    refine div_le_div₀ (sq_nonneg _) (sq_le_sq.mpr ?_) (by positivity) ?_
    · exact (abs_sub _ _).trans ((add_le_add le_rfl (h.growth u)).trans (le_abs_self _))
    · gcongr

section At

variable (H : PTransition μ ν d Vi li Si b M Sj) (hx : inside x) (hV : ∀ i, Vi i ≤ V) (hl0 : 0 < l)
  (hl : ∀ i, l ≤ li i) (hS : ∀ i, Si i ≤ S)
include H hx hV hS

private lemma growth_at (i : ι) {f : Row (k+1) → ℝ} {A : ℝ} {q : ℕ} (hA : 0 ≤ A)
    (hf : ∀ u, |f u| ≤ A * (1 + ‖u‖)^q) (u : Row k) :
    |kernel (meanAtP M x i) (scaleAtP Sj x i) f u| ≤ A * kernelCost V S q * (1 + ‖u‖)^(d*q) :=
  ((H.osc_at hx i).relax (hV i)).growth_kernel H.degree (H.scale_bounds hx i).1
    ((H.scale_bounds hx i).2.trans (hS i)) hA hf u

include hl0 hl in
private lemma common_test {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f) (hn : 0 ≤ f) (i₀ : ι) :
    ∃ g : Row k → ℝ, Measurable g ∧ 0 ≤ g ∧
      (∀ i u, g u ≤ kernel (meanAtP M x i) (scaleAtP Sj x i) f u) ∧
      (∀ u, g u = 0 → kernel (meanAtP M x i₀) (scaleAtP Sj x i₀) f u = 0) := by
  rcases H.live_at hx with ha | ha
  · let G := fun u : Row k => fun y => minor V d l S u y * f (append u y)
    let D := fun i u y => gaussDens (meanAtP M x i u) (scaleAtP Sj x i) y * f (append u y)
    have hm : Measurable (Function.uncurry G) := by
      refine Measurable.mul ?_ (hf.comp (measurable_snoc _))
      unfold minor
      fun_prop
    have hS0 := (ha i₀).trans_le ((H.scale_bounds hx i₀).2.trans (hS i₀))
    have hpos (u : Row k) (y) : 0 < minor V d l S u y := by
      unfold minor
      positivity
    have hn' (u : Row k) : 0 ≤ G u := fun y => mul_nonneg (hpos u y).le (hn _)
    have hle (i u) : G u ≤ D i u := fun y => mul_le_mul_of_nonneg_right
      (minor_le ((H.osc_at hx i).relax (hV i)) hl0
        (hl i |>.trans ((H.branch_at hx i).resolve_right fun he => (ha i).ne' he.1))
        ((H.scale_bounds hx i).2.trans (hS i)) u y) (hn _)
    have hfm (u : Row k) : Measurable fun y => f (append u y) :=
      hf.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id))
    have hi (i u) : Integrable (D i u) :=
      integrable_gaussDens_mul (ha i) _ (hfm u) (fiber_integrable hf hg _ _ _)
    have he (i u) : kernel (meanAtP M x i) (scaleAtP Sj x i) f u = ∫ y, D i u y :=
      integral_affine_gaussianReal (ha i) _ (hfm u)
    refine ⟨fun u => ∫ y, G u y, hm.stronglyMeasurable.integral_prod_right'.measurable,
      fun u => integral_nonneg (hn' u), fun i u => ?_, fun u hu => ?_⟩
    · rw [he]
      exact integral_mono_of_nonneg (ae_of_all _ (hn' u)) (hi i u) (ae_of_all _ (hle i u))
    · have hgu : Integrable (G u) := (hi i₀ u).mono' (hm.comp measurable_prodMk_left).aestronglyMeasurable
        (ae_of_all _ fun y => by
          rw [norm_eq_abs, abs_of_nonneg (hn' u y)]
          exact hle i₀ u y)
      have hz := (integral_eq_zero_iff_of_nonneg (hn' u) hgu).mp hu
      rw [he]
      refine (integral_congr_ae (g := fun _ => 0) ?_).trans (by simp)
      filter_upwards [hz] with y hy
      exact mul_eq_zero_of_right _ ((mul_eq_zero.mp hy).resolve_left (hpos u y).ne')
  · have he (i u) : kernel (meanAtP M x i) (scaleAtP Sj x i) f u = f (append u 0) := by
      have hm := H.mean_dead hx ha i
      unfold kernel
      rw [hm, ha i]
      simp
    exact ⟨_, kernel_meas (H.osc_at hx i₀).meas _ hf, fun u =>
      (hn _).trans_eq (he i₀ u).symm, fun i u => (he i₀ u).trans_le (he i u).symm.le, fun _ => id⟩

include hl0 hl in
/-- Positive floors propagate along a transition with uniform channel constants. -/
lemma PTransition.lower [∀ i, IsProbabilityMeasure (μ i x)] (hp : ∀ i, PolyMoments (μ i x))
    (hμ : Lower fun i => μ i x) : Lower fun i => ν i x := by
  intro f hf hg hn ⟨j,hj⟩
  obtain ⟨g,hm,hn',hle,hz⟩ := common_test H hx hV hl0 hl hS hf hg hn j
  obtain ⟨A,hA,q,hu⟩ := hg.exists_nonneg
  have hpg : PolyBounded g := by
    refine ⟨A * kernelCost V S q, d*q, fun u => ?_⟩
    rw [abs_of_nonneg (hn' _)]
    exact (hle j u).trans ((le_abs_self _).trans (growth_at H hx hV hS j hA hu _))
  have hj' : 0 < ∫ u, g u ∂μ j x := by
    refine (integral_nonneg hn').lt_of_ne fun he => ?_
    have he' := (integral_eq_zero_iff_of_nonneg hn'
      ((hp j).integrable hm.aestronglyMeasurable hpg)).mp he.symm
    rw [H.integral hx j hf hg] at hj
    exact hj.ne' ((integral_congr_ae (g := fun _ => 0) (he'.mono fun u => hz u)).trans (by simp))
  obtain ⟨δ,hδ,hl'⟩ := hμ g hm hpg hn' ⟨j,hj'⟩
  refine ⟨δ,hδ,fun i => ?_⟩
  rw [H.integral hx i hf hg]
  exact (hl' i).trans (integral_mono_of_nonneg (ae_of_all _ hn')
    ((hp i).integrable (kernel_meas (H.osc_at hx i).meas _ hf).aestronglyMeasurable
      ⟨_,_,growth_at H hx hV hS i hA hu⟩) (ae_of_all _ (hle i)))

end At

end TensorEngine.DyckTracking
