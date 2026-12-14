/- A common strictly positive density minorant replaces subsequence compactness and Scheffé in P479 Lemma 2. -/
import TensorEngine.Proofs.DyckTracking.Kernel

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k d : ℕ} {V S l : ℝ} {μ : ι → Measure (Row k)} {ν : ι → Measure (Row (k+1))}
variable {m : ι → Row k → ℝ} {s : ι → ℝ} {b : ι → ℕ → ℝ}

local notation "γ" => gaussianReal 0 1

/-- Uniform integrability of polynomial envelopes and uniform separation of non-null positive tests. -/
structure RegularLaws (μ : ι → Measure (Row k)) : Prop where
  poly : ∀ i, PolyMoments (μ i)
  moments : ∀ p : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ i, ∫ u, (1 + ‖u‖)^p ∂μ i ≤ B
  lower : ∀ f : Row k → ℝ, Measurable f → PolyBounded f → 0 ≤ f →
    (∃ i, 0 < ∫ u, f u ∂μ i) → ∃ δ : ℝ, 0 < δ ∧ ∀ i, δ ≤ ∫ u, f u ∂μ i

def extend (m : Row k → ℝ) (s : ℝ) (z : Row k × ℝ) := append z.1 (m z.1 + s*z.2)

/-- A family of Gaussian transitions with a common zero pattern. -/
structure Transition (μ : ι → Measure (Row k)) (ν : ι → Measure (Row (k+1))) (V : ℝ) (d : ℕ) (l S : ℝ)
    (b : ι → ℕ → ℝ) (m : ι → Row k → ℝ) (s : ι → ℝ) : Prop where
  channel : ∀ i, Channel V d l S (b i) (m i) (s i)
  live : (∀ i, 0 < s i) ∨ ∀ i, s i = 0
  next : ∀ i, ν i = ((μ i).prod γ).map (extend (m i) (s i))
  poly : ∀ i, PolyMoments (ν i)

variable (H : Transition μ ν V d l S b m s) [∀ i, IsProbabilityMeasure (μ i)]
include H

lemma Transition.integral (i : ι) {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f) :
    ∫ u, f u ∂ν i = ∫ u, kernel (m i) (s i) f u ∂μ i := by
  have hm : Measurable (extend (m i) (s i)) := (measurable_snoc _).comp
    (measurable_fst.prodMk (((H.channel i).meas.comp measurable_fst).add (measurable_const.mul measurable_snd)))
  have hi := (H.poly i).integrable hf.aestronglyMeasurable hg
  rw [H.next] at hi ⊢
  rw [integral_map hm.aemeasurable hf.aestronglyMeasurable]
  exact integral_prod _ ((integrable_map_measure hf.aestronglyMeasurable hm.aemeasurable).mp hi)

omit H in
private def minor (V : ℝ) (d : ℕ) (l S : ℝ) (u : Row k) (y : ℝ) : ℝ :=
  (√(2 * π) * S)⁻¹ * exp (-(|y| + V * (1 + ‖u‖)^d)^2 / (2 * l^2))

omit H in
private lemma minor_le {m : Row k → ℝ} {s : ℝ} {b : ℕ → ℝ} (h : Channel V d l S b m s)
    (hs : 0 < s) (u : Row k) (y : ℝ) : minor V d l S u y ≤ gaussDens (m u) s y := by
  have hl := h.low
  have hls : l ≤ s := h.branch.resolve_right fun he => hs.ne' he.1
  have hS := hs.trans_le h.high
  unfold minor gaussDens
  refine mul_le_mul ((inv_le_inv₀ (by positivity) (by positivity)).mpr ?_) (exp_le_exp.mpr ?_)
    (exp_pos _).le (by positivity)
  · exact mul_le_mul_of_nonneg_left h.high (sqrt_nonneg _)
  · rw [neg_div, neg_div, neg_le_neg_iff]
    refine div_le_div₀ (sq_nonneg _) (sq_le_sq.mpr ?_) (by positivity) ?_
    · exact (abs_sub _ _).trans ((add_le_add le_rfl (h.growth u)).trans (le_abs_self _))
    · gcongr

omit [∀ i, IsProbabilityMeasure (μ i)] in
private lemma common_test {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f) (hn : 0 ≤ f)
    (i₀ : ι) :
    ∃ g : Row k → ℝ, Measurable g ∧ 0 ≤ g ∧
      (∀ i u, g u ≤ kernel (m i) (s i) f u) ∧ (∀ u, g u = 0 → kernel (m i₀) (s i₀) f u = 0) := by
  rcases H.live with ha | ha
  · let G := fun u : Row k => fun y => minor V d l S u y * f (append u y)
    let D := fun i u y => gaussDens (m i u) (s i) y * f (append u y)
    have hm : Measurable (Function.uncurry G) := by
      refine Measurable.mul ?_ (hf.comp (measurable_snoc _))
      unfold minor
      fun_prop
    have hl := (H.channel i₀).low
    have hS := (ha i₀).trans_le (H.channel i₀).high
    have hpos (u : Row k) (y) : 0 < minor V d l S u y := by
      unfold minor
      positivity
    have hn' (u : Row k) : 0 ≤ G u := fun y => mul_nonneg (hpos u y).le (hn _)
    have hle (i u) : G u ≤ D i u :=
      fun y => mul_le_mul_of_nonneg_right (minor_le (H.channel i) (ha i) u y) (hn _)
    have hfm (u : Row k) : Measurable fun y => f (append u y) :=
      hf.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id))
    have hi (i u) : Integrable (D i u) :=
      integrable_gaussDens_mul (ha i) _ (hfm u) (fiber_integrable hf hg _ _ _)
    have he (i u) : kernel (m i) (s i) f u = ∫ y, D i u y :=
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
  · have he (i u) : kernel (m i) (s i) f u = f (append u 0) := by
      have hm := ((H.channel i).branch.resolve_left
        (not_le_of_gt (show s i < l from (ha i).trans_lt (H.channel i).low))).2
      simp [kernel, hm, ha]
    exact ⟨_, kernel_meas (H.channel i₀).meas _ hf, fun u =>
      (hn _).trans_eq (he i₀ u).symm, fun i u => (he i₀ u).trans_le (he i u).symm.le, fun _ => id⟩

/-- Uniform moments and positive lower bounds propagate along a bounded Gaussian transition. -/
lemma Transition.regular (hμ : RegularLaws μ) : RegularLaws ν := by
  refine ⟨H.poly, fun p => ?_, fun f hf hg hn hp => ?_⟩
  · obtain ⟨B,hB,hb⟩ := hμ.moments (d*p)
    let f := fun u : Row (k+1) => (1 + ‖u‖)^p
    have hu (u) : |f u| ≤ 1 * (1 + ‖u‖)^p := by
      unfold f
      rw [abs_of_nonneg (by positivity), one_mul]
    refine ⟨|kernelCost V S p| * B, by positivity, fun i => ?_⟩
    rw [H.integral i (f := f) (by
      unfold f
      fun_prop) ⟨1,p,hu⟩]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (hb i) (abs_nonneg _))
    rw [← integral_const_mul]
    refine integral_mono_of_nonneg (ae_of_all _ fun u => integral_nonneg fun _ => by positivity)
      (((hμ.poly i) (d*p)).const_mul _) (ae_of_all _ fun u => ?_)
    refine (le_abs_self _).trans (((H.channel i).growth_kernel zero_le_one hu u).trans ?_)
    rw [one_mul]
    exact mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity)
  · obtain ⟨j,hj⟩ := hp
    obtain ⟨g,hm,hn',hle,hz⟩ := common_test H hf hg hn j
    obtain ⟨A,hA,p,hu⟩ := hg.exists_nonneg
    have hpg : PolyBounded g := by
      refine ⟨A * kernelCost V S p, d*p, fun u => ?_⟩
      rw [abs_of_nonneg (hn' _)]
      exact (hle j u).trans ((le_abs_self _).trans ((H.channel j).growth_kernel hA hu _))
    have hj' : 0 < ∫ u, g u ∂μ j := by
      refine (integral_nonneg hn').lt_of_ne fun he => ?_
      have he' := (integral_eq_zero_iff_of_nonneg hn'
        ((hμ.poly j).integrable hm.aestronglyMeasurable hpg)).mp he.symm
      rw [H.integral j hf hg] at hj
      exact hj.ne' ((integral_congr_ae (g := fun _ => 0) (he'.mono fun u => hz u)).trans (by simp))
    obtain ⟨δ,hδ,hl⟩ := hμ.lower g hm hpg hn' ⟨j,hj'⟩
    refine ⟨δ,hδ,fun i => ?_⟩
    rw [H.integral i hf hg]
    exact (hl i).trans (integral_mono_of_nonneg (ae_of_all _ hn')
      ((hμ.poly i).integrable (kernel_meas (H.channel i).meas _ hf).aestronglyMeasurable
        ⟨_,_,(H.channel i).growth_kernel hA hu⟩) (ae_of_all _ (hle i)))

end TensorEngine.DyckTracking
