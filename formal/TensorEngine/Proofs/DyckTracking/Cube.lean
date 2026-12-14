/- Anchored mixed-partial estimate. Carry an integrable majorant rather than assuming a measurable supremum. -/
import Mathlib.MeasureTheory.Integral.IntervalIntegral.AbsolutelyContinuousFun
import Mathlib.Analysis.Convex.Integral
import Mathlib.MeasureTheory.Integral.Prod

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

abbrev Param (p : ℕ) := Fin p → ℝ
abbrev Mask (p : ℕ) := Fin p → Bool
abbrev Jet (p : ℕ) := Mask p → Param p → ℝ

variable {p r : ℕ}

def inside (x : Param p) : Prop := ∀ j, x j ∈ Icc (0 : ℝ) 1

def front {α : Type} (a : α) (x : Fin p → α) : Fin (p + 1) → α :=
  Fin.cons (α := fun _ => α) a x

def base (p : ℕ) : Mask p := fun _ => false

lemma front_base : front false (base p) = base (p+1) := by
  funext i
  cases i using Fin.cases <;> simp [front, base]

lemma inside_front {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) {x : Param p} (hx : inside x) :
    inside (front t x) := by
  intro i
  cases i using Fin.cases
  · exact ht
  · simpa only [front, Fin.cons_succ] using hx _

lemma inside_zero : inside (0 : Param p) := fun _ => ⟨le_rfl, zero_le_one⟩

lemma measurable_front {Ω : Type} [MeasurableSpace Ω] {t : Ω → ℝ} {x : Ω → Param p}
    (ht : Measurable t) (hx : Measurable x) : Measurable fun w => front (t w) (x w) := by
  apply measurable_pi_iff.mpr
  intro i
  cases i using Fin.cases with
  | zero => exact ht
  | succ j => simpa only [front, Fin.cons_succ] using (measurable_pi_iff.mp hx j)

def slice (F : Jet (p+1)) (b : Bool) (t : ℝ) : Jet p :=
  fun a x => F (front b a) (front t x)

local notation "U" => (volume.restrict (Ioc (0 : ℝ) 1))

local instance : IsProbabilityMeasure U := ⟨by simp⟩

/-- Successive mixed partials are absolutely continuous along the next axis, with the given a.e. derivative. -/
def acPair (f g : ℝ → ℝ) : Prop :=
  AbsolutelyContinuousOnInterval f 0 1 ∧ g =ᵐ[U] deriv f

/-- Only the sections used by the anchored fundamental theorem are needed. -/
def Along (R : (ℝ → ℝ) → (ℝ → ℝ) → Prop) : {p : ℕ} → Jet p → Prop
  | 0, _ => True
  | p+1, F =>
    (∀ x : Param p, inside x → R (fun t => slice F false t (base p) x) (fun t => slice F true t (base p) x)) ∧
    Along R (slice F false 0) ∧ ∀ t ∈ Icc (0 : ℝ) 1, Along R (slice F true t)

/-- Integrated form of a one-axis derivative, stable under averaging. -/
def primitive (f g : ℝ → ℝ) : Prop :=
  Integrable g U ∧ ∀ t ∈ Icc (0 : ℝ) 1, f t - f 0 = ∫ s in Ioc 0 t, g s

lemma acPair.primitive {f g : ℝ → ℝ} (h : acPair f g) : primitive f g := by
  refine ⟨(h.1.intervalIntegrable_deriv.1).congr h.2.symm, ?_⟩
  intro t ht
  have ha := h.1.mono (show uIcc 0 t ⊆ uIcc (0 : ℝ) 1 by
    rw [uIcc_of_le ht.1, uIcc_of_le zero_le_one]
    exact Icc_subset_Icc_right ht.2)
  rw [← ha.integral_deriv_eq_sub, intervalIntegral.integral_of_le ht.1]
  exact integral_congr_ae (ae_mono (Measure.restrict_mono (Ioc_subset_Ioc_right ht.2) le_rfl) h.2.symm)

private lemma axis_bound {f g D : ℝ → ℝ} (hf : primitive f g) (hD : Integrable D U)
    (hb : ∀ᵐ s ∂U, |g s|^r ≤ D s) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    |f t|^r ≤ 2^(r-1) * (|f 0|^r + ∫ s, D s ∂U) := by
  have hi : Integrable (fun s => |g s|^r) U := hD.mono'
    (hf.1.abs.aestronglyMeasurable.pow _) (by simpa [abs_of_nonneg] using hb)
  have h1 : |f t| ≤ |f 0| + ∫ s, |g s| ∂U := by
    rw [← sub_add_cancel (f t) (f 0), hf.2 t ht, add_comm]
    exact (abs_add_le _ _).trans (add_le_add le_rfl (abs_integral_le_integral_abs.trans
      (setIntegral_mono_set hf.1.abs (Eventually.of_forall fun _ => abs_nonneg _)
        (Eventually.of_forall fun _ h => Ioc_subset_Ioc_right ht.2 h))))
  have h2 := (convexOn_pow (𝕜 := ℝ) r).map_integral_le (continuous_pow _).continuousOn
    isClosed_Ici (Eventually.of_forall fun s => abs_nonneg (g s)) hf.1.abs hi
  refine (pow_le_pow_left₀ (abs_nonneg _) h1 r).trans ((add_pow_le (abs_nonneg _)
    (integral_nonneg fun _ => abs_nonneg _) r).trans ?_)
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (h2.trans (integral_mono_ae hi hD hb))) (by positivity)

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {M : ℝ}

/-- Uniform r-th moment bounds on sections pass to the product with the unit interval. -/
private lemma section_moment {G : Ω × ℝ → ℝ} (hg : Measurable G)
    (hb : ∀ t ∈ Icc (0 : ℝ) 1, Integrable (fun w => |G (w,t)|^r) μ ∧ ∫ w, |G (w,t)|^r ∂μ ≤ M) :
    Integrable (fun z => |G z|^r) (μ.prod U) ∧ ∫ z, |G z|^r ∂μ.prod U ≤ M := by
  let H := fun z => |G z|^r
  have hh : Measurable H := (continuous_abs.measurable.comp hg).pow_const _
  have ht : ∀ᵐ t ∂U, t ∈ Icc (0 : ℝ) 1 :=
    (ae_restrict_mem measurableSet_Ioc).mono fun _ h => Ioc_subset_Icc_self h
  have hi : Integrable H (μ.prod U) := by
    refine (integrable_prod_iff' hh.aestronglyMeasurable).mpr ⟨ht.mono fun t h => (hb t h).1, ?_⟩
    refine Integrable.of_bound hh.norm.stronglyMeasurable.integral_prod_left'.aestronglyMeasurable M ?_
    filter_upwards [ht] with t h
    have hn : 0 ≤ ∫ w, |G (w,t)|^r ∂μ := integral_nonneg fun _ => by positivity
    simpa [H, abs_of_nonneg hn]
      using (hb t h).2
  refine ⟨hi, ?_⟩
  rw [integral_prod_symm _ hi]
  exact (integral_mono_ae hi.integral_prod_right (integrable_const M)
    (ht.mono fun t h => (hb t h).2)).trans_eq (by simp)

/-- Uniform moments of mixed partials give a single random majorant on the whole parameter cube. -/
theorem cube_majorant {F : Ω → Jet p}
    (hm : ∀ a, Measurable fun z : Ω × Param p => F z.1 a z.2)
    (ha : ∀ᵐ w ∂μ, Along primitive (F w))
    (hb : ∀ a x, inside x → Integrable (fun w => |F w a x|^r) μ ∧ ∫ w, |F w a x|^r ∂μ ≤ M) :
    ∃ D : Ω → ℝ, Integrable D μ ∧ (∫ w, D w ∂μ) ≤ (2^(r-1) * 2)^p * M ∧
      ∀ᵐ w ∂μ, ∀ x, inside x → |F w (base p) x|^r ≤ D w := by
  induction p generalizing Ω with
  | zero =>
    refine ⟨_, (hb (base 0) 0 inside_zero).1, by simpa using (hb (base 0) 0 inside_zero).2,
      Eventually.of_forall fun w x _ => ?_⟩
    rw [Subsingleton.elim x (0 : Param 0)]
  | succ p ih =>
    let A := fun w => slice (F w) false 0
    let B := fun z : Ω × ℝ => slice (F z.1) true z.2
    have hmA (a) : Measurable fun z : Ω × Param p => A z.1 a z.2 :=
      (hm (front false a)).comp (measurable_fst.prodMk (measurable_front measurable_const measurable_snd))
    have hmB (a) : Measurable fun z : (Ω × ℝ) × Param p => B z.1 a z.2 :=
      (hm (front true a)).comp ((measurable_fst.comp measurable_fst).prodMk
        (measurable_front (measurable_snd.comp measurable_fst) measurable_snd))
    simp only [Along] at ha
    obtain ⟨D, hi, he, hd⟩ := ih hmA (ha.mono fun _ h => h.2.1)
      (fun a x hx => hb (front false a) _ (inside_front ⟨le_rfl, zero_le_one⟩ hx))
    have haB : ∀ᵐ z ∂μ.prod U, Along primitive (B z) := by
      filter_upwards [Measure.quasiMeasurePreserving_fst.ae ha,
        Measure.quasiMeasurePreserving_snd.ae (ae_restrict_mem measurableSet_Ioc)] with z h hz
      exact h.2.2 z.2 (Ioc_subset_Icc_self hz)
    obtain ⟨E, hj, hf, hg⟩ := ih hmB haB (fun a x hx =>
      section_moment ((hmB a).comp (measurable_id.prodMk (measurable_const (a := x))))
        (fun t ht => hb (front true a) _ (inside_front ht hx)))
    refine ⟨fun w => 2^(r-1) * (D w + ∫ t, E (w,t) ∂U), (hi.add hj.integral_prod_left).const_mul _, ?_, ?_⟩
    · rw [integral_const_mul, integral_add hi hj.integral_prod_left, ← integral_prod _ hj]
      refine (mul_le_mul_of_nonneg_left (add_le_add he hf) (by positivity : (0 : ℝ) ≤ 2^(r-1))).trans_eq ?_
      ring
    · filter_upwards [ha, hd, hj.prod_right_ae, Measure.ae_ae_of_ae_prod hg] with w hw hD hE hB
      intro x hx
      let y : Param p := Fin.tail x
      have hy : inside y := fun j => hx j.succ
      have H := axis_bound (hw.1 y hy) hE (hB.mono fun _ h => h y hy) (hx 0)
      have eq : front (x 0) y = x := Fin.cons_self_tail _
      simp only [slice, front_base, eq] at H
      have h := hD y hy
      simp only [A, slice, front_base] at h
      exact H.trans (mul_le_mul_of_nonneg_left (add_le_add h le_rfl) (by positivity))

/-- Markov bound on the entire cube; no measurability of an uncountable union is required. -/
theorem cube_tail {F : Ω → Jet p}
    (hm : ∀ a, Measurable fun z : Ω × Param p => F z.1 a z.2)
    (ha : ∀ w, Along primitive (F w))
    (hb : ∀ a x, inside x → Integrable (fun w => |F w a x|^r) μ ∧ ∫ w, |F w a x|^r ∂μ ≤ M)
    {η : ℝ} (hη : 0 < η) :
    μ.real {w | ∃ x, inside x ∧ η ≤ |F w (base p) x|} ≤ (2^(r-1) * 2)^p * M / η^r := by
  obtain ⟨D, hi, he, hd⟩ := cube_majorant hm (Eventually.of_forall ha) hb
  have hn : 0 ≤ᵐ[μ] D := hd.mono fun w h => (pow_nonneg (abs_nonneg _) _).trans (h 0 inside_zero)
  have hs : {w | ∃ x, inside x ∧ η ≤ |F w (base p) x|} ≤ᵐ[μ] {w | η^r ≤ D w} := by
    filter_upwards [hd] with w hw
    rintro ⟨x, hx, h⟩
    exact (pow_le_pow_left₀ hη.le h _).trans (hw x hx)
  rw [le_div_iff₀ (by positivity), mul_comm]
  exact (mul_le_mul_of_nonneg_left (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono_ae hs))
    (pow_nonneg hη.le r)).trans ((mul_meas_ge_le_integral_of_nonneg hn hi _).trans he)

end TensorEngine.DyckTracking
