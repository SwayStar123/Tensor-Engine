/- Absolute continuity survives centring and projection. Only the test parameter is differentiated. -/
import TensorEngine.Proofs.DyckTracking.Cube
import TensorEngine.Proofs.DyckTracking.Projected

open MeasureTheory ProbabilityTheory Set Filter Matrix Real

noncomputable section

namespace TensorEngine.DyckTracking

open Programs Programs.Measurable

variable {p n : ℕ}

local notation "γ" => gaussianReal 0 1
local notation "U" => (volume.restrict (Ioc (0 : ℝ) 1))

/-- A family with a common pointwise majorant for the value and each mixed partial. -/
structure Family (F : ℝ → Jet p) (E : ℝ → ℝ) : Prop where
  meas : ∀ a, Measurable fun z : ℝ × Param p => F z.1 a z.2
  ac : ∀ y, Along acPair (F y)
  bound : ∀ y a x, inside x → |F y a x| ≤ E y

variable {F : ℝ → Jet p} {E : ℝ → ℝ}

lemma Family.section_meas (h : Family F E) (a x) : Measurable fun y => F y a x :=
  (h.meas a).comp (measurable_id.prodMk measurable_const)

lemma Family.nonneg (h : Family F E) (y) : 0 ≤ E y :=
  (abs_nonneg _).trans (h.bound y (base p) _ inside_zero)

lemma Family.integrable (h : Family F E) (he : Integrable E γ) (a) {x} (hx : inside x) :
    Integrable (fun y => F y a x) γ :=
  he.mono' (h.section_meas a x).aestronglyMeasurable
    (Eventually.of_forall fun y => (norm_eq_abs _).trans_le (h.bound y a x hx))

lemma Family.slice {F : ℝ → Jet (p+1)} (h : Family F E) {b t} (ht : t ∈ Icc (0 : ℝ) 1)
    (hc : b = false → t = 0) : Family (fun y => slice (F y) b t) E where
  meas a := (h.meas (front b a)).comp (measurable_fst.prodMk (measurable_front measurable_const measurable_snd))
  ac y := by
    have hu := h.ac y
    rw [Along] at hu
    cases b
    · rw [hc rfl]
      exact hu.2.1
    · exact hu.2.2 t ht
  bound y a x hx := h.bound y _ _ (inside_front ht hx)

/-- Fubini for the centred row on one parameter axis. -/
private lemma axis_center {F : ℝ → Jet (p+1)} (h : Family F E) (he : Integrable E γ)
    {x : Param p} (hx : inside x) (y : ℝ) :
    primitive (fun t => slice (F y) false t (base p) x - ∫ z, slice (F z) false t (base p) x ∂γ)
      (fun t => slice (F y) true t (base p) x - ∫ z, slice (F z) true t (base p) x ∂γ) := by
  let f := fun z t => slice (F z) false t (base p) x
  let g := fun z t => slice (F z) true t (base p) x
  have hp (z) : primitive (f z) (g z) := by
    have H := h.ac z
    rw [Along] at H
    exact (H.1 x hx).primitive
  have hi {t} (ht : t ∈ Icc (0 : ℝ) 1) : Integrable (fun z => f z t) γ :=
    h.integrable he _ (inside_front ht hx)
  have hg (t : ℝ) (ht : t ≤ 1) :
      Integrable (Function.uncurry g) ((γ).prod (volume.restrict (Ioc 0 t))) := by
    have hm : Measurable (Function.uncurry g) :=
      (h.meas (front true (base p))).comp (measurable_fst.prodMk (measurable_front measurable_snd measurable_const))
    refine (he.comp_fst _).mono' hm.aestronglyMeasurable ?_
    filter_upwards [Measure.quasiMeasurePreserving_snd.ae (ae_restrict_mem measurableSet_Ioc)] with z hz
    rw [norm_eq_abs]
    exact h.bound z.1 _ _ (inside_front ⟨hz.1.le, hz.2.trans ht⟩ hx)
  refine ⟨(hp y).1.sub (hg 1 le_rfl).integral_prod_right, ?_⟩
  intro t ht
  change (f y t - ∫ z, f z t ∂γ) - (f y 0 - ∫ z, f z 0 ∂γ) = ∫ s in Ioc 0 t, g y s - ∫ z, g z s ∂γ
  rw [sub_sub_sub_comm, (hp y).2 t ht, ← integral_sub (hi ht) (hi ⟨le_rfl, zero_le_one⟩),
    integral_sub (g := fun s => ∫ z, g z s ∂γ) (IntegrableOn.mono_set (hp y).1 (Ioc_subset_Ioc_right ht.2))
      (hg t ht.2).integral_prod_right,
    ← integral_integral_swap (hg t ht.2)]
  exact congrArg (_ - ·) (integral_congr_ae (Eventually.of_forall fun z => (hp z).2 t ht))

variable {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ} (P : Matrix (Fin n) (Fin n) ℝ)

def fieldAvg (P : Matrix (Fin n) (Fin n) ℝ) (G : Fin n → ℝ → Jet p) (e : Fin n → ℝ) : Jet p :=
  fun a x => deviation P (fun i y => G i y a x) e

lemma fieldAvg_meas (h : ∀ i, Family (G i) (D i)) (a : Mask p) :
    Measurable fun z : (Fin n → ℝ) × Param p => fieldAvg P G z.1 a z.2 := by
  refine measurable_const.mul (Finset.measurable_sum _ fun i _ => Measurable.sub ?_ ?_)
  · exact ((h i).meas a).comp (((measurable_coord i).comp
      ((measurable_innovation P).comp measurable_fst)).prodMk measurable_snd)
  · exact ((h i).meas a).stronglyMeasurable.integral_prod_left'.measurable.comp measurable_snd

lemma fieldAvg_primitive (h : ∀ i, Family (G i) (D i)) (he : ∀ i, Integrable (D i) γ)
    (e : Fin n → ℝ) : Along primitive (fieldAvg P G e) := by
  induction p with
  | zero => trivial
  | succ p ih =>
    rw [Along]
    refine ⟨fun x hx => ?_, ih (G := fun i y => slice (G i y) false 0)
      (fun i => (h i).slice ⟨le_rfl, zero_le_one⟩ (fun _ => rfl)), fun t ht =>
      ih (G := fun i y => slice (G i y) true t) (fun i => (h i).slice ht (by simp))⟩
    have H (i) := axis_center (h i) (he i) hx ((projStd P *ᵥ e) i)
    refine ⟨(integrable_finsetSum _ fun i _ => (H i).1).const_mul _, ?_⟩
    intro t ht
    simp only [slice, fieldAvg, deviation, ← mul_sub, ← Finset.sum_sub_distrib, integral_const_mul]
    unfold slice at H
    rw [integral_finsetSum _ fun i _ => IntegrableOn.mono_set (H i).1 (Ioc_subset_Ioc_right ht.2)]
    exact congrArg (_ * ·) (Finset.sum_congr rfl fun i _ => (H i).2 t ht)

private lemma zero_jet (p : ℕ) : Along acPair (fun _ _ => 0 : Jet p) := by
  induction p with
  | zero => trivial
  | succ p ih =>
    rw [Along]
    refine ⟨fun _ _ => ?_, ih, fun _ _ => ih⟩
    change acPair (fun _ => 0) (fun _ => 0)
    refine ⟨(LipschitzWith.const (0 : ℝ)).lipschitzOnWith.absolutelyContinuousOnInterval, ?_⟩
    simp

/-- Truncating by a row event leaves every parameter derivative on the same event. -/
lemma Family.indicator (h : Family F E) {s : Set ℝ} (hs : MeasurableSet s) :
    Family (s.indicator F) (s.indicator E) where
  meas a := by
    have H := (h.meas a).indicator (measurable_fst hs)
    convert H using 1
    ext z
    by_cases hz : z.1 ∈ s <;> simp [hz]
  ac y := by
    by_cases hy : y ∈ s
    · rw [indicator_of_mem hy]
      exact h.ac y
    · rw [indicator_of_notMem hy]
      exact zero_jet _
  bound y a x hx := by
    by_cases hy : y ∈ s
    · rw [indicator_of_mem hy, indicator_of_mem hy]
      exact h.bound y a x hx
    · simp [hy]

end TensorEngine.DyckTracking
