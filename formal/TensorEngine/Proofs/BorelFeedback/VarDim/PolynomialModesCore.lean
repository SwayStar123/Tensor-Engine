import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Order.Group.Lattice

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

variable {ι : Type*} {Ω : ι → Type*} [∀ i, MeasurableSpace (Ω i)]
  {μ : ∀ i, Measure (Ω i)} [∀ i, IsProbabilityMeasure (μ i)]
  {Z : ∀ i, Ω i → ℝ} {F : Filter ι}

/-- Uniform integer moments also bound every nonnegative real absolute power. -/
lemma moments_real_of_nat (hZ : ∀ i, Measurable (Z i))
    (h : ∀ q : ℕ, ∃ A : ℝ, 0 ≤ A ∧ ∀ i,
      Integrable (fun w => |Z i w|^q) (μ i) ∧ (∫ w, |Z i w|^q ∂μ i) ≤ A)
    {r : ℝ} (hr : 0 ≤ r) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ i, Integrable (fun w => |Z i w|^r) (μ i) ∧
      (∫ w, |Z i w|^r ∂μ i) ≤ A := by
  obtain ⟨q,hq⟩ := exists_nat_gt r
  obtain ⟨A,hA,h⟩ := h q
  refine ⟨1+A,by positivity,fun i => ?_⟩
  have hy (w : Ω i) : |Z i w|^r ≤ 1+|Z i w|^q := by
    by_cases hw : |Z i w| ≤ 1
    · exact (Real.rpow_le_one (abs_nonneg _) hw hr).trans (le_add_of_nonneg_right (by positivity))
    · exact ((Real.rpow_le_rpow_of_exponent_le (le_of_not_ge hw) hq.le).trans_eq
        (Real.rpow_natCast _ _)).trans (le_add_of_nonneg_left zero_le_one)
  have hI : Integrable (fun w => |Z i w|^r) (μ i) := by
    refine ((integrable_const 1).add (h i).1).mono' (by fun_prop) (ae_of_all _ fun w => ?_)
    rw [Real.norm_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
    exact hy w
  refine ⟨hI,(integral_mono hI ((integrable_const 1).add (h i).1) hy).trans ?_⟩
  rw [integral_add' (integrable_const _) (h i).1]
  simpa using (h i).2

/-- Real Lʳ convergence holds along any filter: the small, middle and large
    error regions use the tolerance, tail, and uniform higher moment respectively. -/
lemma real_moments_of_tails (hZ : ∀ i, Measurable (Z i))
    (hMom : ∀ q : ℕ, ∃ A : ℝ, 0 ≤ A ∧ ∀ i, Integrable (fun w => |Z i w|^q) (μ i) ∧
      (∫ w, |Z i w|^q ∂μ i) ≤ A)
    (hTail : ∀ δ > (0 : ℝ), Tendsto (fun i => μ i {w | δ ≤ |Z i w|}) F (𝓝 0))
    {r : ℝ} (hr : 1 ≤ r) :
    Tendsto (fun i => ∫ w, |Z i w|^r ∂μ i) F (𝓝 0) := by
  have hr₀ : 0 ≤ r := zero_le_one.trans hr
  obtain ⟨A,hA,hA'⟩ := moments_real_of_nat hZ hMom (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hr₀)
  obtain ⟨B,hB,hB'⟩ := moments_real_of_nat hZ hMom hr₀
  refine tendsto_order.2 ⟨fun a ha => Eventually.of_forall fun i =>
    ha.trans_le (integral_nonneg fun _ => Real.rpow_nonneg (abs_nonneg _) _),?_⟩
  intro ε hε
  let δ := min 1 (ε/4)
  have hδ : 0 < δ := lt_min one_pos (by positivity)
  have hδ' : δ^r ≤ ε/4 := by
    refine ((Real.rpow_le_rpow_of_exponent_ge hδ (min_le_left _ _) hr).trans_eq (Real.rpow_one _)).trans ?_
    exact min_le_right _ _
  let T := 1+4*A/ε
  have hT : 1 ≤ T := by dsimp [T]; linarith [div_nonneg (by positivity : 0 ≤ 4*A) hε.le]
  have hTr : 0 < T^r := Real.rpow_pos_of_pos (zero_lt_one.trans_le hT) _
  have hTr' : T ≤ T^r := (Real.rpow_one T).symm.le.trans (Real.rpow_le_rpow_of_exponent_le hT hr)
  have hLarge : A/T^r ≤ ε/4 := by
    rw [div_le_iff₀ hTr]
    have h := mul_le_mul_of_nonneg_left hTr' (show 0 ≤ ε/4 by positivity)
    have he : ε/4*T = ε/4+A := by
      dsimp only [T]
      field_simp [hε.ne']
    linarith
  let E (i : ι) := {w : Ω i | δ ≤ |Z i w|}
  have he : Tendsto (fun i => (μ i).real (E i)) F (𝓝 0) := by
    have ht : Tendsto ENNReal.toReal (𝓝 0) (𝓝 (0 : ℝ)) := by
      rw [← ENNReal.toReal_zero]
      exact (ENNReal.continuousAt_toReal ENNReal.zero_ne_top).tendsto
    exact ht.comp (hTail δ hδ)
  filter_upwards [(tendsto_order.1 (by simpa only [mul_zero] using he.const_mul (T^r) :
    Tendsto (fun i => T^r*(μ i).real (E i)) F (𝓝 0))).2 (ε/4) (by positivity)] with i hi
  have hE : MeasurableSet (E i) := measurableSet_le measurable_const (hZ i).abs
  have hPoint (w : Ω i) :
      |Z i w|^r ≤ δ^r + (E i).indicator (fun _ => T^r) w + (T^r)⁻¹*|Z i w|^(2*r) := by
    by_cases hw : w ∈ E i
    · rw [Set.indicator_of_mem hw]
      by_cases hp : |Z i w| ≤ T
      · have hp' := Real.rpow_le_rpow (abs_nonneg (Z i w)) hp hr₀
        linarith [Real.rpow_nonneg hδ.le r,
          mul_nonneg (inv_nonneg.2 hTr.le) (Real.rpow_nonneg (abs_nonneg (Z i w)) (2*r))]
      · have hp' : T^r ≤ |Z i w|^r := Real.rpow_le_rpow (zero_le_one.trans hT) (le_of_not_ge hp) hr₀
        have hq : |Z i w|^r ≤ (T^r)⁻¹*|Z i w|^(2*r) := by
          rw [← div_eq_inv_mul,le_div_iff₀ hTr,show 2*r = r+r by ring,Real.rpow_add' (abs_nonneg _) (by linarith)]
          exact mul_le_mul_of_nonneg_left hp' (Real.rpow_nonneg (abs_nonneg _) _)
        linarith [Real.rpow_nonneg hδ.le r]
    · rw [Set.indicator_of_notMem hw,add_zero]
      exact (Real.rpow_le_rpow (abs_nonneg _) (le_of_not_ge hw) hr₀).trans
        (le_add_of_nonneg_right (by positivity))
  have hP : Integrable (fun w => δ^r+(E i).indicator (fun _ => T^r) w+(T^r)⁻¹*|Z i w|^(2*r)) (μ i) :=
    ((integrable_const _).add ((integrable_const _).indicator hE)).add ((hA' i).1.const_mul _)
  refine (integral_mono (hB' i).1 hP hPoint).trans_lt ?_
  have hMid : Integrable (fun w => δ^r+(E i).indicator (fun _ => T^r) w) (μ i) :=
    (integrable_const _).add ((integrable_const _).indicator hE)
  rw [integral_add hMid ((hA' i).1.const_mul _),
    integral_add (integrable_const _) ((integrable_const _).indicator hE),
    integral_indicator hE, setIntegral_const, smul_eq_mul, mul_comm ((μ i).real (E i)), integral_const_mul]
  have hc : (∫ _ : Ω i, δ^r ∂μ i) = δ^r := by simp
  rw [hc]
  have hh := mul_le_mul_of_nonneg_left (hA' i).2 (inv_nonneg.2 hTr.le)
  rw [div_eq_inv_mul] at hLarge
  linarith

end TensorEngine.BorelFeedback.VarDim
