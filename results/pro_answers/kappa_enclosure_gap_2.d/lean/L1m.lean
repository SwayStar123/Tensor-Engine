import Mathlib

open MeasureTheory

/-- Cauchy-Schwarz for a signed `g` against a nonnegative `h`, both in L². -/
private theorem integral_mul_le_sqrt {α : Type*} [MeasurableSpace α] {P : Measure α}
    {g h : α → ℝ} (hg : MemLp g 2 P) (hh : MemLp h 2 P) (h0 : ∀ x, 0 ≤ h x) :
    ∫ x, g x * h x ∂P ≤ Real.sqrt (∫ x, g x ^ 2 ∂P) * Real.sqrt (∫ x, h x ^ 2 ∂P) := by
  have hga : MemLp (fun x => |g x|) 2 P := hg.abs
  have key := integral_mul_le_Lp_mul_Lq_of_nonneg (μ := P) (p := 2) (q := 2)
    Real.HolderConjugate.two_two (Filter.Eventually.of_forall fun x => abs_nonneg (g x))
    (Filter.Eventually.of_forall h0) (by simpa using hga) (by simpa using hh)
  have e : ∀ u : ℝ, u ^ (2 : ℝ) = u ^ 2 := fun u => by norm_cast
  simp_rw [e, sq_abs] at key
  calc ∫ x, g x * h x ∂P ≤ ∫ x, |g x| * h x ∂P := by
        refine integral_mono (hg.integrable_mul hh) (hga.integrable_mul hh) fun x => ?_
        exact mul_le_mul_of_nonneg_right (le_abs_self _) (h0 x)
    _ ≤ _ := by
        rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow]
        exact key

theorem chisq_transfer_measure {α : Type*} [MeasurableSpace α] (P : Measure α)
    [IsProbabilityMeasure P] (f : α → NNReal) (hf : Measurable f)
    (hf2 : MemLp (fun x => (f x : ℝ)) 2 P)
    (Z : α → ℝ) (hZ : MemLp Z 2 P) (hZ0 : ∀ x, 0 ≤ Z x) :
    ∫ x, Z x ∂(P.withDensity fun x => (f x : ENNReal)) ≤
      ∫ x, Z x ∂P + Real.sqrt (∫ x, ((f x : ℝ) - 1) ^ 2 ∂P) * Real.sqrt (∫ x, Z x ^ 2 ∂P) := by
  rw [integral_withDensity_eq_integral_smul hf]
  simp only [NNReal.smul_def, smul_eq_mul]
  have hc : MemLp (fun x => (f x : ℝ) - 1) 2 P := hf2.sub (memLp_const 1)
  have hi : Integrable (fun x => (f x : ℝ) * Z x) P := hf2.integrable_mul hZ
  have hZi : Integrable Z P := hZ.integrable (by norm_num)
  have e : ∫ x, (f x : ℝ) * Z x ∂P = ∫ x, Z x ∂P + ∫ x, ((f x : ℝ) - 1) * Z x ∂P := by
    have hcz : Integrable (fun x => ((f x : ℝ) - 1) * Z x) P := hc.integrable_mul hZ
    rw [← integral_add hZi hcz]
    exact integral_congr_ae (Filter.Eventually.of_forall fun x => by ring)
  rw [e]
  have := integral_mul_le_sqrt hc hZ hZ0
  linarith

#print axioms chisq_transfer_measure
