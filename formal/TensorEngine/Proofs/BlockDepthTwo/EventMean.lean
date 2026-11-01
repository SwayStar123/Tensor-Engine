/- Turning a signed good-event bound into a mean bound with an explicit L² tail term. -/
import TensorEngine.Proofs.DepthRay.OneStepODE

open MeasureTheory

noncomputable section

namespace TensorEngine.BlockDepthTwo

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

lemma integral_abs_indicator_le {f : Ω → ℝ} (hf : MemLp f 2 μ)
    {s : Set Ω} (hs : MeasurableSet s) :
    (∫ x, s.indicator (fun x => |f x|) x ∂μ) ≤
      Real.sqrt (∫ x, f x ^ 2 ∂μ) * Real.sqrt (μ.real s) := by
  have hi : MemLp (s.indicator (fun _ : Ω => (1 : ℝ))) 2 μ := (memLp_const 1).indicator hs
  have h := DepthRay.integral_mul_le_sqrt hf.abs hi
  change (∫ x, |f x| * s.indicator (fun _ : Ω => (1 : ℝ)) x ∂μ) ≤
    Real.sqrt (∫ x, |f x| ^ 2 ∂μ) *
      Real.sqrt (∫ x, s.indicator (fun _ : Ω => (1 : ℝ)) x ^ 2 ∂μ) at h
  have he : (fun x => |f x| * s.indicator (fun _ : Ω => (1 : ℝ)) x) =
      s.indicator (fun x => |f x|) := by
    funext x
    by_cases hx : x ∈ s <;> simp [Set.indicator_of_mem, Set.indicator_of_notMem, hx]
  have hsq : (fun x => s.indicator (fun _ : Ω => (1 : ℝ)) x ^ 2) =
      s.indicator (fun _ : Ω => (1 : ℝ)) := by
    funext x
    by_cases hx : x ∈ s <;> simp [Set.indicator_of_mem, Set.indicator_of_notMem, hx]
  simpa only [he, hsq, sq_abs, integral_indicator_const (1 : ℝ) hs, smul_eq_mul, mul_one] using h

/-- The exceptional operator event is paid for using an actual second moment, not discarded. -/
theorem integral_le_of_signed_event {f : Ω → ℝ} (hf : MemLp f 2 μ)
    {E O : Set Ω} (hE : MeasurableSet E) (hO : MeasurableSet O)
    {m C : ℝ} (hC : 0 ≤ C)
    (hgood : ∀ x ∈ E, f x ≤ -m) (hbound : ∀ x ∈ O, |f x| ≤ C) :
    (∫ x, f x ∂μ) ≤ -m + (m + C) * μ.real Eᶜ +
      Real.sqrt (∫ x, f x ^ 2 ∂μ) * Real.sqrt (μ.real Oᶜ) := by
  let g : Ω → ℝ := fun x => -m + Eᶜ.indicator (fun _ => m + C) x +
    Oᶜ.indicator (fun x => |f x|) x
  have hfi : Integrable f μ := hf.integrable (by norm_num)
  have hgi : Integrable g μ :=
    ((integrable_const (-m)).add ((integrable_const (m + C)).indicator hE.compl)).add
      (hfi.abs.indicator hO.compl)
  have hpoint : ∀ x, f x ≤ g x := by
    intro x
    by_cases he : x ∈ E
    · have hbase := hgood x he
      by_cases ho : x ∈ O <;> simp [g, he, ho] <;> linarith [abs_nonneg (f x)]
    · by_cases ho : x ∈ O
      · have hb := (le_abs_self (f x)).trans (hbound x ho)
        simp [g, he, ho]
        linarith
      · simp [g, he, ho]
        linarith [le_abs_self (f x)]
  have h := integral_mono hfi hgi hpoint
  have heval : (∫ x, g x ∂μ) = -m + (m + C) * μ.real Eᶜ +
      ∫ x, Oᶜ.indicator (fun x => |f x|) x ∂μ := by
    simp [g, integral_add, integrable_const, Integrable.indicator,
      hE.compl, hO.compl, hfi.abs, mul_comm]
  rw [heval] at h
  exact h.trans (add_le_add le_rfl (integral_abs_indicator_le hf hO.compl))

#print axioms integral_le_of_signed_event

end TensorEngine.BlockDepthTwo
