/- Markov's inequality for a nonnegative integrable function, in `ℝ≥0∞` (task 41). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Markov's inequality in `ℝ≥0∞`. -/
theorem meas_ge_le_ofReal_integral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P]
    {f : Ω → ℝ} (hf : Integrable f P) (h0 : ∀ x, 0 ≤ f x) {t : ℝ} (ht : 0 < t) :
    P {x | t ≤ f x} ≤ ENNReal.ofReal ((∫ x, f x ∂P) / t) := by
  rw [← ofReal_measureReal]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ ht, mul_comm]
  exact mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall h0) hf t

end TensorEngine.Programs.Univ
