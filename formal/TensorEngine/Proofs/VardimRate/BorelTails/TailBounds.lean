import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal

open scoped ENNReal

namespace TensorEngine.VardimRate

/-- Exponential upper envelope with a real width proxy and an arbitrary exponent scale. -/
def ScaleUpper {ι : Type*} (dom : Set ι) (width : ι → ℝ) (scale : ℝ → ℝ)
    (bad : ι → ℝ≥0∞) : Prop :=
  ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ n ∈ dom,
    bad n ≤ ENNReal.ofReal (K * Real.exp (-(a * scale (width n))))

/-- Exponential lower envelope in the active width of a witness. -/
def ScaleLocalLower {ι : Type*} (width : ι → ℕ) (scale : ℝ → ℝ) (a : ℝ)
    (bad : ι → ℝ≥0∞) : Prop :=
  ∃ K > (0 : ℝ), ∃ N : ℕ, ∀ n, N ≤ width n →
    ENNReal.ofReal (K * Real.exp (-(a * scale (width n)))) ≤ bad n

/-- Remove the prefactor while preserving summability on any occurrence sequence. -/
theorem ScaleLocalLower.normalize {ι : Type*} {width : ι → ℕ} {scale : ℝ → ℝ} {a : ℝ}
    {bad : ι → ℝ≥0∞} (h : ScaleLocalLower width scale a bad)
    (hf : ∀ z, bad z ≠ ∞) (n : ℕ → ι) (hs : (∑' m, bad (n m)) ≠ ∞) :
    ∃ b : ι → ℝ≥0∞, ∃ N : ℕ, (∀ z, b z ≠ ∞) ∧ (∑' m, b (n m)) ≠ ∞ ∧
      ∀ z, N ≤ width z → ENNReal.ofReal (Real.exp (-(a * scale (width z)))) ≤ b z := by
  obtain ⟨c, hc, N, hl⟩ := h
  let C := ENNReal.ofReal c
  have hC : C ≠ 0 := (ENNReal.ofReal_pos.2 hc).ne'
  have hCtop : C ≠ ∞ := ENNReal.ofReal_ne_top
  have hCi := ENNReal.inv_ne_top.2 hC
  refine ⟨fun z => C⁻¹ * bad z, N, fun z => ENNReal.mul_ne_top hCi (hf z), ?_, ?_⟩
  · rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top hCi hs
  · intro z hz
    calc
      _ = C⁻¹ * (C * ENNReal.ofReal (Real.exp (-(a * scale (width z))))) :=
        (ENNReal.inv_mul_cancel_left hC hCtop).symm
      _ ≤ _ := mul_le_mul' le_rfl (by rw [← ENNReal.ofReal_mul hc.le]; exact hl z hz)

/-- Summability at every positive exponent constant, for power or other scales. -/
def ScaleSummable (scale : ℝ → ℝ) (w : ℕ → ℝ) : Prop :=
  ∀ a > (0 : ℝ), Summable fun n => Real.exp (-(a * scale (w n)))

end TensorEngine.VardimRate
