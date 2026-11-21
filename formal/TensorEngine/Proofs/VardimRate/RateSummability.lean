import Mathlib.Topology.Algebra.InfiniteSum.ENNReal
import TensorEngine.Proofs.VardimRate.Defs

open scoped ENNReal

namespace TensorEngine.VardimReal

/-- A finite rate constant preserves summability of the weights. -/
theorem tsum_ne_top_of_mul_bound {ι : Type*} {bad weight : ι → ℝ≥0∞} {K : ℝ≥0∞}
    (hK : K ≠ ∞) (hs : (∑' i, weight i) ≠ ∞) (hbound : ∀ i, bad i ≤ K * weight i) :
    (∑' i, bad i) ≠ ∞ := by
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum hbound)
  rw [ENNReal.tsum_mul_left]
  exact ENNReal.mul_ne_top hK hs

/-- Sum a uniform profile bound along a schedule, counting each repetition separately. -/
theorem ProfileBound.tsum_ne_top {C : Type} [Fintype C] [Nonempty C] {s : ℕ}
    {bad : (C → ℕ) → ℝ≥0∞} (hb : ProfileBound s bad) (n : ℕ → C → ℕ)
    (hn : ∀ m b, 0 < n m b) (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) :
    (∑' m, bad (n m)) ≠ ∞ := by
  obtain ⟨K, hK⟩ := hb
  exact tsum_ne_top_of_mul_bound (K := (K : ℝ≥0∞)) ENNReal.coe_ne_top hs (fun m => hK (n m) (hn m))

end TensorEngine.VardimReal
