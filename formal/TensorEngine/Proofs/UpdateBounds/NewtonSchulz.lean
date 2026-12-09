/- Muon's quintic `Updates.nsPoly` (`Proofs/UpdatesBasic.lean`) peaks at 1.202369 on [0, 121/100], and its factor
   p(t)/t has no real root: every iterate from [0, 121/100] stays in [0, 1503/1250] after one step. -/
import TensorEngine.Proofs.UpdatesBasic

namespace TensorEngine.UpdateBounds

open Updates

/-- p(t)/t = 3.4445 - 4.7750 t² + 2.0315 t⁴ > 0: as a quadratic in t² its discriminant is
    4.7750² - 4 · 2.0315 · 3.4445 ≈ -5.19 < 0. -/
theorem nsFactor_pos (x : ℝ) : 0 < 3.4445 + -4.7750 * x ^ 2 + 2.0315 * x ^ 4 := by
  sorry

/-- p(t) = t · (p(t)/t) ≥ 0 for t ≥ 0. -/
theorem nsPoly_nonneg {t : ℝ} (h0 : 0 ≤ t) : 0 ≤ nsPoly t := by
  sorry

/-- The peak: p(t) ≤ 1503/1250 on [0, 121/100] (max 1.202369 at t ≈ 0.5545; compare `nsPoly_le`). -/
theorem nsPoly_le_peak {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) : nsPoly t ≤ 1503 / 1250 := by
  sorry

/-- After k ≥ 1 steps from [0, 121/100] the iterate lies in [0, 1503/1250] (1503/1250 ≤ 121/100 keeps it in the
    domain). -/
theorem nsPoly_iterate_peak {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) {k : ℕ} (hk : 1 ≤ k) :
    0 ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 1503 / 1250 := by
  sorry

end TensorEngine.UpdateBounds
