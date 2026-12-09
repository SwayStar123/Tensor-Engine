/- Muon's quintic `Updates.nsPoly` (`Proofs/UpdatesBasic.lean`) peaks at 1.202369 on [0, 121/100], and its factor
   p(t)/t has no real root: every iterate from [0, 121/100] stays in [0, 1503/1250] after one step. -/
import TensorEngine.Proofs.UpdatesBasic

namespace TensorEngine.UpdateBounds

open Updates

/-- p(t)/t = 3.4445 - 4.7750 t² + 2.0315 t⁴ > 0: as a quadratic in t² its discriminant is
    4.7750² - 4 · 2.0315 · 3.4445 ≈ -5.19 < 0. -/
theorem nsFactor_pos (x : ℝ) : 0 < 3.4445 + -4.7750 * x ^ 2 + 2.0315 * x ^ 4 := by
  have h0 : (3.4445 : ℝ) + -4.7750 * x ^ 2 + 2.0315 * x ^ 4 =
      34445 / 10000 + (-47750 / 10000) * x ^ 2 + 20315 / 10000 * x ^ 4 := by
    norm_num
  have h1 : (34445 / 10000 : ℝ) + (-47750 / 10000) * x ^ 2 + 20315 / 10000 * x ^ 4 =
      4063 / 2000 * (x ^ 2 - 4775 / 4063) ^ 2 + 2594691 / 4063000 := by
    ring
  rw [h0, h1]
  positivity

/-- The peak: p(t) ≤ 1503/1250 on [0, 121/100] (max 1.202369 at t ≈ 0.5545; compare `nsPoly_le`). -/
theorem nsPoly_le_peak {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) : nsPoly t ≤ 1503 / 1250 := by
  have hid : (1503 / 1250 : ℝ) - nsPoly t =
      (121 / 100 - t) * (t - 111 / 200) ^ 2 *
        (4063 / 2000 * t ^ 2 + 117827 / 25000 * t + 224406813 / 80000000) +
      (4135406121 / 8000000000 * (t - 111 / 200) ^ 2 +
        2701192417 / 640000000000 * (t - 111 / 200) +
        20729158287 / 640000000000000) := by
    rw [nsPoly_eq]
    ring
  have h1' : (0 : ℝ) ≤ 121 / 100 - t := sub_nonneg.2 h1
  have hD : (0 : ℝ) ≤ 4063 / 2000 * t ^ 2 + 117827 / 25000 * t + 224406813 / 80000000 := by
    have ht : (0 : ℝ) ≤ 117827 / 25000 * t := mul_nonneg (by norm_num) h0
    exact add_nonneg (add_nonneg (by positivity) ht) (by norm_num)
  have hT1 : (0 : ℝ) ≤ (121 / 100 - t) * (t - 111 / 200) ^ 2 *
      (4063 / 2000 * t ^ 2 + 117827 / 25000 * t + 224406813 / 80000000) :=
    mul_nonneg (mul_nonneg h1' (sq_nonneg (t - 111 / 200))) hD
  have hR : (0 : ℝ) ≤ 4135406121 / 8000000000 * (t - 111 / 200) ^ 2 +
      2701192417 / 640000000000 * (t - 111 / 200) +
      20729158287 / 640000000000000 := by
    have quad_nonneg : ∀ (a b c u : ℝ), 0 < a → 0 ≤ 4 * a * c - b ^ 2 →
        0 ≤ a * u ^ 2 + b * u + c := by
      intro a b c u ha hdisc
      have hsq : 4 * a * (a * u ^ 2 + b * u + c) = (2 * a * u + b) ^ 2 + (4 * a * c - b ^ 2) := by
        ring
      have hmul : (4 * a) * 0 ≤ (4 * a) * (a * u ^ 2 + b * u + c) := by
        rw [mul_zero, hsq]
        exact add_nonneg (sq_nonneg (2 * a * u + b)) hdisc
      exact le_of_mul_le_mul_left hmul (by positivity)
    refine quad_nonneg (4135406121 / 8000000000) (2701192417 / 640000000000)
      (20729158287 / 640000000000000) (t - 111 / 200) ?_ ?_
    · norm_num
    · norm_num
  have hdiff : (0 : ℝ) ≤ 1503 / 1250 - nsPoly t := by
    rw [hid]
    exact add_nonneg hT1 hR
  exact sub_nonneg.1 hdiff

/-- After k ≥ 1 steps from [0, 121/100] the iterate lies in [0, 1503/1250] (1503/1250 ≤ 121/100 keeps it in the
    domain). -/
theorem nsPoly_iterate_peak {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) {k : ℕ} (hk : 1 ≤ k) :
    0 ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 1503 / 1250 := by
  have h0k : ∀ j, 0 ≤ nsPoly^[j] t := fun j =>
    (le_min (by positivity) (by norm_num)).trans (nsPoly_iterate_growth h0 h1 j).1
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le' hk
  rw [Function.iterate_succ_apply']
  exact ⟨h0k (n + 1) |>.trans_eq (Function.iterate_succ_apply' nsPoly n t),
    nsPoly_le_peak (h0k n) (nsPoly_iterate_growth h0 h1 n).2⟩

end TensorEngine.UpdateBounds
