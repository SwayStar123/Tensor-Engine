/- The coordinate update of the shipped Adam is Lipschitz in (m, N) on the cone |m| ≤ K N, N ≥ 0 (area TrainingNoAtom).

   a(m, N) = (m / c₁) / (N / c₂ + ε) with c₁ = 1 − β₁^(s+1), c₂ = √(1 − β₂^(s+1)) (`adamCoord`, the update of
   `rsA`): |a(m, N) − a(m', N')| ≤ (|m − m'| + K |N − N'|) / (c₁ ε). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Training.AdamT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

/-- The Adam coordinate update at step count s + 1 from the moments (m, N): (m/(1 − β₁^(s+1)))/(N/√(1 − β₂^(s+1)) + ε). -/
def adamCoord (β₁ β₂ ε : ℝ) (s : ℕ) (m N : ℝ) : ℝ :=
  (m / (1 - β₁ ^ (s + 1))) / (N / Real.sqrt (1 - β₂ ^ (s + 1)) + ε)

lemma adamCoord_lip {β₁ β₂ ε : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
    (s : ℕ) {K m N m' N' : ℝ} (hK : 0 ≤ K) (hN : 0 ≤ N) (hN' : 0 ≤ N')
    (hm' : |m'| ≤ K * N') :
    |adamCoord β₁ β₂ ε s m N - adamCoord β₁ β₂ ε s m' N'|
      ≤ (|m - m'| + K * |N - N'|) / ((1 - β₁ ^ (s + 1)) * ε) := by
  have hc1 : 0 < 1 - β₁ ^ (s + 1) := by
    have : β₁ ^ (s + 1) < 1 := pow_lt_one₀ hβ₁ hβ₁' (Nat.succ_ne_zero s)
    linarith
  have hc2 : 0 < Real.sqrt (1 - β₂ ^ (s + 1)) := by
    apply Real.sqrt_pos.2
    have : β₂ ^ (s + 1) < 1 := pow_lt_one₀ hβ₂.le hβ₂' (Nat.succ_ne_zero s)
    linarith
  set c1 := 1 - β₁ ^ (s + 1)
  set c2 := Real.sqrt (1 - β₂ ^ (s + 1))
  set D := N / c2 + ε with hD
  set D' := N' / c2 + ε with hD'
  have hDe : ε ≤ D := by have : 0 ≤ N / c2 := div_nonneg hN hc2.le; linarith
  have hDe' : ε ≤ D' := by have : 0 ≤ N' / c2 := div_nonneg hN' hc2.le; linarith
  have hDp : 0 < D := lt_of_lt_of_le hε hDe
  have hDp' : 0 < D' := lt_of_lt_of_le hε hDe'
  have hND : N' ≤ c2 * D' := by
    rw [hD', mul_add, mul_div_cancel₀ _ hc2.ne']
    linarith [mul_pos hc2 hε]
  have hdiff : adamCoord β₁ β₂ ε s m N - adamCoord β₁ β₂ ε s m' N'
      = (m - m') / (c1 * D) + (m' / (c1 * D')) * ((N' - N) / (c2 * D)) := by
    show (m / c1) / D - (m' / c1) / D' = _
    have : D' - D = (N' - N) / c2 := by rw [hD, hD']; ring
    field_simp
    rw [show N' - N = c2 * (D' - D) by rw [this]; field_simp]
    ring
  rw [hdiff]
  have hden : 0 < (1 - β₁ ^ (s + 1)) * ε := mul_pos hc1 hε
  have t1 : |(m - m') / (c1 * D)| ≤ |m - m'| / (c1 * ε) := by
    rw [abs_div, abs_of_pos (mul_pos hc1 hDp)]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (mul_pos hc1 hε) (mul_le_mul_of_nonneg_left hDe hc1.le)
  have t2a : |m' / (c1 * D')| ≤ K * c2 / c1 := by
    rw [abs_div, abs_of_pos (mul_pos hc1 hDp'), div_le_div_iff₀ (mul_pos hc1 hDp') hc1]
    calc |m'| * c1 ≤ K * N' * c1 := mul_le_mul_of_nonneg_right hm' hc1.le
      _ ≤ K * (c2 * D') * c1 := by gcongr
      _ = K * c2 * (c1 * D') := by ring
  have t2 : |(m' / (c1 * D')) * ((N' - N) / (c2 * D))| ≤ K * |N - N'| / (c1 * ε) := by
    rw [abs_mul, abs_div (N' - N), abs_of_pos (mul_pos hc2 hDp), abs_sub_comm N' N]
    calc |m' / (c1 * D')| * (|N - N'| / (c2 * D)) ≤ (K * c2 / c1) * (|N - N'| / (c2 * D)) :=
          mul_le_mul_of_nonneg_right t2a (by positivity)
      _ = K * |N - N'| / (c1 * D) := by field_simp
      _ ≤ K * |N - N'| / (c1 * ε) :=
          div_le_div_of_nonneg_left (by positivity) (mul_pos hc1 hε) (mul_le_mul_of_nonneg_left hDe hc1.le)
  calc _ ≤ |(m - m') / (c1 * D)| + |(m' / (c1 * D')) * ((N' - N) / (c2 * D))| := abs_add_le _ _
    _ ≤ |m - m'| / (c1 * ε) + K * |N - N'| / (c1 * ε) := add_le_add t1 t2
    _ = _ := by rw [← add_div, mul_comm c1 ε]


/-- Sharp form of Minkowski for the EMA of second moments:
    |√(β x² + (1 − β) y²) − √(β x'² + (1 − β) y'²)| ≤ √β |x − x'| + √(1 − β) |y − y'|. -/
lemma emaN_lip_sharp {β : ℝ} (hβ : 0 ≤ β) (hβ' : β ≤ 1) (x y x' y' : ℝ) :
    |Real.sqrt (β * x ^ 2 + (1 - β) * y ^ 2) - Real.sqrt (β * x' ^ 2 + (1 - β) * y' ^ 2)|
      ≤ Real.sqrt β * |x - x'| + Real.sqrt (1 - β) * |y - y'| := by
  have hc : 0 ≤ 1 - β := by linarith
  set A := Real.sqrt (β * x ^ 2 + (1 - β) * y ^ 2)
  set B := Real.sqrt (β * x' ^ 2 + (1 - β) * y' ^ 2)
  set D := Real.sqrt (β * (x - x') ^ 2 + (1 - β) * (y - y') ^ 2)
  have hA0 : 0 ≤ A := Real.sqrt_nonneg _
  have hB0 : 0 ≤ B := Real.sqrt_nonneg _
  have hD0 : 0 ≤ D := Real.sqrt_nonneg _
  have cs : ∀ u v w z : ℝ, |β * u * w + (1 - β) * v * z|
      ≤ Real.sqrt (β * u ^ 2 + (1 - β) * v ^ 2) * Real.sqrt (β * w ^ 2 + (1 - β) * z ^ 2) := by
    intro u v w z
    rw [← Real.sqrt_mul (by positivity)]
    apply Real.abs_le_sqrt
    nlinarith [sq_nonneg (u * z - v * w), mul_nonneg hβ hc]
  have hA2 : A ^ 2 = β * x ^ 2 + (1 - β) * y ^ 2 := Real.sq_sqrt (by positivity)
  have hB2 : B ^ 2 = β * x' ^ 2 + (1 - β) * y' ^ 2 := Real.sq_sqrt (by positivity)
  have hD2 : D ^ 2 = β * (x - x') ^ 2 + (1 - β) * (y - y') ^ 2 := Real.sq_sqrt (by positivity)
  have h1 : A ≤ B + D := by
    have := cs x' y' (x - x') (y - y')
    nlinarith [abs_le.1 (le_trans (le_refl _) this)]
  have h2 : B ≤ A + D := by
    have := cs x y (x' - x) (y' - y)
    have hD' : Real.sqrt (β * (x' - x) ^ 2 + (1 - β) * (y' - y) ^ 2) = D := by
      congr 1
      ring
    rw [hD'] at this
    nlinarith [abs_le.1 (le_trans (le_refl _) this)]
  have hsb : Real.sqrt β ^ 2 = β := Real.sq_sqrt hβ
  have hsc : Real.sqrt (1 - β) ^ 2 = 1 - β := Real.sq_sqrt hc
  have hD : D ≤ Real.sqrt β * |x - x'| + Real.sqrt (1 - β) * |y - y'| := by
    rw [show D = Real.sqrt (β * (x - x') ^ 2 + (1 - β) * (y - y') ^ 2) from rfl]
    rw [Real.sqrt_le_left (by positivity)]
    have e1 : β * (x - x') ^ 2 = (Real.sqrt β * |x - x'|) ^ 2 := by rw [mul_pow, hsb, sq_abs]
    have e2 : (1 - β) * (y - y') ^ 2 = (Real.sqrt (1 - β) * |y - y'|) ^ 2 := by rw [mul_pow, hsc, sq_abs]
    rw [e1, e2]
    have := mul_nonneg (mul_nonneg (Real.sqrt_nonneg β) (abs_nonneg (x - x')))
      (mul_nonneg (Real.sqrt_nonneg (1 - β)) (abs_nonneg (y - y')))
    nlinarith
  rw [abs_le]
  constructor <;> linarith

end TensorEngine.Programs.TrainNoAtom
