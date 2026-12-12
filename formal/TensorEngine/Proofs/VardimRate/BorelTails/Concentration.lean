import TensorEngine.Proofs.VardimRate.BorelTails.Model

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

/-- The two scales for unconditional i.i.d. truncation. -/
inductive TailScale
  | power (β : ℝ)
  | logarithmic (γ : ℝ)

/-- Real exponent scale, evaluated on nonnegative arguments. -/
def TailScale.eval : TailScale → ℝ → ℝ
  | .power β => fun x => x ^ β
  | .logarithmic γ => logScale γ

/-- Allowed range before applying dominated truncation. -/
def TailScale.Valid : TailScale → Prop
  | .power β => 0 < β ∧ β ≤ 1
  | .logarithmic γ => 1 < γ

/-- Both admissible scales increase with nonnegative width. -/
theorem TailScale.eval_mono (H : TailScale) (hH : H.Valid) {x y : ℝ}
    (hx : 0 ≤ x) (hxy : x ≤ y) : H.eval x ≤ H.eval y := by
  cases H with
  | power β =>
    exact Real.rpow_le_rpow hx hxy hH.1.le
  | logarithmic γ =>
    have hγ : 0 ≤ γ := zero_le_one.trans hH.le
    exact Real.rpow_le_rpow (Real.log_nonneg (by linarith))
      (Real.log_le_log (by linarith) (by linarith)) hγ

private theorem terminalExponent_pos {b r : ℝ} (hb : 0 ≤ b) (hr : 0 < r) :
    0 < (if b = 0 then 1 else 2 / (b*r)) := by
  split_ifs with h
  · exact one_pos
  · exact div_pos (by norm_num) (mul_pos (lt_of_le_of_ne hb (Ne.symm h)) hr)

theorem polynomial_exponent_valid (D : ℕ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    (TailScale.power (exponent D q b)).Valid := by
  have hq₀ := zero_lt_one.trans_le hq
  refine ⟨?_, min_le_left _ _⟩
  unfold exponent
  exact lt_min one_pos (lt_min (by positivity) (terminalExponent_pos hb (pow_pos hq₀ _)))

theorem forward_exponent_valid (D : ℕ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    (TailScale.power (forwardExponent D q b)).Valid := by
  have hq₀ := zero_lt_one.trans_le hq
  have hp : 0 < (if b = 0 then 1 else 2 / b) := by simpa only [mul_one] using terminalExponent_pos hb one_pos
  by_cases h : D ≤ 1
  · change 0 < forwardExponent D q b ∧ forwardExponent D q b ≤ 1
    rw [forwardExponent, ite_eq_left h]
    exact ⟨lt_min one_pos hp, min_le_left _ _⟩
  · change 0 < forwardExponent D q b ∧ forwardExponent D q b ≤ 1
    rw [forwardExponent, ite_eq_right h]
    exact ⟨lt_min (lt_min one_pos (by positivity)) hp, (min_le_left _ _).trans (min_le_left _ _)⟩

/-- Dominated one-sided concentration with constants uniform in the dominated observable. -/
lemma dominated_iid_tail {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (H : TailScale) (hH : H.Valid) (Y : Ω → ℝ) (hY : Measurable Y) (hY₀ : ∀ x, 0 ≤ Y x)
    (K a : ℝ) (hK : 0 < K) (ha : 0 < a)
    (hdom : ∀ t ≥ 0, μ {x | t < Y x} ≤ ENNReal.ofReal (K * Real.exp (-(a * H.eval t)))) :
    ∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ (X : Ω → ℝ), Measurable X →
      (∀ x, 0 ≤ X x ∧ X x ≤ Y x) → ∀ (m : ℕ), 0 < m → ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
        Measure.pi (fun _ : Fin m => μ)
          {x | (∫ z, X z ∂μ) + δ < (∑ i, X (x i)) / m} ≤
            ENNReal.ofReal (C * Real.exp (-(c * δ^2 * H.eval m))) := by
  sorry

end TensorEngine.VardimReal.BorelTails
