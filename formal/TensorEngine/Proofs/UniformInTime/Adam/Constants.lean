/- Arithmetic of p8's constants (1.1)–(1.4): what the learning-rate bound η ≤ η₀ buys (Lemma 6, (8.4)–(8.11)). -/
import TensorEngine.Proofs.UniformInTime.Adam.Defs

noncomputable section

namespace TensorEngine.UniformInTime.Adam

variable {ε β₁ Y η : ℝ}

/-- Sign and size facts of the constants. -/
theorem consts_pos (hε : 0 < ε) (hY : 1 ≤ Y) :
    0 < Ds ε Y ∧ 0 < alpha ε Y ∧ alpha ε Y ≤ (2 ^ 40 : ℝ)⁻¹ ∧ 4 ≤ Mc ε Y ∧ 0 < nu ε Y ∧ nu ε Y ≤ (2 ^ 8 : ℝ)⁻¹ ∧
      0 < Sbar ε Y ∧ 4 ≤ Lc ε Y ∧ 16 ≤ Pc ε Y ∧ 1 ≤ Bc ε Y ∧ 0 ≤ Cc ε Y ∧ 0 < Deltas ε Y ∧
      Deltas ε Y ≤ 1 ∧ 4 * Ds ε Y / ε ≤ mstar ε Y := by
  sorry

theorem eta0_pos (hε : 0 < ε) (hβ₁ : β₁ < 1) (hY : 1 ≤ Y) : 0 < eta0 ε β₁ Y := by
  sorry

/-- p8 Lemma 6's arithmetic: d_* ≤ Δ_* ≤ 1, the secant error is at most ν²/(2D_*), (P + 1) d_* ≤ ν,
    4 η B²/(3 ε) ≤ (1 − β₁)/6, η R ≤ ε 2⁻²⁵, and 0 < λ < 1. -/
theorem eta_consequences (hε : 0 < ε) (hβ₁ : β₁ < 1) (hY : 1 ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y) :
    4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁)) ≤ 1 ∧
    Cc ε Y / ε * Real.sqrt (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁))) ≤ nu ε Y ^ 2 / (2 * Ds ε Y) ∧
    (Pc ε Y + 1) * (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁))) ≤ nu ε Y ∧
    4 * η * Bc ε Y ^ 2 / (3 * ε) ≤ (1 - β₁) / 6 ∧
    η * Rc Y ≤ ε * (2 ^ 25 : ℝ)⁻¹ ∧
    0 < lam ε Y η ∧ lam ε Y η < 1 := by
  sorry

/-- The envelope arithmetic of the two phases: (8.4), (8.9)–(8.11). -/
theorem phase_arith (hε : 0 < ε) (hY : 1 ≤ Y) :
    (2 ^ 17 : ℝ) * Ds ε Y * (5 / 4 * alpha ε Y) = 10 * ε * (2 ^ 26 : ℝ)⁻¹ ∧
    Mc ε Y / 2 = 2 * (Y / alpha ε Y) ^ mstar ε Y ∧
    ε * (2 ^ 20 : ℝ)⁻¹ + 2 * Ds ε Y * Y / nu ε Y ^ 2 < Sbar ε Y / 2 ∧
    2 + Sbar ε Y / (2 * ε) < Lc ε Y ∧
    8 + Mc ε Y * Sbar ε Y / (2 * ε) < Pc ε Y := by
  sorry

end TensorEngine.UniformInTime.Adam
