/- Gate 1a.1's decay bounds: each one's null holds every law on its side of its start ratio ρ moved at least as far
   as the registered rate (`coord.decay_contrast`). Open side: ρ the derived power law's, whatever the law's constants;
   closed side: ρ the row's family's extreme end ratio (`coord.family_end_ratio`), every law of the family. -/
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
namespace TensorEngine.GateLevel

theorem decay_contrast_null : ∀ (fW f1 ρ κ τ c : ℝ), 0 ≤ f1 → 0 ≤ ρ → 0 ≤ κ →
    (0 ≤ τ → τ ≤ κ → fW ≤ ρ * f1 → ρ * κ ≤ c → τ * fW - c * f1 ≤ 0) ∧
    (κ ≤ τ → ρ * f1 ≤ fW → c ≤ ρ * κ → c * f1 - τ * fW ≤ 0) := by
  intro fW f1 ρ κ τ c hf1 hρ hκ
  constructor
  · intro hτ hτκ hlow hc
    have h1 : τ * fW ≤ τ * (ρ * f1) := mul_le_mul_of_nonneg_left hlow hτ
    have h2 : τ * (ρ * f1) ≤ κ * (ρ * f1) := mul_le_mul_of_nonneg_right hτκ (mul_nonneg hρ hf1)
    have h3 : ρ * κ * f1 ≤ c * f1 := mul_le_mul_of_nonneg_right hc hf1
    nlinarith [h1, h2, h3]
  · intro hκτ hup hc
    have hW : 0 ≤ fW := le_trans (mul_nonneg hρ hf1) hup
    have h1 : c * f1 ≤ ρ * κ * f1 := mul_le_mul_of_nonneg_right hc hf1
    have h2 : κ * (ρ * f1) ≤ κ * fW := mul_le_mul_of_nonneg_left hup hκ
    have h3 : κ * fW ≤ τ * fW := mul_le_mul_of_nonneg_right hκτ hW
    nlinarith [h1, h2, h3]

end TensorEngine.GateLevel
