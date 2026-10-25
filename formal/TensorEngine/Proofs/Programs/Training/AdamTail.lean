/- The width-limit readout and hidden momentum of the scalar Adam row at large pre-activation (area Programs).

   As Z₀ → ∞ the readout gradient is θ_s φ(Z_s) ≈ θ_s Z₀, so the readout takes the ε-free Adam direction `tailA` of
   the loss-derivative sequence θ; the hidden first moment tends to `mLim`. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Unnormalised first-moment EMA of θ after q + 1 steps. -/
def tailP (β₁ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ := ∑ j ∈ range (q + 1), β₁ ^ (q - j) * θ j

/-- Second-moment EMA of θ after q + 1 steps. -/
def tailD (β₂ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ := ∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * θ j ^ 2

/-- The ε-free bias-corrected Adam direction of θ at step q + 1. -/
def tailA (β₁ β₂ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ :=
  ((1 - β₁) * tailP β₁ θ q / (1 - β₁ ^ (q + 1))) / (Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)))

/-- The limit readout after s steps. -/
def vLim (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (v₀ : ℝ) (s : ℕ) : ℝ := v₀ - η * ∑ q ∈ range s, tailA β₁ β₂ θ q

/-- The limit hidden first moment after t steps. -/
def mLim (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) : ℝ :=
  ∑ s ∈ range t, (1 - β₁) * β₁ ^ (t - 1 - s) * (θ s * vLim η β₁ β₂ θ v₀ s * x)

end TensorEngine.Programs.Training
