/- p8 Lemma 5: the history-dependent secant estimate (5.3)–(5.4), and the per-step update bounds (5.8). -/
import TensorEngine.Proofs.UniformInTime.Adam.Momentum

open Finset
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh

variable {n : ℕ} {η β₁ β₂ ε y : ℝ} {θ : ℕ → State n} {t : ℕ}

/-- p8 (5.8) with the actual envelopes: one step of the oriented trajectory (residuals y − f_s > 0 through t) moves
    each readout entry by at most ℓ/ε, the hidden matrix by ℓ Ma/ε in Frobenius norm and the first layer by
    ℓ Pa Ma/ε, ℓ = η H_t. -/
theorem step_bounds (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁)
    (hβ₂ : 0 ≤ β₂) (hpos : ∀ s ≤ t, 0 < y - out (θ s)) {Ma Pa : ℝ}
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ Ma) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ Pa) :
    (∀ i, |a (θ (t + 1)) i - a (θ t) i| ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε) ∧
    frob (A (θ (t + 1)) - A (θ t)) ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε * Ma ∧
    norm₂ (u (θ (t + 1)) - u (θ t)) ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε * (Pa * Ma) := by
  sorry

/-- p8 Lemma 5, (5.3)–(5.4): with D_* = ε + R̄ and d_* = 4 η R̄ B / (ε (1 − β₁)) ≤ 1. -/
theorem secant (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 < η) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) {Rb M L P : ℝ}
    (hpos : ∀ s ≤ t, 0 < y - out (θ s)) (hle : ∀ s ≤ t, y - out (θ s) ≤ Rb)
    (hratio : ∀ s < t, (1 - (1 - β₁) / 4) * (y - out (θ s)) ≤ y - out (θ (s + 1)) ∧
      y - out (θ (s + 1)) ≤ y - out (θ s))
    (ha : ∀ s ≤ t, norm₂ (a (θ s)) ≤ M) (ha4 : ∀ s ≤ t, norm₄ (a (θ s)) ≤ L) (hA : ∀ s ≤ t, ‖A (θ s)‖ ≤ P)
    (hd : 4 * η * Rb * Bf M P / (ε * (1 - β₁)) ≤ 1) :
    η * Hm β₁ (fun s => y - out (θ s)) t * (norm₂ (z (θ t)) ^ 2 / (ε + Rb)
        - Cf M L P / ε * Real.sqrt (4 * η * Rb * Bf M P / (ε * (1 - β₁)))) ≤ out (θ (t + 1)) - out (θ t) ∧
    out (θ (t + 1)) - out (θ t) ≤ η * Hm β₁ (fun s => y - out (θ s)) t * Bf M P ^ 2 / ε ∧
    norm₂ (a (θ (t + 1)) - a (θ t)) ≤ η * Hm β₁ (fun s => y - out (θ s)) t / ε *
      (norm₂ (z (θ t)) + (P + 1) * (4 * η * Rb * Bf M P / (ε * (1 - β₁)))) := by
  sorry

end TensorEngine.UniformInTime.Adam
