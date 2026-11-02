/- p8 Lemmas 6–9: on the initialization event the executed Adam trajectory contracts geometrically for all time,
   with the envelopes (1.8). Two phases: before the oriented output reaches α the accumulated step stays below
   ε 2⁻²⁰ (Lemma 7); after, ‖a‖ₙ / f^{m*} does not increase (Lemma 8). -/
import TensorEngine.Proofs.UniformInTime.Adam.Secant
import TensorEngine.Proofs.UniformInTime.Adam.Constants
import TensorEngine.Proofs.UniformInTime.Adam.Update

open Finset
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh

variable {n : ℕ} {η β₁ β₂ ε Y y : ℝ} {θ : ℕ → State n}

/-- p8 (1.7)–(1.8) and monotonicity: |f_t − y| ≤ |f_0 − y| λ^t, f moves monotonically toward y without reaching
    it (unless f_0 = y), |f_t| ≤ Y, ‖a_t‖ₙ ≤ M/2, ‖a_t‖₄,ₙ ≤ L, ‖A_t‖ ≤ P, ‖z_t‖ₙ ≥ ν. -/
theorem deterministic (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y)
    (hE : InitEvent ε Y (θ 0)) (t : ℕ) :
    |out (θ t) - y| ≤ |out (θ 0) - y| * lam ε Y η ^ t ∧
    (out (θ (t + 1)) - out (θ t)) * (y - out (θ 0)) ≥ 0 ∧
    (out (θ 0) ≠ y → (y - out (θ t)) * (y - out (θ 0)) > 0) ∧
    |out (θ t)| ≤ Y ∧
    norm₂ (a (θ t)) ≤ Mc ε Y / 2 ∧ norm₄ (a (θ t)) ≤ Lc ε Y ∧ ‖A (θ t)‖ ≤ Pc ε Y ∧ nu ε Y ≤ norm₂ (z (θ t)) := by
  sorry

end TensorEngine.UniformInTime.Adam
