import TensorEngine.Proofs.Programs.Degenerate.BPLike

noncomputable section

namespace TensorEngine.Programs

/-- A compositional certificate for BP parity: scalar b can itself be odd under the joint readout flip. -/
def SignedMomentFeedback {width : ℕ → ℕ} (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (width k) → ℝ) → ℝ)
    (rowOdd scalarOdd tr : ℕ → Bool) (T : ℕ) : Prop :=
  (∀ k < T, ∀ m u, φ k (flipB scalarOdd m) (flipB rowOdd u) = pm (tr k) * φ k m u) ∧
  (∀ b < T, ∀ m u, ψ b (flipB scalarOdd m) (flipB rowOdd u) = pm (scalarOdd b) * ψ b m u)

end TensorEngine.Programs
