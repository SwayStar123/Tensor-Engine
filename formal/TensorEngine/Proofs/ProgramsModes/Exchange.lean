/- Exchangeability of the executed rows of square NETSOR⊤ for Borel nonlinearities. -/
import TensorEngine.Proofs.Blocks.Exchangeable
import TensorEngine.Proofs.ProgramsModes.Bridge

open MeasureTheory

namespace TensorEngine.ProgramsModes

open Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The executed rows are exchangeable for Borel nonlinearities. -/
theorem gvarsT_exchangeable (hφ : ∀ k, Measurable (φ k)) (n K : ℕ) :
    Blocks.Exchangeable ((matsLaw M n).map (gvarsT mat tr σ φ n K)) := by
  intro π
  have hπ : Measurable fun (x : Fin n → Fin K → ℝ) i => x (π i) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
  rw [Measure.map_map hπ (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφ (n := n) K)]
  exact rows_exchangeable mat tr σ φ hφ π K

end TensorEngine.ProgramsModes
