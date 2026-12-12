import TensorEngine.Proofs.Programs.Rate.MomentLLN

open MeasureTheory Filter Topology

namespace TensorEngine.Programs.GenX.NonSmooth

variable {Θ : Type*} [SeminormedAddCommGroup Θ]

/-- **LLN with a random parameter, for LocReg functions.** -/
theorem lln_param_reg {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  Rate.lln_param_reg_I Rate.rateIdeal_probRate hF θ hθ

end TensorEngine.Programs.GenX.NonSmooth
