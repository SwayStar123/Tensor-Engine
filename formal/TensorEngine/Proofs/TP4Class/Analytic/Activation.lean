import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.OpsReal.Gelu
import Mathlib.Analysis.Complex.Trigonometric

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

/-- Gaussian-smoothed ReLU from defn:gelu [MP:13–15]. -/
def sigmaGelu (σ x : ℝ) : ℝ :=
  x * Ops.normCdf (Real.sqrt 2 * x / σ) +
    σ * Real.exp (-(x / σ) ^ 2) / (2 * Real.sqrt Real.pi)

/-- Eventual membership means tanh and every sufficiently small positive σ [TP4:610–616]. -/
def paperActivations : Filter (ℝ → ℝ) :=
  pure Real.tanh ⊔ Filter.map sigmaGelu (𝓝[>] (0 : ℝ))

theorem smooth_paper : ∀ᶠ φ in paperActivations, Smooth φ := by
  sorry

/-- A2 and A4 for the two source activations [MP:251–253, 299–301]. -/
theorem activation_witnesses : ∀ᶠ φ in paperActivations, (∃ x, φ x ≠ 0) ∧ ∃ x, deriv φ x ≠ 0 := by
  sorry

def second (g : ℝ → ℝ) := deriv (deriv g)

-- MP:983 says "and they converge to $0$ as $\sigma\to0$." Take the centered standard Gaussian (v = 1).
/-- Corrected Gaussian limits in prop:geluprop [MP:978–990], TP4 §9a-3. -/
theorem gelu_square_limits (v : NNReal) (hv : 0 < v) :
    let E := fun (g : ℝ → ℝ) => ∫ x, g x ∂gaussianReal 0 v
    let D := fun σ => second (fun x => sigmaGelu σ x ^ 2)
    Tendsto (fun σ => E (D σ)) (𝓝[>] 0) (𝓝 1) ∧
    Tendsto (fun σ => E (fun x => D σ x * deriv (sigmaGelu σ) x ^ 2)) (𝓝[>] 0) (𝓝 1) ∧
    ∀ σ : ℝ, 0 < σ → E (fun x => second (sigmaGelu σ) x ^ 2) =
      1 / (Real.pi * σ * Real.sqrt (σ ^ 2 + 4 * v)) := by
  sorry

end TensorEngine.TP4Class.Analytic
