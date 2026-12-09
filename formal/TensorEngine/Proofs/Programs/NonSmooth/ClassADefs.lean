/- Class 𝒜 (P447 T1): the semantic class of the corrected parameter-controlled NETSOR⊤+ master theorem. A map is in
   𝒜 at a limit point when it is jointly Borel, polynomially bounded and continuous at the limit point for a.e.
   Gaussian row. Jointly polynomially bounded parameter-controlled maps whose frozen map is a.e. continuous at the
   limit, piecewise expressions without kink atoms and jointly pseudo-Lipschitz maps are in 𝒜. Definitions only. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- φ_a(m; u) as one function of the stacked vector m ++ u. -/
def stacked {a : ℕ} (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) : (Fin (a + a) → ℝ) → ℝ :=
  fun v => f (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))

/-- The point (m*_(<a); Z^(<a)(ξ)) at which φ_a is evaluated in the limit, ξ ~ N(0, I_a). -/
def limPtA {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (K a : ℕ) (ξ : Fin a → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) (zG mat tr σ φ a (thetaStarG mat tr σ φ ψ K a) ξ)

/-- f is in class 𝒜 along pt: polynomially bounded and continuous at pt ξ for a.e. ξ ~ N(0, I_k). -/
def RegAt {d k : ℕ} (f : (Fin d → ℝ) → ℝ) (pt : (Fin k → ℝ) → Fin d → ℝ) : Prop :=
  (∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ v, |f v| ≤ C * (1 + ‖v‖) ^ p) ∧ ∀ᵐ ξ ∂(stdPi k), ContinuousAt f (pt ξ)

/-- **The program is in class 𝒜 (horizon K).** Every φ_a and ψ_b is jointly Borel; every φ_a (a < K) and ψ_b
    (b ≤ K) is polynomially bounded and continuous at (m*_(<a); Z^(<a)) for a.e. limit row. -/
def ClassA {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (K : ℕ) : Prop :=
  (∀ a, Measurable (stacked (φ a))) ∧ (∀ b, Measurable (stacked (ψ b))) ∧
    (∀ a < K, RegAt (stacked (φ a)) (limPtA mat tr σ φ ψ K a)) ∧
    ∀ b ≤ K, RegAt (stacked (ψ b)) (limPtA mat tr σ φ ψ K b)

end TensorEngine.Programs.GenX.NonSmooth
