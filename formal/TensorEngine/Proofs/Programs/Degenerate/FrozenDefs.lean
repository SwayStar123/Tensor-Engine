/- NETSOR⊤+ programs whose nonlinearities are mean-square stable (round 3): definitions the claims are stated about.

   The master theorem of `Degenerate/Cvp.lean` needs rank stability when a degenerate use reads a moment. Here it is
   replaced by a regularity condition on the nonlinearities, under which the program stays close (in mean square, in
   probability) to its FROZEN program, the moment-free program with every moment replaced by its limit value
   (`Degenerate/Frozen*.lean`):
   * `Good G Z P`: averages of every pseudo-Lipschitz test function of the rows of the width-indexed array G converge
     in probability (under the law `P n` of the matrices, default `matsLaw M n`) to the Gaussian expectation under the
     row map Z (pseudo-Lipschitz coordinates): what the master theorem says about a program;
   * `StabAlong G h m0`: h(m; u) (moments m, row u) is mean-square stable along the array G at m0: for any array G'
     with columns close to G's in mean square (in probability) and any moments m → m0 in probability,
     h(m; G'_i) − h(m0; G_i) → 0 in mean square in probability; `AvgStabAlong`: the same for averages;
   * `MsStab h m0`: h(m0; ·) is pseudo-Lipschitz and h is stable along every good array, under every law. Closed under sums, Lipschitz
     compositions, scalar coefficients continuous in m, and products with a BOUNDED stable factor; contains every
     Lipschitz function of the row (`Degenerate/FrozenStab.lean`). E.g. dl(m) · g2 · act'(g3) with act' bounded
     Lipschitz and dl continuous; act(ρ g0 + s g1 − η ρ g5 act'(g0)) with act Lipschitz.
   * `AvgStab h m0`: the same for averages. Contains products of two mean-square stable functions (second moments,
     inner products ⟨x, x̄⟩_n).
   * `momStar … K b`: the limit moment m*_b = E ψ_b(m*_(<b); Z^(b)). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.Stability.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-- The width-indexed array G (n rows of length k) obeys the master theorem with limit row map Z: averages of every
    pseudo-Lipschitz test function converge in probability to the Gaussian expectation, ξ ~ N(0, I_j). -/
def Good {M k j : ℕ} (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ)
    (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  (∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) ∧
  ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => P n {Ws | ε ≤ |(∑ i, f (G n Ws i)) / n - ∫ ξ, f (Z ξ) ∂(stdPi j)|}) atTop (𝓝 0)

/-- h(m; u) is mean-square stable along the width-indexed array G at m0: for every array G' whose columns are close
    to G's in mean square and moments m → m0 in probability, h(m; G'_i) − h(m0; G_i) → 0 in mean square in
    probability. -/
def StabAlong {M a k : ℕ} (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ)
    (m0 : Fin a → ℝ) (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ (G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ),
    (∀ s, Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s) P) →
    (∀ b, CvP P (fun n Ws => m n Ws b) (m0 b)) →
    Stab.MsToZero (fun n Ws i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) P

/-- The averages of h(m; u) are stable along G at m0: (1/n) Σ_i h(m; G'_i) − (1/n) Σ_i h(m0; G_i) → 0 in probability
    for every G' close to G and m → m0. -/
def AvgStabAlong {M a k : ℕ} (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ)
    (m0 : Fin a → ℝ) (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ (G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ),
    (∀ s, Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s) P) →
    (∀ b, CvP P (fun n Ws => m n Ws b) (m0 b)) →
    CvP P (fun n Ws => (∑ i, h (m n Ws) (G' n Ws i)) / n - (∑ i, h m0 (G n Ws i)) / n) 0

/-- Mean-square stability of a nonlinearity h(m; u) at the moment vector m0: h(m0; ·) is pseudo-Lipschitz and h is
    stable along every good array. -/
def MsStab {a k : ℕ} (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ) (m0 : Fin a → ℝ) : Prop :=
  (∃ (L : ℝ) (p : ℕ), PseudoLipschitz (h m0) L p) ∧
  ∀ {M j : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)} [∀ n, IsProbabilityMeasure (P n)]
    (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ),
    Good G Z P → StabAlong G h m0 P

/-- Stability of averages of a moment nonlinearity h(m; u) at the moment vector m0. -/
def AvgStab {a k : ℕ} (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ) (m0 : Fin a → ℝ) : Prop :=
  (∃ (L : ℝ) (p : ℕ), PseudoLipschitz (h m0) L p) ∧
  ∀ {M j : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)} [∀ n, IsProbabilityMeasure (P n)]
    (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ),
    Good G Z P → AvgStabAlong G h m0 P

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The limit moment m*_b of horizon K: E ψ_b(m*_(<b); Z^(b)), Z^(b) the stage-b limit row map. -/
def momStar (K b : ℕ) : ℝ :=
  ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
    (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)

end TensorEngine.Programs.GenX
