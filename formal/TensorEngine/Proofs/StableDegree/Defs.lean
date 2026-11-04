/- Degree p > 1 test functions (round 4): definitions the claims are stated about.

   * `clip R u`: the coordinatewise clip to [−R, R] (1-Lipschitz in the sup norm, the identity on ‖u‖ ≤ R);
   * `tailPow q R G = (1/n) Σ_i ‖G_i‖^q 1{‖G_i‖^q > R}`: the empirical tail of the q-th power of the row norm;
   * `TailUI q G`: empirical uniform integrability of the q-th powers in probability;
   * `ConvDeg p G Z`: every pseudo-Lipschitz average of degree p of the array G converges in probability to the
     Gaussian expectation under the row map Z (`Limits.PseudoLipschitz f L p`: growth ‖u‖^(p+1)). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.Clip
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

variable {M k : ℕ}

/-- The coordinatewise clip to [−R, R]. -/
def clip (R : ℝ) (u : Fin k → ℝ) : Fin k → ℝ := fun c => Limits.clip R (u c)

/-- (1/n) Σ_i ‖G_i‖^q 1{‖G_i‖^q > R}: the empirical tail of the q-th power of the row norm (sup norm). -/
def tailPow (q : ℕ) (R : ℝ) {n : ℕ} (G : Fin n → Fin k → ℝ) : ℝ :=
  (∑ i, if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0) / n

/-- Empirical uniform integrability, in probability, of the q-th powers of the row norms of a width-indexed array:
    for every η > 0 there is a level R such that the empirical tail beyond R exceeds η with probability → 0. -/
def TailUI (q : ℕ) (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) : Prop :=
  ∀ η : ℝ, 0 < η → ∃ R : ℝ, Tendsto (fun n => matsLaw M n {Ws | η ≤ tailPow q R (G n Ws)}) atTop (𝓝 0)

/-- Weak empirical uniform integrability (tightness of the tails): for every η and δ there is a level R with
    P(tailPow q R (G) ≥ η) ≤ δ for all large n. Implied by `TailUI` and by a bounded 2q-th empirical moment. The matrix
    laws `P` default to iid N(0, 1). -/
def WeakTailUI (q : ℕ) (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ η : ℝ, 0 < η → ∀ δ : ENNReal, 0 < δ → ∃ R : ℝ, ∀ᶠ n in atTop,
    P n {Ws | η ≤ tailPow q R (G n Ws)} ≤ δ

/-- Degree-p convergence of a width-indexed array of rows to the Gaussian row map Z (ξ ~ N(0, I_j)): every
    pseudo-Lipschitz average of degree p converges in probability to the Gaussian expectation (the conclusion of the
    master theorems; round 3's stable theorem has it for p = 1). The matrix laws `P` default to iid N(0, 1). -/
def ConvDeg {j : ℕ} (p : ℕ) (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ)
    (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L p → ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => P n
      {Ws | ε ≤ |(∑ i, f (G n Ws i)) / n - ∫ ξ, f (Z ξ) ∂(stdPi j)|}) atTop (𝓝 0)


end TensorEngine.Programs.StableDeg
