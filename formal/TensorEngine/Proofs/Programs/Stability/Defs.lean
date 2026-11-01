/- Stability of programs under mean-square perturbations (round 3): shared definitions.

   The interface between the operator-norm bound of a Gaussian matrix (`OpNormBoundC`, proved with C = 8 in
   `Stability/OpNorm.lean`) and its users: programs whose inputs are only APPROXIMATELY rowwise functions of the
   earlier G-vars (Adam's entrywise update of an n × n matrix, smoothed non-smooth nonlinearities such as relu',
   uses whose limit input is in the span of earlier ones). The bound is proved
   (`opNormBoundC_eight`), so the users' operator-norm hypotheses are discharged.

   Conventions: width n, matrices `blk Ws w` with iid N(0, 1) entries under `matsLaw M n`, used with the factor
   1/√n (as `Ops.linear (1/√n)` in `GenX.gvarsT`). "In probability" is stated with the (outer) measure of the bad
   set, as in the master theorems. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Stab

variable {M : ℕ}

/-- The mean square (1/n) Σ_i v_i² of a width-n vector. -/
def ms {n : ℕ} (v : Fin n → ℝ) : ℝ := (∑ i, v i ^ 2) / n

/-- ‖A v‖² ≤ C² ‖v‖² for every v (the operator norm of A is at most |C|). -/
def OpNormLe {n : ℕ} (A : Fin n → Fin n → ℝ) (C : ℝ) : Prop :=
  ∀ v : Fin n → ℝ, ∑ i, (∑ j, A i j * v j) ^ 2 ≤ C ^ 2 * ∑ j, v j ^ 2

/-- A width-indexed random vector tends to 0 in mean square, in probability. -/
def MsToZero (V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ ms (V n Ws)}) atTop (nhds 0)

end TensorEngine.Programs.Stab
