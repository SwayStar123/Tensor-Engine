/- Stability of programs under mean-square perturbations (round 3): shared definitions.

   The interface between the operator-norm bound of a Gaussian matrix (`OpNormBound`, proved in
   `Stability/OpNorm.lean`) and its users: programs whose inputs are only APPROXIMATELY rowwise functions of the
   earlier G-vars (Adam's entrywise update of an n × n matrix, smoothed non-smooth nonlinearities such as relu',
   uses whose limit input is in the span of earlier ones). The bound is proved
   (`opNormBound_holds`, C = 8), so `OpNormBound M` hypotheses of the users are discharged.

   Conventions: width n, matrices `blk Ws w` with iid N(0, 1) entries under `matsLaw M n`, used with the factor
   1/√n (as `Ops.linear (1/√n)` in `GenX.gvarsT`). "In probability" is stated with the (outer) measure of the bad
   set, as in the master theorems. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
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

/-- Every matrix of the family, scaled by 1/√n, has operator norm at most C with probability → 1
    (Gaussian n × n matrices: proved with C = 8, `opNormBoundC_eight` / `opNormBound_holds` in
    `Stability/OpNorm.lean`; true for any C > 2, not proved here). -/
def OpNormBound (M : ℕ) : Prop :=
  ∃ C : ℝ, ∀ w : Fin M, Tendsto (fun n => matsLaw M n
    {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) C}) atTop (nhds 0)

/-- A width-indexed random vector tends to 0 in mean square, in probability. -/
def MsToZero (V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ ms (V n Ws)}) atTop (nhds 0)

end TensorEngine.Programs.Stab
