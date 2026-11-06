/- First derivatives of the executed Sinkhorn potentials. -/
import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.SinkhornSensitivity.Conditional
import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian
import TensorEngine.Proofs.SinkhornSensitivity.BlockOsc
import TensorEngine.Proofs.SinkhornSensitivity.Constants
import TensorEngine.Proofs.SinkhornSensitivity.Scalar

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- The explicitly differentiated potential iteration along a differentiable input curve. -/
noncomputable def potDeriv (ε : ℝ) (B : ℝ → Fin n → Fin n → ℝ)
    (B1 : ℝ → Fin n → Fin n → ℝ) : ℕ → ℝ → State n
  | 0, s =>
      (0, fun j => -(∑ i, Real.exp (B s i j) * B1 s i j) /
        ((∑ i, Real.exp (B s i j)) + ε))
  | k + 1, s =>
      let z := pot ε (B s) k
      let v := potDeriv ε B B1 k s
      let vx := fun i =>
        (∑ j, rowW ε (B s) z.1 z.2 i j * (B1 s i j + v.2 j)) +
          rowA ε (B s) z.1 z.2 i * v.1 i
      let vy := fun j =>
        (∑ i, colW ε (B s) (rowPot ε (B s) z.1 z.2) z.2 j i *
          (vx i - B1 s i j)) +
          colA ε (B s) (rowPot ε (B s) z.1 z.2) z.2 j * v.2 j
      (vx, vy)



end TensorEngine.SinkhornSensitivity
