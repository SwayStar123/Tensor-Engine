/- First derivatives of the executed Sinkhorn potentials. -/
import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.SinkhornSensitivity.Conditional
import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian
import TensorEngine.Proofs.SinkhornSensitivity.BlockOsc
import TensorEngine.Proofs.SinkhornSensitivity.Constants
import TensorEngine.Proofs.SinkhornSensitivity.Scalar
import TensorEngine.Proofs.SinkhornSensitivity.SweepDeriv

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

/-- The explicit recursion `potDeriv` differentiates every executed potential iterate. -/
theorem pot_hasDerivAt [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ s i j, HasDerivAt (fun r => B r i j) (B1 s i j) s) :
    ∀ k s,
      (∀ i, HasDerivAt (fun r => (pot ε (B r) k).1 i)
        ((potDeriv ε B B1 k s).1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (pot ε (B r) k).2 j)
        ((potDeriv ε B B1 k s).2 j) s) := by
  classical
  intro k
  induction k with
  | zero =>
      intro s
      constructor
      · intro i
        simpa [pot, initPot, potDeriv] using (hasDerivAt_const s (0 : ℝ))
      · intro j
        have H := colPot_hasDerivAt ε hε s B
          (fun _ _ => 0) (fun _ _ => 0) (B1 s)
          (fun _ => 0) (fun _ => 0) (hB s)
          (fun i => hasDerivAt_const s (0 : ℝ))
          (fun j => hasDerivAt_const s (0 : ℝ)) j
        convert H using 1
        · simp [pot, initPot, colPot]
        · simp [potDeriv, colW, colA, div_mul_eq_mul_div, ← Finset.sum_div]
          ring
  | succ k ih =>
      intro s
      have hk := ih s
      let z : ℝ → State n := fun r => pot ε (B r) k
      let v : State n := potDeriv ε B B1 k s
      let vx : Fin n → ℝ := fun i =>
        (∑ j, rowW ε (B s) (z s).1 (z s).2 i j * (B1 s i j + v.2 j)) +
          rowA ε (B s) (z s).1 (z s).2 i * v.1 i
      have hx : ∀ i, HasDerivAt (fun r => rowPot ε (B r) (z r).1 (z r).2 i)
          (vx i) s := fun i => rowPot_hasDerivAt ε hε s B
            (fun r => (z r).1) (fun r => (z r).2) (B1 s) v.1 v.2
            (hB s) hk.1 hk.2 i
      constructor
      · intro i
        simpa [pot, Function.iterate_succ_apply', sweep, potDeriv, z, v, vx] using hx i
      · intro j
        have hy := colPot_hasDerivAt ε hε s B
          (fun r => rowPot ε (B r) (z r).1 (z r).2) (fun r => (z r).2)
          (B1 s) vx v.2 (hB s) hx hk.2 j
        simpa [pot, Function.iterate_succ_apply', sweep, potDeriv, z, v, vx] using hy

#print axioms pot_hasDerivAt



end TensorEngine.SinkhornSensitivity
