import TensorEngine.Ops.Sinkhorn
import TensorEngine.OpsReal
/-! Signed potentials of the executed Sinkhorn (`Ops.sinkhorn`, gpt-6-pro p19 §3.2): a state z = (x, y) stands for the matrix exp (B i j - x i + y j), with B the log of the softmax-plus-eps input. -/

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- A potential state: row potentials `x`, column potentials `y`. -/
abbrev State (n : ℕ) := (Fin n → ℝ) × (Fin n → ℝ)

/-- Row potential after a row normalisation (p19 (10)). -/
noncomputable def rowPot (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.log (∑ j, Real.exp (B i j + y j) + ε * Real.exp (x i))

/-- Column potential after a column normalisation (p19 (11)); `x` is the row potential after the row step. -/
noncomputable def colPot (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (j : Fin n) : ℝ :=
  -Real.log (∑ i, Real.exp (B i j - x i) + ε * Real.exp (-y j))

/-- One row-then-column round on potentials. -/
noncomputable def sweep (ε : ℝ) (B : Fin n → Fin n → ℝ) (z : State n) : State n :=
  (rowPot ε B z.1 z.2, colPot ε B (rowPot ε B z.1 z.2) z.2)

/-- The initial column step (p19 (12)). -/
noncomputable def initPot (ε : ℝ) (B : Fin n → Fin n → ℝ) : State n :=
  (0, fun j => -Real.log (∑ i, Real.exp (B i j) + ε))

/-- Potentials after the initial column step and `k` rounds: `Ops.sinkhorn (k + 1)`'s state. -/
noncomputable def pot (ε : ℝ) (B : Fin n → Fin n → ℝ) (k : ℕ) : State n :=
  (sweep ε B)^[k] (initPot ε B)

/-- The matrix a potential state stands for. -/
noncomputable def scaled (B : Fin n → Fin n → ℝ) (z : State n) : Fin n → Fin n → ℝ :=
  fun i j => Real.exp (B i j - z.1 i + z.2 j)

/-- The log of the executed softmax-plus-eps input. -/
noncomputable def logInput (ε : ℝ) (Z : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => Real.log (Ops.sinkhornSoftmax ε Z i j)

/-- The state's combined (row and column) coordinates oscillate by at most `D`. -/
def OscLe (z : State n) (D : ℝ) : Prop :=
  ∀ a b : Fin n ⊕ Fin n, |Sum.elim z.1 z.2 a - Sum.elim z.1 z.2 b| ≤ D

end TensorEngine.SinkhornSensitivity
