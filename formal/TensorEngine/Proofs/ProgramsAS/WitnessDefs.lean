/- The NETSOR⊤+ programs of the strictness witnesses (`Witness.lean`): K = 5 instructions over four matrices, the
   rectifier `Ops.relu` in the inputs. `wPhi` reads the moments m1 = ⟨g0⟩_n, m2 = ⟨g1⟩_n; `vPhi` reads m1 and g0. -/
import TensorEngine.Ops.Elementwise
import TensorEngine.Proofs.Programs.General.Defs

noncomputable section

namespace TensorEngine.ProgramsAS.Witness

open Programs (eg)

/-- Matrices: 0, 1, 2 used once, 3 used at instructions 3 and 4. -/
def wMat (k : ℕ) : Fin 4 := ⟨min k 3, by omega⟩

def wTr (_ : ℕ) : Bool := false

def wSig (_ : ℕ) : ℝ := 1

/-- The inputs: x^3 = relu(relu(m1)² − |m2|)·1, constant 1 otherwise. -/
def wPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m _ =>
  if k = 3 then Ops.relu (Ops.relu (eg m 1) ^ 2 - |eg m 2|) else 1

/-- The moments: m1 = ⟨g0⟩_n, m2 = ⟨g1⟩_n (0 otherwise). -/
def wPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u =>
  if k = 1 then eg u 0 else if k = 2 then eg u 1 else 0

/-- Matrices: 0, 1 used once, 2 used at instructions 2, 3, 4. -/
def vMat (k : ℕ) : Fin 4 := ⟨min k 2, by omega⟩

/-- The inputs: x^3 = 1 + relu(m1)·g0, constant 1 otherwise. -/
def vPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if k = 3 then 1 + Ops.relu (eg m 1) * eg u 0 else 1

end TensorEngine.ProgramsAS.Witness
