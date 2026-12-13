/- The program of the degenerate witness of `rankStableG_pw` (`StepPivotWitness.lean`): g0 = A 1, g1 = W 1[g0 > 0],
   g2 = W 1[g0 ≥ 0], g3 = W 1 (definitions only). -/
import TensorEngine.Proofs.Programs.NonSmooth.MlpDefs

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- Matrices: A for instruction 0, W after. -/
def aeMat (k : ℕ) : Fin 2 := if k = 0 then 0 else 1

/-- 1[e ≥ 0], written 1 − 1[−e > 0]. -/
def stepGeE {d : ℕ} (e : PExpr d) : PExpr d :=
  .comp (fun v : Fin 1 → ℝ => 1 - v 0) ![.step (.comp (fun v : Fin 1 → ℝ => -v 0) ![e])]

/-- The inputs: 1, 1[g0 > 0], 1[g0 ≥ 0], then 1. -/
def aePhiE (a : ℕ) : PExpr (a + a) :=
  if a = 1 then .step (rowE a 0) else if a = 2 then stepGeE (rowE a 0) else cstE 1

end TensorEngine.Programs.GenX.NonSmooth
