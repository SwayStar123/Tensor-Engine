/- The Dobrushin floor: a table L of rational lower bounds on a kernel's entries certifies an overlap floor c (every
   pair of rows shares at least c of L's mass), hence δ ≤ 1 - c; an outward-rounded exp certifies c < 1 / (d e^w),
   which with d = 4, w = 8 H is the executed Sinkhorn's floor (`sinkhorn_floor`). Soundness: `Proofs/Core/Dobrushin.lean`.
   Not yet a core query (outside `Core.Api`'s closure) and not read by the engine. -/
import TensorEngine.Ops
import TensorEngine.Core.Elementary

namespace TensorEngine.Core.Dobrushin

/-- min(1, min_{i,k} Σ_j min(L_ij, L_kj)). -/
def overlapFloor {m n : Nat} (L : Fin m → Fin n → Rat) : Rat :=
  ((List.finRange m).flatMap fun i => (List.finRange m).map fun k => Ops.sumFin n fun j => min (L i j) (L k j)).foldl
    min 1

/-- 0 < c ≤ the table's overlap floor. -/
def check {m n : Nat} (L : Fin m → Fin n → Rat) (c : Rat) : Bool := decide (0 < c ∧ c ≤ overlapFloor L)

/-- 0 < d, 0 < c and c < 1 / (d e^w), through the interval exp of -w. -/
def checkExp (d w c : Rat) : Bool :=
  decide (0 < d ∧ 0 < c) && Interval.Ival.loGt (Interval.Ival.exp (Interval.Ival.ofRat (-w) (-w))) (d * c)

end TensorEngine.Core.Dobrushin
