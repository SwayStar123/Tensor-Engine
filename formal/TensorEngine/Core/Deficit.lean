/- The least-deficit checker (`tensor_engine/deficit.py`): a stage's level is a point's slack that a bound proof shows
   no point of the rows and disjunctions (with the fixed variables at the point's values) goes below. The requirements'
   alternatives carry the slack (`a - s ≤ b`), the earlier stages' slacks are fixed at their levels: the shifted rows.
   Lines: `rows <row>*`, `fixed <indices>`, `point <q>*`, `disj <row>*` (one per disjunction), `slack <index>`,
   `proof <proof>` (`Core/SolverData.lean`'s formats). Soundness: `Proofs/Core/Deficit.lean` (`deficit_sound`).
   Lean core only. -/
import TensorEngine.Core.SolverData

namespace TensorEngine.Core.Deficit

open TensorEngine.Solver TensorEngine.Core.SolverData

structure Instance where
  rows : List Row
  fixed : List Nat
  point : List Rat
  disjunctions : List (List Row)
  slack : Nat
  proof : Proof

/-- The point as a function of the variable index (missing entries are 0). -/
def Instance.at (d : Instance) (i : Nat) : Rat := d.point.getD i 0

/-- The slack is free, the point meets every row and an alternative of every disjunction, and the proof bounds
`-slack` by its value at the point. -/
def Instance.accepts (d : Instance) : Bool :=
  !d.fixed.contains d.slack && d.rows.all (holdsAt · d.at) && disjOk d.disjunctions d.at &&
    proofOk d.disjunctions d.at d.fixed [(d.slack, -1)] (d.disjunctions.length + 2) d.rows d.proof

def line (d : Instance) (l : List String) : Except String Instance := do
  match l with
  | "rows" :: ts => do pure { d with rows := ← rowsOf ts }
  | ["fixed", is] => do pure { d with fixed := ← nats is }
  | "point" :: qs => do pure { d with point := ← qs.mapM rat }
  | "disj" :: ts => do pure { d with disjunctions := d.disjunctions ++ [← rowsOf ts] }
  | ["slack", i] => do pure { d with slack := ← nat i }
  | "proof" :: ts => do
    let (p, rest) ← (proof (ts.length + 1)).run ts
    if !rest.isEmpty then throw "trailing tokens after a proof"
    pure { d with proof := p }
  | t => throw s!"bad deficit line {t.take 2}"

def parse (lines : List String) : Except String Instance := do
  let ls := (lines.map fun l => (l.splitOn " ").filter (!·.isEmpty)).filter (!·.isEmpty)
  distinct ["rows", "fixed", "point", "slack", "proof"] ls
  ls.foldlM line ⟨[], [], [], [], 0, .leaf []⟩

/-- `accepted`, or the rejection. -/
def answer (lines : List String) : Except String String := do
  if (← parse lines).accepts then pure "accepted" else throw "rejected"

end TensorEngine.Core.Deficit
