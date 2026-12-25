/- Max-plus rows over a graph: node `dst` is at least node `src` plus `gain` (an edge), and at least its seed. `solve`
   gives their least solution, or none where its passes find none (`Proofs/Core/MaxPlus.lean`: `solve_holds`,
   `solve_least`). The certificate's
   backward pass is one instance (`Core/StepCoef.lean`): a tensor's gradient is the largest of what its readers send it.
   Lean core only. -/

namespace TensorEngine.Core.MaxPlus

structure Edge where
  src : Nat
  dst : Nat
  gain : Rat

/-- A node's value: `none` is no value, below every value. -/
abbrev Values := List (Option Rat)

def ole : Option Rat → Option Rat → Bool
  | none, _ => true
  | some _, none => false
  | some x, some y => decide (x ≤ y)

def omax (a b : Option Rat) : Option Rat := if ole a b then b else a

/-- Node `i`'s value (`none` past the end). -/
def Values.at (v : Values) (i : Nat) : Option Rat := (v[i]?).getD none

/-- What edge `e` sends its target at `v`. -/
def Edge.sends (e : Edge) (v : Values) : Option Rat := (v.at e.src).map (· + e.gain)

/-- One pass: every target raised to what its edge sends. -/
def relax (es : List Edge) (v : Values) : Values :=
  es.foldl (fun v e => v.set e.dst (omax (v.at e.dst) (e.sends v))) v

/-- `v` meets every seed and every edge's row. -/
def holds (es : List Edge) (seeds v : Values) : Bool :=
  (List.range seeds.length).all (fun i => ole (seeds.at i) (v.at i)) && es.all fun e => ole (e.sends v) (v.at e.dst)

/-- At most `n` passes, stopping at the first that changes nothing. -/
def iterate (es : List Edge) : Nat → Values → Values
  | 0, v => v
  | n + 1, v =>
    let w := relax es v
    if w == v then v else iterate es n w

/-- The passes' result where it meets every seed and row, then the least such values (`solve_least`); else none (as
    on a seeded cycle of positive gain; that none means no solution is not proved). -/
def solve (es : List Edge) (seeds : Values) : Option Values :=
  let v := iterate es (seeds.length + 1) seeds
  if holds es seeds v then some v else none

end TensorEngine.Core.MaxPlus
