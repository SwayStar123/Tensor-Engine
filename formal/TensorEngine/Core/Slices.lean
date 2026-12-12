/- Slice facts at init: flipping slice `e` of draw `p` along a parameter axis negates a tensor's entries at coordinate
   `e` of an axis and fixes the rest. A sum over coordinates an input is sliced along, whose other factors `p` cannot
   affect, has pairwise orthogonal terms: it reads CLT. Trusted: the per-op odd slots (`Node.odd`), carries
   (`Node.carry`) and summed coordinates (`Node.sums`), and the flip symmetry of a draw. Soundness:
   Proofs/Core/Slices.lean. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Slices

open Dependence

/-- Per tensor, `(axis, p)`: a slice fact of draw `p` along that axis. -/
abbrev Facts := List (String × List (Nat × String))

def Facts.at (fs : Facts) (t : String) : List (Nat × String) := (fs.lookup t).getD []

/-- The op with input slot `i` dropped: what the flip must leave fixed. -/
def without (n : Node) (i : Nat) : Node := { n with ins := n.ins.eraseIdx i }

/-- A flip of `p` read through input slot `i` alone. -/
def through (a : Analysis) (n : Node) (i : Nat) (p : String) : Bool :=
  n.param != some p && a.fresh (without n i) p

/-- `n`'s own draw, read by no input. -/
def own (a : Analysis) (n : Node) : List String :=
  n.param.toList.filter fun p => a.fresh n p

/-- The slice facts of `n`'s output. A carry's start is the last layer's output, so it has none. -/
def step (cs : List Carry) (a : Analysis) (fs : Facts) (n : Node) : List (Nat × String) :=
  if cs.any (·.start == n.out) then [] else
  n.carry.flatMap fun
    | (k, none) => if n.odd.contains none then (own a n).map (k, ·) else []
    | (k, some (i, ax)) => if n.odd.contains (some i) then
        (((n.ins[i]?).elim [] fs.at).filter fun (ax', p) => ax' == ax && through a n i p).map fun (_, p) => (k, p)
      else []

/-- Facts in graph order; a tensor read before its producer has none. -/
def facts (ns : List Node) (cs : List Carry) (a : Analysis) : Facts :=
  ns.foldl (fun fs n => (n.out, step cs a fs n) :: fs) []

/-- `n` sums coordinates, each with an input slot sliced by a draw read through that slot alone. -/
def sumAt (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  !n.sums.isEmpty && n.sums.all fun comp => comp.any fun (i, ax) =>
    (n.ins[i]?).any fun t => (fs.at t).any fun (ax', p) => ax' == ax && through a n i p

end TensorEngine.Core.Slices
