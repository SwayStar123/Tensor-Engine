/- Slice facts at init: flipping block `e` of draw `p` negates a tensor's entries in coordinate class `e` of an axis
   and fixes the rest. Classes have a fixed size `b` (1: one coordinate; an op mixing pairs, rope's: 2). A sum over
   coordinates an input is sliced along, whose other factors `p` cannot affect, is a sum of pairwise orthogonal blocks:
   it reads CLT, each block's second moment at most `b` times its terms'. A block of one coordinate also gives the
   lower side (`exactAt`); a larger block may cancel inside, so it bounds the sum from above only. Two class
   partitions meet only where one is trivial, so a block never grows past the largest op's. A regroup (a row-major
   split of one axis) reads a digit of a coordinate: flipping the slices with that digit is one flip, so it passes
   only a one-coordinate slice. Trusted: the per-op odd slots (`Node.odd`), carries (`Node.carry`), class sizes
   (`Node.blocks`, width-independent), regroups (`Node.regroup`) and summed coordinates (`Node.sums`), and the flip
   symmetry of a draw. Soundness: Proofs/Core/Slices.lean. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Slices

open Dependence

/-- Per tensor, `(axis, p, b)`: a slice fact of draw `p` along that axis, in classes of size `b`. -/
abbrev Facts := List (String × List (Nat × String × Nat))

def Facts.at (fs : Facts) (t : String) : List (Nat × String × Nat) := (fs.lookup t).getD []

/-- The size of the coordinate classes `n` mixes along output axis `k`. -/
def blockAt (n : Node) (k : Nat) : Nat := (n.blocks.lookup k).getD 1

/-- Whether a slice in classes of `b` passes `n`'s carry along output axis `k`: one side's classes are single
    coordinates, a regroup's input's always. -/
def passes (n : Node) (k b : Nat) : Bool := b == 1 || (blockAt n k == 1 && !n.regroup.contains k)

/-- The op with input slot `i` dropped: what the flip must leave fixed. -/
def without (n : Node) (i : Nat) : Node := { n with ins := n.ins.eraseIdx i }

/-- A flip of `p` read through input slot `i` alone. -/
def through (a : Analysis) (n : Node) (i : Nat) (p : String) : Bool :=
  n.param != some p && a.fresh (without n i) p

/-- `n`'s own draw, read by no input. -/
def own (a : Analysis) (n : Node) : List String :=
  n.param.toList.filter fun p => a.fresh n p

/-- The slice facts of `n`'s output. A carry's start is the last layer's output, so it has none. -/
def step (cs : List Carry) (a : Analysis) (fs : Facts) (n : Node) : List (Nat × String × Nat) :=
  if cs.any (·.start == n.out) then [] else
  n.carry.flatMap fun
    | (k, none) => if n.odd.contains none then (own a n).map (k, ·, blockAt n k) else []
    | (k, some (i, ax)) => if n.odd.contains (some i) then
        (((n.ins[i]?).elim [] fs.at).filter fun (ax', p, b) => ax' == ax && passes n k b &&
          through a n i p).map fun (_, p, b) => (k, p, max b (blockAt n k))
      else []

/-- Facts in graph order; a tensor read before its producer has none. -/
def facts (ns : List Node) (cs : List Carry) (a : Analysis) : Facts :=
  ns.foldl (fun fs n => (n.out, step cs a fs n) :: fs) []

/-- `n` sums coordinates, each with an input slot sliced, in classes of one coordinate where `single`, by a draw read
    through that slot alone. -/
def slicedSum (single : Bool) (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  !n.sums.isEmpty && n.sums.all fun comp => comp.any fun (i, ax) =>
    (n.ins[i]?).any fun t => (fs.at t).any fun (ax', p, b) => ax' == ax && (!single || b == 1) && through a n i p

/-- `n`'s inputs and parameter pairwise uncorrelated: all but at most one flip alone under a draw, so each cross
    moment vanishes. An input is sliced by a draw read through that slot alone; the parameter is its own
    sign-symmetric draw. -/
def uncorrelated (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  let inputs := (List.range n.ins.length).filter fun i => !(n.ins[i]?).any fun t => (fs.at t).any fun (_, p, _) =>
    through a n i p
  let param := n.param.isSome && !(n.draw && !(own a n).isEmpty)
  inputs.length + (if param then 1 else 0) ≤ 1

/-- The sum reads CLT from above. -/
def sumAt : Analysis → Facts → Node → Bool := slicedSum false

/-- The sum reads CLT on both sides: its blocks are single terms. -/
def exactAt : Analysis → Facts → Node → Bool := slicedSum true

end TensorEngine.Core.Slices
