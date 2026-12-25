/- Slice facts at init: flipping block `e` of draw `p` negates a tensor's entries in coordinate class `e` of an axis
   and fixes the rest. Classes have a fixed size `b` (1: one coordinate; an op mixing pairs, rope's: 2). A sum over
   coordinates an input is sliced along, whose other factors `p` cannot affect, is a sum of pairwise orthogonal blocks:
   it reads CLT, each block's second moment at most `b` times its terms'. A block of one coordinate also gives the
   lower side (`slicedSum true`); a larger block may cancel inside, so it bounds the sum from above only. Two class
   partitions meet only where one is trivial, so a block never grows past the largest op's. A regroup (a row-major
   split of one axis) reads a digit of a coordinate: flipping the slices with that digit is one flip, so it passes
   only a one-coordinate slice. Trusted: the per-op odd slots (`Node.odd`: `GOp.decideOdd`, its parity table's
   kernels), carries, class sizes, regroups and joint carries (`Node.carry`, `Node.blocks`, `Node.regroup`,
   `Node.joint`: `Core/SliceParity.lean`, proved against the op's term's value), summed coordinates (`Node.sums`), the
   flip symmetry of a draw, and that an op reads its inputs only through its slots (`through` does not see an input
   read through `reads=`). Soundness: Proofs/Core/Slices.lean (the decisions
   supply the hypotheses of Proofs/Core/Orthogonal.lean's second-moment lemmas).

   A fact's draw is a set: a joint carry's output is negated in a class by flipping that class of every slot's slice
   together, since the flips of independent draws compose to a measure-preserving involution. Each slot reads none of
   the other slots' draws (`through`), so the union flip negates each slot's class alone, and disjointness keeps a
   draw from being flipped twice. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Slices

open Dependence

/-- Per tensor, `(axis, ps, b)`: a slice fact of the draws `ps` flipped together along that axis, in classes of
    size `b`. -/
abbrev Facts := List (String × List (Nat × List String × Nat))

def Facts.at (fs : Facts) (t : String) : List (Nat × List String × Nat) := (fs.lookup t).getD []

/-- The size of the coordinate classes `n` mixes along output axis `k`. -/
def blockAt (n : Node) (k : Nat) : Nat := (n.blocks.lookup k).getD 1

/-- Whether a slice in classes of `b` passes `n`'s carry along output axis `k`: one side's classes are single
    coordinates, a regroup's input's always. -/
def passes (n : Node) (k b : Nat) : Bool := b == 1 || (blockAt n k == 1 && !n.regroup.contains k)

/-- The op with input slot `i` dropped: what the flip must leave fixed. -/
def without (n : Node) (i : Nat) : Node := { n with ins := n.ins.eraseIdx i }

/-- A flip of `ps` read through input slot `i` alone. -/
def through (a : Analysis) (n : Node) (i : Nat) (ps : List String) : Bool :=
  ps.all fun p => n.param != some p && a.fresh (without n i) p

/-- `n`'s own draw, read by no input. -/
def own (a : Analysis) (n : Node) : List String :=
  n.param.toList.filter fun p => a.fresh n p

/-- Every choice of one element from `f x` per `x`. -/
def picks {α β : Type} (f : α → List β) : List α → List (List β)
  | [] => [[]]
  | x :: xs => (f x).flatMap fun y => (picks f xs).map (y :: ·)

/-- A sum's facts along output axis `k` from its slots' `srcs`: one fact per slot, jointly flipped. The draws are
    disjoint and at most one slot's classes exceed one coordinate. -/
def jointFacts (a : Analysis) (fs : Facts) (n : Node) (k : Nat) (srcs : List (Nat × Nat)) :
    List (Nat × List String × Nat) :=
  if srcs.isEmpty || srcs.map (·.1) != List.range n.ins.length then [] else
  (picks (fun (i, ax) => ((n.ins[i]?).elim [] fs.at).filter fun (ax', ps, b) =>
      ax' == ax && passes n k b && through a n i ps) srcs).filterMap fun ch =>
    if (ch.flatMap (·.2.1)).Nodup && (ch.filter (·.2.2 > 1)).length ≤ 1 then
      some (k, ch.flatMap (·.2.1), ch.foldl (fun m f => max m f.2.2) (blockAt n k))
    else none

/-- The slice facts of `n`'s output. A carry's start is the last layer's output, so it has none. -/
def step (cs : List Carry) (a : Analysis) (fs : Facts) (n : Node) : List (Nat × List String × Nat) :=
  if cs.any (·.start == n.out) then [] else
  (n.carry.flatMap fun
    | (k, none) => if n.odd.contains none then (own a n).map (k, [·], blockAt n k) else []
    | (k, some (i, ax)) => if n.odd.contains (some i) then
        (((n.ins[i]?).elim [] fs.at).filter fun (ax', ps, b) => ax' == ax && passes n k b &&
          through a n i ps).map fun (_, ps, b) => (k, ps, max b (blockAt n k))
      else []) ++ n.joint.flatMap fun (k, srcs) => jointFacts a fs n k srcs

/-- Facts in graph order; a tensor read before its producer has none. -/
def facts (ns : List Node) (cs : List Carry) (a : Analysis) : Facts :=
  ns.foldl (fun fs n => (n.out, step cs a fs n) :: fs) []

/-- Summed coordinate `comp` of `n` has an input slot sliced along it, in classes of one coordinate where `single`, by
    a draw read through that slot alone. -/
def slicedComp (single : Bool) (a : Analysis) (fs : Facts) (n : Node) (comp : List (Nat × Nat)) : Bool :=
  comp.any fun (i, ax) =>
    (n.ins[i]?).any fun t => (fs.at t).any fun (ax', ps, b) => ax' == ax && (!single || b == 1) && through a n i ps

/-- `n` sums coordinates, each `slicedComp`. -/
def slicedSum (single : Bool) (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  !n.sums.isEmpty && n.sums.all (slicedComp single a fs n)

/-- `n`'s inputs and parameter pairwise uncorrelated: all but at most one flip alone under a draw, so each cross
    moment vanishes. An input is sliced by a draw read through that slot alone; the parameter is its own
    sign-symmetric draw. -/
def uncorrelated (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  let inputs := (List.range n.ins.length).filter fun i => !(n.ins[i]?).any fun t => (fs.at t).any fun (_, ps, _) =>
    through a n i ps
  let param := n.param.isSome && !(n.draw && !(own a n).isEmpty)
  inputs.length + (if param then 1 else 0) ≤ 1

end TensorEngine.Core.Slices
