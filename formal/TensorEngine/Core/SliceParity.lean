/- Slice parity: each node of a valued term (`Core/TermEval`) under flipping the sign of any set of one label's
   coordinates of one flip target (an op input, or every parameter leaf), the rest fixed: `zero`, `even` (unchanged),
   `odd` (negated exactly at the flipped coordinates) or `unknown`, by `Interval.Parity`'s calculus
   (`Core/Parity.lean`). Elementwise nodes follow `parityOps`; a contraction or reduction keeps a parity along the
   other labels and, over the flipped label, keeps only evenness; a one-operand move keeps it where it moves no
   coordinate of that label. A node outside `TermEval`'s value semantics (`Valued.nodeOk`) is unknown, as is every
   move along the label (rope's pair rotation, a radix regroup: no `blocks` or `regroup` carry is derived). The
   certificate's slice carries (`Core/Slices.lean`) are an op's output axes odd under a flip of an input's axis or its
   parameter's along that axis's label, at init (a parameter that starts at zero is zero under an input's flip).
   Soundness against `Valued.eval`: `Proofs/Core/SliceParity.lean`. Trusted: the wire (`vt`: the op's term, its
   inputs' and output's axis labels), that `TermEval` is the op's value where `nodeOk` holds, and the parameter's
   init law (`law`). -/
import TensorEngine.Core.Parity
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

open Interval (Parity parityOps)

namespace Valued

variable (t : Valued)

/-- Whether node `n` reads the flip target: op input `i` (`some i`), or a parameter leaf (`none`). -/
def flipped (tgt : Option Nat) (n : Nat) : Bool :=
  match t.nd n, tgt with
  | .input j _, some i => j == i
  | .leaf _, none => t.val n == .param
  | _, _ => false

/-- A `co` function's parity where `parityOps` (or `where`'s selection) gives one. -/
def fnSpecial : Fn → List Parity → Option Parity
  | .add, [a, b] => some (parityOps.add a b)
  | .sub, [a, b] => some (parityOps.sub a b)
  | .mul, [a, b] => some (parityOps.mul a b)
  | .div, [a, b] => if a == .zero || b == .zero then none else some (a.mul b)
  | .neg, [a] => some (parityOps.neg a)
  | .identity, [a] => some a
  | .tanh, [a] => some (parityOps.tanh a)
  | .sin, [a] => parityOps.sin a
  | .sq, [a] => some (parityOps.sq a)
  | .abs, [a] => parityOps.abs a
  | .where, [c, a, b] => if c.isEven then some (a.add b) else none
  | _, _ => none

/-- A `co` node's parity from its operands': `fnSpecial`, else evenness kept (`Parity.map`). -/
def fnParity (f : Fn) (ps : List Parity) : Parity := (fnSpecial f ps).getD (Parity.map ps)

/-- Over `ls`: a parity kept along other labels, only evenness over `l`. -/
def across (l : Nat) (ls : List Nat) (p : Parity) : Parity := if ls.contains l then Parity.map [p] else p

/-- Node `n`'s parity under the flip of `tgt` along label `l`, given its operands' (`p`); parameter leaves are zero
    where `pz`. -/
def sliceStep (pz : Bool) (tgt : Option Nat) (l : Nat) (p : Nat → Parity) (n : Nat) : Parity :=
  if !t.nodeOk n then .unknown else
  match t.nd n with
  | .input _ ls => if t.flipped tgt n then (if ls.contains l then .odd else .unknown) else .even
  | .leaf ls =>
    if t.flipped tgt n then (if ls.contains l then .odd else .unknown) else
    match t.val n with
    | .lit q => parityOps.rat q
    | .param => if pz then .zero else .even
    | _ => .even
  | .draw _ | .pred .. => .even
  | .stop _ a => p a
  | .co _ fn args => (Fn.ofName fn).elim .unknown fun f => fnParity f (args.map p)
  | .ein ls args => across l (t.summed ls args) (args.foldl (fun q a => q.mul (p a)) .even)
  | .red _ over a _ => match t.val n with
    | .how .max => Parity.map [p a]
    | _ => across l over (p a)
  | .move _ [(a, axes, _)] => if axes.contains l then .unknown else p a
  | _ => .unknown

/-- Every node's parity, in node order (as `values`). -/
def sliceParities (pz : Bool) (tgt : Option Nat) (l : Nat) : Array Parity :=
  (List.range t.term.nodes.size).foldl (fun ps n => ps.push (t.sliceStep pz tgt l (ps.getD · .unknown) n)) #[]

/-- The output's parity. -/
def sliceParity (pz : Bool) (tgt : Option Nat) (l : Nat) : Parity :=
  (t.sliceParities pz tgt l).getD t.term.root .unknown

/-- Whether `l` labels exactly one of the dims `ds`. -/
def once (ds : Dims) (l : Nat) : Bool := (ds.map (·.2)).count l == 1

/-- The slice carries (`Node.carry`): per output axis `k` labelled once by `l`, its parameter's (`none`, where it has
    one) and each input axis `(i, ax)` labelled once by `l` whose flip along `l` leaves the output odd, the parameter
    zero where it starts so (`pz`: the carry is a fact at init). -/
def carries (xs : List Dims) (y : Dims) (param pz : Bool) : List (Nat × Option (Nat × Nat)) :=
  y.zipIdx.flatMap fun ((_, l), k) =>
    if !once y l then [] else
    (if param && t.sliceParity false none l == .odd then [(k, none)] else []) ++
      xs.zipIdx.filterMap fun (x, i) => (x.findIdx? (·.2 == l)).bind fun ax =>
        if once x l && t.sliceParity pz (some i) l == .odd then some (k, some (i, ax)) else none

end Valued

end TensorEngine.Core.Term
