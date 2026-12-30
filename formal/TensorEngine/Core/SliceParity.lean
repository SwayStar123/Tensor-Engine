/- Slice parity: each node of a valued term (`Core/TermEval`) under flipping the sign of a set of one label's
   coordinates of one flip target (an op input, every op input, or every parameter leaf), the rest fixed: `zero`,
   `even` (unchanged), `odd` (negated exactly at the flipped coordinates of the label it carries) or `unknown`, by
   `Interval.Parity`'s calculus (`Core/Parity.lean`). Elementwise nodes follow `parityOps` where every odd operand
   carries one label; a contraction or reduction keeps a parity along the other labels and, over the carried label,
   keeps only evenness; a one-operand move keeps an even, zero or unknown parity, and an odd one where it moves no
   coordinate of the carried label. Along it, two moves keep it: rope's half roll, under a flip closed under it
   (`pairs`: the certificate's `blocks`, classes of two), and a radix of the flipped label, under a flip of the
   coordinates whose digit along `dst` lies in a set, which it carries to that digit (the certificate's `regroup`). A
   node outside `TermEval`'s value semantics (`Valued.nodeOk`) is even where it computes from its operands alone
   (`ofOperands`) and they are even, else unknown. The certificate's slice carries (`Core/Slices.lean`) are an op's
   output axes odd under a flip of an input's axis or its parameter along that axis's label (or, regrouped, a digit of
   it), its joint carries the same under a flip of every input, at init (a parameter that starts at zero is zero under
   an input's flip). Soundness: `Proofs/Core/SliceParity.lean`, against `TermEval`'s step at the `nodeOk` nodes and
   any function of the operands' values at the others (`evalWith`). Trusted: the wire (`vt`: the op's term, its
   inputs' and output's axis labels), that `TermEval`'s step is the op's at the `nodeOk` nodes (torch-differential
   only on whole `evaluable` terms, `tests/test_lean_differential_term.py`), that the other `ofOperands` nodes compute
   from their operands, that a half roll's extent is even (its orbits are then the pairs `blocks` declares; the
   extent is symbolic on the wire, and rope, the one op that emits one, refuses odd sizes: `Rope.validate_shape`),
   and the parameter's init law (`law`). -/
import TensorEngine.Core.Parity
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

open Interval (Parity parityOps)

/-- What a flip negates: the parameter leaves, op input `i`, or every op input. -/
inductive Target where
  | param
  | input (i : Nat)
  | inputs
  deriving DecidableEq

/-- A slice-parity question: flip target along label `l`, the parameter zero (`pz`), the flip closed under the half
    roll along `l` (`pairs`), a radix of `l` carried to digit `dst`. -/
structure Ask where
  pz : Bool
  tgt : Target
  l : Nat
  pairs : Bool := false
  dst : Option Nat := none

/-- A node's parity and the label whose flipped coordinates an odd one is negated at. -/
abbrev Signed := Parity × Nat

/-- Half a label's extent: rope's roll. -/
def half (l : Nat) : Size := .div (.axis l) (.lit 2)

namespace Valued

variable (t : Valued)

/-- Whether node `n` reads the flip target. -/
def flipped (tgt : Target) (n : Nat) : Bool :=
  match t.nd n, tgt with
  | .input j _, .input i => j == i
  | .input .., .inputs => true
  | .leaf _, .param => t.val n == .param
  | _, _ => false

/-- A `co` function's parity where `parityOps` (or `where`'s selection) gives one. -/
def fnSpecial : Fn → List Parity → Option Parity
  | .add, [a, b] => some (parityOps.add a b)
  | .sub, [a, b] => some (parityOps.sub a b)
  | .mul, [a, b] => some (parityOps.mul a b)
  | .div, [a, b] => if a == .zero || b == .zero then none else some (a.mul b)
  | .neg, [a] => some (parityOps.neg a)
  | .identity, [a] => some a
  | .kernel .tanh, [a] => some (parityOps.tanh a)
  | .kernel .sin, [a] => parityOps.sin a
  | .sq, [a] => some (parityOps.sq a)
  | .kernel .abs, [a] => parityOps.abs a
  | .where, [c, a, b] => if c.isEven then some (a.add b) else none
  | _, _ => none

/-- A `co` node's parity from its operands': `fnSpecial`, else evenness kept (`Parity.map`). -/
def fnParity (f : Fn) (ps : List Parity) : Parity := (fnSpecial f ps).getD (Parity.map ps)

/-- Over `ls`: a parity kept along other labels, only evenness over `l`. -/
def across (l : Nat) (ls : List Nat) (p : Parity) : Parity := if ls.contains l then Parity.map [p] else p

/-- The label every odd operand carries (`d` without one); none where two differ. -/
def joint (d : Nat) (ps : List Signed) : Option Nat :=
  match ps.filter (·.1 == .odd) with
  | [] => some d
  | q :: qs => if qs.all (·.2 == q.2) then some q.2 else none

/-- The label an odd operand's move along `lab` (its one axis `x`) leaves it odd along: the half roll under a
    pair-closed flip (`pairs`), a radix of the flipped label to the digit `dst`; none for any other. -/
def along (q : Ask) (lab x : Nat) : Action → Option Nat
  | .roll out s _ => if q.pairs && x == q.l && lab == q.l && out == q.l && s == half q.l then some lab else none
  | .radix _ outs => match q.dst with
    | some m => if x == q.l && lab == q.l && outs.contains m then some m else none
    | none => none
  | _ => none

/-- Whether node `n`'s value is a function of its operands' alone (it reads no input, leaf, draw or loop state). -/
def ofOperands (n : Nat) : Bool := match t.nd n with
  | .co .. | .ein .. | .red .. | .sel .. | .move .. | .shape .. | .pred .. | .table .. | .stop .. => true
  | _ => false

/-- Node `n`'s parity under the flip `q`, given its operands' (`p`). -/
def sliceStep (q : Ask) (p : Nat → Signed) (n : Nat) : Signed :=
  if !t.nodeOk n then
    (if t.ofOperands n && (t.nd n).refs.all fun a => (p a).1.isEven then .even else .unknown, q.l) else
  match t.nd n with
  | .input _ ls => (if t.flipped q.tgt n then (if ls.contains q.l then .odd else .unknown) else .even, q.l)
  | .leaf ls =>
    (if t.flipped q.tgt n then (if ls.contains q.l then .odd else .unknown) else
    match t.val n with
    | .lit r => parityOps.rat r
    | .param => if q.pz then .zero else .even
    | _ => .even, q.l)
  | .draw _ | .pred .. => (.even, q.l)
  | .stop _ a => p a
  | .co _ fn args => match Fn.ofName fn, joint q.l (args.map p) with
    | some f, some lab => (fnParity f (args.map (p · |>.1)), lab)
    | _, _ => (.unknown, q.l)
  | .ein ls args => match joint q.l (args.map p) with
    | some lab => (across lab (t.summed ls args) (args.foldl (fun r a => r.mul (p a).1) .even), lab)
    | none => (.unknown, q.l)
  | .red _ over a _ => match t.val n with
    | .how .max => (Parity.map [(p a).1], (p a).2)
    | _ => (across (p a).2 over (p a).1, (p a).2)
  | .move _ [(a, axes, act)] =>
    if !axes.all (t.labelsOf a).contains then (.unknown, q.l) else
    if (p a).1 != .odd || !axes.contains (p a).2 then p a else
    match axes with
    | [x] => ((along q (p a).2 x act).map fun lab => (.odd, lab)).getD (.unknown, q.l)
    | _ => (.unknown, q.l)
  | _ => (.unknown, q.l)

/-- Every node's parity, in node order (as `values`). -/
def sliceParities (q : Ask) : Array Signed :=
  (List.range t.term.nodes.size).foldl (fun ps n => ps.push (t.sliceStep q (ps.getD · (.unknown, q.l)) n)) #[]

/-- The output's parity. -/
def sliceParity (q : Ask) : Signed := (t.sliceParities q).getD t.term.root (.unknown, q.l)

/-- Whether the output is odd along `m` under the flip `q`. -/
def oddAt (q : Ask) (m : Nat) : Bool := t.sliceParity q == (.odd, m)

/-- Whether `l` labels exactly one of the dims `ds`. -/
def once (ds : Dims) (l : Nat) : Bool := (ds.map (·.2)).count l == 1

/-- Whether every parameter leaf has label `l`, at one axis position (so flipping it is flipping a parameter axis). -/
def paramOnce (l : Nat) : Bool :=
  match (List.range t.term.nodes.size).filterMap fun n => match t.nd n with
    | .leaf ls => if t.val n == .param then some (ls.idxOf? l) else none
    | _ => none with
  | [] => false
  | i :: is => i.isSome && is.all (· == i)

/-- Output label `m`'s carries, each with the question that made it odd along `m`: the parameter (`none`, where it
    has `m` at one axis, `paramOnce`) and each input axis `(i, ax)` labelled once by `m`, under a flip along `m`,
    else a pair-closed one; each input axis labelled once by another label, under a flip of the coordinates whose
    digit along `m` lies in a set. The parameter is zero where it starts so (`pz`: a carry is a fact at init). -/
def found (xs : List Dims) (param pz : Bool) (m : Nat) : List (Option (Nat × Nat) × Ask) :=
  let first := fun (qs : List Ask) => qs.find? (t.oddAt · m)
  let both := fun (tgt : Target) (pz : Bool) => first [{ pz, tgt, l := m }, { pz, tgt, l := m, pairs := true }]
  let own := if param && t.paramOnce m then ((both .param false).map (none, ·)).toList else []
  let ins := xs.zipIdx.filterMap fun (x, i) =>
    (x.findIdx? (·.2 == m)).bind fun ax => if once x m then (both (.input i) pz).map (some (i, ax), ·) else none
  let regrouped := xs.zipIdx.flatMap fun (x, i) => x.zipIdx.filterMap fun ((_, l), ax) =>
    if l != m && once x l then (first [{ pz, tgt := .input i, l, dst := some m }]).map (some (i, ax), ·) else none
  own ++ ins ++ regrouped

/-- Output label `m`'s joint carry: each of two or more inputs' axis labelled once by `m`, where flipping every input
    along `m` leaves the output odd along `m`. -/
def jointAt (xs : List Dims) (pz : Bool) (m : Nat) : Option (List (Nat × Nat)) :=
  if xs.length < 2 || !t.oddAt { pz, tgt := .inputs, l := m } m then none else
  let srcs := xs.zipIdx.filterMap fun (x, i) => if once x m then (x.findIdx? (·.2 == m)).map (i, ·) else none
  if srcs.length == xs.length then some srcs else none

/-- An op's slice carries (`Node.carry`), the class sizes of its output axes (`Node.blocks`: 2 where a pair-closed
    flip made a carry), the axes a regroup made one of (`Node.regroup`) and its joint carries (`Node.joint`). -/
structure Carries where
  carry : List (Nat × Option (Nat × Nat))
  blocks : List (Nat × Nat)
  regroup : List Nat
  joint : List (Nat × List (Nat × Nat))

/-- The op's carries: `found` and `jointAt` per output axis labelled once. -/
def carries (xs : List Dims) (y : Dims) (param pz : Bool) : Carries :=
  let per := y.zipIdx.map fun ((_, m), k) => (k, if once y m then t.found xs param pz m else [])
  { carry := per.flatMap fun (k, fs) => fs.map fun (e, _) => (k, e),
    blocks := per.filterMap fun (k, fs) => if fs.any (·.2.pairs) then some (k, 2) else none,
    regroup := per.filterMap fun (k, fs) => if fs.any (·.2.dst.isSome) then some k else none,
    joint := y.zipIdx.filterMap fun ((_, m), k) => if once y m then (t.jointAt xs pz m).map (k, ·) else none }

end Valued

end TensorEngine.Core.Term
