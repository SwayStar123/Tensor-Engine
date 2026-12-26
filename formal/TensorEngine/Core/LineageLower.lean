/- Lowering a valued op term (`Core.Term.Valued`) to lineage terms over physical keys. Each node's value at a
   coordinate becomes a `Lineage.Term` over the keys its inputs, leaves and draws are bound to (`emit`, `lower`); the
   `Fn` catalogue maps to the term language over ℝ (subtraction as `x + (-y)`, division by a reciprocal, max and min
   through the positive part, `where` through a 0/1 indicator; the opcodes' real meaning is fixed in
   `Proofs/Core/LineageLower.lean`, `ops`). `chain` composes ops through a bank of earlier outputs. A sum node
   (`inspect`: an `ein`, a sum or a mean) splits into blocks indexed by the chosen outer labels, the other summed labels
   summed inside each block (`blocks`); `request` checks those blocks with the strict row check. Inlining can cost
   exponential size. Proved: `lower_val` (the lowered term evaluates to `Valued.v`), `site_strict` and `cone_strict`
   (an accepted request makes the sum's second moment at one coordinate the sum of its blocks', under a law every
   admissible flip preserves and square-integrable blocks; one block, `outer = []`, says nothing). Lean core only. -/
import TensorEngine.Core.TermEval
import TensorEngine.Core.Lineage

namespace TensorEngine.Core.Lineage.Lower

open TensorEngine.Core.Term (Valued Coord Tensor Fn)

variable {K : Type}

abbrev Inputs (α : Type) := TensorEngine.Core.Term.Env α

def quotE (a b : Term K) : Term K := .mul a (.oddFn 1 b)

def literal (q : Rat) : Term K :=
  let r : Term K := quotE (.fixed q.num.natAbs) (.fixed q.den)
  if q.num < 0 then .oddFn 0 r else r

def subE (a b : Term K) : Term K := .add a (.oddFn 0 b)

def maxE (a b : Term K) : Term K := .add b (.anyFn 2 (subE a b))

def minE (a b : Term K) : Term K := subE a (.anyFn 2 (subE a b))

def chooseE (x a b : Term K) : Term K := .add b (.mul (.anyFn 7 x) (subE a b))

/-- Odd opcodes: 0 negation, 1 reciprocal, 2 tanh, 3 sin; others: 0 sqrt, 1 exp, 2 relu, 3 sigmoid, 4 silu, 5 cos,
    6 abs, 7 the nonzero indicator. -/
def applyE : Fn → List (Term K) → Term K
  | .add, [a, b] => .add a b
  | .sub, [a, b] => subE a b
  | .mul, [a, b] => .mul a b
  | .div, [a, b] => quotE a b
  | .max, [a, b] => maxE a b
  | .min, [a, b] => minE a b
  | .neg, [a] => .oddFn 0 a
  | .sq, [a] => .mul a a
  | .sqrt, [a] => .anyFn 0 a
  | .rsqrt, [a] => .oddFn 1 (.anyFn 0 a)
  | .exp, [a] => .anyFn 1 a
  | .identity, [a] => a
  | .relu, [a] => .anyFn 2 a
  | .tanh, [a] => .oddFn 2 a
  | .sigmoid, [a] => .anyFn 3 a
  | .silu, [a] => .anyFn 4 a
  | .sin, [a] => .oddFn 3 a
  | .cos, [a] => .anyFn 5 a
  | .abs, [a] => .anyFn 6 a
  | .where, [x, a, b] => chooseE x a b
  | _, _ => .fixed 0

/-- A sum with no zero seed (which would lose an odd summand's parity). -/
def plus : List (Term K) → Term K
  | [] => .fixed 0
  | [x] => x
  | x :: xs => .add x (plus xs)

def times : List (Term K) → Term K
  | [] => .fixed 1
  | [x] => x
  | x :: xs => .mul x (times xs)

/-- The coordinates of the box over `ls` through `c`, in `boxSum`'s order. -/
def coords (ext : Nat → Nat) : List Nat → Coord → List Coord
  | [], c => [c]
  | l :: ls, c => (List.range (ext l)).flatMap fun i => coords ext ls (c.set l i)

def sumE (ext : Nat → Nat) (ls : List Nat) (f : Tensor (Term K)) (c : Coord) : Term K :=
  plus ((coords ext ls c).map f)

def largest (ext : Nat → Nat) : List Nat → Tensor (Term K) → Tensor (Term K)
  | [], f, c => f c
  | l :: ls, f, c =>
    ((List.range (ext l)).map fun i => largest ext ls f (c.set l i)).foldl maxE (largest ext ls f (c.set l 0))

/-- Node `n`'s terms, given the earlier nodes' (`Valued.step`'s cases). -/
def emit (t : Valued) (E : Inputs (Term K)) (v : Nat → Tensor (Term K)) (n : Nat) : Tensor (Term K) :=
  match t.nd n with
  | .input i ls => fun c => E.input i (ls.map c)
  | .leaf ls => match t.val n with
    | .lit q => fun _ => literal q
    | _ => fun c => E.leaf n (ls.map c)
  | .draw ls => fun c => E.draw n (ls.map c)
  | .stop _ a => v a
  | .ein ls args => sumE E.ext (t.summed ls args) fun c => times (args.map (v · c))
  | .co _ fn args => match Fn.ofName fn with
    | some f => fun c => applyE f (args.map (v · c))
    | none => fun _ => .fixed 0
  | .red _ over a _ => match t.val n with
    | .how .sum => sumE E.ext over (v a)
    | .how .mean => fun c => quotE (sumE E.ext over (v a) c) (.fixed (Valued.count E.ext over))
    | .how .max => largest E.ext over (v a)
    | _ => fun _ => .fixed 0
  | .pred _ _ => match t.val n with
    | .pred e => fun c => literal (e.eval E.ext c)
    | _ => fun _ => .fixed 0
  | .move _ [(a, axes, act)] => fun c => match t.pull E.ext n a axes act c with
    | some p => v a p
    | none => .fixed 0
  | _ => fun _ => .fixed 0

def lowerAll (t : Valued) (E : Inputs (Term K)) : Array (Tensor (Term K)) :=
  (List.range t.term.nodes.size).foldl
    (fun vs j => vs.push (emit t E (fun i => vs.getD i fun _ => .fixed 0) j)) #[]

def lower (t : Valued) (E : Inputs (Term K)) (n : Nat) : Tensor (Term K) :=
  (lowerAll t E).getD n fun _ => .fixed 0

/-- Earlier outputs: slot, then coordinates. -/
abbrev Bank (α : Type) := Nat → List Nat → α

/-- An op reading the bank (its input `i` at `xs` is bank slot `port i xs`) and keys for its leaves and draws. -/
structure Stage (K : Type) where
  t : Valued
  ext : Nat → Nat
  port : Nat → List Nat → Nat × List Nat
  leaf : Bank K
  draw : Bank K

def Stage.inputs {α : Type} (s : Stage K) (key : K → α) (b : Bank α) : Inputs α where
  ext := s.ext
  input i xs := let p := s.port i xs; b p.1 p.2
  leaf j xs := key (s.leaf j xs)
  draw j xs := key (s.draw j xs)

/-- The stage's output becomes slot 0, the older slots shift up. -/
def push {α : Type} (s : Stage K) (b : Bank α) (x : Tensor α) : Bank α
  | 0, xs => x (TensorEngine.Core.Term.Coord.put (fun _ => 0) (s.t.labelsOf s.t.term.root) xs)
  | i + 1, xs => b i xs

def chain (ss : List (Stage K)) (initial : Bank K) : Bank (Term K) :=
  ss.foldl (fun b s => push s b (lower s.t (s.inputs Term.key b) s.t.term.root)) fun i xs => .key (initial i xs)

def inject (p : Term K) : Term (K ⊕ Nat) := p.bind fun a => .key (.inl a)

def refs (K : Type) (N : Nat) : Term (K ⊕ Nat) := plus (List.ofFn fun i : Fin N => Term.key (Sum.inr i.val))

/-- The terms as cells `0..N-1`, and their sum as cell `N`. -/
def pack {N : Nat} (x : Fin N → Term K) : Graph K := (List.ofFn fun i => inject (x i)) ++ [refs K N]

/-- A sum node: the labels it sums, its operands, whether it divides by the count. -/
structure Site where
  over : List Nat
  args : List Nat
  mean : Bool

def inspect (t : Valued) (n : Nat) : Option Site :=
  match t.nd n with
  | .ein ls args => some ⟨t.summed ls args, args, false⟩
  | .red _ over a _ => match t.val n with
    | .how .sum => some ⟨over, [a], false⟩
    | .how .mean => some ⟨over, [a], true⟩
    | _ => none
  | _ => none

def Site.rest (s : Site) (outer : List Nat) : List Nat := s.over.filter fun l => !outer.contains l

def Site.body (s : Site) (t : Valued) (E : Inputs (Term K)) (c : Coord) : Term K :=
  let p := times (s.args.map fun a => lower t E a c)
  if s.mean then quotE p (.fixed (Valued.count E.ext s.over)) else p

/-- Block `i`: the outer labels at the box's `i`-th coordinate, the rest summed. -/
def blocks (s : Site) (t : Valued) (E : Inputs (Term K)) (outer : List Nat) (c : Coord)
    (i : Fin (coords E.ext outer c).length) : Term K :=
  sumE E.ext (s.rest outer) (s.body t E) ((coords E.ext outer c).get i)

/-- Extra masks per block. -/
abbrev Masks (K : Type) := Nat → List (List K)

/-- The strict row check of the terms, with extra masks. -/
def checked [DecidableEq K] {N : Nat} (x : Fin N → Term K) (src : K → Source) (data : Bool) (extra : Masks K) :
    Bool :=
  ({ src, term := x, extra := fun i => extra i.val } : Row K N).check data 0

def accepts [DecidableEq K] (s : Site) (t : Valued) (E : Inputs (Term K)) (n : Nat) (outer : List Nat) (c : Coord)
    (src : K → Source) (data : Bool) (extra : Masks K) : Bool :=
  t.evaluable && decide (n < t.term.nodes.size) && decide outer.Nodup && decide s.over.Nodup &&
    outer.all s.over.contains && checked (blocks s t E outer c) src data extra

/-- Node `n` is a sum and its blocks over `outer` pass the strict check. -/
def request [DecidableEq K] (t : Valued) (E : Inputs (Term K)) (n : Nat) (outer : List Nat) (c : Coord)
    (src : K → Source) (data : Bool) (extra : Masks K) : Bool :=
  (inspect t n).any fun s => accepts s t E n outer c src data extra

/-- `request` at op `a` after the stages `ss`. -/
def coneRequest [DecidableEq K] (ss : List (Stage K)) (initial : Bank K) (a : Stage K) (n : Nat) (outer : List Nat)
    (c : Coord) (src : K → Source) (data : Bool) (extra : Masks K) : Bool :=
  request a.t (a.inputs Term.key (chain ss initial)) n outer c src data extra

end TensorEngine.Core.Lineage.Lower
