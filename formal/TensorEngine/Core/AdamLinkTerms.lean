/- A local tensor calculus. Infer a type per SSA value, then check the
   resulting derivation. No distinguished SSA addresses or label numbers. -/
import TensorEngine.Core.AdamCompile

namespace TensorEngine.Core.AdamCompile.Link

open Term

inductive Axis where
  | batch | time | grow (base : Nat) | fixed (size : Nat)
  deriving DecidableEq, Repr

structure Kernel where
  axes : Nat → Axis
  layout : List Shape × Shape

def Kernel.shape (k : Kernel) : Option Bool → Shape
  | none => k.layout.2
  | some b => k.layout.1.getD b.toNat (.fixed 0)

def Kernel.small (k : Kernel) (l : Nat) := match k.axes l with
  | .time => true
  | .fixed d => decide (0 < d)
  | _ => false

/-- Determine the two kinds of unlabelled auxiliary extent: a closed
    subaxis (e.g. rotate-half), or the multiplicity of a broadcast view. -/
def axisOf (s : Site) (t : Valued) (axis : String) (j : Nat) (v : String) : Except String Axis := do
  let l := labelOf t.term j
  match l.sort with
  -- Batch and position sizes are plain counts (`Cert.boundSize`); a position count must not grow along `axis`.
  -- Batch growth is harmless: a batch slot is one fixed index per world (`AdamLinkLayout.count`), never reduced
  -- (`Kernel.small` excludes it).
  | .batch => if let some (none, _) := Cert.boundSize v then return .batch
  | .position | .key =>
    if let some (none, e) := Cert.boundSize v then
      if e.all fun (a, q) => a != axis || q == 0 then return .time
  | .feature =>
    match l.extent with
    | .dim x =>
      -- A named size (`Cert.boundSize`) must name this label's dimension.
      if let some (name, e) := Cert.boundSize v then
        if !x.isEmpty && 0 < l.base && e == [(axis,1)] &&
            name.all (some · == (Rules.Protocol.pctDecode x).toOption) then
          return .grow l.base
    | .lit d =>
      if let some (_, []) := Cert.boundSize v then
        if 0 < l.base && d == l.base then return .fixed l.base
    | .div (.axis a) (.lit n) =>
      let src := labelOf t.term a
      if v == "_" && n > 0 && src.base > 0 && src.extent == .lit src.base &&
          src.base % n.toNat == 0 then return .fixed (src.base / n.toNat)
    | .unknown =>
      if let ([Shape.heads h _], Shape.heads a _) := (s.xs,s.y) then
        -- An unknown multiplicity, or its emitted count, which must not grow.
        let unknown := match Cert.boundSize v with | some (none, []) => true | _ => v == "_"
        if unknown && h > 0 && a > 0 && a % h == 0 then return .fixed (a/h)
    | _ => pure ()
  | _ => pure ()
  throw s!"unsupported label extent/power at {j}"

def fits (k : Kernel) : Shape → List Nat → Bool
  | .stream d, [b,q,w] =>
    decide (k.axes b = .batch ∧ k.axes q = .time ∧ k.axes w = .grow d ∧ 0 < d)
  | .heads h d, [b,q,w,c] =>
    decide (k.axes b = .batch ∧ k.axes q = .time ∧ k.axes w = .grow h ∧ k.axes c = .fixed d ∧
      0 < h ∧ 0 < d)
  | .scores h, [b,q,r,w] =>
    decide (k.axes b = .batch ∧ k.axes q = .time ∧ k.axes r = .time ∧ k.axes w = .grow h ∧ 0 < h)
  | _, _ => false

def fixedSize (k : Kernel) : Size → Bool
  | .lit _ => true
  | .axis a => k.small a
  | .div a b | .add a b | .mul a b => fixedSize k a && fixedSize k b
  | _ => false

def fixedIx (k : Kernel) : Ix → Bool
  | .coord a | .size a => k.small a
  | .lit _ => true
  | .bin _ a b => fixedIx k a && fixedIx k b
  | .table _ a | .floor32 a _ => fixedIx k a

/-- Volume of a row-local radix word: growing major digit, fixed minor digits. -/
def volume (k : Kernel) : List Nat → Option Nat
  | [i] => match k.axes i with | .grow h => some h | _ => none
  | [i,j] => match k.axes i, k.axes j with
    | .grow h, .fixed d => if d > 0 then some (h*d) else none
    | _,_ => none
  | _ => none

def motion (k : Kernel) (axes : List Nat) (act : Action) : Bool :=
  match axes, act with
  | [], .copy => true
  | [i], .roll j s _ => k.small i && k.small j && fixedSize k s
  | _, .radix ins outs =>
    decide (axes = ins) && (volume k ins).isSome && volume k ins == volume k outs
  | _, _ => false

/-- Only plain/local grades may be output. Exponentials can flow
    through normalization, never into a globally PL row unnormalized. -/
inductive Grade where
  | plain | constant | positive | floor | nn | raised | raisedRoot
  | peak | hole | masked | mass | den
  deriving DecidableEq, Repr, Inhabited

def Grade.reg : Grade → Bool
  | .plain | .constant | .positive | .floor | .nn | .raised | .raisedRoot => true
  | _ => false

def Grade.fixed : Grade → Bool
  | .constant | .positive | .floor => true
  | _ => false

def Grade.pos : Grade → Bool
  | .positive | .floor => true
  | _ => false

def Grade.visible (g : Grade) := g.reg || g == .masked

def plusType (a b : Grade) : Grade :=
  if a == .nn && b == .floor || a == .floor && b == .nn then .raised
  else if a.fixed && b.fixed then .constant else .plain

def timesType (a b : Grade) (same : Bool) : Grade :=
  if a.fixed && b.fixed then .constant else if same then .nn else .plain

def keep (a : Grade) : Grade := if a.fixed then .constant else .plain

def litType (floor : Floor) (q : Rat) : Grade :=
  match floor with
  | .fixed ε _ => if q == ε then .floor else if q > 0 then .positive else .constant
  | .runtime => if q > 0 then .positive else .constant

def bufferOK : Floor → Bool
  | .runtime => true
  | _ => false

/-- Local inference rules refer only to operands. Their indices must be
    earlier (checked separately); a DAG edge does not copy its subgraph. -/
inductive Rule (k : Kernel) (f : Floor) (t : Valued) (g : Nat → Grade) (j : Nat) :
    Node → Grade → Prop where
  | input {b : Bool} {ls} (ok : fits k (k.shape (some b)) ls) :
      Rule k f t g j (.input b.toNat ls) .plain
  | literal {q} (hv : t.val j = .lit q) : Rule k f t g j (.leaf []) (litType f q)
  | buffer (hv : t.val j = .buffer) (ok : bufferOK f) : Rule k f t g j (.leaf []) .floor
  | factor (hv : t.val j = .factor) : Rule k f t g j (.leaf []) .constant
  | pred {ls a e} (hv : t.val j = .pred e) (ix : fixedIx k e) :
      Rule k f t g j (.pred ls a) .constant
  | masked : Rule k f t g j .masked .hole
  | stop {ls a} (ok : ((g a).reg || g a == .peak) = true) : Rule k f t g j (.stop ls a) .plain
  | move {ls a axes act} (ok : (g a).reg) (hm : motion k axes act) :
      Rule k f t g j (.move ls [(a,axes,act)]) (keep (g a))
  | ein {ls args} (ok : args.all fun a => (g a).reg)
      (hs : (t.summed ls args).all k.small) : Rule k f t g j (.ein ls args) .plain
  | sum {ls a over} (hv : t.val j = .how .sum) (hs : over.all k.small) (ok : (g a).reg) :
      Rule k f t g j (.red ls over a true) (if g a == .nn then .nn else .plain)
  | mean {ls a over} (hv : t.val j = .how .mean) (hs : over.all k.small) (ok : (g a).reg) :
      Rule k f t g j (.red ls over a false) (if g a == .nn then .nn else .plain)
  | max {ls a l} (hv : t.val j = .how .max) (hs : k.small l) (ok : (g a).visible) :
      Rule k f t g j (.red ls [l] a false) .peak
  | den {ls a l} (hv : t.val j = .how .sum) (hs : k.small l) (ok : g a = .mass) :
      Rule k f t g j (.red ls [l] a true) .den
  | add {ls a b} (ha : (g a).reg) (hb : (g b).reg) :
      Rule k f t g j (.co ls "add" [a,b]) (plusType (g a) (g b))
  | mul {ls a b} (ha : (g a).reg) (hb : (g b).reg) :
      Rule k f t g j (.co ls "mul" [a,b]) (timesType (g a) (g b) (a == b))
  | sub {ls a b} (ha : (g a).visible) (hb : (g b).reg) :
      Rule k f t g j (.co ls "sub" [a,b]) (if g a == .masked then .masked else .plain)
  | neg {ls a} (ha : (g a).reg) : Rule k f t g j (.co ls "neg" [a]) (keep (g a))
  | sq {ls a} (ha : (g a).reg) : Rule k f t g j (.co ls "sq" [a]) .nn
  | rsqrt {ls a} (ha : g a = .raised) : Rule k f t g j (.co ls "rsqrt" [a]) .plain
  | sqrt {ls a} (ha : g a = .raised) : Rule k f t g j (.co ls "sqrt" [a]) .raisedRoot
  | div {ls a b} (ha : (g a).reg) (hb : (g b).fixed) :
      Rule k f t g j (.co ls "div" [a,b]) (keep (g a))
  | inv {ls a b} (ha : (g a).reg) (hb : g b = .raisedRoot) :
      Rule k f t g j (.co ls "div" [a,b]) .plain
  | pow {ls a b} (ha : (g a).pos) (hb : (g b).fixed) :
      Rule k f t g j (.co ls "pow" [a,b]) .constant
  | sin {ls a} (ha : (g a).fixed) : Rule k f t g j (.co ls "sin" [a]) .constant
  | cos {ls a} (ha : (g a).fixed) : Rule k f t g j (.co ls "cos" [a]) .constant
  | select {ls a b c} (ha : (g a).fixed) (hb : (g b).reg) (hc : (g c).reg) :
      Rule k f t g j (.co ls "where" [a,b,c]) (if (g b).fixed && (g c).fixed then .constant else .plain)
  | hide {ls a b c} (ha : (g a).fixed) (hb : (g b).reg) (hc : g c = .hole) :
      Rule k f t g j (.co ls "where" [a,b,c]) .masked
  | exp {ls a} (ha : (g a).visible) : Rule k f t g j (.co ls "exp" [a]) .mass
  | ratio {ls a b l ds} (ha : g a = .mass) (hb : t.nd b = .red ds [l] a true)
      (hv : t.val b = .how .sum) (hs : k.small l) (hl : l ∈ ls) :
      Rule k f t g j (.co ls "div" [a,b]) .plain
  | id {ls a} (ha : (g a).reg) : Rule k f t g j (.co ls "identity" [a]) (g a)

end TensorEngine.Core.AdamCompile.Link
