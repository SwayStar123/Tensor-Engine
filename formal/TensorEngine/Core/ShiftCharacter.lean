/- Row translations of a valued tensor DAG (not the Gaussian translation in Shift).
   A rational coefficient includes a fixed temperature without changing the action. -/
import TensorEngine.Core.Range

namespace TensorEngine.Core.Term

inductive Character
  | offset (q : Rat)
  | factor (q : Rat)
  | unknown
  deriving Inhabited, DecidableEq

namespace Character

def fixed := offset 0

def unary (f : Fn) (a : Character) (positive : Bool) : Character :=
  match f, a with
  | .identity, x => x
  | .neg, .offset q => .offset (-q)
  | .exp, .offset q => .factor q
  | .log, .factor q => if positive then .offset q else .unknown
  | _, _ => .unknown

def product (a b : Character) (x y : Option Rat) : Character :=
  match a, b with
  | .factor q, .offset r | .offset r, .factor q => if r = 0 then .factor q else .unknown
  | .offset q, .offset r =>
    if r = 0 then y.elim .unknown fun k => .offset (q*k)
    else if q = 0 then x.elim .unknown fun k => .offset (k*r)
    else .unknown
  | _, _ => .unknown

def quotient (a b : Character) (y : Option Rat) : Character :=
  match a, b with
  | .factor q, .factor r => if q = r then fixed else .unknown
  | .factor q, .offset r => if r = 0 then .factor q else .unknown
  | .offset q, .offset r => if r = 0 then y.elim .unknown fun k =>
      if k = 0 then .unknown else .offset (q/k)
    else .unknown
  | _, _ => .unknown

def limit : Character → Character
  | .offset q => if fits q then .offset q else .unknown
  | c => c

def binary (f : Fn) (a b : Character) (x y : Option Rat) : Character :=
  match f, a, b with
  | .add, .offset q, .offset r => .offset (q+r)
  | .sub, .offset q, .offset r => .offset (q-r)
  | .add, .factor q, .factor r => if q = r then .factor q else .unknown
  | .mul, _, _ => product a b x y
  | .div, _, _ => quotient a b y
  | _, _, _ => .unknown

def reduce (w : How) (a : Character) : Character :=
  match w, a with
  | .mean, .offset q | .max, .offset q => .offset q
  | .sum, .factor q => .factor q
  | _, _ => .unknown

end Character

def Span.constant (r : Span) : Option Rat := do
  let (l,_) ← r.lo
  let (u,_) ← r.hi
  if l = -u then some l else none

structure Row where
  port : Nat
  labels : List Nat
  axes : List Nat

def Row.rest (r : Row) := r.labels.filter fun l => !r.axes.contains l

namespace Valued

open Character

def action (t : Valued) (r : Row) (hold : Bool) (bounds : Nat → Span)
    (get : Nat → Character) (n : Nat) : Character :=
  match t.nd n with
  | .input j _ => if j = r.port then .offset 1 else fixed
  | .stop _ a => if hold then fixed else get a
  | .leaf _ | .draw _ | .pred .. => fixed
  | .co _ name args =>
    if args.all (fun i => decide (get i = fixed)) then fixed
    else match Fn.ofName name, args with
    | some f, [a] => unary f (get a) (bounds a).lo.pos
    | some f, [a,b] => (binary f (get a) (get b) (bounds a).constant (bounds b).constant).limit
    | _, _ => .unknown
  | .red _ over a _ =>
    if get a = fixed then fixed
    else if over.any r.rest.contains then .unknown
    else match t.val n with
    | .how w => reduce w (get a)
    | _ => .unknown
  | _ => .unknown

def characters (t : Valued) (r : Row) (hold : Bool) (rs : Array Enclosure) :=
  scan .unknown (t.action r hold fun i => (rs.getD i {}).span) t.term.nodes.size

def charAt (t : Valued) (r : Row) (hold : Bool) (n : Nat) : Character :=
  (t.characters r hold t.ranges).getD n .unknown

/-- Ratio to the sum of the same entries along any nonempty list of labels. -/
def simplex (t : Valued) (rs : Array Enclosure) (n : Nat) : Option (List Nat) := do
  let .co _ name [a,b] := t.nd n | none
  let some .div := Fn.ofName name | none
  let .red _ over u _ := t.nd b | none
  let .how .sum := t.val b | none
  if u = a ∧ over ≠ [] ∧ (rs.getD a {}).span.lo.pos then some over else none

/-- The denominator of a normalized measure is its own labelled sum, possibly
    augmented by a further mass. Indices below are addresses on the valued DAG. -/
structure Normal where
  axes : List Nat
  logits : Nat
  extra : Option Nat
  removed : Option Nat := none

def binaryAt (t : Valued) (n : Nat) (f : Fn) : Option (Nat × Nat) :=
  match t.nd n with
  | .co _ name [a,b] => if Fn.ofName name = some f then some (a,b) else none
  | _ => none

def expArg (t : Valued) (n : Nat) : Option Nat :=
  match t.nd n with
  | .co _ name [a] => if Fn.ofName name = some .exp then some a else none
  | _ => none

def sums (t : Valued) (a n : Nat) : Option (List Nat) :=
  match t.nd n, t.val n with
  | .red _ over u _, .how .sum => if u = a ∧ over ≠ [] then some over else none
  | _, _ => none

def partition (t : Valued) (a n : Nat) : Option (List Nat × Option Nat) :=
  match t.sums a n with
  | some ls => some (ls, none)
  | none => do
    let (b,c) ← t.binaryAt n .add
    match t.sums a b with
    | some ls => return (ls, some c)
    | none => return (← t.sums a c, some b)

/-- A ratio to the sum of the same entries, with optional residual. No sign premise. -/
def own (t : Valued) (n : Nat) : Option (Nat × List Nat × Option Nat) := do
  let (a,b) ← t.binaryAt n .div
  return (a, ← t.partition a b)

def normal (t : Valued) (n : Nat) : Option Normal := do
  let (a,ls,w) ← t.own n
  let z ← t.expArg a
  match w with
  | none => return ⟨ls,z,none,none⟩
  | some i => return ⟨ls,z,some (← t.expArg i),none⟩

/-- An edge translates by a field independent of the bound labels.
    The same signed field can be removed from every mass in a partition. -/
structure Translation where
  base : Nat
  field : Nat
  neg : Bool

def edge (t : Valued) (ls : List Nat) (n : Nat) (want : Option Nat := none) :
    Option Translation :=
  let allowed := fun b => (want.isNone || want == some b) && !(t.labelsOf b).any ls.contains
  match t.binaryAt n .sub with
  | some (a,b) => if allowed b then some ⟨a,b,true⟩ else none
  | none => match t.binaryAt n .add with
    | some (a,b) =>
      if allowed b then some ⟨a,b,false⟩ else if allowed a then some ⟨b,a,false⟩ else none
    | none => none

def normalized (t : Valued) (n : Nat) : Option Normal := do
  let r ← t.normal n
  -- With no extra mass, leave the port intact for composition of row translations.
  let some w := r.extra | return r
  let some d := t.edge r.axes r.logits | return r
  let u ← t.edge r.axes w (some d.field)
  if u.field = d.field ∧ u.neg = d.neg then
    return ⟨r.axes, d.base, some u.base, some d.field⟩
  else none

end Valued
end TensorEngine.Core.Term
