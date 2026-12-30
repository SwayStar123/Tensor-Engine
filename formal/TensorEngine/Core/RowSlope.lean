/- Affine logits modulo row constants. Sum addresses refer to this DAG, not to
   the exponential's slope: different offsets give different denominators. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Term.RowSlope

inductive Fact where
  | fixed (q : Rat)
  | affine (q : Rat)
  | exponential (q : Rat)
  | total (a : Nat)
  | probability (q : Rat)

open Fact

def linear : Fact → Option Rat
  | .affine q => some q
  | .fixed _ | .total _ => some 0
  | _ => none

def binary (a : Nat) : Fn → Fact → Fact → Option Fact
  | .sub, x, y => do return affine ((← linear x) - (← linear y))
  | .mul, .fixed q, .fixed r => some (fixed (q * r))
  | .mul, .affine q, .fixed r => some (affine (q * r))
  | .mul, .fixed q, .affine r => some (affine (q * r))
  | .div, .affine q, .fixed r => if r = 0 then none else some (affine (q / r))
  | .div, .exponential q, .total b => if a = b then some (probability q) else none
  | _, _, _ => none

def reduction (a : Nat) : How → Fact → Fact
  | .sum, .probability _ => fixed 1
  | .sum, .exponential _ => total a
  | _, _ => affine 0

/-- Precision veto, not an equality test. Do not elide arbitrary offsets such
    as mass sums or rescaled extrema. A row statistic used directly as an
    offset must be subtracted and in the convex hull of the very operand
    being shifted. Adding it can amplify a common offset at every step. -/
def projection (t : Valued) (a b : Nat) : Bool :=
  let r := match t.nd b with
    | .stop _ i => i
    | _ => b
  match t.nd r, t.val r with
  | .red _ _ source _, .how .mean | .red _ _ source _, .how .max => source == a
  | _, _ => false

def eligible (t : Valued) (a b : Nat) : Fn → Bool
  | .sub => projection t a b
  | _ => true

-- A reduction root has already dropped the trailing row axis.
def portLabels (k : Nat) (ls : List Nat) : List Nat :=
  if k ∈ ls then ls else ls ++ [k]

def step (k : Nat) (t : Valued) (f : Nat → Option Fact) (n : Nat) : Option Fact :=
  match t.nd n with
  | .input 0 ls => if ls = portLabels k (t.labelsOf t.term.root) then some (affine 1) else none
  | .leaf _ => match t.val n with
    | .lit q => some (fixed q)
    | _ => none
  | .stop ls _ => if k ∈ ls then none else some (affine 0)
  | .co _ name [a] => do
    guard (Fn.ofName name = some .exp)
    return exponential (← linear (← f a))
  | .co _ name [a,b] => do
    let op ← Fn.ofName name
    guard (eligible t a b op)
    binary a op (← f a) (← f b)
  | .red ls over a _ => do
    guard (over = [k] ∧ k ∉ ls)
    let .how h := t.val n | none
    return reduction a h (← f a)
  | _ => none

-- Bound rational growth through shared scalar products.
def small (q : Rat) : Bool := q.num.natAbs.log2 < 1023 && q.den.log2 < 1023

def bounded : Option Fact → Option Fact
  | some (.fixed q) => if small q then some (.fixed q) else none
  | some (.affine q) => if small q then some (.affine q) else none
  | x => x

def facts (k : Nat) (t : Valued) : Array (Option Fact) :=
  (List.range t.term.nodes.size).foldl
    (fun vs n => vs.push (bounded (step k t (vs.getD · none) n))) #[]

def exportable : Fact → Bool
  -- Hoist only binary contractions: never magnify a common offset or
  -- change the significand of a normal input when moving a temperature.
  | .probability q => q.num == 1 && q.den == 2 ^ q.den.log2
  | .fixed _ => true
  | _ => false

def result (k : Nat) (t : Valued) : Option Fact := do
  let vs := facts k t
  guard (vs.all Option.isSome)
  let r ← vs.getD t.term.root none
  guard (exportable r)
  return r

def query : Protocol.Parser String := do
  let k ← Protocol.nat
  let t ← Valued.parse
  if t.evaluable then
    match result k t with
    | some (.probability q) => return s!"p {q.num} {q.den}"
    | some (.fixed q) => return s!"f {q.num} {q.den}"
    | _ => pure ()
  return "_"

end TensorEngine.Core.Term.RowSlope
