/- Exact entrywise value and executed pullback series. Materialise every prefix before
   storing it on the scalar DAG; shared operands are never recomputed. -/
import TensorEngine.Core.ScalarMap

namespace TensorEngine.Core.ScalarMap.Series

structure S where
  coeff : Nat → Rat

instance : CoeFun S (fun _ => Nat → Rat) := ⟨S.coeff⟩
abbrev Jet := S × S

def coeffs (n : Nat) (x : S) := (List.range n).map x.coeff

def read (xs : List Rat) : S := ⟨fun k => xs[k]?.getD 0⟩

def truncate (n : Nat) (x : S) : S := read (coeffs n x)

def constant (q : Rat) : S := ⟨fun k => if k = 0 then q else 0⟩

def add (x y : S) : S := ⟨fun k => x k + y k⟩

def mul (x y : S) : S :=
  ⟨fun k => ((List.range (k+1)).map fun i => x i * y (k-i)).sum⟩

def horner (cut : S → S) (x : S) : List Rat → S
  | [] => constant 0
  | q :: qs => cut (add (constant q) (mul x (horner cut x qs)))

def derivative (qs : List Rat) : List Rat :=
  qs.tail.zipIdx.map fun (q, i) => q * (i+1 : Nat)

def algebra (cut : S → S) (xs : Array Jet) (taylor : List Rat) (fac : Option Rat) :
    Algebra (Option Jet) where
  input i := xs[i]?
  literal q := some (constant q, constant 0)
  fac := fac.map fun f => (constant f, constant 0)
  act i := do
    let (x,d) ← xs[i]?
    guard (x 0 == 0)
    return (horner cut x taylor, cut (mul (horner cut x (derivative taylor)) d))
  stop x := x.map fun p => (p.1, constant 0)
  add a b := do
    let (x,d) ← a
    let (y,e) ← b
    return (cut (add x y), cut (add d e))
  mul a b := do
    let (x,d) ← a
    let (y,e) ← b
    return (cut (mul x y), cut (add (mul d y) (mul x e)))
  other _ _ _ := none

structure Reply where
  value : List Rat
  pullback : List Rat
  order : Option Nat

def factor (base : Rat) (unit : Bool) : Option Rat :=
  if unit || base == 0 then some base else none

def compute (n : Nat) (ops : List Op) (xs : Array Jet) (taylor : List Rat)
    (base : Rat) (unit : Bool) : Option Reply := do
  guard (0 < n && (taylor.length > n || !ops.any fun op => match op with | .act .. => true | _ => false))
  let some (x,d) ← (runDAG (algebra (truncate n) xs taylor (factor base unit)) ops).back? | none
  return ⟨coeffs n x, coeffs n d, (List.range n).find? fun k => d k != 0⟩

open Protocol

def run : Parser String := do
  let base ← rat
  let unit ← flag
  let ops ← (List.range (← nat)).mapM node
  let n ← nat
  if n > countLimit then throw countError
  let xs ← repeatP (Prod.mk <$> (read <$> repeatP rat n) <*> (read <$> repeatP rat n)) (← nat)
  let taylor ← boundedList rat
  if !(← get).isEmpty then throw "trailing input"
  match compute n ops xs.toArray taylor base unit with
  | none => return "_"
  | some r =>
    let data := (r.value ++ r.pullback).map fun q => s!"{q.num}/{q.den}"
    return " ".intercalate (r.order.elim "_" toString :: data)

end TensorEngine.Core.ScalarMap.Series
