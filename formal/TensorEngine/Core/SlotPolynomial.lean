/- Exact gate incidence for pointwise polynomial terms. Combining like powers before
   looking for an interaction is essential: a product buried in a zero is not a gate.
   Bound the representation at *each* DAG node and refuse overflow, never truncate. -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Slots.Poly
open Scalar

abbrev Power := List Nat
abbrev Term := Power × Rat
abbrev Form := List Term

def insert (x : Term) : Form → Form
  | [] => [x]
  | y :: ys =>
    if x.1 == y.1 then (x.1, x.2 + y.2) :: ys else y :: insert x ys

def collect (xs : Form) := (xs.foldr insert []).filter (·.2 != 0)

def times (xs ys : Form) : Form :=
  xs.flatMap fun x => ys.map fun y => ((x.1 ++ y.1).mergeSort, x.2 * y.2)

def supported (n : Node) : Bool := match n.op with
  | .input .. | .param .. | .const .. | .stop | .sharedMul => true
  | .co fn => ["mul", "add", "sub", "neg", "sq", "identity"].contains fn
  | _ => false

def compute (read : Nat → Form) (n : Node) : Form :=
  let x := read (n.args.getD 0 0)
  let y := read (n.args.getD 1 0)
  match n.op with
  | .input i _ | .param i _ => [([i], 1)]
  | .const c => [([], c)]
  | .co "add" => x ++ y
  | .co "sub" => x ++ y.map fun z => (z.1, -z.2)
  | .co "neg" => x.map fun z => (z.1, -z.2)
  | .co "mul" | .sharedMul => times x y
  | .co "sq" => times x x
  | _ => x

def push (st : Array Form) (n : Node) : Option (Array Form) := do
  guard (supported n)
  let f := collect (compute (fun i => st[i]?.getD []) n)
  guard (f.length ≤ 64 && f.all fun z => z.1.length ≤ 32 && z.2.num.natAbs.log2 ≤ 1024 && z.2.den.log2 ≤ 1024)
  return st.push f

def forms (ns : List Node) := ns.foldlM push #[]
def output (p : Program) := (forms p.nodes).bind (·.back?)

def mixed (f : Form) (i j : Nat) := f.any fun z => z.1.contains i && z.1.contains j && z.2 != 0

def affine (f : Form) (i : Nat) := f.all fun z => z.1.count i ≤ 1

def pairs (f : Form) (arity : Nat) :=
  (List.range arity).flatMap fun i =>
    ((List.range arity).filter fun j => i != j && affine f i && mixed f i j).map (i, ·)

def gates (f : Form) (arity : Nat) := (List.range arity).filter fun i => mixed f i arity

/-- A nonzero rectangular difference certifies actual modulation. A failed
    search is never a certificate of independence: refuse the whole reply. -/
def testAt (f : Form) (x : Nat → Rat) : Rat :=
  (f.map fun z => z.2 * (z.1.map x).prod).sum

def corner (i j : Nat) (s : Rat) (u v : Bool) (k : Nat) :=
  if k == i then (if u then s else 0) else
  if k == j then (if v then s else 0) else s + k

def moves (f : Form) (i j : Nat) :=
  [1, -1, 2].any fun s =>
    let at_ := fun a b => testAt f (corner i j s a b)
    at_ true true - at_ false true != at_ true false - at_ false false

def witnessed (f : Form) (n : Nat) :=
  (gates f n).all (fun i => moves f i n) && (pairs f n).all (fun (i,j) => moves f i j)

end TensorEngine.Core.Slots.Poly
