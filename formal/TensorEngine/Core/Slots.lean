/- Slot algebra of a scalar program. The linear maps include movement and finite sums; products include
   contractions. A scope is one raw slot, or all slots together (not the union of individual oddness). -/
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.Slots
open Scalar Protocol

inductive D where
  | fixed | linear | odd | even | unknown
  deriving DecidableEq, Inhabited

def D.negates : D → Bool
  | .linear | .odd => true
  | _ => false

def D.sum : D → D → D
  | .fixed, .fixed => .fixed
  | .linear, .linear => .linear
  | .even, .even | .fixed, .even | .even, .fixed => .even
  | .linear, .odd | .odd, .linear | .odd, .odd => .odd
  | _, _ => .unknown

def D.product : D → D → D
  | .fixed, d | d, .fixed => d
  | .unknown, _ | _, .unknown => .unknown
  | .even, .even => .even
  | .even, _ | _, .even => .odd
  | _, _ => .even

def D.apply (odd : Bool) : D → D
  | .fixed => .fixed
  | .even => .even
  | .linear | .odd => if odd then .odd else .unknown
  | .unknown => .unknown

/-- Slot projection of the DAG, retaining sharing. A sum admits a linear map on each summand, a product
    any bilinear map. 'state' is bound by the innermost zero-started scan. -/
inductive Expr where
  | fixed | state | unknown
  | leaf (slot : Nat)
  | sum (x y : Expr)
  | mul (x y : Expr)
  | fn (odd : Bool) (x : Expr)
  | scan (step out : Expr)
  deriving Inhabited

def Expr.degree (active : Nat → Bool) (s : D) : Expr → D
  | .fixed => .fixed
  | .unknown => .unknown
  | .state => s
  | .leaf i => if active i then .linear else .fixed
  | .sum x y => (degree active s x).sum (degree active s y)
  | .mul x y => (degree active s x).product (degree active s y)
  | .fn odd x => (degree active s x).apply odd
  | .scan step out =>
    if degree active .fixed step == .fixed then degree active .fixed out
    else if degree active .linear step == .linear then degree active .linear out
    else .unknown

structure Evidence where
  mapped : Bool
  ids : List Nat
  odd : List Nat
  features : List Nat
  keys : List Nat
  positions : List Nat

def node (ns : Array Node) (i : Nat) : Node := ns[i]?.getD ⟨.unsupported, []⟩

def zero (n : Node) : Bool := match n.op with
  | .const q => q == 0
  | _ => false

def project (e : Evidence) (ns : Array Node) (st : Array Expr) (n : Node) : Expr :=
  let get := fun (i : Nat) => st[i]?.getD Expr.unknown
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  let k := n.args.getD 2 st.size
  let x := get i
  let y := get j
  match n.op with
  | .input a _ => if e.ids.contains a then .fn false (.leaf a) else .leaf a
  | .param a _ => if e.mapped then .fn false (.leaf a) else .leaf a
  | .state => .state
  | .loop => .scan x y
  | .alias | .stop | .fold | .copy | .radix | .patch | .co "neg" | .co "identity" => x
  | .cat => n.args.tail.foldl (fun a b => .sum a (get b)) x
  | .ein => n.args.foldl (fun a b => .mul a (get b)) .fixed
  | .co "mul" | .sharedMul => .mul x y
  | .co "sq" => .mul x x
  | .co "add" | .co "sub" => .sum x y
  | .co "div" => .mul x (.fn false y)
  | .co "where" =>
    let select := fun a => Expr.mul (.fn false x) a
    if zero (node ns j) then select (get k)
    else if zero (node ns k) then select y
    else .sum (select y) (select (get k))
  | .red "sum" .. | .red "mean" .. => x
  | .unsupported => .unknown
  | .co _ | .red .. | .clamp _ | .sel _ | .partialSel _ =>
    .fn (e.odd.contains st.size) (n.args.tail.foldl (fun a b => .sum a (get b)) x)
  | _ => .fixed

def expression (p : Program) (e : Evidence) : Expr :=
  (p.nodes.foldl (projectStep p.nodes.toArray) #[]).back?.getD .unknown
where
  projectStep ns st n := st.push (project e ns st n)

def individual (x : Expr) (i : Nat) := x.degree (· == i) .unknown

def joint (x : Expr) := x.degree (fun _ => true) .unknown == .linear

/-- Support of each subexpression, including selector operands. -/
def supports (p : Program) : Array (List Nat) :=
  p.nodes.foldl (fun st n => st.push (match n.op with
    | .input i _ | .param i _ => [i]
    | _ => (n.args.flatMap (fun j => st[j]?.getD [])).eraseDups)) #[]

def input (n : Node) : Option Nat := match n.op with
  | .input i _ => some i
  | _ => none

def factor (n : Node) : Bool := match n.op with
  | .param .. => true
  | _ => false

def contraction (n : Node) : Bool := match n.op with
  | .ein => true
  | _ => false

def direct (n : Node) : Bool := match n.op with
  | .input .. | .param .. | .copy | .radix | .patch | .cat | .fold | .co "add" => true
  | _ => false

/-- Gate orientation: the carried value has the trailing payload, the weights the routing/target axes.
    A product with identical axes has both orientations. -/
def edges (p : Program) (e : Evidence) (supp : Array (List Nat)) (idx : Nat) (n : Node) :
    List (Nat × Nat) :=
  let src := fun i => supp[i]?.getD []
  let ls := fun i => p.labels[i]?.getD []
  let pair := fun i j => (src i).flatMap fun a =>
    if a == p.arity || (src i).length != 1 || (src j).contains a then []
    else (src j).map (a, ·)
  match n.op, n.args with
  | .co "where", c :: i :: j :: _ => pair i c ++ pair j c
  | .co "mul", [i,j] | .sharedMul, [i,j] | .ein, [i,j] =>
    if src i == [p.arity] || src j == [p.arity] then [] else
    let tail := ((ls idx).filter e.features.contains).getLast?
    let carries := fun i => tail.any (ls i).contains
    if carries i && !carries j then pair i j
    else if carries j && !carries i then pair j i
    else if contraction n then pair j i
    else pair i j ++ pair j i
  | _, _ => []

structure Report where
  adds : Bool
  score : Bool
  swap : Bool
  plain : Bool
  gates : List Nat
  pairs : List (Nat × Nat)

def report (p : Program) (e : Evidence) (x : Expr) : Report := Id.run do
  let ns := p.nodes.toArray
  let supp := supports p
  let src := fun i => supp[i]?.getD []
  let ls := fun i => p.labels[i]?.getD []
  let root := ns.size - 1
  let out := node ns root
  let first := out.args.headD root
  let last := out.args.getLast?.getD root
  let adds := match out.op with
    | .co "add" => p.arity == 1 && input (node ns first) == some 0 && src last == [p.arity] && joint x
    | _ => false
  let swap := match out.op with
    | .co "mul" | .sharedMul | .co "add" => p.arity == 2 && input (node ns first) == some 0 &&
        input (node ns last) == some 1 && ls first == ls last
    | _ => false
  let prod := match out.op with
    | .co "mul" => if (src last).isEmpty then first else root
    | _ => root
  let score := match node ns prod with
    | ⟨.ein, [a,b]⟩ =>
      let shared := (ls a).filter (ls b).contains
      let free := ls prod
      p.arity == 2 && input (node ns a) == some 0 && input (node ns b) == some 1 &&
        (individual x 0 == .linear && individual x 1 == .linear) &&
        free.any (fun l => e.positions.contains l && (ls a).contains l && !(ls b).contains l) &&
        free.any (fun l => e.keys.contains l && (ls b).contains l && !(ls a).contains l) &&
        shared.any (fun l => e.features.contains l && !free.contains l)
    | _ => false
  let gates := p.nodes.flatMap fun n => match n.op, n.args with
    | .co "mul", [i,j] =>
      if src i == [p.arity] then src j else if src j == [p.arity] then src i else []
    | _, _ => []
  let pairs := match out.op with
    | .loop =>
      let values := p.nodes.zipIdx.flatMap fun ((n,i) : Node × Nat) => match n.op with
        | .alias => if ls i == ls last && (src first).any (src i).contains then src i else []
        | _ => []
      values.flatMap fun v => ((src root).filter (· != v)).map (v, ·)
    | _ => if score then [] else p.nodes.zipIdx.flatMap fun (n,i) => edges p e supp i n
  return ⟨adds, score, swap, joint x && p.nodes.all direct,
          (List.range p.arity).filter gates.contains, pairs.eraseDups⟩

def answer : Parser String := do
  let p ← ScalarApi.program
  let e ← Evidence.mk <$> flag <*> ids <*> ids <*> ids <*> ids <*> ids
  if !(← get).isEmpty then throw "trailing slot evidence"
  let x := expression p e
  let r := report p e x
  let slots := (List.range (p.arity + 1)).map fun i => match individual x i with
    | .linear => "l"
    | .odd => "o"
    | .even => "e"
    | _ => "-"
  return " ".intercalate [String.join slots, String.join ([joint x, r.adds, r.score, r.swap, r.plain].map ScalarApi.bit),
    String.join ((List.range p.arity).map (fun i => ScalarApi.bit (r.gates.contains i))),
    ",".intercalate (r.pairs.map fun (a,b) => s!"{a}:{b}")]

end TensorEngine.Core.Slots
