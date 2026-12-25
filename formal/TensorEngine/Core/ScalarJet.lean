/- A first jet and a finite step. The derivative support is a set of input slots,
   not a generic-dependence set: detached selection can change but has no tangent. -/
import TensorEngine.Core.ScalarTerm
import TensorEngine.Core.Step

namespace TensorEngine.Core.Scalar

structure Jet where
  now : Bool := false
  later : Bool := false
  same : Bool := false
  live : List Nat := []
  deriving Inhabited

def nilJet : Jet := ⟨true, true, true, []⟩

def Jet.join (x y : Jet) : Jet :=
  ⟨x.now && y.now, x.later && y.later, x.same && y.same, (x.live ++ y.live).eraseDups⟩

def Jet.map (x : Jet) (preserves : Bool) : Jet :=
  { x with now := x.now && preserves, later := x.later && preserves }

/-- B(x', y') - B(x, y) = B(dx, y') + B(x, dy) = B(dx, y) + B(x', dy): either split proves no change. -/
def Jet.bilinear (x y : Jet) : Jet :=
  ⟨x.now || y.now, x.later || y.later,
    (x.same || y.later) && (y.same || x.now) || (x.same || y.now) && (y.same || x.later),
    ((if y.now then [] else x.live) ++ (if x.now then [] else y.live)).eraseDups⟩

def Jet.covers (x y : Jet) : Bool :=
  (!x.now || y.now) && (!x.later || y.later) && (!x.same || y.same) && y.live.all x.live.contains

def preservesZero : String → Bool
  | "relu" | "relu6" | "hardswish" | "identity" | "leaky_relu" | "sin" | "tanh"
  | "gelu" | "gelu_tanh" | "silu" | "abs" | "sq" | "sqrt" | "sqrt0" | "neg" => true
  | _ => false

/-- A step leaf (`Core/Step.lean`): piecewise constant up to its slope part, executed with a zero tangent. -/
def detached (fn : String) : Bool := (Step.leaf fn).isSome

structure Step where
  start : List Bool
  finish : List Bool
  moved : List Bool

def Step.input (s : Step) (i : Nat) : Jet :=
  ⟨s.start.getD i false, s.finish.getD i false, !s.moved.getD i true, [i]⟩

abbrev Tape := Array (Nat × Jet)

def unknownJet (s : Step) : Jet := { live := List.range s.start.length }

def propagate (s : Step) (state : Jet) (st : Tape) (node : Node) : Nat × Jet :=
  let get := fun (i : Nat) => st[i]?.getD (i, unknownJet s)
  let (i, x) := get (node.args.getD 0 st.size)
  let (j, y) := get (node.args.getD 1 st.size)
  let here := fun z => (st.size, z)
  match node.op with
  | .input k _ | .param k _ => here (s.input k)
  | .const q => here (if q == 0 then nilJet else { same := true })
  | .leaf sign fixed => here (if sign.nn && sign.np then nilJet else { same := fixed })
  | .draw | .mask | .epsilon | .relation .. => here { same := true }
  | .sel _ | .partialSel _ => here { same := x.same }
  | .co "where" =>
    let z := (get (node.args.getD 2 st.size)).2
    here { y.join z with same := x.same && y.same && z.same }
  | .co "max" | .co "min" => here (x.join y)
  | .co "sub" => here (if i == j then nilJet else x.join y)
  | .co "add" => here (x.join y)
  | .co "mul" | .sharedMul => here (x.bilinear y)
  | .co "div" => here (x.bilinear (y.map false))
  | .co "sq" => here (x.bilinear x)
  | .co fn => here (if detached fn then { same := x.same }
      else if node.args.length == 1 then x.map (preservesZero fn) else unknownJet s)
  | .clamp q => here (x.map (decide (q ≤ 0)))
  | .red how _ _ one _ nonempty =>
    if !(nonempty || how == "sum") then here (unknownJet s)
    else if one && nonempty then (i, x) else here x
  | .ein =>
    here (node.args.foldl (fun a b => a.bilinear (get b).2) { same := true })
  | .stop => here { x with live := [] }
  | .cat => here (node.args.foldl (fun a b => a.join (get b).2) nilJet)
  | .fold | .radix | .copy | .patch | .alias => here x
  | .state => here state
  | .loop => here (if state.covers x then y else unknownJet s)
  | .unsupported => here (unknownJet s)

def sweep (s : Step) (prog : List Node) (state : Jet) : Tape :=
  prog.foldl (fun st n => st.push (propagate s state st n)) #[]

/-- Each widening can add a live slot or drop one of the three exact facts.
    The loop itself checks closure, even at the iteration limit. -/
def close (s : Step) (prog : List Node) (k : Nat) (state : Jet) : Nat → Tape
  | 0 => sweep s prog state
  | fuel + 1 =>
    let tape := sweep s prog state
    let next := tape[k]?.map Prod.snd |>.getD (unknownJet s)
    if state.covers next then tape else close s prog k (state.join next) fuel

def nextState (n : Node) : Option Nat :=
  match n.op with
  | .loop => n.args.head?
  | _ => none

def jet (s : Step) (prog : List Node) : Jet :=
  let next := prog.filterMap nextState
  let tape := match next with
    | [k] => close s prog k nilJet (s.start.length + 3)
    | [] => sweep s prog nilJet
    | _ => #[]
  (tape.back?.map Prod.snd).getD (unknownJet s)

/-- Node `n` at index `k` reads nothing that moves: its operands earlier, its slot unmoved, its table fixed, or, without
    operands, a constant, a draw or the state. -/
def stillAt (s : Step) (n : Node) (k : Nat) : Bool :=
  n.args.all (· < k) && match n.op with
    | .input i _ | .param i _ => !s.moved.getD i true
    | .leaf _ fixed => fixed
    | .const _ | .draw | .mask | .epsilon | .relation .. | .state => true
    | _ => !n.args.isEmpty

/-- Nothing the program reads moves, so its output does not change whatever its divisors (`Sample.still_sound`). -/
def still (s : Step) (prog : List Node) : Bool :=
  prog.zipIdx.all fun (n, k) => stillAt s n k

end TensorEngine.Core.Scalar
