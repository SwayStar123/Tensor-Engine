/- A first jet and a finite step. The derivative support is a set of input slots,
   not a generic-dependence set: detached selection can change but has no tangent. -/
import TensorEngine.Core.ScalarTerm
import TensorEngine.Core.Support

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

/-- B(x', y') - B(x, y) = B(dx, y') + B(x, dy). -/
def Jet.bilinear (x y : Jet) : Jet :=
  ⟨x.now || y.now, x.later || y.later, (x.same || y.later) && (y.same || x.now),
    ((if y.now then [] else x.live) ++ (if x.now then [] else y.live)).eraseDups⟩

def Jet.covers (x y : Jet) : Bool :=
  (!x.now || y.now) && (!x.later || y.later) && (!x.same || y.same) && y.live.all x.live.contains

def preservesZero : String → Bool
  | "relu" | "relu6" | "hardswish" | "identity" | "leaky_relu" | "sin" | "tanh"
  | "gelu" | "gelu_tanh" | "silu" | "abs" | "sq" | "sqrt" | "neg" => true
  | _ => false

/-- Only cancel direct copies. Expanding through a rounded product could equate
    operations with different rounding points. -/
def difference (i j : Nat) : Support.Poly := Support.normalize [([i], 1), ([j], -1)]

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
  | .leaf | .mask => here { same := true }
  | .sel _ => here { same := x.same }
  | .co "sub" => here (if (difference i j).isEmpty then nilJet else x.join y)
  | .co "add" => here (x.join y)
  | .co "mul" => here (x.bilinear y)
  | .co "div" => here (x.bilinear (y.map false))
  | .co "sq" => here (x.bilinear x)
  | .co fn => here (x.map (preservesZero fn))
  | .clamp q => here (x.map (decide (q ≤ 0)))
  | .red _ _ _ one => if one then (i, x) else here x
  | .ein =>
    here (node.args.foldl (fun a b => a.bilinear (get b).2) { same := true })
  | .patch | .alias => here x
  | .state => here state
  | .loop => here (if state.covers x then y else unknownJet s)
  | .unsupported => here (unknownJet s)

def sweep (s : Step) (prog : List Node) (state : Jet) : Tape :=
  prog.foldl (fun st n => st.push (propagate s state st n)) #[]

/-- Try the first step from zero as an invariant. A loop uses it only if the
    second pass proves closure. No bound on the number of recurrent steps. -/
def jet (s : Step) (prog : List Node) : Jet :=
  let initial := sweep s prog nilJet
  let next := prog.filterMap fun n => match n.op with
    | .loop => n.args.head?
    | _ => none
  let tape := match next with
    | [k] => sweep s prog (initial[k]?.map Prod.snd |>.getD (unknownJet s))
    | [] => initial
    | _ => #[]
  (tape.back?.map Prod.snd).getD (unknownJet s)

end TensorEngine.Core.Scalar
