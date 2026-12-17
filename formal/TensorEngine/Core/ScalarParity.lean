/- The slots a term's scalar program is odd in at init: f(.., -s, ..) = -f(.., s, ..), the other slots fixed (the
   certificate's `odd`, `Core/CertData.lean`'s `GOp.decideOdd`, read by `Core/Slices.lean`'s carries). Each node's parity
   in one slot: zero, even (a function of operands even in it), odd, or unknown. Sums, moves and odd functions keep a
   parity; a product multiplies them; even functions make an odd operand even; a fold keeps its step's parity where it
   equals its stream's (by induction over the repetitions); a loop, state or unsupported node is unknown.
   Proved only about this table (`Proofs/Core/ScalarParity.lean`), not against the term's value; trusted: the kernels keep these
   parities (IEEE negation is exact; `oddFns` and `evenFns` are odd and even), and the program is the op's term. -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

/-- `zero` is both odd and even; `top` is unknown. Unlike `Interval.Parity` (`Core/Parity.lean`, over `Core.Program`),
    it keeps zero, so a masked value `where(m, x, 0)` stays odd. -/
inductive Parity
  | zero | even | odd | top
  deriving DecidableEq, Inhabited

/-- Even in the slot: a zero or an even value. -/
def Parity.isEven (p : Parity) : Bool := p == .zero || p == .even

/-- A sum's parity, or a choice between two values: a zero term keeps the other's. -/
def Parity.add : Parity → Parity → Parity
  | .zero, p => p
  | p, .zero => p
  | .odd, .odd => .odd
  | .even, .even => .even
  | _, _ => .top

/-- A product's parity. -/
def Parity.mul : Parity → Parity → Parity
  | .top, _ => .top
  | _, .top => .top
  | .zero, _ => .zero
  | _, .zero => .zero
  | .odd, .odd => .even
  | .even, .even => .even
  | _, _ => .odd

/-- Any function of operands even in the slot is even in it. -/
def Parity.map (ps : List Parity) : Parity := if ps.all (·.isEven) then .even else .top

/-- Odd functions: f(-x) = -f(x). -/
def oddFns : List String := ["identity", "neg", "tanh", "sin"]

/-- Even functions: f(-x) = f(x). -/
def evenFns : List String := ["sq", "abs", "cos"]

/-- Reductions of one entry, which return it. -/
def entryReds : List String := ["sum", "mean", "max", "min", "prod"]

/-- Node `n`'s parity in slot `s` of a program of `arity` inputs (`s = arity`: its parameter), given its operands'. -/
def parityOf (arity s : Nat) (st : Array Parity) (n : Node) : Parity :=
  let get := fun i => st[i]?.getD .top
  let a := n.args.map get
  let x := get (n.args.headD st.size)
  let y := get (n.args.getD 1 st.size)
  match n.op with
  | .input k _ => if k == s then .odd else .even
  | .param _ _ => if s == arity then .odd else .even
  | .const q => if q == 0 then .zero else .even
  | .mask | .epsilon | .leaf .. | .draw | .relation .. => .even
  | .co "add" | .co "sub" => x.add y
  | .co "mul" => x.mul y
  | .co "div" => if y == .zero then .top else if x == .zero then .even else x.mul y
  | .co "where" => if x.isEven then y.add (get (n.args.getD 2 st.size)) else .top
  | .co f =>
    if a.length == 1 && oddFns.contains f then x
    else if a.length == 1 && evenFns.contains f then (if x == .top then .top else .even)
    else Parity.map a
  | .sharedMul => x.mul y
  | .red how _ _ singleton _ _ =>
    if how == "sum" || how == "mean" || (singleton && entryReds.contains how) then x else Parity.map [x]
  | .ein => a.foldl Parity.mul .even
  | .sel _ | .partialSel _ | .clamp _ => Parity.map [x]
  | .copy | .radix | .patch | .stop => x
  | .cat => (a.drop 1).foldl Parity.add x
  | .fold => if x == y then x else .top
  | .alias | .state | .loop | .unsupported => .top

/-- Every node's parity in slot `s`. -/
def parities (arity s : Nat) (ns : List Node) : Array Parity :=
  ns.foldl (fun st n => st.push (parityOf arity s st n)) #[]

/-- The output's parity in slot `s`: its last node's. -/
def outParity (p : Program) (s : Nat) : Parity := (parities p.arity s p.nodes).back?.getD .top

/-- The slots (inputs, then its parameter's where `param`) the output is odd in. -/
def oddSlots (p : Program) (param : Bool) : List (Option Nat) :=
  ((List.range p.arity).filter (outParity p · == .odd)).map some ++
    if param && outParity p p.arity == .odd then [none] else []

end TensorEngine.Core.Scalar
