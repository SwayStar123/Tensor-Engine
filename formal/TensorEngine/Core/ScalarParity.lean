/- The slots a term's scalar program is odd in at init: f(.., -s, ..) = -f(.., s, ..), the other slots fixed (the
   certificate's `odd`, `GOp.decideOdd`, read by `Core/Slices.lean`'s carries). Each node's parity in one slot is
   `Interval.Parity` by its calculus (`Core/Parity.lean`: lattice, sums, products, `parityOps`' function table, proved
   over reals by `parity_sound`). Moves keep a parity; a `where` on an even condition joins its branches; a sum or mean
   keeps it; a fold keeps its step's where it equals its stream's; a loop, state, alias or unsupported node is unknown.
   Proved here only about this table (`Proofs/Core/ScalarParity.lean`), not against the term's value (no `Program`
   denotation); trusted: the kernels keep these parities, and the program is the op's term. -/
import TensorEngine.Core.Parity
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

open Interval (Parity parityOps)

/-- A function's parity from `parityOps` (`parity_sound`); none for a function outside it. The wire names a family
    member (`leaky_relu@0.1`) by its family (`scalar._function`), so no family may be listed here. -/
def fnParity (f : String) (x : Parity) : Option Parity :=
  match f with
  | "identity" => some x
  | "neg" => some (parityOps.neg x)
  | "sq" => some (parityOps.sq x)
  | "exp" => some (parityOps.exp x)
  | "tanh" => some (parityOps.tanh x)
  | "erf" => some (parityOps.erf x)
  | "sin" => parityOps.sin x
  | "sqrt" => parityOps.sqrt x
  | "softplus" => parityOps.softplus x
  | "abs" => parityOps.abs x
  | "sign" => parityOps.sign x
  | _ => none

/-- Any function of operands even in the slot is even in it. -/
def mapParity (ps : List Parity) : Parity := if ps.all (·.isEven) then .even else .unknown

/-- Reductions of one entry, which return it. -/
def entryReds : List String := ["sum", "mean", "max", "min", "prod"]

/-- Node `n`'s parity in slot `s` of a program of `arity` inputs (`s = arity`: its parameter), given its operands'. -/
def parityOf (arity s : Nat) (st : Array Parity) (n : Node) : Parity :=
  let get := fun i => st[i]?.getD .unknown
  let a := n.args.map get
  let x := get (n.args.headD st.size)
  let y := get (n.args.getD 1 st.size)
  match n.op with
  | .input k _ => if k == s then .odd else .even
  | .param _ _ => if s == arity then .odd else .even
  | .const q => parityOps.rat q
  | .mask | .epsilon | .leaf .. | .draw | .relation .. => .even
  | .co "add" => parityOps.add x y
  | .co "sub" => parityOps.sub x y
  | .co "mul" | .sharedMul => parityOps.mul x y
  | .co "div" => if y == .zero then .unknown else if x == .zero then .even else x.mul y
  | .co "where" => if x.isEven then y.add (get (n.args.getD 2 st.size)) else .unknown
  | .co f => (if a.length == 1 then fnParity f x else none).getD (mapParity a)
  | .red how _ _ singleton _ _ =>
    if how == "sum" || how == "mean" || (singleton && entryReds.contains how) then x else mapParity [x]
  | .ein => a.foldl Parity.mul .even
  | .sel _ | .partialSel _ | .clamp _ => mapParity [x]
  | .copy | .radix | .patch | .stop => x
  | .cat => (a.drop 1).foldl Parity.add x
  | .fold => if x == y then x else .unknown
  | .alias | .state | .loop | .unsupported => .unknown

/-- Every node's parity in slot `s`. -/
def parities (arity s : Nat) (ns : List Node) : Array Parity :=
  ns.foldl (fun st n => st.push (parityOf arity s st n)) #[]

/-- The output's parity in slot `s`: its last node's. -/
def outParity (p : Program) (s : Nat) : Parity := (parities p.arity s p.nodes).back?.getD .unknown

/-- The slots (inputs, then its parameter's where `param`) the output is odd in. -/
def oddSlots (p : Program) (param : Bool) : List (Option Nat) :=
  ((List.range p.arity).filter (outParity p · == .odd)).map some ++
    if param && outParity p p.arity == .odd then [none] else []

end TensorEngine.Core.Scalar
