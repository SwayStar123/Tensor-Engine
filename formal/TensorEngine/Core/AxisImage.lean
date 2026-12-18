/- Feature projections of Move. Each instruction defines a fresh digit; a pick also
   emits a hidden (singleton) digit. Indices address the previous digits in wire order. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.AxisImage

inductive Op
  | source (slot : Nat)
  | bc
  | radix (axes : List Nat) (outputs : Nat)
  | crop (axis : Nat) (lo hi : Rat)
  | pick (axis size : Nat) (index : Int)
  | unknown
  deriving DecidableEq

inductive Digit
  | own (slot : Nat)
  | copy
  | repeated (slot minor : Nat)
  | cut (slot axis : Nat) (lo hi : Rat)
  | fixed (slot size index : Nat)
  | spread
  deriving DecidableEq, Inhabited

def infer (a : Array Digit) : Op → Digit
  | .source i => .own i
  | .bc => .copy
  | .radix [i,j] 1 =>
    match a[i]?, a[j]? with
    | some (.own k), some .copy => .repeated k j
    | _, _ => .spread
  | .crop i lo hi =>
    match a[i]? with
    | some (.own k) => if 0 ≤ lo && lo < hi && hi ≤ 1 then .cut k i lo hi else .spread
    | _ => .spread
  | .pick i n x =>
    match a[i]? with
    | some (.own k) =>
      if 0 < n && -(n : Int) ≤ x && x < n then .fixed k n (x % n).toNat else .spread
    | _ => .spread
  | _ => .spread

def compile (ops : List Op) : Array Digit :=
  ops.foldl (fun a op => a.push (infer a op)) #[]

def owner : Digit → Option Nat
  | .own k | .repeated k _ | .cut k .. | .fixed k .. => some k
  | _ => none

structure Frame where
  growth : Nat
  base : Option Nat
  deriving DecidableEq

inductive Plan
  | slots (digits : List Digit)
  | regroup
  | spread
  deriving DecidableEq

/-- A reshape can relabel a flat frame only on one contiguous block, preserving its
    order, growth and known base count. The encoder flattens packed feature labels. -/
def contiguous (src dst axes outs : List Nat) : Bool :=
  let n := src.takeWhile (fun l => some l != axes.head?) |>.length
  let pre := src.take n
  let post := src.drop (n + axes.length)
  !axes.isEmpty && !outs.isEmpty && src == pre ++ axes ++ post && dst == pre ++ outs ++ post

structure Program where
  ops : List Op
  inputs : List Nat
  outputs : List Nat
  dropped : List Nat
  before : Frame
  after : Frame
  /-- All physical labels of the operand and result, with positions included. -/
  src : List Nat
  dst : List Nat
  /-- The radix axes and outputs for a single regroup, absent for any other chain. -/
  block : Option (List Nat × List Nat)

def digits (p : Program) :=
  let table := compile p.ops
  (p.outputs ++ p.dropped).map fun i => table[i]?.getD .spread

/-- All source slots accounted for once. A bitmap avoids sorting a growing axis list. -/
def covered (slots : List Nat) (n : Nat) : Bool :=
  let seen := slots.foldl (fun a i => a.setIfInBounds i true) (Array.replicate n false)
  slots.length == n && (List.range n).all fun i => seen[i]? == some true

def classify (p : Program) : Plan :=
  let ds := digits p
  let slots := ds.filterMap owner
  let slotsAll := List.range p.inputs.length
  if !ds.contains .spread && covered slots p.inputs.length &&
      (p.dropped.isEmpty || (p.dropped.length == 1 && slots.dropLast == slotsAll.filter (· != slots.getLast?.getD 0))) then
    .slots ds
  else match p.block with
    | some (axes, outs) =>
      if p.before = p.after ∧ contiguous p.src p.dst axes outs then .regroup else .spread
    | none => .spread

open Protocol in
def parseOp : Parser Op := do
  match ← token with
  | "i" => return .source (← nat)
  | "b" => return .bc
  | "r" => return .radix (← ids) (← nat)
  | "c" => return .crop (← nat) (← rat) (← rat)
  | "p" => return .pick (← nat) (← nat) (← int)
  | _ => return .unknown

open Protocol in
def frame : Parser Frame := do
  let g ← nat
  let n ← nat
  return ⟨g, if n == 0 then none else some n⟩

def showDigit : Digit → String
  | .copy => "_"
  | .own i => s!"i {i}"
  | .repeated i _ => s!"r {i}"
  | .cut i _ l h => s!"c {i} {l.num} {l.den} {h.num} {h.den}"
  | .fixed i n k => s!"p {i} {k} {n} {k+1} {n}"
  | .spread => "?"

open Protocol in
def run : Parser String := do
  let ops ← repeatP parseOp (← nat)
  let inputs ← ids
  let outputs ← ids
  let dropped ← ids
  let before ← frame
  let after ← frame
  let src ← ids
  let dst ← ids
  let block ← if ← flag then do pure (some (← ids, ← ids)) else pure none
  let plan := classify ⟨ops, inputs, outputs, dropped, before, after, src, dst, block⟩
  return match plan with
    | .slots ds => (if dropped.isEmpty then "slots " else "pick ") ++ " ".intercalate (ds.map showDigit)
    | .regroup => "regroup"
    | .spread => "spread"

end TensorEngine.Core.AxisImage
