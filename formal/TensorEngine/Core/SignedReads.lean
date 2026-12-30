/- Reverse affine DAG, consumers first. A demand pairs a boundary cotangent with a
   signed, reindexed copy of the perturbation at this node. Equal maps add BEFORE
   the zero test, including maps made equal by a further projection. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.SignedReads

/-- One input coordinate: zero (a dropped singleton) or an output slot, followed
    by unary maps. Each opaque unary map is named by its own movement node. -/
structure Axis where
  slot : Option Nat := none
  via : List Nat := []
  deriving DecidableEq, Inhabited

abbrev Projection := List Axis

def Axis.through (p : Projection) (a : Axis) : Axis :=
  let b := ((a.slot.bind (p[·]?))).getD {}
  { b with via := b.via ++ a.via }

/-- One term of a consumer's affine action on this operand. -/
structure Edge where
  consumer : Nat
  axes : Projection
  slope : Rat

/-- None is a boundary: loss, untracked consumer, etc. Its total cotangent is arbitrary. -/
abbrev Node := Option (List Edge)

/-- Boundary number and projection from its coordinates (none: identity). -/
abbrev Key := Nat × Option Projection
abbrev Piece := Key × Rat
abbrev Form := List Piece

def pull (e : Edge) (t : Piece) : Piece :=
  let axes := t.1.2.elim e.axes (fun p => e.axes.map (Axis.through p))
  ((t.1.1, some axes), t.2 * e.slope)

def collect (t : Piece) : Form → Form
  | [] => if t.2 = 0 then [] else [t]
  | x :: xs =>
    if t.1 = x.1 then
      if t.2 + x.2 = 0 then xs else (x.1, t.2 + x.2) :: xs
    else x :: collect t xs

/-- Bound state per DAG node, not path count. Overflow is unknown, never zero. -/
def bounded (f : Form) : Bool :=
  f.length ≤ 32 && f.all fun t =>
    t.2.num.natAbs.log2 ≤ 4096 && t.2.den.log2 ≤ 4096 &&
      t.1.2.all (fun p => p.all (fun a => a.via.length ≤ 32))

abbrev State := Array (Option Form)

def extend (a : State) (acc : Option Form) (e : Edge) : Option Form := do
  let f ← acc
  let g ← a[e.consumer]?.join
  let out := g.foldl (fun s t => collect (pull e t) s) f
  guard (bounded out)
  return out

def step (a : State) : Node → Option Form
  | none => some [((a.size, none), 1)]
  | some es => es.foldl (extend a) (some [])

def sweep (ns : List Node) : State :=
  ns.foldl (fun a n => a.push (step a n)) #[]

def cancelled (ns : List Node) : Array Bool :=
  (sweep ns).map (fun f => decide (f = some []))

open Protocol

def edge : Parser Edge := do
  let j ← nat
  let c ← match ← token with
    | "copy" | "add" => pure (1 : Rat)
    | "neg" => pure (-1)
    | "sub" => do pure (if (← nat) = 0 then 1 else -1)
    | "mul" => rat
    | _ => throw "unknown affine action"
  let axes ← repeatP (do
    let i ← nat
    let via ← flag
    pure (⟨if i = 0 then none else some (i - 1), if via then [j] else []⟩ : Axis)) (← nat)
  return ⟨j, axes, c⟩

def run : Parser String := do
  let ns ← (List.range (← nat)).mapM fun _ => do
    let k ← nat
    if k = 0 then pure none else some <$> repeatP edge k
  if !(← get).isEmpty then throw "trailing input"
  return String.ofList ((cancelled ns).toList.map (fun b => if b then '1' else '0'))

end TensorEngine.Core.SignedReads
