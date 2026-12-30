/- The context axis's mixing reads (`tensor_engine/context_count.py`): per tensor, every op read some path of its
   cotangent reaches that mixes positions or, keyed, couples one query's keys. A sweep to a fixed point, replied only
   once the reply is checked closed under every read and stream edge (`run_sound`). -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.ContextReads

/-- An op's input slot as `Primitive.index_map` gives it (`mapped`: the op has an index map); `pairIn`: the input is
    laid out pairwise. -/
structure Slot where
  src : Nat
  mapped : Bool
  kind : String
  keys : String
  moves : Bool
  through : Bool
  unsure : Bool
  detached : Bool
  pairIn : Bool

structure Op where
  out : Nat
  pairOut : Bool
  slots : List Slot

/-- The ops, and each stream update's output with its stream start (`Graph.stream_of`). -/
structure Graph where
  ops : List Op
  streams : List (Nat × Nat)

/-- A read: the op's index, and whether it is a keyed coupling. -/
abbrev Read := Nat × Bool

def keyKeeps (k : String) : Bool := k == "identity" || k == "all" || k == "prefix" || k == "permute"

/-- Each entry reads its own position (a pairwise output's: its query's). -/
def keeps (s : Slot) : Bool :=
  s.mapped && s.kind == "identity" && keyKeeps s.keys && !(s.moves || s.through || s.unsure)

/-- A pairwise output reading a pairwise input across its keys (a softmax over keys). -/
def couples (pairOut : Bool) (s : Slot) : Bool := pairOut && s.pairIn && s.keys != "identity"

/-- A pairwise output reading a per-position input: a keyed read stays at its query, summed there. -/
def summed (pairOut : Bool) (s : Slot) : Bool := pairOut && !s.pairIn

abbrev Table := Array (List Read)

def reads (R : Table) (t : Nat) : List Read := R.getD t []

/-- What op `i` reading slot `s` gives the slot's source, from what its output reaches in `R`. -/
def pulled (R : Table) (i : Nat) (op : Op) (s : Slot) : List Read :=
  if s.detached then []
  else if !keeps s then [(i, false)]
  else (if couples op.pairOut s then [(i, true)] else []) ++
    (reads R op.out).filter fun r => !(summed op.pairOut s && r.2)

def add (R : Table) (t : Nat) (rs : List Read) : Table :=
  rs.foldl (fun R r => if (reads R t).contains r then R else R.setIfInBounds t (r :: reads R t)) R

def sweep (g : Graph) (R : Table) : Table :=
  let R := g.ops.zipIdx.foldl (fun R (op, i) => op.slots.foldl (fun R s => add R s.src (pulled R i op s)) R) R
  g.streams.foldl (fun R (u, st) => add R u (reads R st)) R

def closed (g : Graph) (R : Table) : Bool :=
  (g.ops.zipIdx.all fun (op, i) => op.slots.all fun s => (pulled R i op s).all (reads R s.src).contains) &&
  g.streams.all fun (u, st) => (reads R st).all (reads R u).contains

/-- One more than every tensor id. -/
def size (g : Graph) : Nat :=
  1 + (g.ops.flatMap (fun op => op.out :: op.slots.map (·.src)) ++ g.streams.flatMap (fun (u, st) => [u, st])).foldl max 0

def iterate (g : Graph) : Nat → Table → Table
  | 0, R => R
  | n + 1, R => let R' := sweep g R; if R' == R then R else iterate g n R'

/-- Each sweep short of the fixed point adds a read; there are at most `size * (2 * ops + 1)`. -/
def run (g : Graph) : Option Table :=
  let R := iterate g (size g * (2 * g.ops.length + 1) + 1) (Array.replicate (size g) [])
  if closed g R then some R else none

/-- Every read some path of a tensor's cotangent reaches, as `context_count.mixing_reads` defines it. -/
inductive Reaches (g : Graph) : Nat → Read → Prop
  | mix {op i s} : (op, i) ∈ g.ops.zipIdx → s ∈ op.slots → s.detached = false → keeps s = false →
      Reaches g s.src (i, false)
  | couple {op i s} : (op, i) ∈ g.ops.zipIdx → s ∈ op.slots → s.detached = false → keeps s = true →
      couples op.pairOut s = true → Reaches g s.src (i, true)
  | pass {op i s r} : (op, i) ∈ g.ops.zipIdx → s ∈ op.slots → s.detached = false → keeps s = true →
      Reaches g op.out r → (summed op.pairOut s && r.2) = false → Reaches g s.src r
  | stream {u st r} : (u, st) ∈ g.streams → Reaches g st r → Reaches g u r

open Protocol

def slot : Parser Slot := do
  return ⟨← nat, ← flag, ← token, ← token, ← flag, ← flag, ← flag, ← flag, ← flag⟩

def op : Parser Op := do
  let out ← nat
  let pairOut ← flag
  return ⟨out, pairOut, ← repeatP slot (← nat)⟩

def pair : Parser (Nat × Nat) := do return (← nat, ← nat)

/-- `<ops> (<out> <pairOut> <slots> (<src> <mapped> <kind> <keys> <moves> <through> <unsure> <detached> <pairIn>)*)*
    <streams> (<update> <start>)*`; the reply: per tensor id, `<count> (<op> <keyed>)*`, or `_` where not closed. -/
def answer : Parser String := do
  let ops ← repeatP op (← nat)
  let streams ← repeatP pair (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let some R := run ⟨ops, streams⟩ | return "_"
  return " ".intercalate (R.toList.map fun rs =>
    " ".intercalate (toString rs.length :: rs.flatMap fun (i, k) => [toString i, if k then "1" else "0"]))

end TensorEngine.Core.ContextReads
