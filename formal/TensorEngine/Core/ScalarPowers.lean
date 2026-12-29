/- Product multiplicities. An operand is a row of leaf reads, initially one identity read.
   Merge the operands at their physical projections; the resulting row can itself be an operand. -/
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.Scalar.Powers

/-- Input axes in physical order: zero for a dropped singleton, otherwise the one-based output
    axis. A bare leaf is read in place. -/
abbrev Projection := Option (List Nat)
abbrev Read := Nat × Projection
abbrev Row := List (Nat × Read)
abbrev Table := Array Read

/-- Domain of an entry in the exact graph, *conditional* on finite arithmetic on real
    operands. A hidden -∞ is not an ordinary real. Arithmetic on it may yield NaN. -/
inductive Domain where
  | real | masked | unknown
  deriving BEq, DecidableEq

/-- How a scalar node can transport a hidden entry. Copies include choice of one
    branch and padding by zero. The finite selector returns an indicator, not a score. -/
inductive Flow where
  | input (slot : Nat)
  | mask | copy | indicator | arithmetic | unknown

def flow : Op → Flow
  | .input k _ => .input k
  | .mask => .mask
  | .copy | .radix | .patch | .stop | .alias | .cat | .co "where" => .copy
  | .partialSel _ => .indicator
  | .unsupported => .unknown
  | _ => .arithmetic

def readDomain (ds : Array Domain) (i : Nat) := ds[i]?.getD .unknown

def propagate (ports st : Array Domain) (n : Node) : Domain :=
  let real := n.args.all fun i => readDomain st i == .real
  if n.args.any (fun i => readDomain st i == .unknown) then .unknown
  else match flow n.op with
    | .input k => readDomain ports k
    | .mask => .masked
    | .copy => if real then .real else .masked
    | .indicator => .real
    | .arithmetic => if real then .real else .unknown
    | .unknown => .unknown

def domains (ports : Array Domain) (ns : List Node) : Array Domain :=
  ns.foldl (fun st n => st.push (propagate ports st n)) #[]

/-- A normalized row can consume masked logits with the existing nonempty witness.
    It cannot recover a value already lost to undefined arithmetic. -/
def domain (ports : Array Domain) (p : Program) (masked empty : Bool) : Domain :=
  if ports.contains .unknown then .unknown
  else match normalized p.nodes.toArray p.labels with
    | some (_, _, sink) => if rowSafe masked empty sink then .real else .unknown
    | none => readDomain (domains ports p.nodes) (p.nodes.length - 1)

/-- Width zero denotes a position run binding the axes left by fixed labels (defn.run._spread). -/
structure View where
  rank : Option Nat
  widths : List Nat
  outRank : Nat
  axes : List Nat

def View.projection (v : View) : Projection := some v.axes

/-- Project by label ordinal only when each label binds a single physical axis.
    In particular a run needs a recorded rank leaving exactly one axis for it. -/
def View.valid (v : View) : Bool :=
  v.widths.length == v.axes.length && v.axes.all (· ≤ v.outRank) && (v.widths.count 0 ≤ 1) &&
    v.widths.all (· ≤ 1) && match v.rank with
      | some r => r == v.widths.length
      | none => !(v.widths.contains 0)

abbrev Product := List (View × Row)

def pick (xs : List Nat) : Nat → Nat
  | 0 => 0
  | i+1 => xs[i]?.getD 0

def project (p : Projection) (xs : List Nat) : List Nat :=
  match p with
  | none => xs
  | some axes => axes.map (pick xs)

def compose : Projection → Projection → Projection
  | none, q => q
  | p, none => p
  | some xs, some ys => some (ys.map (pick xs))

def fits : Projection → Projection → Bool
  | some xs, some ys => ys.all (· ≤ xs.length)
  | _, _ => true

/-- Require agreement of every path to a shared tensor, not just of the outermost broadcast. -/
def send (s : Table) (p : Projection) : Row → Option Table
  | [] => some s
  | (i, n, q) :: rest =>
    if h : i < s.size then
      let old := s[i]
      let atLeaf := compose p q
      if fits p q ∧ (old.1 = 0 ∨ old.2 = atLeaf) then
        send (s.set i (old.1 + n, atLeaf)) p rest
      else none
    else none

def merge (s : Table) : Product → Option Table
  | [] => some s
  | (view, row) :: rest =>
    if view.valid then (send s view.projection row).bind fun next => merge next rest
    else none

def get (s : Table) (i : Nat) : Read := s[i]?.getD (0, none)

def summary (s : Table) : Row := (List.range s.size).map fun i => (i, get s i)

def counts (s : Table) : List Nat := (List.range s.size).map fun i => (get s i).1

def answer (leaves : Nat) (args : Product) : Option (Table × Bool × Bool) :=
  (merge (Array.replicate leaves (0, none)) args).map fun s => (s, multiplicities (counts s))

end TensorEngine.Core.Scalar.Powers
