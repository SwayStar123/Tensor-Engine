/- Product multiplicities. One slot per physical tensor, leaves first, then products in dependency
   order. Expand products last to first, accumulating all uses before expanding a shared slot. -/
import TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar.Powers

/-- Input axes in physical order: zero for a dropped singleton, otherwise the one-based output
    axis. An identity can carry an unplaced run of axes without knowing its length. -/
abbrev Projection := Option (List Nat)
abbrev Edge := Nat × Projection
abbrev Row := List Edge
abbrev Read := Nat × Projection
abbrev Table := Array Read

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
def send (s : Table) (r : Read) : Row → Option Table
  | [] => some s
  | (i, q) :: rest =>
    if h : i < s.size then
      let old := s[i]
      let p := compose r.2 q
      if fits r.2 q ∧ (old.1 = 0 ∨ old.2 = p) then
        send (s.set i (old.1 + r.1, p)) r rest
      else none
    else none

def get (s : Table) (i : Nat) : Read := s[i]?.getD (0, none)

def expand (s : Table) : List Row → Option Table
  | [] => some s
  | row :: rest =>
    let r := get s (s.size - 1)  -- read first so pop can consume the array in place
    (send s.pop r row).bind fun next => expand next rest

def collect (leaves : Nat) (rows : List Row) (roots : Row) : Option Table :=
  (send (Array.replicate (leaves + rows.length) (0, none)) (1, none) roots).bind fun s => expand s rows

def counts (s : Table) : List Nat := (List.range s.size).map fun i => (get s i).1

def answer (leaves : Nat) (rows : List Row) (roots : Row) : Option (Bool × Bool) :=
  (collect leaves rows roots).map fun s => multiplicities (counts s)

end TensorEngine.Core.Scalar.Powers
