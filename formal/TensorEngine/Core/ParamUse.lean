/- Structural coverage of one parameter adjoint (defn/structure.py). Labels identify coordinates,
   never extents. A full box allows a dense law; it does not assert nonzero derivatives. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.ParamUse

abbrev Axes := List Nat

def covers (axes box : Axes) : Bool := axes.all (box.contains ·)

/-- Each stored axis lies on exactly its own side of the adjoint product. Axes outside
    storage (batch, positions, ...) are fixed for one summand. -/
def split (rows cols g x : Axes) : Bool :=
  !cols.isEmpty &&
  rows.all (fun l => g.contains l && !x.contains l) &&
  cols.all (fun l => x.contains l && !g.contains l)

inductive Support where
  | full | columns | unknown
  deriving DecidableEq

/-- A one-hot x selects stored columns only in the forward orientation. -/
def matrix (rows cols g x : Axes) (lookup : Bool) : Support :=
  if split rows cols g x then if lookup then .columns else .full
  else if !lookup && split cols rows g x then .full
  else .unknown

open Protocol in
def run : Parser String := do
  let support ← match ← token with
    | "entry" => do
      let axes ← ids
      let box ← ids
      pure (if covers axes box then Support.full else .unknown)
    | "product" => do
      let rows ← ids
      let cols ← ids
      let g ← ids
      let x ← ids
      pure (matrix rows cols g x (← flag))
    | _ => throw "unknown parameter adjoint"
  return match support with
    | .full => "full"
    | .columns => "columns"
    | .unknown => "_"

/-- One consumer of a tensor coordinate. The compiler supplies the operand's per-head
    declaration, the arity of the joined input coordinate and its retained output slots.
    An exposed endpoint or an unplaced read has no continuation. -/
structure Port where
  paired : Bool
  arity : Nat
  outputs : List Nat

abbrev Readers := List (List Port)

/-- Reverse topological order: an absent slot (including a forward reference) earns no credit. -/
def mark (seen : Array Bool) (ports : List Port) : Array Bool :=
  seen.push (!ports.isEmpty && ports.all fun p =>
    !p.outputs.isEmpty && (p.outputs.all fun j => j < seen.size) && ((p.paired && p.arity > 1) ||
      (p.arity == 1 && p.outputs.all fun j => seen[j]? == some true)))

def features (g : Readers) (slots : Axes) : Bool :=
  let seen := g.foldl mark #[]
  slots.all fun i => seen[i]? == some true

open Protocol in
def runFeatures : Parser String := do
  let port : Parser Port := do return ⟨← flag, ← nat, ← ids⟩
  let row : Parser (List Port) := do repeatP port (← nat)
  let g ← repeatP row (← nat)
  let slots ← ids
  if !(← get).isEmpty then throw "trailing input"
  return toString (features g slots)

end TensorEngine.Core.ParamUse
