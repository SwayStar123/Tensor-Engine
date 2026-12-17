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

end TensorEngine.Core.ParamUse
