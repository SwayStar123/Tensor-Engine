/- The valued wire followed by an optional input port and a label list.
   Replies in DAG order: endpoints, value and held characters, simplex axes. -/
import TensorEngine.Core.ShiftCharacter
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.RowApi

open Term Protocol ReadsApi

def endpoint (b : Term.Bound) (upper : Bool) : String :=
  match b with
  | none => "_"
  | some (q,s) => s!"{showBit s} {showRat (if upper then -q else q)}"

def character : Character → String
  | .unknown => "unknown"
  | .offset q => if q = 0 then "invariant" else "shifted " ++ showRat q
  | .factor q => "scaled " ++ showRat q

def answer (t : Valued) (row : Option Row) : String :=
  let rs := t.ranges
  let chars := fun h => row.elim #[] (fun r => t.characters r h rs)
  let forward := chars false
  let held := chars true
  " ".intercalate ((List.range t.term.nodes.size).map fun n =>
    let x := (rs.getD n {}).span
    " ".intercalate [endpoint x.lo false, endpoint x.hi true,
      character (forward.getD n .unknown), character (held.getD n .unknown),
      showList toString ((t.simplex rs n).getD [])])

def run : Parser String := do
  let t ← Valued.parse
  let port ← optNat
  let axes ← ids
  if !(← get).isEmpty then throw "trailing input"
  -- parse checks wellFormed (including ordered refs, unique inputs and labels).
  if t.vals.size != t.term.nodes.size || !(List.range t.term.nodes.size).all t.nodeOk then return "_"
  if (List.range t.term.labels.size).any (fun l => t.extent l == some 0) then return "_"
  let some i := port | return answer t none
  let some ls := t.term.nodes.findSome? (fun n => match n with
    | .input j ls => if i = j then some ls else none
    | _ => none) | return "_"
  -- No axes: the port itself is a row offset, free to vary on all its labels.
  if !axes.all ls.contains || !decide axes.Nodup then return "_"
  return answer t (some ⟨i,ls,axes⟩)

end TensorEngine.Core.RowApi
