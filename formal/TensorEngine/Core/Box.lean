/- The interval read's lower corner (`onset._lower_corners`): a boxed input's init order, raised to the change of it
   attained at the state read where the gate holds (`onset.rows_recur`, a necessary structural filter decided in
   Python; the update's coherence it passes rests on the stated `UPDATE_INPUT_ALIGNMENT`). `box.corner <gate 0|1>
   <init> <change>` (`_`: none; scales as in `Core/ScaleCodec.lean`, well formed) answers the corner. Soundness:
   `Proofs/Core/Box.lean`. -/
import TensorEngine.Core.TimeApi

namespace TensorEngine.Core.Box

open TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec TensorEngine.Core.TimeApi

/-- `a`, or `a ∨ b` where the gate holds and the change `b` is attained. -/
def corner (gate : Bool) (a : Scale) (b : Option Scale) : Scale :=
  match gate, b with
  | true, some b => Scale.max a b
  | _, _ => a

def run : Parser String := do
  if (← token) != "box.corner" then throw "unknown box op"
  let gate ← flag
  let a ← wfScale
  let b ← optional wfScale
  if !(← get).isEmpty then throw "trailing input"
  pure (showScale (corner gate a b))

end TensorEngine.Core.Box
