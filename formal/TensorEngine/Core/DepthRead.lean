/- A stream op's `depth` read (the rules' `Attr.depth`), checked by the core where the engine's Python reads it
   (`vocabulary.attr`: one at the block's earliest layer, `vocabulary.earliest`). Trusted: each op line's `depth` is its
   declared depth (graph IR, as its sizes are) and `el` is `Assumptions.earliest`. Soundness:
   `Proofs/Core/DepthRead.lean`. -/
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.DepthRead

open TensorEngine.Rules

/-- An op as the check reads it: its output, the stream it starts or updates and its `depth` field. -/
structure Entry where
  out : String
  stream : Option String
  depth : String

/-- The outputs read at their stream block's earliest layer (the assume line's `el`, decoded); none where the line
    does not say or a name does not decode. -/
def earliest (assume : Protocol.Fields) : Option (List String) :=
  match assume.lookup "el" with
  | some "-" => some []
  | some s => (s.splitOn "|").mapM (Protocol.pctDecode · |>.toOption)
  | none => none

/-- Whether op `e` reads its declared depth: it starts or updates stream `s`, `s` is not in `el` (the engine reads one
    only where the op and its stream both are), and its `depth` is a monomial equal to that of the op starting `s` (for
    a start, itself). -/
def decide (assume : Protocol.Fields) (ops : List Entry) (e : Entry) : Bool :=
  match earliest assume, e.stream with
  | some el, some s => !el.contains s && (Protocol.parseMono e.depth).toOption.isSome &&
      (ops.find? (·.out == s)).any fun st => st.stream == some s && st.depth == e.depth
  | _, _ => false

end TensorEngine.Core.DepthRead
