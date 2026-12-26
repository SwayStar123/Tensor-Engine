/- A stream op's `depth` read (`vocabulary.attr`, the rules' `Attr.depth`): its residual stream's declared depth, decided
   by the core from the bound lines where the engine's Python read it (`vocabulary.earliest`). Trusted: the stream
   start's declared depth (graph IR, as every op line's sizes are). Soundness: `Proofs/Core/DepthRead.lean`. -/
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.DepthRead

open TensorEngine.Rules

/-- An op as the decision reads it: its output, the stream it starts or updates and its `depth` field. -/
structure Entry where
  out : String
  stream : Option String
  depth : String

/-- The outputs read at their stream block's earliest layer (`Assumptions.earliest`, the assume line's `el`, decoded);
    none where the line does not say or a name does not decode. -/
def earliest (assume : Protocol.Fields) : Option (List String) :=
  match assume.lookup "el" with
  | some "-" => some []
  | some s => (s.splitOn "|").mapM (Protocol.pctDecode · |>.toOption)
  | none => none

/-- Whether op `out` reads its stream's declared depth: it starts or updates stream `s`, `s` is not listed earliest (so
    neither `out` nor the start is read at the block's earliest layer, where `vocabulary.earliest` reads one), and its
    `depth` field is a monomial equal to that of the op starting `s`. -/
def decide (el : List String) (ops : List Entry) (out : String) : Bool :=
  match ops.find? (·.out == out) with
  | some e => match e.stream with
    | some s => !el.contains s && (Protocol.parseMono e.depth).toOption.isSome &&
        (ops.find? (·.out == s)).any fun st => st.stream == some s && st.depth == e.depth
    | none => false
  | none => false

end TensorEngine.Core.DepthRead
