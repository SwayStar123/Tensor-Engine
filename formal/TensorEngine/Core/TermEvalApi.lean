/- The valued term wire (`tensor_engine/defn/reads.py::valued`): a term as `reads.term` sends it (`termDims`), then
   `<k>` node values in node order, each `_` (none), `p` (parameter), `f` (factor), `b` (buffer), `c <rational>` (a
   constant), `sum` or `mean` (a reduction's kind). -/
import TensorEngine.Core.ReadsApi
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

open TensorEngine.Core.Protocol TensorEngine.Core.ReadsApi

def Val.parse : Parser Val := do
  match ← token with
  | "_" => pure .none
  | "p" => pure .param
  | "f" => pure .factor
  | "b" => pure .buffer
  | "c" => .lit <$> rat
  | "sum" => pure (.how .sum)
  | "mean" => pure (.how .mean)
  | t => throw s!"expected a node value, got '{t}'"

def Valued.parse : Parser Valued := do
  let (term, _, _) ← termDims
  pure ⟨term, (← repeatP Val.parse (← nat)).toArray⟩

end TensorEngine.Core.Term
