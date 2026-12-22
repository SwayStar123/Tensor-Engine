/- The valued term wire (`tensor_engine/defn/reads.py::valued`): a term as `reads.term` sends it (`termDims`), then
   `<k>` node values in node order, each `_` (none), `p` (parameter), `f` (factor), `b` (buffer), `c <rational>` (a
   constant), `sum`, `mean` or `max` (a reduction's kind), `aff <bit>` (a zero-padded affine move, its taps reversed),
   `pred <ix>` (a predicate). An `<ix>` is `l <label>` (its coordinate), `i <int>`, `s <label>` (its extent),
   `t <k> <int>[k] <ix>` (a table at an index), `f <rational> <ix>` (`floor32`) or `<op> <ix> <ix>` with `<op>` one of
   `<= < = + * / % &`. -/
import TensorEngine.Core.ReadsApi
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

open TensorEngine.Core.Protocol TensorEngine.Core.ReadsApi

def binOf : String → Option Bin
  | "<=" => some .le | "<" => some .lt | "=" => some .eq | "+" => some .add | "*" => some .mul | "/" => some .div
  | "%" => some .mod | "&" => some .and | _ => none

/-- A predicate's expression nested at most `fuel` deep. -/
def ixF : Nat → Parser Ix
  | 0 => throw "unexpected end of input"
  | fuel + 1 => do
    match ← token with
    | "l" => .coord <$> nat
    | "i" => .lit <$> int
    | "s" => .size <$> nat
    | "t" => do let data ← repeatP int (← nat); .table data <$> ixF fuel
    | "f" => do let q ← rat; pure (.floor32 (← ixF fuel) q)
    | t => match binOf t with
      | some op => do let a ← ixF fuel; .bin op a <$> ixF fuel
      | none => throw s!"expected a predicate expression, got '{t}'"

def Val.parse : Parser Val := do
  match ← token with
  | "_" => pure .none
  | "p" => pure .param
  | "f" => pure .factor
  | "b" => pure .buffer
  | "c" => .lit <$> rat
  | "sum" => pure (.how .sum)
  | "mean" => pure (.how .mean)
  | "max" => pure (.how .max)
  | "aff" => .flip <$> bit
  | "pred" => do .pred <$> ixF (← get).length
  | t => throw s!"expected a node value, got '{t}'"

/-- The valued term with its op's input dims and output dims (`termDims`). -/
def Valued.parseDims : Parser (Valued × List Dims × Dims) := do
  let (term, xs, y) ← termDims
  pure (⟨term, (← repeatP Val.parse (← nat)).toArray⟩, xs, y)

def Valued.parse : Parser Valued := (·.1) <$> Valued.parseDims

end TensorEngine.Core.Term
