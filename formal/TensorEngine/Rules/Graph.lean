/- One op of a graph as `solve.evaluate` sweeps it (`GOp`). Lean core only. -/
import TensorEngine.Rules.Op

namespace TensorEngine.Rules

/-- One op of a graph: the op, its input tensors' indices, its parameter's scales (zero-init and grown as
    `evaluate` sets them), its context (assumptions, resolved multiplier, exact input scale) and, for a stream op
    (`stream`, `residual`), the name of its stream (`graph.stream_of(out)`). -/
structure GOp where
  op : OpInfo
  inputs : List Nat
  p : Option ParamScales
  ctx : Ctx
  stream : Option String := none

end TensorEngine.Rules
