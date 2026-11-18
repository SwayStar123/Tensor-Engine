/- One op of a graph as `solve.evaluate` sweeps it (`GOp`). Lean core only. -/
import TensorEngine.Rules.Op

namespace TensorEngine.Rules

/-- `solve._forward`'s split of one op's forward reading, solve's values passed per op (not derived here): `own`, an
    init-coherent use's own component's scales (`solve._own_scales`); `means`, per summed write input of a stream
    update, the scales of its part identical in every block (`solve._write_means`). -/
structure Split where
  own : Option (List Exp) := none
  means : Option (List (Nat × List Exp)) := none

/-- One op of a graph: the op, its input tensors' indices, its parameter's scales (zero-init and grown as
    `evaluate` sets them), its context (assumptions, resolved multiplier, exact input scale) and, for a stream op
    (`stream`, `residual`), the name of its stream (`graph.stream_of(out)`), and its forward split (`Split`). -/
structure GOp where
  op : OpInfo
  inputs : List Nat
  p : Option ParamScales
  ctx : Ctx
  stream : Option String := none
  split : Split := {}

end TensorEngine.Rules
