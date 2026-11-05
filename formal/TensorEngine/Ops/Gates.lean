/- Executable gate and score activations (`torch_ops.act` of `activations.ACTIVATIONS`), in the conventions of
   `TensorEngine/Ops.lean`. Bridged to ℝ in `TensorEngine/OpsReal/Gates.lean`; evaluated on Float by
   `PrimCheck/Elementwise.lean` and compared with torch by `tests/test_lean_differential_elementwise.py`.

   * `softplus` = `F.softplus` (beta 1, threshold 20): x for x > 20, else log1p(exp x) (ATen's formula).
   * `sqrtSoftplus` = `activations.sqrt_softplus`: √(softplus x).
   * `boundedDecay` = `activations.bounded_decay`: min(exp(−5 sigmoid x), 1 − 2^-24) (`DECAY_LOG_FLOOR = −5`, the
     float32 cap `DECAY_FLOAT32_GAP = 2^-24`).

   `log1p` comes from the class `ScalarLog1p`: over ℝ log(1 + u); on Float (core has no log1p) Goldberg's
   `log(w) u / (w − 1)`, w = 1 + u (u when w = 1), accurate where log(1 + u) rounds 1 + u (validated numerically, by
   the differential test, like Float's exp). -/
import TensorEngine.Ops.Elementwise

namespace TensorEngine.Ops

/-- log(1 + u), for the scalar types the ops are instantiated at (`Float` here, `ℝ` in `OpsReal/Gates.lean`). -/
class ScalarLog1p (α : Type) where
  log1p : α → α

/-- Goldberg's log1p from `Float.log`: u when 1 + u rounds to 1, else log(w) u / (w − 1), w = 1 + u. -/
def floatLog1p (u : Float) : Float :=
  let w := 1 + u
  if w == 1 then u else Float.log w * u / (w - 1)

instance : ScalarLog1p Float := ⟨floatLog1p⟩

variable {α : Type}

/-- `F.softplus` (beta 1, threshold 20): x above 20, else log1p(exp x). -/
def softplus [LT α] [DecidableRel (α := α) (· < ·)] [Scalar α] [ScalarLog1p α] (x : α) : α :=
  if Scalar.ofNat 20 < x then x else ScalarLog1p.log1p (Scalar.exp x)

/-- `activations.sqrt_softplus`: √(softplus x). -/
def sqrtSoftplus [LT α] [DecidableRel (α := α) (· < ·)] [Scalar α] [ScalarLog1p α] (x : α) : α :=
  Scalar.sqrt (softplus x)

/-- `activations.bounded_decay`: min(exp(−5 sigmoid x), 1 − 2^-24). -/
def boundedDecay [One α] [Add α] [Sub α] [Neg α] [Mul α] [Div α] [Min α] [Scalar α] (x : α) : α :=
  min (Scalar.exp (-Scalar.ofNat 5 * sigmoid x)) (1 - 1 / Scalar.ofNat 16777216)

end TensorEngine.Ops
