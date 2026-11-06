/- Executable maps of the activations whose forward or backward `Ops/Elementwise.lean` does not hold
   (`torch_ops.act` and its autograd, in ATen's operation order): `hardSwish`, the leaky ReLU family `leakyRelu s`
   (slope s), `sqrtAct`, and the backward maps of identity, abs, exp, hardswish, tanh GELU, sin, the decay gate,
   leaky ReLU and sqrt. Kept apart from `Ops/Elementwise.lean` so the claims and checks reading them rebuild only
   their own importers. -/
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.GeluTanh

namespace TensorEngine.Ops

variable {α : Type}

/-- Backward of the identity: dy. -/
def identityVjp (dy _x : α) : α := dy

/-- Backward of `torch.abs` (torch: `sgn(x) * dy`): dy where x > 0, -dy where x < 0, 0 at 0. -/
def absVjp [Zero α] [Neg α] [LT α] [DecidableRel (α := α) (· < ·)] (dy x : α) : α :=
  if 0 < x then dy else if x < 0 then -dy else 0

/-- Backward of `torch.exp`: dy exp(x). -/
def expVjp [Mul α] [Scalar α] (dy x : α) : α := dy * Scalar.exp x

/-- `F.hardswish` (ATen: x min(max(x + 3, 0), 6) / 6). -/
def hardSwish [Zero α] [Add α] [Mul α] [Div α] [Min α] [Max α] [Scalar α] (x : α) : α :=
  x * min (max (x + Scalar.ofNat 3) 0) (Scalar.ofNat 6) / Scalar.ofNat 6

/-- Backward of `hardswish` (torch autograd): dy (x / 3 + 1/2) on the open interval (-3, 3), 0 at and below -3, dy at
    and above 3. -/
def hardSwishVjp [Zero α] [One α] [Add α] [Neg α] [Mul α] [Div α] [LT α] [DecidableRel (α := α) (· < ·)]
    [Scalar α] (dy x : α) : α :=
  if -Scalar.ofNat 3 < x then (if x < Scalar.ofNat 3 then dy * (x / Scalar.ofNat 3 + 1 / Scalar.ofNat 2) else dy)
  else 0

/-- Backward of `F.gelu(approximate='tanh')` (ATen's GeluBackward): dy (l' + r'), t = tanh(β (x + κ x³)),
    l' = (1 + t) / 2, r' = (x / 2)(1 − t²) β (1 + 3 κ x²). -/
def geluTanhVjp [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] (dy x : α) : α :=
  let t := Scalar.tanh (geluTanhBeta * (x + geluTanhKappa * (x * x * x)))
  dy * ((1 + t) / Scalar.ofNat 2
    + x / Scalar.ofNat 2 * (1 - t * t) * geluTanhBeta * (1 + Scalar.ofNat 3 * geluTanhKappa * (x * x)))

/-- Backward of `torch.sin`: dy cos(x). -/
def sinVjp [Mul α] [Scalar α] (dy x : α) : α := dy * Scalar.cos x

/-- Backward of `activations.bounded_decay` = min(c, cap), c = exp(−5 sigmoid x), cap = 1 − 2^-24 (`boundedDecay`):
    torch's `minimum` passes dy where c < cap, dy / 2 on a tie, 0 above; then exp's, the scale's and sigmoid's. -/
def boundedDecayVjp [Zero α] [One α] [Add α] [Sub α] [Neg α] [Mul α] [Div α] [LT α] [DecidableRel (α := α) (· < ·)]
    [Scalar α] (dy x : α) : α :=
  let c := Scalar.exp (-Scalar.ofNat 5 * sigmoid x)
  let cap : α := 1 - 1 / Scalar.ofNat 16777216
  let g := if c < cap then dy else if cap < c then 0 else dy / Scalar.ofNat 2
  sigmoidVjp (g * c * -Scalar.ofNat 5) x

/-- `F.leaky_relu(x, s)` (ATen: x > 0 ? x : x s). -/
def leakyRelu [Zero α] [Mul α] [LT α] [DecidableRel (α := α) (· < ·)] (s x : α) : α :=
  if 0 < x then x else x * s

/-- Backward of `leaky_relu` (ATen's `leaky_relu_backward`): x > 0 ? dy : dy s. -/
def leakyReluVjp [Zero α] [Mul α] [LT α] [DecidableRel (α := α) (· < ·)] (s dy x : α) : α :=
  if 0 < x then dy else dy * s

/-- `torch.sqrt`. -/
def sqrtAct [Scalar α] (x : α) : α := Scalar.sqrt x

/-- Backward of `torch.sqrt` (ATen: dy / (2 result)). -/
def sqrtVjp [Mul α] [Div α] [Scalar α] (dy x : α) : α := dy / (Scalar.ofNat 2 * Scalar.sqrt x)

end TensorEngine.Ops
