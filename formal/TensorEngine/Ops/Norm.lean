/- Executable definitions of area Norm's ops, mirroring `tensor_engine/torch_ops.py` (same conventions as
   `TensorEngine/Ops.lean`: generic over the scalar type, Lean core only, so the `primcheck_norm` exe
   links without Mathlib). Bridged to ℝ in `TensorEngine/OpsReal/Norm.lean`; evaluated on Float by
   `PrimCheck/Norm.lean` and compared with torch_ops by `tests/test_lean_differential_norm.py`.

   Ops here (the RMS forward `rmsnorm` / `rmsnormGain` is in the shared `Ops.lean`):
   * `l2norm` / `l2normGain`: `torch_ops.norm(kind="l2")`, x * (1 / sqrt(sum_j x_j^2 + eps)) (* gain). As for
     rmsnorm, torch's `rsqrt` is executed as 1 / sqrt.
   * `rmsnormVjp` / `rmsnormGainVjp`: the backward map of `rmsnorm` (the vector-Jacobian product torch autograd
     computes w.r.t. x) with r = sqrt(ms + eps), u = gain * dy: dx_i = u_i / r - x_i (sum_j u_j x_j) / (n r^3).
   * `l2normVjp` / `l2normGainVjp`: the same for `l2norm` with r = sqrt(sum x^2 + eps):
     dx_i = u_i / r - x_i (sum_j u_j x_j) / r^3.
   * `l2normClamp` / `l2normClampGain`: `torch_ops.norm(kind="l2", clamp=True)`, x / max(sqrt(sum_j x_j^2), eps);
     `l2normClampVjp` / `l2normClampGainVjp`: its backward map with torch's convention at the clamp's threshold.
   * `layernorm` / `layernormGain`: `torch_ops.norm(kind="layer")`, rmsnorm of the centred input
     (`centre`: x - mean x); `layernormVjp` / `layernormGainVjp`: its backward map, the chain rule
     centre (rmsnormVjp u (centre x)) (the centring is symmetric).
   The backward maps are written in the closed form of the derivative, not as an autograd trace; the
   differential test compares them with `torch.autograd` of `torch_ops.norm` (including inputs whose mean
   square is ~eps), and `Proofs/Norm.lean` proves they are the adjoint of the derivative of the forward ops. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- Sum of squares, `sum_j x_j * x_j`. -/
def sumSq [Zero α] [Add α] [Mul α] (n : Nat) (x : Fin n → α) : α :=
  sumFin n fun j => x j * x j

/-- `torch_ops.norm(kind="l2")` without gain: x_i * (1 / sqrt(sumSq x + eps)). -/
def l2norm [Zero α] [One α] [Add α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α) (x : Fin n → α) :
    Fin n → α :=
  fun i => x i * (1 / Scalar.sqrt (sumSq n x + eps))

/-- `torch_ops.norm(kind="l2")` with a gain: l2norm(x)_i * g_i. -/
def l2normGain [Zero α] [One α] [Add α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α) (g x : Fin n → α) :
    Fin n → α :=
  fun i => l2norm eps x i * g i

/-- Backward map of `rmsnorm` w.r.t. x, for the gradient `u` at the normalised output (u = dy without a gain,
    u = dy * gain with one): dx_i = u_i * (1 / r) - x_i * ((sum_j u_j x_j) / (n r^3)), r = sqrt(ms + eps). -/
def rmsnormVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (u x : Fin n → α) : Fin n → α :=
  fun i =>
    let r := Scalar.sqrt (meanSquare n x + eps)
    u i * (1 / r) - x i * (dot n u x / (Scalar.ofNat n * (r * r * r)))

/-- Backward map of `rmsnormGain` w.r.t. x, for the gradient `dy` at its output. -/
def rmsnormGainVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (g dy x : Fin n → α) : Fin n → α :=
  rmsnormVjp eps (fun i => dy i * g i) x

/-- Backward map of `l2norm` w.r.t. x, for the gradient `u` at the normalised output:
    dx_i = u_i * (1 / r) - x_i * ((sum_j u_j x_j) / r^3), r = sqrt(sumSq x + eps). -/
def l2normVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (u x : Fin n → α) : Fin n → α :=
  fun i =>
    let r := Scalar.sqrt (sumSq n x + eps)
    u i * (1 / r) - x i * (dot n u x / (r * r * r))

/-- Backward map of `l2normGain` w.r.t. x, for the gradient `dy` at its output. -/
def l2normGainVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (g dy x : Fin n → α) : Fin n → α :=
  l2normVjp eps (fun i => dy i * g i) x

/-- `torch_ops.norm(kind="l2", clamp=True)` without gain (`F.normalize`'s form): x_i / max(sqrt(sumSq x), eps). -/
def l2normClamp [Zero α] [Add α] [Mul α] [Div α] [Max α] [Scalar α] {n : Nat} (eps : α) (x : Fin n → α) :
    Fin n → α :=
  fun i => x i / max (Scalar.sqrt (sumSq n x)) eps

/-- `torch_ops.norm(kind="l2", clamp=True)` with a gain: l2normClamp(x)_i * g_i. -/
def l2normClampGain [Zero α] [Add α] [Mul α] [Div α] [Max α] [Scalar α] {n : Nat} (eps : α)
    (g x : Fin n → α) : Fin n → α :=
  fun i => l2normClamp eps x i * g i

/-- Backward map of `l2normClamp` w.r.t. x, for the gradient `u` at the normalised output, as torch autograd computes
    it: `clamp_min` passes no gradient at or below its threshold (`where(self > min, grad, 0)`), so dx_i = u_i / eps
    where sqrt(sumSq x) ≤ eps; above it the unit-L2 backward at r = sqrt(sumSq x):
    u_i / r - x_i (sum_j u_j x_j) / r^3. -/
def l2normClampVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [LT α]
    [DecidableRel (α := α) (· < ·)] [Scalar α] {n : Nat} (eps : α) (u x : Fin n → α) : Fin n → α :=
  fun i =>
    let r := Scalar.sqrt (sumSq n x)
    if eps < r then u i * (1 / r) - x i * (dot n u x / (r * r * r)) else u i / eps

/-- Backward map of `l2normClampGain` w.r.t. x, for the gradient `dy` at its output. -/
def l2normClampGainVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [LT α]
    [DecidableRel (α := α) (· < ·)] [Scalar α] {n : Nat} (eps : α) (g dy x : Fin n → α) : Fin n → α :=
  l2normClampVjp eps (fun i => dy i * g i) x

/-- The input centred over its entries, x_i - (sum_j x_j) / n (`torch_ops.norm(kind="layer")`'s first step). -/
def centre [Zero α] [Add α] [Sub α] [Div α] [Scalar α] (n : Nat) (x : Fin n → α) : Fin n → α :=
  fun i => x i - sumFin n x / Scalar.ofNat n

/-- `torch_ops.norm(kind="layer")` without gain: rmsnorm of the centred input. -/
def layernorm [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α) (x : Fin n → α) :
    Fin n → α :=
  rmsnorm eps (centre n x)

/-- `torch_ops.norm(kind="layer")` with a gain: layernorm(x)_i * g_i. -/
def layernormGain [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (g x : Fin n → α) : Fin n → α :=
  fun i => layernorm eps x i * g i

/-- Backward map of `layernorm` w.r.t. x, for the gradient `u` at the normalised output:
    centre (rmsnormVjp u (centre x)). -/
def layernormVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (u x : Fin n → α) : Fin n → α :=
  centre n (rmsnormVjp eps u (centre n x))

/-- Backward map of `layernormGain` w.r.t. x, for the gradient `dy` at its output. -/
def layernormGainVjp [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (g dy x : Fin n → α) : Fin n → α :=
  layernormVjp eps (fun i => dy i * g i) x

end TensorEngine.Ops
