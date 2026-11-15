/- Executable definitions of area Elementwise's ops, mirroring `tensor_engine/torch_ops.py` (same conventions as
   `TensorEngine/Ops.lean`: generic over the scalar type, Lean core only, so the `primcheck_elementwise` exe
   links without Mathlib). Bridged to ℝ in `TensorEngine/OpsReal/Elementwise.lean`; evaluated on Float by
   `PrimCheck/Elementwise.lean` and compared with torch by `tests/test_lean_differential_elementwise.py`.

   Scalar maps (applied elementwise by the vector statements):
   * activations (`torch_ops.ACTIVATIONS`): `relu` = max(x, 0); `tanhAct` = tanh; `sigmoid` = 1 / (1 + exp(-x))
     and `silu` = x / (1 + exp(-x)); `relu6` = min(max(x, 0), 6); `hardSigmoid` = min(max(x / 6 + 1/2, 0), 1);
     `hardswish` = x min(max(x + 3, 0), 6) / 6 (ATen's formula).
     Exact `gelu` needs the error function, which Lean's Float lacks; it is defined in `Ops/Gelu.lean` with its own
     Float erf.
   * activation backward maps (the vector-Jacobian products torch autograd computes, written in ATen's operation
     order): `reluVjp` = dy if x > 0 else 0; `tanhVjp` = dy (1 - tanh(x)^2); `sigmoidVjp` = dy (1 - s) s;
     `siluVjp` = dy s (1 + x (1 - s)), s = sigmoid(x); `relu6Vjp` = dy if 0 < x < 6 else 0; `hardSigmoidVjp` =
     dy * fl32(1/6) if -3 < x < 3 else 0 (both zero at the kinks); `hardswishVjp` = 0 for x <= -3, dy (x / 3 + 1/2)
     for -3 < x < 3, dy for x >= 3; `sinVjp` = dy cos(x).
   * `biasAdd` (`torch_ops.bias`: x + b), `gainMul` (`torch_ops.gain`: x * w), `scaleBy` (the `scale` op: x * k),
     `mulElem` (the `mul` op: a * b), `offsetBy` (x + c), `residualAdd` (`torch_ops.residual`: x + factor * branch),
     `residualStack` (L blocks' branches added one after the other), `lerpMix` (`torch.lerp`, as ATen
     computes it: start + w (end - start) for |w| < 1/2, end - (end - start)(1 - w) otherwise).
   * `normResidual` (`torch_ops.normalized_residual`, the nGPT step): h = x + factor * step * (branch - x),
     then the RMS normalisation `rmsnorm eps h`; its backward maps `normResidualVjpX/Branch/Step`
     (`Ops/NormResidual.lean`) are the RMS norm's backward (`rmsnormVjp`, `Ops/Norm.lean`) composed with the mix's
     partial derivatives.
   * `reindex` (reshape / permute / slice of the flattened features: a gather), `concat2` (`torch.cat` of two vectors; `concatParts`, of k, nests it) and `expandCopies` (`torch.repeat_interleave`: every feature
     repeated K times; stored as `Fin n → Fin K → α`, flattened row-major = the repeat_interleave layout).
   * backward maps of the broadcast / copy ops (each is the sum over the K copies a parameter or feature is
     used in): `biasVjpB`, `gainVjpW`, `expandVjp`; `gainVjpX` (dy * w), and `lerpVjpA/B/W`.
   The reshapes torch does around these maps (broadcasting a suffix-shaped parameter, flattening) are tested,
   not proved: the differential tests pass flattened, row-major data with the parameter tiled. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-! ### Activations -/

/-- `F.relu`: max(x, 0). -/
def relu [Zero α] [Max α] (x : α) : α := max x 0

/-- Backward of `relu` (torch: `threshold_backward`): dy where the output is positive, 0 elsewhere. -/
def reluVjp [Zero α] [LT α] [DecidableRel (α := α) (· < ·)] (dy x : α) : α := if 0 < x then dy else 0

/-- `torch.tanh`. -/
def tanhAct [Scalar α] (x : α) : α := Scalar.tanh x

/-- Backward of `tanh` (torch: `tanh_backward`, from the output y = tanh x): dy (1 - y y). -/
def tanhVjp [One α] [Sub α] [Mul α] [Scalar α] (dy x : α) : α :=
  dy * (1 - Scalar.tanh x * Scalar.tanh x)

/-- `torch.sigmoid`: 1 / (1 + exp(-x)). -/
def sigmoid [One α] [Add α] [Neg α] [Div α] [Scalar α] (x : α) : α := 1 / (1 + Scalar.exp (-x))

/-- Backward of `sigmoid` (torch: `sigmoid_backward`, from the output y): dy (1 - y) y. -/
def sigmoidVjp [One α] [Add α] [Sub α] [Neg α] [Mul α] [Div α] [Scalar α] (dy x : α) : α :=
  dy * (1 - sigmoid x) * sigmoid x

/-- `F.silu`: x / (1 + exp(-x)) (ATen's formula). -/
def silu [One α] [Add α] [Neg α] [Div α] [Scalar α] (x : α) : α := x / (1 + Scalar.exp (-x))

/-- Backward of `silu` (torch: `silu_backward`): dy s (1 + x (1 - s)), s = sigmoid x. -/
def siluVjp [One α] [Add α] [Sub α] [Neg α] [Mul α] [Div α] [Scalar α] (dy x : α) : α :=
  dy * sigmoid x * (1 + x * (1 - sigmoid x))

/-- `F.hardsigmoid`: clamp(x / 6 + 1/2, 0, 1). -/
def hardSigmoid [Zero α] [One α] [Add α] [Div α] [Min α] [Max α] [Scalar α] (x : α) : α :=
  min (max (x / Scalar.ofNat 6 + 1 / Scalar.ofNat 2) 0) 1

/-- Backward of `hardsigmoid` (torch: `hardsigmoid_backward`): dy times ATen's constant `1.0f / 6.0f` (1/6 rounded
    to float32, 11184811 / 2^26, also in float64) on the open interval (-3, 3), 0 elsewhere. -/
def hardSigmoidVjp [Zero α] [Neg α] [Mul α] [Div α] [LT α] [DecidableRel (α := α) (· < ·)] [Scalar α] (dy x : α) :
    α :=
  if -Scalar.ofNat 3 < x ∧ x < Scalar.ofNat 3 then dy * (Scalar.ofNat 11184811 / Scalar.ofNat 67108864) else 0

/-- `F.relu6` (torch: `hardtanh(x, 0, 6)`): min(max(x, 0), 6). -/
def relu6 [Zero α] [Min α] [Max α] [Scalar α] (x : α) : α := min (max x 0) (Scalar.ofNat 6)

/-- Backward of `relu6` (torch: `hardtanh_backward`): dy on the open interval (0, 6), 0 elsewhere. -/
def relu6Vjp [Zero α] [LT α] [DecidableRel (α := α) (· < ·)] [Scalar α] (dy x : α) : α :=
  if 0 < x ∧ x < Scalar.ofNat 6 then dy else 0

/-- `F.hardswish` (ATen: `x * min(max(x + 3, 0), 6) / 6`). -/
def hardswish [Zero α] [Add α] [Mul α] [Div α] [Min α] [Max α] [Scalar α] (x : α) : α :=
  x * min (max (x + Scalar.ofNat 3) 0) (Scalar.ofNat 6) / Scalar.ofNat 6

/-- Backward of `hardswish` (torch: `hardswish_backward`): 0 for x <= -3, dy (x / 3 + 1/2) on (-3, 3), dy for
    x >= 3. -/
def hardswishVjp [Zero α] [One α] [Add α] [Mul α] [Div α] [Neg α] [LT α] [LE α] [DecidableRel (α := α) (· < ·)]
    [DecidableRel (α := α) (· ≤ ·)] [Scalar α] (dy x : α) : α :=
  if x ≤ -Scalar.ofNat 3 then 0
  else if x < Scalar.ofNat 3 then dy * (x / Scalar.ofNat 3 + 1 / Scalar.ofNat 2) else dy

/-- Backward of `torch.sin`: dy cos(x). -/
def sinVjp [Mul α] [Scalar α] (dy x : α) : α := dy * Scalar.cos x

/-! ### Sums, products, scalings -/

/-- `torch_ops.bias` (and the `add` op): x + b. -/
def biasAdd [Add α] (x b : α) : α := x + b

/-- `torch_ops.gain`: x * w. -/
def gainMul [Mul α] (x w : α) : α := x * w

/-- The `scale` op: x * k. -/
def scaleBy [Mul α] (x k : α) : α := x * k

/-- The `mul` op (e.g. a GLU gate): a * b. -/
def mulElem [Mul α] (a b : α) : α := a * b

/-- The `offset` op: x + c. -/
def offsetBy [Add α] (x c : α) : α := x + c

/-- `torch_ops.residual`: x + factor * branch. -/
def residualAdd [Add α] [Mul α] (x branch factor : α) : α := x + factor * branch

/-- A stream x0 through L residual blocks whose branches are b_0 ... b_{L-1} (applied in order), each added
    with the factor: `residualAdd (... (residualAdd x0 b_0 factor) ...) b_{L-1} factor`. -/
def residualStack [Add α] [Mul α] {L : Nat} (factor x0 : α) (b : Fin L → α) : α :=
  (List.finRange L).foldl (fun h l => residualAdd h (b l) factor) x0

/-- `torch.lerp` (ATen): start + w (end - start) when |w| < 1/2, else end - (end - start) (1 - w). -/
def lerpMix [One α] [Sub α] [Mul α] [Div α] [Neg α] [Max α] [LT α] [DecidableRel (α := α) (· < ·)] [Add α]
    [Scalar α] (a b w : α) : α :=
  if max w (-w) < 1 / Scalar.ofNat 2 then a + w * (b - a) else b - (b - a) * (1 - w)

/-- Backward of `lerp` w.r.t. start (torch: grad * (1 - w)). -/
def lerpVjpA [One α] [Sub α] [Mul α] (dy w : α) : α := dy * (1 - w)

/-- Backward of `lerp` w.r.t. end (torch: grad * w). -/
def lerpVjpB [Mul α] (dy w : α) : α := dy * w

/-- Backward of `lerp` w.r.t. one weight entry (torch: grad * (end - start)), before summing over the
    entries the weight is broadcast across. -/
def lerpVjpW [Sub α] [Mul α] (dy a b : α) : α := dy * (b - a)

/-! ### Normalised residual (nGPT) -/

/-- The pre-normalisation of `torch_ops.normalized_residual`: h_i = x_i + factor * step_i * (branch_i - x_i). -/
def normResidualMix [Add α] [Sub α] [Mul α] {n : Nat} (factor : α) (step x branch : Fin n → α) : Fin n → α :=
  fun i => x i + factor * step i * (branch i - x i)

/-- `torch_ops.normalized_residual` over the flattened last dims: `rmsnorm eps h`. -/
def normResidual [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat}
    (eps factor : α) (step x branch : Fin n → α) : Fin n → α :=
  rmsnorm eps (normResidualMix factor step x branch)

/-! ### Structural ops and the backward maps of broadcast / copy -/

/-- A reshape, permutation or slice of the features (`torch.reshape`, `.transpose().reshape`, `x[a:b]`, flattened):
    entry i of the result is entry `σ i` of the input. -/
def reindex {m n : Nat} (σ : Fin m → Fin n) (x : Fin n → α) : Fin m → α := fun i => x (σ i)

/-- Scatter into the selected coordinates, summing if an index is repeated. -/
def scatter [Zero α] [Add α] {m n : Nat} (σ : Fin m → Fin n) (x : Fin m → α) : Fin n → α :=
  fun j => sumFin m fun i => if σ i = j then x i else 0

/-- `torch.cat` of two vectors along the feature axis. -/
def concat2 {m n : Nat} (a : Fin m → α) (b : Fin n → α) : Fin (m + n) → α :=
  Fin.addCases (motive := fun _ => α) a b

/-- Total size of k parts, n 0 + ... + n (k - 1) (the size of `concatParts`). -/
def concatSize : (k : Nat) → (Fin k → Nat) → Nat
  | 0, _ => 0
  | k + 1, n => concatSize k (fun i => n i.castSucc) + n (Fin.last k)

/-- `torch.cat` of k vectors along the feature axis: left-nested `concat2`. -/
def concatParts : (k : Nat) → (n : Fin k → Nat) → ((i : Fin k) → Fin (n i) → α) → Fin (concatSize k n) → α
  | 0, _, _ => fun j => j.elim0
  | k + 1, n, a => concat2 (concatParts k (fun i => n i.castSucc) fun i => a i.castSucc) (a (Fin.last k))

/-- `torch.repeat_interleave(x, K)`: feature j appears K times (row j of the `Fin n → Fin K → α` array). -/
def expandCopies (K : Nat) {n : Nat} (x : Fin n → α) : Fin n → Fin K → α := fun j _ => x j

/-- Backward of `expandCopies`: the gradient of a repeated feature sums over its K copies. -/
def expandVjp [Zero α] [Add α] {n K : Nat} (dy : Fin n → Fin K → α) : Fin n → α :=
  fun j => sumFin K fun c => dy j c

/-- Backward of `biasAdd` w.r.t. a bias vector broadcast over K copies (rows c, features j): the gradient
    sums over the copies. -/
def biasVjpB [Zero α] [Add α] {K n : Nat} (dy : Fin K → Fin n → α) : Fin n → α :=
  fun j => sumFin K fun c => dy c j

/-- Backward of `gainMul` w.r.t. a gain vector broadcast over K copies: sum over the copies of dy * x. -/
def gainVjpW [Zero α] [Add α] [Mul α] {K n : Nat} (dy x : Fin K → Fin n → α) : Fin n → α :=
  fun j => sumFin K fun c => dy c j * x c j

/-- Backward of `gainMul` w.r.t. x: dy * w. -/
def gainVjpX [Mul α] (dy w : α) : α := dy * w

end TensorEngine.Ops
