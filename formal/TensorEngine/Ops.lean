/- Executable definitions of the primitives' computations, mirroring `tensor_engine/torch_ops.py`.

   Each definition is generic over the scalar type: the arithmetic comes from the standard classes
   (`Zero One Add Sub Mul Div Neg Max`) and the remaining functions from `Scalar`. Two instances are
   used: `Float` (here; executed by `primcheck`, compared with torch in `tests/test_lean_differential.py`)
   and `ℝ` (`TensorEngine/OpsReal.lean`; the claims in `Generated/<Area>.lean` are stated about these
   definitions over ℝ and proved in `Proofs/<Area>.lean`).

   Shared file (edited by the integrator only): further ops go in `TensorEngine/Ops/<Area>.lean`.

   Faithfulness to torch_ops (same formula, same operation order within a term):
   * sums are left folds over `Fin n` in index order (`sumFin`). torch sums in a different
     (vectorised / pairwise) order, so Float results agree only up to summation-order rounding;
     over ℝ the order is irrelevant (`OpsReal.sumFin_eq_sum`).
   * `linear`: (W x)_i * factor, i.e. the dot product first, then the fused factor.
   * `rmsnorm`: x_i * (1 / sqrt(mean_j x_j^2 + eps)), eps inside the square root (torch: `x * rsqrt(
     x.pow(2).mean() + eps)`, eps = 1e-12 by default; torch's CPU rsqrt is 1 / sqrt).
   * `causalSoftmaxRow`: exp(s_k - m) / sum_{j <= q} exp(s_j - m) for k <= q, 0 otherwise, with m the
     max over the unmasked keys (torch masks with -inf, whose exp is exactly 0, and subtracts the
     row max). Over ℝ the shift cancels (`OpsReal.causalSoftmaxRow_eq`).
   * `rope`: rotate-half layout (first half x1, second half x2; out = [x1 cos - x2 sin, x1 sin + x2 cos])
     with angle_i = t * base^(-(2 i) / d), d = h + h, as torch computes it (`-arange(0, d, 2) / d`).
   Not here (see `TensorEngine/Ops/<Area>.lean`): `act`, `bias`/`gain`/`residual`, `normalized_residual`,
   l2 norm, backward maps. The reshapes torch_ops does around these maps are not formalized (the
   differential tests pass flattened, row-major data, so those reshapes are tested, not proved).
-/

namespace TensorEngine.Ops

/-- Scalar functions beyond field arithmetic that the primitives use. -/
class Scalar (α : Type) where
  ofNat : Nat → α
  sqrt : α → α
  exp : α → α
  cos : α → α
  sin : α → α
  tanh : α → α
  rpow : α → α → α

instance : Scalar Float where
  ofNat := Float.ofNat
  sqrt := Float.sqrt
  exp := Float.exp
  cos := Float.cos
  sin := Float.sin
  tanh := Float.tanh
  rpow := Float.pow

variable {α : Type}

/-- Sum over `Fin n`, as a left fold in index order starting from 0. -/
def sumFin [Zero α] [Add α] (n : Nat) (f : Fin n → α) : α :=
  (List.finRange n).foldl (fun acc j => acc + f j) 0

/-- Dot product `sum_j w_j * x_j`. -/
def dot [Zero α] [Add α] [Mul α] (n : Nat) (w x : Fin n → α) : α :=
  sumFin n fun j => w j * x j

/-- `torch_ops.linear` (flattened): y_i = (sum_j W_ij x_j) * factor. -/
def linear [Zero α] [Add α] [Mul α] {m n : Nat} (factor : α) (w : Fin m → Fin n → α) (x : Fin n → α) :
    Fin m → α :=
  fun i => dot n (w i) x * factor

/-- Weight VJP of `linear`, accumulated over its positions. -/
def linearWeightVjp [Zero α] [Add α] [Mul α] {P m n : Nat} (factor : α)
    (δ : Fin P → Fin m → α) (x : Fin P → Fin n → α) : Fin m → Fin n → α :=
  fun i j => sumFin P (fun q => δ q i * x q j) * factor

/-- `torch_ops.linear(..., transpose=True)` (flattened): y_j = (sum_i x_i W_ij) * factor. -/
def linearT [Zero α] [Add α] [Mul α] {m n : Nat} (factor : α) (w : Fin m → Fin n → α) (x : Fin m → α) :
    Fin n → α :=
  fun j => dot m x (fun i => w i j) * factor

/-- Mean of squares, `(sum_j x_j * x_j) / n`. -/
def meanSquare [Zero α] [Add α] [Mul α] [Div α] [Scalar α] (n : Nat) (x : Fin n → α) : α :=
  sumFin n (fun j => x j * x j) / Scalar.ofNat n

/-- `torch_ops.norm` without gain (RMSNorm over the flattened normalised dims):
    x_i * (1 / sqrt(meanSquare x + eps)). -/
def rmsnorm [Zero α] [One α] [Add α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α) (x : Fin n → α) :
    Fin n → α :=
  fun i => x i * (1 / Scalar.sqrt (meanSquare n x + eps))

/-- `torch_ops.norm` with a gain: rmsnorm(x)_i * g_i. -/
def rmsnormGain [Zero α] [One α] [Add α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α) (g x : Fin n → α) :
    Fin n → α :=
  fun i => rmsnorm eps x i * g i

/-- `torch_ops.contract` for one head: S_qk = (sum_c a_qc b_kc) * factor. -/
def contract [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (factor : α) (a : Fin Tq → Fin d → α)
    (b : Fin Tk → Fin d → α) : Fin Tq → Fin Tk → α :=
  fun q k => dot d (a q) (b k) * factor

/-- Max of `s_k` over the unmasked keys `k ≤ q`. -/
def rowMax [Max α] {T : Nat} (q : Fin T) (s : Fin T → α) : α :=
  (List.finRange T).foldl (fun acc k => if k ≤ q then max acc (s k) else acc) (s q)

/-- Unnormalised causal weights exp(s_k - m) (k ≤ q), 0 for masked keys. -/
def causalExp [Zero α] [Sub α] [Max α] [Scalar α] {T : Nat} (q : Fin T) (s : Fin T → α) (k : Fin T) : α :=
  if k ≤ q then Scalar.exp (s k - rowMax q s) else 0

/-- Softmax over visible keys. A fully masked positive-length row is undefined. -/
def softmaxOn {α : Type} [Zero α] [Add α] [Sub α] [Div α] [Max α]
    [Scalar α] {n : Nat} (v : Fin n → Bool) (s : Fin n → α) :
    Option (Fin n → α) :=
  match (List.finRange n).filter v with
  | [] => if n = 0 then some (fun _ => 0) else none
  | j :: js =>
    let a := js.foldl (fun acc k => max acc (s k)) (s j)
    let w := fun k => if v k then Scalar.exp (s k - a) else 0
    some (fun k => w k / sumFin n w)

/-- One query row of `primitives.softmax.causal_softmax`. -/
def causalSoftmaxRow [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {T : Nat} (q : Fin T)
    (s : Fin T → α) : Fin T → α :=
  fun k => causalExp q s k / sumFin T (causalExp q s)

/-- `primitives.softmax.causal_softmax` for one head: row q is softmax over keys k ≤ q. -/
def causalSoftmax [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {T : Nat}
    (s : Fin T → Fin T → α) : Fin T → Fin T → α :=
  fun q => causalSoftmaxRow q (s q)

/-- One output coordinate of `primitives.attend.attend`: sum_k p_k * v_k. -/
def attend [Zero α] [Add α] [Mul α] {T : Nat} (p v : Fin T → α) : α :=
  sumFin T fun k => p k * v k

/-- `primitives.attend.attend` for one head: out_qc = sum_k p_qk * v_kc. -/
def attendMap [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (p : Fin Tq → Fin Tk → α)
    (v : Fin Tk → Fin d → α) : Fin Tq → Fin d → α :=
  fun q c => attend (p q) fun k => v k c

/-- RoPE inverse frequency of pair i, base^(-(2 i) / d) with d = h + h. -/
def ropeInvFreq [Neg α] [Div α] [Scalar α] (base : α) (h : Nat) (i : Fin h) : α :=
  Scalar.rpow base (-(Scalar.ofNat (2 * i.val)) / Scalar.ofNat (h + h))

/-- RoPE angle of pair i at position t: t * invFreq_i. -/
def ropeAngle [Mul α] [Neg α] [Div α] [Scalar α] (base : α) (t h : Nat) (i : Fin h) : α :=
  Scalar.ofNat t * ropeInvFreq base h i

/-- `torch_ops.rope` at position t (rotate-half): out = [x1 cos - x2 sin, x1 sin + x2 cos]. -/
def rope [Add α] [Sub α] [Mul α] [Neg α] [Div α] [Scalar α] (base : α) (t h : Nat)
    (x : Fin (h + h) → α) : Fin (h + h) → α :=
  Fin.addCases (motive := fun _ => α)
    (fun i => x (Fin.castAdd h i) * Scalar.cos (ropeAngle base t h i)
      - x (Fin.natAdd h i) * Scalar.sin (ropeAngle base t h i))
    (fun i => x (Fin.castAdd h i) * Scalar.sin (ropeAngle base t h i)
      + x (Fin.natAdd h i) * Scalar.cos (ropeAngle base t h i))

end TensorEngine.Ops
