/- Executable definitions of area Updates's ops, mirroring `tensor_engine/torch_optim.py` (same conventions as
   `TensorEngine/Ops.lean`: generic over the scalar type, Lean core only, so the `primcheck_updates` exe
   links without Mathlib). Bridged to ℝ in `TensorEngine/OpsReal/Updates.lean`; evaluated on Float by
   `PrimCheck/Updates.lean` and compared with `torch_optim.orthogonalise` and `calculus.Elementwise.execute` by
   `tests/test_lean_differential_updates.py`.

   Ops here:
   * `orthogonalise`: `torch_optim.orthogonalise(g, steps, eps)`, Muon's Newton-Schulz quintic:
     x = g / (||g||_F + eps); transpose if rows > cols; `steps` times s = x xᵀ, x ← a x + (b s + (c s) s) x
     (Python's `c * s @ s` is `(c * s) @ s`: `*` and `@` share a precedence level, left-associative);
     transpose back. (a, b, c) = (3.4445, -4.7750, 2.0315) as Float literals (`nsA nsB nsC`; the
     differential test checks their bit patterns against Python's).
   * `adamUpdate`: one coordinate of `calculus.Elementwise.execute` (damped Adam, power 1), the update at
     1-based step t for the gradients g_1..g_t: m ← b1 m + (1 - b1) g, v ← b2 v + ((1 - b2) g) g (the order of
     torch's `addcmul_`), update = (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps). The corrections are
     `calculus._bias_correction`'s: `beta ** t` computed afresh (the betas are constant), not a running product.
   * the pieces: `nsMatmul` (sum over the inner index, a left fold in index order; torch's BLAS sums in another
     order, so Float results agree up to summation-order rounding), `nsTranspose`, `nsFrob` (sqrt of the
     row-by-row sum of squares; torch's `norm()` reduces in another order), `nsStep`, `nsIter`.
   * `Stored`: a matrix whose entries were computed once and stored (`Stored.ofFn`, read with `.get`). It is
     an evaluation strategy only: a matrix as a function recomputes its entries on each access, so the
     iterated step would cost exponentially many operations in the number of steps. Over any scalar
     type `(Stored.ofFn f).get = f` (`Stored.get_ofFn`), so the definitions mean the same as without it. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- Matrix product (A B)_ij = sum_k A_ik * B_kj. -/
def nsMatmul [Zero α] [Add α] [Mul α] {p q r : Nat} (A : Fin p → Fin q → α) (B : Fin q → Fin r → α) :
    Fin p → Fin r → α :=
  fun i j => sumFin q fun k => A i k * B k j

/-- Transpose. -/
def nsTranspose {p q : Nat} (A : Fin p → Fin q → α) : Fin q → Fin p → α :=
  fun j i => A i j

/-- Frobenius norm `g.norm()`: sqrt(sum_i sum_j g_ij * g_ij). -/
def nsFrob [Zero α] [Add α] [Mul α] [Scalar α] {p q : Nat} (g : Fin p → Fin q → α) : α :=
  Scalar.sqrt (sumFin p fun i => sumFin q fun j => g i j * g i j)

/-- Muon's quintic coefficients in `torch_optim.orthogonalise`. -/
def nsA [OfScientific α] : α := 3.4445
def nsB [OfScientific α] [Neg α] : α := -4.7750
def nsC [OfScientific α] : α := 2.0315

/-- A p × q matrix with stored entries (row-major arrays). -/
structure Stored (α : Type) (p q : Nat) where
  rows : Array (Array α)

/-- Compute and store the entries of `f`. -/
def Stored.ofFn {p q : Nat} (f : Fin p → Fin q → α) : Stored α p q :=
  ⟨Array.ofFn fun i => Array.ofFn (f i)⟩

/-- Entry (i, j) of a stored matrix. -/
def Stored.get [Zero α] {p q : Nat} (x : Stored α p q) (i : Fin p) (j : Fin q) : α :=
  (x.rows.getD i.val #[]).getD j.val 0

theorem Stored.get_ofFn [Zero α] {p q : Nat} (f : Fin p → Fin q → α) : (Stored.ofFn f).get = f := by
  funext i j
  simp [Stored.get, Stored.ofFn, Array.getD, i.isLt, j.isLt]

/-- One Newton-Schulz step: s = x xᵀ; x ← a x + (b s + (c s) s) x (intermediates stored). -/
def nsStep [Zero α] [Add α] [Mul α] {p q : Nat} (a b c : α) (x : Fin p → Fin q → α) : Stored α p q :=
  let s := (Stored.ofFn (nsMatmul x (nsTranspose x))).get
  let B := (Stored.ofFn fun i j => b * s i j + nsMatmul (fun i k => c * s i k) s i j).get
  Stored.ofFn fun i j => a * x i j + nsMatmul B x i j

/-- `k` Newton-Schulz steps. -/
def nsIter [Zero α] [Add α] [Mul α] {p q : Nat} (a b c : α) : Nat → Stored α p q → Stored α p q
  | 0, x => x
  | k + 1, x => nsIter a b c k (nsStep a b c x.get)

/-- `torch_optim.orthogonalise(g, steps, eps)` for an m × n matrix g, stored. -/
def orthogonaliseStored [Zero α] [Add α] [Mul α] [Div α] [Neg α] [OfScientific α] [Scalar α] {m n : Nat}
    (steps : Nat) (eps : α) (g : Fin m → Fin n → α) : Stored α m n :=
  let d := nsFrob g + eps
  let x := (Stored.ofFn fun i j => g i j / d).get
  if n < m then Stored.ofFn (nsTranspose (nsIter nsA nsB nsC steps (Stored.ofFn (nsTranspose x))).get)
  else nsIter nsA nsB nsC steps (Stored.ofFn x)

/-- `torch_optim.orthogonalise(g, steps, eps)` for an m × n matrix g. -/
def orthogonalise [Zero α] [Add α] [Mul α] [Div α] [Neg α] [OfScientific α] [Scalar α] {m n : Nat}
    (steps : Nat) (eps : α) (g : Fin m → Fin n → α) : Fin m → Fin n → α :=
  (orthogonaliseStored steps eps g).get

/-- Adam's moment after t steps: s ← b s + inc_k, from s = 0 (`state["m"].mul_(b1).add_(...)`). -/
def adamEma [Zero α] [Add α] [Mul α] (b : α) (inc : Nat → α) : Nat → α
  | 0 => 0
  | t + 1 => b * adamEma b inc t + inc (t + 1)

/-- `calculus._bias_correction`: 1 - b^t. -/
def biasCorrection [Sub α] [One α] [Scalar α] (b : α) (t : Nat) : α :=
  1 - Scalar.rpow b (Scalar.ofNat t)

/-- The damped Adam update at step t ≥ 1 for the gradient sequence g (g k is the gradient at step k):
    `Elementwise().execute`'s `(m / m_correction) / (sqrt(v / v_correction) + eps)`. -/
def adamUpdate [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] (b1 b2 eps : α) (g : Nat → α)
    (t : Nat) : α :=
  (adamEma b1 (fun k => (1 - b1) * g k) t / biasCorrection b1 t) /
    (Scalar.sqrt (adamEma b2 (fun k => (1 - b2) * g k * g k) t / biasCorrection b2 t) + eps)

end TensorEngine.Ops
