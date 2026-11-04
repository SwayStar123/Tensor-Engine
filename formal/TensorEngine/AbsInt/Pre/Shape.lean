/- Preconditions of the shape-preserving kinds: `scale` (the executed `Ops.scaleBy` by a multiplier within explicit
   bounds of the rule's factor), `reshape` (the executed `Ops.reindex` by a bijection of the entries) and the kinds
   whose forward rule is their input (stream, stop_gradient, spatial_pool, depth_stack: executed as the identity). -/
import TensorEngine.AbsInt.Obligation
import TensorEngine.Ops.Elementwise

namespace TensorEngine.AbsInt.Pre

open Rules

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The kinds whose generated forward rule is their input. -/
def identityKinds : List String := ["stream", "stop_gradient", "spatial_pool", "depth_stack"]

/-- A node's constants for a transfer that keeps the input's certificate. -/
def passκ : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (c.hi, c.lo, c.N0)
  | _ => (0, none, 0)

/-- The constants of `scale`: the input's, times the multiplier's bounds (`cHi` upper, `cLo` lower), beyond the larger
    of the input's threshold and the multiplier's `N0`. -/
def scaleκ (cHi cLo N0 : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (cHi * c.hi, c.lo.map (cLo * ·), max c.N0 N0)
  | _ => (0, none, 0)

/-- Identity: the node reads one tensor, has no pretrained grown part, runs `id` (the input's entries), keeps its size
    and its certificate (for a kind in `identityKinds`, by the kind hypothesis of `KindSound`). -/
def identityExec : Precond Ω := fun n _ X out =>
  ∃ j, n.op.inputs = [j] ∧ pretrainedShape n.op.p = false ∧
    n.exec = (fun _ _ xs => xs.headD fun _ => 0) ∧ n.κ = passκ ∧ ∀ N, X.dim out N = X.dim j N

/-- Reshape: the node reads one tensor, has no pretrained grown part, runs `Ops.reindex` by a bijection `σ N` of the
    `X.dim out N` output entries onto the `X.dim j N` input entries (a slice or scatter is excluded), and keeps its
    certificate. -/
def reshapeExec : Precond Ω := fun n _ X out =>
  ∃ j, n.op.inputs = [j] ∧ pretrainedShape n.op.p = false ∧
    ∃ σ : ∀ N, Fin (X.dim out N) → Fin (X.dim j N), (∀ N, Function.Bijective (σ N)) ∧
      n.exec = (fun N _ xs i => if h : i < X.dim out N then
        Ops.reindex (σ N) (fun t : Fin (X.dim j N) => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0) ∧ n.κ = passκ

/-- Scale on the ray `(A, r)`: the node reads one tensor, has no pretrained grown part, a multiplier of exponent `k`,
    runs `Ops.scaleBy` by `kf N` with `cLo N^(2 val k) ≤ kf N² ≤ cHi N^(2 val k)` beyond `N0` (`0 < cLo`), keeps
    its size, and has the constants `scaleκ cHi cLo N0`. -/
def scale (A : Finset String) (r : String → ℝ) (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : Precond Ω := fun n _ X out =>
  ∃ j k, n.op.inputs = [j] ∧ pretrainedShape n.op.p = false ∧ n.op.ctx.factor = some k ∧
    n.exec = (fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (kf N)) ∧ n.κ = scaleκ cHi cLo N0 ∧
    (∀ N, X.dim out N = X.dim j N) ∧ 0 < cLo ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N →
      kf N ^ 2 ≤ cHi * N ^ (2 * Exp.val A r k) ∧ cLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2

end TensorEngine.AbsInt.Pre
