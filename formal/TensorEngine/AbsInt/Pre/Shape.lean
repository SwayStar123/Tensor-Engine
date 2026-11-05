/- Preconditions of the shape-preserving kinds: `scale` (the executed `Ops.scaleBy` by a multiplier within explicit
   bounds of the rule's factor), `reshape` (the executed `Ops.reindex` by a bijection of the entries) and the kinds
   whose forward rule is their input and whose executed op keeps the entries (stream, stop_gradient, depth_stack's
   unsqueeze). -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops.Elementwise

namespace TensorEngine.AbsInt.Pre

open Rules

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The constants of a transfer that keeps the input's certificate. -/
def passκ : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (c.hi, c.lo, c.N0)
  | _ => (0, none, 0)

/-- The law of a transfer that keeps the input's. -/
def passLaw : List Cert → Law
  | [c] => c.law
  | _ => {}

/-- The law of `scale` by a multiplier with `kf² ≤ cHi N^(2 val k)`: the fourth moment bound times `cHi²` (the mixing
    law's image under `kf²` is not tracked: no `gmix`). -/
def scaleLaw (cHi : ℝ) : List Cert → Law
  | [c] => { q4 := c.law.q4.map (cHi ^ 2 * ·) }
  | _ => {}

/-- The constants of `scale`: the input's, times the multiplier's bounds (`cHi` upper, `cLo` lower), beyond the larger
    of the input's threshold and the multiplier's `N0`. -/
def scaleκ (cHi cLo N0 : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (cHi * c.hi, c.lo.map (cLo * ·), max c.N0 N0)
  | _ => (0, none, 0)

/-- Identity: one input `v` of size `d`, no pretrained grown part, `exec` returns the input's entries, the output has
    the input's size, constants `passκ`, law `passLaw`, deterministic (the kind's forward rule is its input:
    `identity_kindSound`). -/
def identityExec : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ d v, ins.dims = [d] ∧ ins.vals = [v] ∧ pretrainedShape n.op.p = false ∧
    n.exec = (fun _ _ xs => xs.headD fun _ => 0) ∧ n.κ = passκ ∧ n.law = passLaw ∧ n.src = some [] ∧ od = d

/-- Reshape: one input of size `d`, no pretrained grown part, `exec` is `Ops.reindex` by a bijection `σ N` of the
    `od N` output entries onto the `d N` input entries (a slice or scatter is excluded), constants `passκ`, law `passLaw`,
    deterministic. -/
def reshapeExec : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ d v, ins.dims = [d] ∧ ins.vals = [v] ∧ pretrainedShape n.op.p = false ∧
    ∃ σ : ∀ N, Fin (od N) → Fin (d N), (∀ N, Function.Bijective (σ N)) ∧
      n.exec = (fun N _ xs i => if h : i < od N then
        Ops.reindex (σ N) (fun t : Fin (d N) => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0) ∧ n.κ = passκ ∧
      n.law = passLaw ∧ n.src = some []

/-- Scale: one input of size `d`, no pretrained grown part, a multiplier of exponent `k`, `exec` is `Ops.scaleBy` by
    `kf N` with `cLo N^(2 val k) ≤ kf N² ≤ cHi N^(2 val k)` beyond `N0` along the ray (`0 < cLo`), the output has
    the input's size, constants `scaleκ cHi cLo N0`, law `scaleLaw cHi`, deterministic. -/
def scale (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : Precond Ω := fun A r _ _ n _ ins od =>
  ∃ d v k, ins.dims = [d] ∧ ins.vals = [v] ∧ pretrainedShape n.op.p = false ∧ n.op.ctx.factor = some k ∧
    n.exec = (fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (kf N)) ∧ n.κ = scaleκ cHi cLo N0 ∧ n.law = scaleLaw cHi ∧
    n.src = some [] ∧ od = d ∧
    0 < cLo ∧ ∀ N : ℝ, 1 ≤ N → N0 ≤ N →
      kf N ^ 2 ≤ cHi * N ^ (2 * Exp.val A r k) ∧ cLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2

end TensorEngine.AbsInt.Pre
