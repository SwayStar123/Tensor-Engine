/- Precondition of `act` at init for the activations whose generated rule exponent is 0 and requires an O(1) input
   (ξ ≤ 0): sigmoid, hardsigmoid, softplus, sqrt_softplus, bounded_decay, nonzero at 0 so O(1) on an O(1) input; the
   executed activation of one input, its constants read from the input's certificate (`actOffsetκ`), no law fact. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Proofs.RuleCheck.Link5Basic

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A witness for such an activation `fn`: its executed op `φ` (`actOp`, measurable), `φ(z)² ≤ a + b|z| + c z²`
    and the symmetric lower bound `2 lo ≤ φ(z)² + φ(−z)²`, `lo > 0`. -/
structure ActOffsetMoments (fn : String) where
  φ : ℝ → ℝ
  exec : actOp fn = some φ
  meas : Measurable φ
  a : ℝ
  b : ℝ
  c : ℝ
  a_nonneg : 0 ≤ a
  b_nonneg : 0 ≤ b
  c_nonneg : 0 ≤ c
  sq_le : ∀ z, φ z ^ 2 ≤ a + b * |z| + c * z ^ 2
  lo : ℝ
  lo_pos : 0 < lo
  pair : ∀ z, 2 * lo ≤ φ z ^ 2 + φ (-z) ^ 2

/-- The constants of such an `act`: upper `a + b √hi_x + c hi_x`, lower `lo` on a Gaussian-mixture input
    (`gmix`: symmetric entries), the input's threshold. -/
noncomputable def actOffsetκ {fn : String} (w : ActOffsetMoments fn) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (w.a + w.b * Real.sqrt c.hi + w.c * c.hi, c.law.gmix.map fun _ => w.lo, c.N0)
  | _ => (0, none, 0)

/-- Such an act, executed: no pretrained grown part, `fn` the witness's, one input (size `d`, nonempty at every
    `N ≥ 1`) run through the witness's activation entrywise, the size kept, constants `actOffsetκ w`, no law fact, a
    probability law. -/
def actOffsetExec {fn : String} (w : ActOffsetMoments fn) : Precond Ω := fun _ _ _ _ n μ ins od =>
  ∃ d x, ins.dims = [d] ∧ ins.vals = [x] ∧ pretrainedShape n.op.p = false ∧ n.op.op.fn = fn ∧
    n.exec = (fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)) ∧ n.κ = actOffsetκ w ∧ n.law = (fun _ => {}) ∧
        od = d ∧
    IsProbabilityMeasure μ ∧ ∀ N : ℝ, 1 ≤ N → 0 < d N

end TensorEngine.AbsInt.Pre
