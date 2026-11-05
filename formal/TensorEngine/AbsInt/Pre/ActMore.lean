/- Precondition of `act` at init for the saturating activations (output O(1) whatever the input's scale: the
   generated rule's exponent is 0): the executed activation of one input, its constants read from the input's
   certificate (`satκ`), no law fact. -/
import TensorEngine.AbsInt.Node
import TensorEngine.OpsReal.Elementwise

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The executed saturating activations over ℝ: `Ops.sigmoid`, `Ops.hardSigmoid`; softplus `log(1 + e^z)` and its
    square root as in claims.ACT_SOFTPLUS_FORWARD (torch's `F.softplus` returns `z` above 20, within `e^-20`);
    bounded_decay `min(exp(−5 σ(z)), 1 − 2^-24)` as in claims.ACT_LIPSCHITZ (`DECAY_LOG_FLOOR = −5`, the float32
    cap). -/
noncomputable def satOp : String → Option (ℝ → ℝ)
  | "sigmoid" => some Ops.sigmoid
  | "hardsigmoid" => some Ops.hardSigmoid
  | "softplus" => some fun z => Real.log (1 + Real.exp z)
  | "sqrt_softplus" => some fun z => Real.sqrt (Real.log (1 + Real.exp z))
  | "bounded_decay" => some fun z => min (Real.exp (-5 * Ops.sigmoid z)) (1 - 1 / 16777216)
  | _ => none

/-- A witness for a saturating activation `fn`: its executed op `φ` (`satOp`, measurable), `φ(z)² ≤ a + b|z| + c z²`
    and the symmetric lower bound `2 lo ≤ φ(z)² + φ(−z)²`, `lo > 0`. -/
structure SatMoments (fn : String) where
  φ : ℝ → ℝ
  exec : satOp fn = some φ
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

/-- The constants of a saturating `act`: upper `a + b √hi_x + c hi_x`, lower `lo` on a Gaussian-mixture input
    (`gmix`: symmetric entries), the input's threshold. -/
noncomputable def satκ {fn : String} (w : SatMoments fn) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (w.a + w.b * Real.sqrt c.hi + w.c * c.hi, c.law.gmix.map fun _ => w.lo, c.N0)
  | _ => (0, none, 0)

/-- Saturating act, executed: no pretrained grown part, `fn` the witness's, one input (size `d`, nonempty at every
    `N ≥ 1`) run through the witness's activation entrywise, the size kept, constants `satκ w`, no law fact, a
    probability law. -/
def satExec {fn : String} (w : SatMoments fn) : Precond Ω := fun _ _ _ _ n μ ins od =>
  ∃ d x, ins.dims = [d] ∧ ins.vals = [x] ∧ pretrainedShape n.op.p = false ∧ n.op.op.fn = fn ∧
    n.exec = (fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)) ∧ n.κ = satκ w ∧ n.law = (fun _ => {}) ∧ od = d ∧
    IsProbabilityMeasure μ ∧ ∀ N : ℝ, 1 ≤ N → 0 < d N

end TensorEngine.AbsInt.Pre
