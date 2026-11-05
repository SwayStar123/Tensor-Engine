/- Precondition of `act` at init: the executed elementwise activation of one input, its constants and law fact read
   from the input's certificate (`actκ`, `actLaw`): Gaussian moment constants when the input's law component says
   its entries are centred Gaussian scale mixtures, else the activation's Lipschitz bound. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.AbsInt.Node
import TensorEngine.Proofs.RuleCheck.ActBounded
import TensorEngine.Proofs.RuleCheck.Link5Basic

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A moment witness for activation `fn`: its executed op `φ` (`actOp`, measurable), `E φ(Z)² ≤ hi v` for every
    `Z ~ N(0, v)`, `φ(z)² ≤ lip z²`, and (with `lo = some m`) a lower moment: for `T ≥ 0`, `m T > 0` and
    `m T · E_ρ v ≤ E_ρ E_{N(0,v)} φ²` on every mixing law `ρ` of finite mean, meeting `MixRatio T` when `fn` is in
    the generated rule's bounded-activation set (`actBoundedFns`). -/
structure ActMoments (fn : String) where
  φ : ℝ → ℝ
  exec : actOp fn = some φ
  meas : Measurable φ
  hi : ℝ
  upper : ∀ v : NNReal, Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v
  lip : ℝ
  lip_nonneg : 0 ≤ lip
  lip_sq : ∀ z, φ z ^ 2 ≤ lip * z ^ 2
  lo : Option (ℝ → ℝ)
  lower : ∀ m, lo = some m → ∀ T : ℝ, 0 ≤ T → 0 < m T ∧ ∀ ρ : Measure NNReal, ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤ →
    (fn ∈ actBoundedFns → MixRatio T ρ) →
      ENNReal.ofReal (m T) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (∫ z, φ z ^ 2 ∂gaussianReal 0 v) ∂ρ

/-- The constants of `act`: on a Gaussian-mixture input (`gmix = some T`) the input's times the witness's (the lower
    one at `T` clipped at 0); otherwise `lip` times the input's upper one. -/
noncomputable def actκ {fn : String} (w : ActMoments fn) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => match c.law.gmix with
    | some T => (w.hi * c.hi, w.lo.bind fun m => c.lo.map (m (max T 0) * ·), c.N0)
    | none => (w.lip * c.hi, none, c.N0)
  | _ => (0, none, 0)

/-- The law fact of `act`: entry fourth moment `lip² M`, `M` the input's effective one (`Cert.m4e`); no mixture
    law. -/
noncomputable def actLaw {fn : String} (w : ActMoments fn) : List Cert → Law
  | [c] => { m4 := c.m4e.map (w.lip ^ 2 * ·) }
  | _ => {}

/-- Act, executed: the node has no pretrained grown part, its `fn` is the witness's, it reads one tensor (size `d`)
    and runs the witness's executed activation entrywise, keeps the size, has the constants `actκ w` and law map
    `actLaw w`. -/
def actExec {fn : String} (w : ActMoments fn) : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ d x, ins.dims = [d] ∧ ins.vals = [x] ∧ pretrainedShape n.op.p = false ∧ n.op.op.fn = fn ∧
    n.exec = (fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)) ∧ n.κ = actκ w ∧ n.law = actLaw w ∧ od = d

end TensorEngine.AbsInt.Pre
