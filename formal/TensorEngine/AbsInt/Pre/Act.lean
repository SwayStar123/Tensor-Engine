/- Precondition of `act` at init: the executed elementwise activation of one input with measurable entries, its
   constants and law fact read from the input's certificate (`actκ`, `actLaw`): Gaussian moment constants when the
   input's law component says its entries are centred Gaussian scale mixtures, else the activation's Lipschitz
   bound. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.AbsInt.Node
import TensorEngine.Proofs.RuleCheck.ActBounded
import TensorEngine.Proofs.RuleCheck.Link5Basic

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A mixing law's moment ratio: `E_ρ v² ≤ T E_ρ v`. -/
def MixRatio (T : ℝ) (ρ : Measure NNReal) : Prop :=
  ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ ≤ ENNReal.ofReal T * ∫⁻ v, ENNReal.ofReal v ∂ρ

/-- A moment witness for activation `fn`: its executed op `φ` (`actOp`, measurable), `E φ(Z)² ≤ hi v` for every
    `Z ~ N(0, v)`, `φ(z)² ≤ lip z²`, and (with `lo = some m`) a lower moment: for `V > 0`, `T ≥ 0`,
    `m V T > 0` and `m V T · E_ρ v ≤ E_ρ E_{N(0,v)} φ²` on every mixing law `ρ` of finite mean, meeting `MixRatio T`
    for the bounded activations. -/
structure ActMoments (fn : String) where
  φ : ℝ → ℝ
  exec : actOp fn = some φ
  meas : Measurable φ
  hi : ℝ
  upper : ∀ v : NNReal, Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v
  lip : ℝ
  lip_nonneg : 0 ≤ lip
  lip_sq : ∀ z, φ z ^ 2 ≤ lip * z ^ 2
  lo : Option (ℝ → ℝ → ℝ)
  lower : ∀ m, lo = some m → ∀ V T : ℝ, 0 < V → 0 ≤ T → 0 < m V T ∧ ∀ ρ : Measure NNReal,
    ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤ →
    (fn ∈ actBoundedFns → MixRatio T ρ) →
      ENNReal.ofReal (m V T) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (∫ z, φ z ^ 2 ∂gaussianReal 0 v) ∂ρ

/-- The constants of `act`: on a Gaussian-mixture input (`gmix = some T`) the input's times the witness's (the lower
    one at `V` = the input's upper constant, `T` clipped at 0); otherwise `lip` times the input's upper one. -/
noncomputable def actκ {fn : String} (w : ActMoments fn) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => match c.law.gmix with
    | some T => (w.hi * c.hi, w.lo.bind fun m => c.lo.map (m c.hi (max T 0) * ·), c.N0)
    | none => (w.lip * c.hi, none, c.N0)
  | _ => (0, none, 0)

/-- The law fact of `act`: fourth moment `lip² Q`, `Q` the input's, or `3 T hi` from its Gaussian-mixture law
    (`E ms(x)² ≤ avg E x_i⁴ = 3 avg E_ρ v²`, `T` clipped at 0); no mixture law. -/
noncomputable def actLaw {fn : String} (w : ActMoments fn) : List Cert → Law
  | [c] => { q4 := (c.law.q4.or (c.law.gmix.map fun T => 3 * max T 0 * c.hi)).map (w.lip ^ 2 * ·) }
  | _ => {}

/-- Act, executed: the node has no pretrained grown part, its `fn` is the witness's, it reads one tensor (size `d`,
    entries `x`, measurable) and runs the witness's executed activation entrywise, keeps the size, has the constants
    `actκ w` and law map `actLaw w`, and draws nothing. -/
def actExec {fn : String} (w : ActMoments fn) : Precond Ω := fun _ _ _ _ n μ ins od =>
  ∃ d x, ins.dims = [d] ∧ ins.vals = [x] ∧ pretrainedShape n.op.p = false ∧ n.op.op.fn = fn ∧
    n.exec = (fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)) ∧ n.κ = actκ w ∧ n.law = actLaw w ∧
    n.src = some [] ∧ od = d ∧ ∀ N j, AEStronglyMeasurable (fun ω => x N ω j) μ

end TensorEngine.AbsInt.Pre
