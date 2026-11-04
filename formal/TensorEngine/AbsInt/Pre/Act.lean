/- Precondition of `act` at init: the executed elementwise activation of an input whose entries are centred Gaussian
   scale mixtures (a fresh Gaussian linear map's output on an input independent of its weights is one, the mixing
   law being that of s²‖x‖²), with a Gaussian moment witness for the constants. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.AbsInt.Obligation
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.RuleCheck.LangSound

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The executed activation (`Ops`, over ℝ) of each covered `fn`. -/
noncomputable def actExec : String → Option (ℝ → ℝ)
  | "relu" => some Ops.relu
  | "tanh" => some Ops.tanhAct
  | "silu" => some Ops.silu
  | "gelu" => some Ops.gelu
  | "relu6" => some Ops.relu6
  | "identity" => some id
  | _ => none

/-- A Gaussian moment witness for activation `fn`: its executed op `φ` (measurable), `E φ(Z)² ≤ hi v` for every
    `Z ~ N(0, v)`, and (with `lo = some m`) a lower moment: `m V > 0` and, on every mixing law `ρ` of finite mean
    meeting `mix M ρ` (`M ≥ 0` the input's expected mean square, `M ≤ V` where the rule requires a bounded input),
    `m V · E_ρ v ≤ E_ρ E_{N(0,v)} φ²`; `mix` holds for a unit Gaussian entry. -/
structure ActMoments (fn : String) where
  φ : ℝ → ℝ
  exec : actExec fn = some φ
  meas : Measurable φ
  hi : ℝ
  upper : ∀ v : NNReal, Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v
  lo : Option (ℝ → ℝ)
  mix : ℝ → Measure NNReal → Prop
  mix_dirac : mix 1 (Measure.dirac 1)
  lower : ∀ m, lo = some m → ∀ V : ℝ, 0 < V → 0 < m V ∧ ∀ M : ℝ, 0 ≤ M → (fn ∈ actBoundedFns → M ≤ V) →
    ∀ ρ : Measure NNReal, mix M ρ → ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤ →
      ENNReal.ofReal (m V) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (∫ z, φ z ^ 2 ∂gaussianReal 0 v) ∂ρ

/-- The centred Gaussian scale mixture with mixing law `ρ` on the variance. -/
noncomputable def gaussMix (ρ : Measure NNReal) : Measure ℝ := ρ.bind fun v => gaussianReal 0 v

/-- The constants of `act`: the input's times the witness's (the lower one at `V` = the input's upper constant). -/
def actκ {fn : String} (w : ActMoments fn) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (w.hi * c.hi, w.lo.bind fun m => c.lo.map (m c.hi * ·), c.N0)
  | _ => (0, none, 0)

/-- Act on Gaussian-mixture input: the node has no pretrained grown part, its `fn` is the witness's, it reads one
    tensor (size `d`, entries `x`) and runs the witness's executed activation entrywise, keeps the size, has the
    constants `actκ w`, and at every `N ≥ 1` input entry `i` has law `gaussMix (ρ N i)`, meeting the witness's
    `mix` at the input's expected mean square when the witness has a lower constant. -/
def gaussianMixtureAct {fn : String} (w : ActMoments fn) : Precond Ω := fun _ _ n μ ins od =>
  ∃ d x, ins.dims = [d] ∧ ins.vals = [x] ∧ pretrainedShape n.op.p = false ∧ n.op.op.fn = fn ∧
    n.exec = (fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)) ∧ n.κ = actκ w ∧ od = d ∧
    ∃ ρ : ℝ → ℕ → Measure NNReal, ∀ N : ℝ, 1 ≤ N → ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussMix (ρ N i)) μ ∧
      (w.lo.isSome → w.mix (ems μ d x N) (ρ N i))

end TensorEngine.AbsInt.Pre
