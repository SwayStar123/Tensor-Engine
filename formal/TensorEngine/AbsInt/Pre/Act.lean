/- Precondition of `act` at init: the executed elementwise activation of an input whose entries are centred Gaussian
   with a common variance, with a Gaussian moment witness for the constants. The input's Gaussianity is a hypothesis
   here; upstream, a fresh Gaussian linear map's output is Gaussian only conditionally on its input (marginally a
   Gaussian scale mixture), so this precondition follows from it when the linear map's input norm is deterministic. -/
import Mathlib.Probability.HasLaw
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.AbsInt.Obligation
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.Gelu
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

/-- A Gaussian moment witness for activation `fn`: its executed op `φ` and, for `Z ~ N(0, v)`, `E φ(Z)² ≤ hi v`, and
    (with `lo = some m`) `m V v ≤ E φ(Z)²`, `m V > 0`, for every `v ≤ V` when the rule requires a bounded input
    (`actBoundedFns`), for every `v` otherwise. -/
structure ActMoments (fn : String) where
  φ : ℝ → ℝ
  exec : actExec fn = some φ
  hi : ℝ
  upper : ∀ v : NNReal, Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v
  lo : Option (ℝ → ℝ)
  lower : ∀ m, lo = some m → ∀ V : ℝ, 0 < V → 0 < m V ∧
    ∀ v : NNReal, (fn ∈ actBoundedFns → (v : ℝ) ≤ V) → m V * v ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v

/-- The constants of `act`: the input's times the witness's (the lower one at `V` = the input's upper constant). -/
def actκ {fn : String} (w : ActMoments fn) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (w.hi * c.hi, w.lo.bind fun m => c.lo.map (m c.hi * ·), c.N0)
  | _ => (0, none, 0)

/-- Act on Gaussian input: the node has no pretrained grown part, its `fn` is the witness's, it reads one tensor
    (size `d`, entries `x`) and runs the witness's executed activation entrywise, keeps the size, has the constants
    `actκ w`, and every input entry at `N` has law `N(0, v N)`. -/
def gaussianInputAct {fn : String} (w : ActMoments fn) : Precond Ω := fun _ _ n μ ins od =>
  ∃ d x, ins.dims = [d] ∧ ins.vals = [x] ∧ pretrainedShape n.op.p = false ∧ n.op.op.fn = fn ∧
    n.exec = (fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i)) ∧ n.κ = actκ w ∧ od = d ∧
    ∃ v : ℝ → NNReal, ∀ N, ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussianReal 0 (v N)) μ

end TensorEngine.AbsInt.Pre
