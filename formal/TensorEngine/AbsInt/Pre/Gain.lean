/- The `gain` precondition at init: the executed `Ops.gainMul` by a deterministic gain within declared bounds, with
   `scale`'s constants and law. -/
import TensorEngine.AbsInt.Pre.Shape

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The executed `gain`: entrywise `Ops.gainMul` of input 0 by the gain `w` (deterministic at init, `w + U` at step
    t). -/
def gainExec (w : ℝ → Ω → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs j =>
  Ops.gainMul ((xs.headD fun _ => 0) j) (w N ω j)

/-- `gain` by a deterministic gain `w` whose squared entries lie within `[cLo, cHi] N^(2σ)` beyond `N0` (`0 < cLo`, the
    output nonempty there), σ the parameter's declared scale, the input's size; `scale`'s constants and law
    (`Pre.scaleκ`, `Pre.scaleLaw`). -/
def Pre.gainBounded (w : ℝ → ℕ → ℝ) (cHi cLo N0 : ℝ) : Precond Ω := fun A r _ _ n _ ins od =>
  ∃ v σ mu g, ins.dims = [od] ∧ ins.vals = [v] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧
      pretrainedShape n.op.p = false ∧
    n.exec = gainExec (fun N _ => w N) ∧ n.κ = Pre.scaleκ cHi cLo N0 ∧ n.law = Pre.scaleLaw cHi ∧ 0 < cLo ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 < od N ∧ ∀ j < od N,
      w N j ^ 2 ≤ cHi * N ^ (2 * val A r σ) ∧ cLo * N ^ (2 * val A r σ) ≤ w N j ^ 2

end TensorEngine.AbsInt
