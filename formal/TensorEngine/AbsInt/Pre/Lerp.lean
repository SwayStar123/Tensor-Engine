/- The `lerp` preconditions at init: the executed `Ops.lerpMix` (torch.lerp) of two inputs by the node's own fresh
   mean-zero weight draw, with the constants `lerpκ` of LERP_FORWARD's terms, or by a deterministic weight, upper only
   (`lerpUpκ`). -/
import TensorEngine.AbsInt.Pre.AddMore
import TensorEngine.OpsReal

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The executed `lerp`: entrywise `Ops.lerpMix` of inputs 0 and 1 by the drawn weights `W` (torch.lerp). -/
noncomputable def lerpExec (W : ℝ → Ω → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ :=
    fun N ω xs j =>
  Ops.lerpMix (xs.getD 0 0 j) (xs.getD 1 0 j) (W N ω j)

/-- `lerp`'s terms for a weight of exponent `σ` (LERP_FORWARD): `a`, `σ + b`, `σ + a`. -/
def lerpTerms (C : DrawConsts) (σ : Exp) (ca cb : Cert) : List Term :=
  [ca.term, (σ.add cb.exp, C.sHi * cb.hi, cb.lo.map (C.sLo * ·)),
      (σ.add ca.exp, C.sHi * ca.hi, ca.lo.map (C.sLo * ·))]

/-- `lerp`'s upper constants for weights `w² ≤ sHi N^(2σ)` (lerp² ≤ 3 (a² + w² b² + w² a²)): three times
    the sum of LERP_FORWARD's terms' upper constants, no lower, beyond the inputs' thresholds and `N0`. -/
def lerpUpκ (sHi N0 : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [ca, cb] => (3 * (ca.hi + sHi * cb.hi + sHi * ca.hi), none, max (max ca.N0 cb.N0) N0)
  | _ => (0, none, 0)

/-- `lerp`'s constants: for orthogonal inputs (`Cert.orth`) `termsκ` of `lerpTerms` (E ms = E ms(a) + E w² (E ms(a)
    + E ms(b))); otherwise `lerpUpκ`. -/
noncomputable def lerpκ (C : DrawConsts) (σ : Exp) : List Cert → ℝ × Option ℝ × ℝ
  | [ca, cb] => if ca.orth cb then termsκ (lerpTerms C σ ca cb) (max (max ca.N0 cb.N0) C.N0)
    else lerpUpκ C.sHi C.N0 [ca, cb]
  | _ => (0, none, 0)

/-- `lerp` by the node's own draw `W` of its parameter `p` (random part σ): a mean-zero draw of `p`, each entry's
    second moment within `[sLo, sHi] N^(2σ)` beyond `C.N0` (the output nonempty there), inputs of the output's size,
    independent sources, no law claimed. Only a random mean-zero init weight; a deterministic one is
    `Pre.lerpDeterministic`. -/
def Pre.lerpOrthogonal (C : DrawConsts) : Precond Ω := fun A r _ S n μ ins od =>
  ∃ va vb σ mu g p W, ins.dims = [od, od] ∧ ins.vals = [va, vb] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧
    n.op.op.paramName = some p ∧ pretrainedShape n.op.p = false ∧ n.exec = lerpExec W ∧ n.κ = lerpκ C σ ∧
    n.law = (fun _ => {}) ∧ Sources S μ ∧ IsProbabilityMeasure μ ∧ 0 < C.sLo ∧ MeanZeroDraw S μ p od W ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < od N ∧
        ∀ j < od N, C.sLo * N ^ (2 * val A r σ) ≤ ∫ ω, W N ω j ^ 2 ∂μ ∧
      ∫ ω, W N ω j ^ 2 ∂μ ≤ C.sHi * N ^ (2 * val A r σ)

/-- `lerp` by a deterministic weight `w` (the parameter's declared scale σ), every `w_j² ≤ sHi N^(2σ)` beyond `N0`
    (`0 ≤ sHi`), inputs of the output's size, any law, none claimed; `lerpUpκ`. -/
def Pre.lerpDeterministic (w : ℝ → ℕ → ℝ) (sHi N0 : ℝ) : Precond Ω := fun A r _ _ n μ ins od =>
  ∃ va vb σ mu g, ins.dims = [od, od] ∧ ins.vals = [va, vb] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧
    pretrainedShape n.op.p = false ∧ n.exec = lerpExec (fun N _ => w N) ∧ n.κ = lerpUpκ sHi N0 ∧
    n.law = (fun _ => {}) ∧ IsProbabilityMeasure μ ∧ 0 ≤ sHi ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N → ∀ j < od N, w N j ^ 2 ≤ sHi * N ^ (2 * val A r σ)

end TensorEngine.AbsInt
