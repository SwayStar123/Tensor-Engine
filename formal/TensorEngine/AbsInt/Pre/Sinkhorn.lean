/- Precondition of `sinkhorn` at init on a batch of fixed-size matrices: the executed `Ops.sinkhorn` per matrix
   (`torch_ops.sinkhorn` over the trailing n × n dims), its constants from the logits' upper constant. -/
import TensorEngine.AbsInt.Node
import TensorEngine.OpsReal.Sinkhorn

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- `Ops.sinkhorn` on a batch of `B N` matrices `n × n` laid out by `ix N` (zero past the entries). -/
noncomputable def sinkhornExec (n iters : ℕ) (eps : ℝ) (d B : ℝ → ℕ) (ix : ∀ N, Fin (B N) × Fin n × Fin n ≃ Fin (d N)) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs l =>
  if h : l < d N then
    let t := (ix N).symm ⟨l, h⟩
    Ops.sinkhorn iters eps (fun i j => (xs.headD 0) (ix N (t.1, i, j))) t.2.1 t.2.2
  else 0

/-- The logits' bound `H = √(2 n² hi)` read from their certificate's upper constant. -/
noncomputable def sinkhornH (n : ℕ) (hi : ℝ) : ℝ := √(2 * n ^ 2 * hi)

/-- `sinkhorn`'s constants: hi = 1, and lo = (1/2)(4 e^(8H) n)^(−2) when `4 e^(8H) eps ≤ 1`. -/
noncomputable def sinkhornκ (n : ℕ) (eps : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (1, if 4 * Real.exp (8 * sinkhornH n c.hi) * eps ≤ 1 then
      some (1 / 2 * (4 * Real.exp (8 * sinkhornH n c.hi) * n)⁻¹ ^ 2) else none, c.N0)
  | _ => (0, none, 0)

/-- Sinkhorn on fixed-size matrices: one input (the logits) of the output's size, no pretrained part, executed as
    `sinkhornExec` over a nonempty batch with `n, iters ≥ 1`, `eps ≥ 0`, the rule's rows of value 0 along the ray
    (`n` of scale `N^0`), a probability law; constants `sinkhornκ`, law m4 = 1 (entries in (0, 1]). -/
def sinkhornFixed (n iters : ℕ) (eps : ℝ) : Precond Ω := fun A r _ _ nd μ ins od =>
  ∃ z B ix s, ins.dims = [od] ∧ ins.vals = [z] ∧ pretrainedShape nd.op.p = false ∧ nd.op.op.rows = some s ∧
    Exp.val A r s = 0 ∧ 1 ≤ n ∧ 1 ≤ iters ∧ 0 ≤ eps ∧ (∀ N : ℝ, 1 ≤ N → 0 < B N) ∧ IsProbabilityMeasure μ ∧
    nd.exec = sinkhornExec n iters eps od B ix ∧ nd.κ = sinkhornκ n eps ∧ nd.law = fun _ => { m4 := some 1 }

end TensorEngine.AbsInt.Pre
