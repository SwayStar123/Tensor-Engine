/- The `add` precondition at init: the executed sum of two equal-size tensors (`Ops.biasAdd`, `torch_ops`' `add`),
   with the constant map `addκ`: upper constant 2(hi_a + hi_b) for any law, and the lower constant
   (√lo_a − √hi_b)² when one input dominates the other (its exponent componentwise and its constants strictly). -/
import TensorEngine.AbsInt.Obligation
import TensorEngine.Ops.Elementwise

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The executed `add` op: entrywise `Ops.biasAdd` of its first two inputs. -/
def addExec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs j => Ops.biasAdd (xs.getD 0 0 j) (xs.getD 1 0 j)

/-- The lower constant when `ca` dominates `cb`: `cb`'s exponent at most `ca`'s componentwise, `hi_b < lo_a`. -/
noncomputable def addLo (ca cb : Cert) : Option ℝ :=
  ca.lo.bind fun l => if cb.exp.le ca.exp = true ∧ cb.hi < l then some ((√l - √cb.hi) ^ 2) else none

/-- `add`'s constants: hi = 2(hi_a + hi_b), lo from whichever input dominates, N0 = max of the inputs'. -/
noncomputable def addκ : List Cert → ℝ × Option ℝ × ℝ
  | [ca, cb] => (2 * (ca.hi + cb.hi), (addLo ca cb).or (addLo cb ca), max ca.N0 cb.N0)
  | _ => (0, none, 0)

/-- The node executes the sum of two inputs of the output's size with measurable entries, with `add`'s constants and
    no pretrained part. -/
def Pre.addDominant : Precond Ω := fun _ _ n μ ins od => ∃ va vb, ins.dims = [od, od] ∧ ins.vals = [va, vb] ∧
  n.exec = addExec ∧ n.κ = addκ ∧ pretrainedShape n.op.p = false ∧
  ∀ N j, AEStronglyMeasurable (fun ω => va N ω j) μ ∧ AEStronglyMeasurable (fun ω => vb N ω j) μ

end TensorEngine.AbsInt
