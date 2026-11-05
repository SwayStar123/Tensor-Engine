/- The `add` precondition at init: the executed sum of two equal-size tensors (`Ops.biasAdd`, `torch_ops`' `add`),
   with the constant map `addκ` of the ray: upper constant 2(hi_a + hi_b) for any law, and a lower constant when one
   input dominates the other (its exponent componentwise and either its constants strictly, (√lo_a − √hi_b)², or
   its exponent strictly along the ray, lo_a/4 beyond a threshold from the gap). -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops.Elementwise

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The executed `add` op: entrywise `Ops.biasAdd` of its first two inputs. -/
def addExec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs j => Ops.biasAdd (xs.getD 0 0 j) (xs.getD 1 0 j)

/-- The lower constant and its extra threshold when `ca` dominates `cb` (`cb`'s exponent at most `ca`'s
    componentwise): `(√lo_a − √hi_b)²` if `hi_b < lo_a`; else, if the gap `g = val a − val b` along the ray `(A, r)` is
    positive, `lo_a/4` beyond `(4 hi_b/lo_a)^(1/(2g))`. -/
noncomputable def addLo (A : Finset String) (r : String → ℝ) (ca cb : Cert) : Option (ℝ × ℝ) :=
  ca.lo.bind fun l => if cb.exp.le ca.exp = true then
    if cb.hi < l then some ((√l - √cb.hi) ^ 2, 0)
    else if val A r cb.exp < val A r ca.exp then
      some (l / 4, (4 * cb.hi / l) ^ (1 / (2 * (val A r ca.exp - val A r cb.exp))))
    else none
  else none

/-- `add`'s constants on the ray `(A, r)`: hi = 2(hi_a + hi_b), lo from whichever input dominates, N0 the max of
    the inputs' and the lower constant's threshold. -/
noncomputable def addκ (A : Finset String) (r : String → ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [ca, cb] =>
    let lo := (addLo A r ca cb).or (addLo A r cb ca)
    (2 * (ca.hi + cb.hi), lo.map (·.1), max (max ca.N0 cb.N0) ((lo.map (·.2)).getD 0))
  | _ => (0, none, 0)

/-- `add`'s law: a fourth moment bound `8 (Qa + Qb)` when both inputs have one (any laws, any dependence). -/
def addLaw : List Cert → Law
  | [ca, cb] => { q4 := (ca.law.q4.bind fun a => cb.law.q4.map fun b => 8 * (a + b)) }
  | _ => {}

/-- The node executes the sum of two inputs of the output's size with measurable entries, with `add`'s constants on
    the ray and law, deterministic, and no pretrained part. -/
def Pre.addDominant : Precond Ω := fun A r _ _ n μ ins od => ∃ va vb, ins.dims = [od, od] ∧ ins.vals = [va, vb] ∧
  n.exec = addExec ∧ n.κ = addκ A r ∧ n.law = addLaw ∧ n.src = some [] ∧ pretrainedShape n.op.p = false ∧
  ∀ N j, AEStronglyMeasurable (fun ω => va N ω j) μ ∧ AEStronglyMeasurable (fun ω => vb N ω j) μ

end TensorEngine.AbsInt
