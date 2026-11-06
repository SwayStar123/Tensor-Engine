/- Precondition of `softmax` at init over keys of scale N^0: the executed row softmax (`primitives.softmax.softmax`:
   `Ops.softmaxRow` unmasked, `Ops.causalSoftmaxRow` causal) on every row of its input, the rows laid out by a
   bijection; its law the row layout (each row nonnegative, summing to 1) and an entry fourth moment. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops.Sinkhorn
import TensorEngine.OpsReal

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- One executed softmax row over `K` keys: unmasked `Ops.softmaxRow` (`none`) or causal `Ops.causalSoftmaxRow` at
    query `q` (`some q`). -/
noncomputable def softmaxRowOf {K : ℕ} : Option (Fin K) → (Fin K → ℝ) → Fin K → ℝ
  | none => Ops.softmaxRow
  | some q => Ops.causalSoftmaxRow q

/-- The executed softmax over `R N` rows of `K N` keys laid out by `ix N` (the input's layout and the output's): row
    `ρ` is the softmax of the input's row `ρ` with mask `q N ρ`; zero past the entries. -/
noncomputable def softmaxExec (R K d : ℝ → ℕ) (ix : ∀ N, Fin (R N) × Fin (K N) ≃ Fin (d N))
    (q : ∀ N, Fin (R N) → Option (Fin (K N))) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs l =>
  if h : l < d N then
    let t := (ix N).symm ⟨l, h⟩
    softmaxRowOf (q N t.1) (fun k => xs.getD 0 0 (ix N (t.1, k))) t.2
  else 0

/-- The row layout of `ix`: entry `k` of row `ρ` at `ix N (ρ, k)`. -/
def ixLayout (R K d : ℝ → ℕ) (ix : ∀ N, Fin (R N) × Fin (K N) ≃ Fin (d N)) : RowLayout :=
  ⟨R, K, fun N ρ k => if h : ρ < R N ∧ k < K N then ix N (⟨ρ, h.1⟩, ⟨k, h.2⟩) else 0⟩

/-- `softmax`'s constants over `K ∈ [cK, CK]` keys: hi = 1/cK, lo = 1/CK² (each row's squares sum to within
    [1/K, 1]), beyond the input's threshold. -/
noncomputable def softmaxκ (cK CK : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (1 / cK, some (1 / CK ^ 2), c.N0)
  | _ => (0, none, 0)

/-- Softmax over keys of scale `N^0`: one input (the scores) of the output's size, no pretrained part, executed as
    `softmaxExec` over `R N ≥ 1` rows of `K N ∈ [cK, CK]` keys (`cK > 0`), the rule's keys of value 0 along the
    ray, a probability law; constants `softmaxκ cK CK`, law: entry fourth moment `1/cK` and the rows of `ix`. It
    discharges `spread attention`: over a bounded number of keys every row is two-sided whatever the scores. -/
def softmaxFixed (cK CK : ℝ) : Precond Ω := fun A r _ _ n μ ins od =>
  n.discharged = ["spread attention"] ∧ ∃ z R K ix q kx, ins.dims = [od] ∧ ins.vals = [z] ∧
      pretrainedShape n.op.p
      = false ∧ n.op.op.keys = some kx ∧
    Exp.val A r kx = 0 ∧ 0 < cK ∧ (∀ N : ℝ, 1 ≤ N → 0 < R N ∧ cK ≤ K N ∧ (K N : ℝ) ≤ CK) ∧
    IsProbabilityMeasure μ ∧ n.exec = softmaxExec R K od ix q ∧ n.κ = softmaxκ cK CK ∧
    n.law = fun _ => { m4 := some (1 / cK), rows := some (ixLayout R K od ix) }

end TensorEngine.AbsInt.Pre
