import TensorEngine.Proofs.Programs.UpdateMap.LinearFilter
import Mathlib.Algebra.BigOperators.GroupWithZero.Action

open Finset

noncomputable section

namespace TensorEngine.Programs

/-- Matrix, embedding and readout history filters. -/
structure Training where
  matrix : LinearFilter
  embedding : LinearFilter
  readout : LinearFilter

namespace Training

/-- Use one filter on every parameter group. -/
def uniform (u : LinearFilter) : Training := ⟨u, u, u⟩

end Training

namespace AttnNet

/-- Apply an unrolled filter to the initial form and the earlier gradient forms. -/
def filterForm {α : Type*} [AddCommGroup α] [Module ℝ α] (u : LinearFilter)
    (t : ℕ) (init : α) (grad : Fin t → α) : α :=
  u.base t • init + ∑ r, u.weight t r • grad r

@[simp] theorem filterForm_sgd {α : Type*} [AddCommGroup α] [Module ℝ α] (η : ℝ)
    (t : ℕ) (init : α) (grad : Fin t → α) :
    filterForm (.sgd η) t init grad = init - η • ∑ r, grad r := by
  simp only [filterForm, LinearFilter.base_sgd, LinearFilter.weight_sgd, one_smul]
  rw [← Finset.smul_sum, neg_smul, ← sub_eq_add_neg]

end AttnNet
end TensorEngine.Programs
