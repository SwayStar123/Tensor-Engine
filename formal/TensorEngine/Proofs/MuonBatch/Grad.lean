/- The backward maps of `Net.lean` are the gradients of the batch-mean loss L = (1/B) Σ_b ℓ(f(x_b)): the coordinate
   derivatives of ℓ ∘ f through the executed forward ops (`Ops.linear`), for act differentiable with derivative act'
   and ℓ differentiable with derivative ℓ' (the per-sample theorems are `BatchLimit.netGrad*_hasDerivAt`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.BatchLimit.Grad
import TensorEngine.Proofs.MuonBatch.Defs

set_option linter.deprecated false

open Finset

noncomputable section

open TensorEngine.BatchLimit (meanGradU meanGradW meanGradV)

namespace TensorEngine.Programs.GenX.MuonBatch


/-! ### The batch-mean loss -/

section BatchGrad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℕ → ℝ → ℝ}
  (hℓ : ∀ b f, HasDerivAt (ℓ b) (dl b f) f) (C : Cfg) {n : ℕ}

include hℓ in
theorem bGradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ b (BatchLimit.netOut act W U (fun k => v k + if k = i then t else 0) (C.x b)))
      (meanGradV act C.B C.x dl W U v i) 0 := by
  have h := (HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin C.B)))
    (fun b _ => BatchLimit.netGradV_hasDerivAt (act := act) (hℓ b) W U v (C.x b) i)).const_mul (1 / (C.B : ℝ))
  exact h

include hact hℓ in
theorem bGradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ b (BatchLimit.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v (C.x b)))
      (meanGradW act dact C.B C.x dl W U v i j) 0 := by
  have h := (HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin C.B)))
    (fun b _ => BatchLimit.netGradW_hasDerivAt hact (hℓ b) W U v (C.x b) i j)).const_mul (1 / (C.B : ℝ))
  exact h

include hact hℓ in
theorem bGradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i : Fin n)
    (j : Fin C.d) :
    HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ b (BatchLimit.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v (C.x b)))
      (meanGradU act dact C.B C.x dl W U v i j) 0 := by
  have h := (HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin C.B)))
    (fun b _ => BatchLimit.netGradU_hasDerivAt hact (hℓ b) W U v (C.x b) i j)).const_mul (1 / (C.B : ℝ))
  exact h

end BatchGrad

end TensorEngine.Programs.GenX.MuonBatch
