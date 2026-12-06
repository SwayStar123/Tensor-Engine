/- The batch-mean backward map is the gradient of the batch-mean loss through the executed ops: for act
   differentiable with derivative act' and every ℓ_b differentiable with derivative ℓ'_b, the derivatives of
   (1/B) Σ_b ℓ_b(f(x_b)) are the batch means `meanGradV`, `meanGradW`, `meanGradU` used by the executed Adam step (`step`), the
   batch mean of the per-sample derivative theorems `BatchLimit.netGradV/W/U_hasDerivAt`. -/
import TensorEngine.Proofs.BatchLimit.Sample
import TensorEngine.Proofs.BatchLimit.Grad

open Finset

noncomputable section

open TensorEngine.BatchLimit (meanGradU meanGradW meanGradV batchMean_range)

namespace TensorEngine.Programs.AdamBatch

variable {d : ℕ} {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {n : ℕ} (B : ℕ) (xs : ℕ → Fin d → ℝ)
  {ℓ dl : ℕ → ℝ → ℝ} (hℓ : ∀ b f, HasDerivAt (ℓ b) (dl b f) f)

/-- The batch-mean loss (1/B) Σ_b ℓ_b(f(x_b)). -/
def batchLoss (ℓ : ℕ → ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : ℝ :=
  (∑ b ∈ range B, ℓ b (BatchLimit.netOut act W U v (xs b))) / B

include hℓ in
/-- ∂L/∂v_i of the batch-mean loss is `meanGradV`. -/
theorem gradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t => batchLoss (act := act) B xs ℓ W U (fun k => v k + if k = i then t else 0))
      (meanGradV act B xs dl W U v i) 0 := by
  simpa only [meanGradV, batchMean_range] using
    (HasDerivAt.fun_sum (u := range B) fun b _ =>
    BatchLimit.netGradV_hasDerivAt (act := act) (hℓ b) W U v (xs b) i).div_const (B : ℝ)

include hact hℓ in
/-- ∂L/∂W_ij of the batch-mean loss is `meanGradW`. -/
theorem gradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    HasDerivAt (fun t => batchLoss (act := act) B xs ℓ (fun k l => W k l + if k = i ∧ l = j then t else 0) U v)
      (meanGradW act dact B xs dl W U v i j) 0 := by
  simpa only [meanGradW, batchMean_range] using
    (HasDerivAt.fun_sum (u := range B) fun b _ =>
    BatchLimit.netGradW_hasDerivAt hact (hℓ b) W U v (xs b) i j).div_const (B : ℝ)

include hact hℓ in
/-- ∂L/∂U_ij of the batch-mean loss is `meanGradU`. -/
theorem gradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i : Fin n) (j : Fin d) :
    HasDerivAt (fun t => batchLoss (act := act) B xs ℓ W (fun k l => U k l + if k = i ∧ l = j then t else 0) v)
      (meanGradU act dact B xs dl W U v i j) 0 := by
  simpa only [meanGradU, batchMean_range] using
    (HasDerivAt.fun_sum (u := range B) fun b _ =>
    BatchLimit.netGradU_hasDerivAt hact (hℓ b) W U v (xs b) i j).div_const (B : ℝ)

end TensorEngine.Programs.AdamBatch
