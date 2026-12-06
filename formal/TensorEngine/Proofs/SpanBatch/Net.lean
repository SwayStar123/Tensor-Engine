import TensorEngine.Proofs.SpanBatch.Cfg
import TensorEngine.Proofs.BatchLimit.Sample

noncomputable section

open TensorEngine.BatchLimit (meanGradU meanGradV)

namespace TensorEngine.Programs.GenX.SpanBatch

section Batch

variable (C : Cfg) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) {n : ℕ}

variable (η : ℝ)

/-- U after one SGD step (learning rate η n). -/
def bStepU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → Fin C.d → ℝ :=
  fun i k => U i k - η * n * meanGradU act dact C.B C.x dl W U v i k

/-- v after one SGD step (learning rate η n). -/
def bStepV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => v i - η * n * meanGradV act C.B C.x dl W U v i

end Batch

end TensorEngine.Programs.GenX.SpanBatch
