import TensorEngine.Proofs.BorelFeedback.ProgramMeasurability
import TensorEngine.Proofs.BorelFeedback.Stage

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

lemma measurable_run_before (h : Standing P K) (n k : ℕ) (hk : k ≤ K) :
    Measurable (P.run n k) := by
  rw [← run_clippedInput P K n k hk]
  have hf : (fun W => GenX.Fprog P.mat P.tr (clippedInput P K) k
      (GenX.ansR P.mat P.tr (clippedInput P K) k W)) = GenX.gvarsT P.mat P.tr (clippedInput P K) n k :=
    funext fun W => (GenX.gvarsT_eq_Fprog P.mat P.tr (clippedInput P K) W k).1.symm
  rw [← hf]
  exact (GenX.measurable_Fprog P.mat P.tr _ (measurable_clippedInput h) k).comp
    (GenX.measurable_ansR P.mat P.tr _ (measurable_clippedInput h) k)

end TensorEngine.BorelFeedback
