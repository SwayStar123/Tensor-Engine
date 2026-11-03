/- The causal softmax backward weight is pseudo-Lipschitz in the scores and the incoming moments. -/
import TensorEngine.Proofs.AttentionLimit.Softmax
import TensorEngine.Proofs.Programs.Adam.IdealPL

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX Ops

/-- Along vectors with pseudo-Lipschitz coordinates, the softmax backward weight of the scores sc and moments dp is. -/
lemma plx_softmaxBack {N S : ℕ} {sc dp : Fin S → (Fin N → ℝ) → ℝ} (hsc : ∀ k, Plx (sc k)) (hdp : ∀ k, Plx (dp k))
    (p q : Fin S) : Plx fun v => causalSoftmaxBackRow p (fun k => sc k v) (fun k => dp k v) q := by
  have hP : ∀ k, Plx fun v => causalSoftmaxRow p (fun k' => sc k' v) k := fun k =>
    AdamMlp.Plx.comp_vec (softmaxRow_pl p k) hsc
  simp only [causalSoftmaxBackRow_apply]
  exact (hP q).mul ((hdp q).sub (AdamMlp.Plx.sum _ fun j _ => (hdp j).mul (hP j)))

end TensorEngine.Programs.AttnNet
