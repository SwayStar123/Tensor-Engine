/- P448 T1b D1 on the executed ops: a softmax read's weights do not move with logits that stay all equal, its read does
   not move with the logits when every value is the same, and a depth read whose keys are all equal does not depend on
   its query. -/
import TensorEngine.Ops.ConvexRead
import TensorEngine.OpsReal.ConvexRead

namespace TensorEngine.SoftmaxZero

/-- Equal logits give the weights 1/n whatever their common value (empty: both rows are the empty function). -/
theorem softmaxRow_const {n : ℕ} {z z' : Fin n → ℝ} (hz : ∀ s s', z s = z s') (hz' : ∀ s s', z' s = z' s') :
    Ops.softmaxRow z = Ops.softmaxRow z' := by
  sorry

/-- Σ_s p_s h = h since the weights sum to one (`Ops.softmaxRow_prob`). -/
theorem attend_softmaxRow_const {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) {v : Fin n → ℝ} {h : ℝ}
    (hv : ∀ s, v s = h) : Ops.attend (Ops.softmaxRow z) v = h := by
  sorry

/-- Equal keys make the logits dot(rmsnorm eps v_s, w) equal over s for every w, so the weights are 1/(S + P)
    whatever w (`softmaxRow_const`). -/
theorem depthRead_const {S P F : ℕ} (eps : ℝ) (stack : Fin S → Fin F → ℝ) (part : Fin P → Fin F → ℝ)
    (hk : ∀ s s' : Fin (S + P), Ops.rmsnorm eps (Ops.depthSources stack part s) =
      Ops.rmsnorm eps (Ops.depthSources stack part s')) (w w' : Fin F → ℝ) :
    Ops.depthRead eps stack part w = Ops.depthRead eps stack part w' := by
  sorry

end TensorEngine.SoftmaxZero
