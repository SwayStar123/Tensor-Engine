/- Proofs of area SoftmaxZero (`Generated/SoftmaxZero.lean`): the core lemmas are in `SoftmaxZero/`. -/
import TensorEngine.Generated.SoftmaxZero
import TensorEngine.Proofs.SoftmaxZero.DepthRead

namespace TensorEngine

theorem softmax_read_structural_zero_identity_holds : softmax_read_structural_zero_identity := by
  unfold softmax_read_structural_zero_identity
  refine ⟨fun _ _ _ hz hz' => SoftmaxZero.softmaxRow_const hz hz',
    fun _ z _ _ hn hv => SoftmaxZero.attend_softmaxRow_const hn z hv, ?_⟩
  intro S P F eps stack part hk
  have hc := SoftmaxZero.depthRead_const eps stack part hk
  refine ⟨hc, fun g w => ?_⟩
  have hfun : (fun w' : Fin F → ℝ => ∑ f, g f * Ops.depthRead eps stack part w' f) =
      fun _ => ∑ f, g f * Ops.depthRead eps stack part w f := by
    funext w'
    rw [hc w' w]
  rw [hfun]
  exact fderiv_const_apply _

end TensorEngine
