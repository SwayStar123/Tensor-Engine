/- Proofs of the generated claim statements of area PreNormLimit (`TensorEngine/Generated/PreNormLimit.lean`, generated
   from `tensor_engine/claims/prenorm_limit.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/PreNormLimit/`. -/
import TensorEngine.Generated.PreNormLimit
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.PreNormLimit.Depth
import TensorEngine.Proofs.PreNormLimit.ExecLimit
import TensorEngine.Proofs.PreNormLimit.Grad
import TensorEngine.Proofs.PreNormLimit.InitLimit
import TensorEngine.Proofs.PreNormLimit.OneStep
import TensorEngine.Proofs.PreNormLimit.OneStepScaled
import TensorEngine.Proofs.PreNormLimit.ScaledEvent
import TensorEngine.Proofs.PreNormLimit.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem prenorm_init_depth_identity_holds : prenorm_init_depth_identity := by
  refine ⟨fun act ε γ s0 c => ⟨rfl, fun l => rfl⟩, ?_, ?_, ?_, ?_, ?_, Programs.ResNet.fsq_relu_bounds⟩
  · intro act ε γ s0 C' C hε hlow hup hC' c0 α L hL l hl
    refine ⟨Programs.PreNorm.preQ_sandwich hε hlow hup hC' c0 α hL hl, fun hα => ?_⟩
    exact Programs.PreNorm.preQ_bounded hε hup c0 hα hL hl
  · intro act ε γ s0 c0 α C' hε hs0 hc0 hγ hC' hlow hα B
    exact Programs.PreNorm.preQ_diverges hε hs0 hc0 hγ hC' hlow hα B
  · intro act γ s0 c hs0 l
    exact Programs.PreNorm.preQ_eps0 act γ s0 c hs0 l
  · intro act γ s0 hs0 c0 L hL
    exact Programs.PreNorm.preQ_alpha_half_eps0 act γ s0 hs0 c0 hL
  · intro γ s0 c hs0 l
    exact Programs.PreNorm.preQ_relu_eps0 γ s0 c hs0 l

theorem prenorm_init_limit_identity_holds : prenorm_init_limit_identity := by
  intro act c γ s0 σv ε L hε ha
  refine ⟨?_, ?_, ?_⟩
  · intro n Ws l hl i
    have hS := Programs.PreNorm.scaleOK_sN (act := act) (dact := fun _ => 0) (dl := fun _ => 0) c 0 0 0 γ s0 σv ε L 0 Ws
    rw [(Programs.PreNorm.rState_exec hS hε (Nat.zero_le 0)).2.1 l hl i]
    exact Programs.PreNorm.val_x0 _ _ hl
  · intro f Lf hLf hf l hl ζ hζ
    exact Programs.PreNorm.preInit_limit act c γ s0 σv ε L hε ha hLf hf hl ζ hζ
  · intro l hl ζ hζ
    exact Programs.PreNorm.preInit_ms_limit act c γ s0 σv ε L hε ha hl ζ hζ

theorem prenorm_t_steps_executed_identity_holds : prenorm_t_steps_executed_identity := by
  intro act dact dl c ηu ηW ηv γ s0 σv ε L T n Ws t hε ht
  exact Programs.PreNorm.rState_exec (Programs.PreNorm.scaleOK_sN c ηu ηW ηv γ s0 σv ε L T Ws) hε ht

theorem prenorm_sgd_gradients_identity_holds : prenorm_sgd_gradients_identity := by
  intro act dact dl ℓ hact hℓ ε γ c hε L n W u v
  exact ⟨fun i => Programs.PreNorm.gradU_hasDerivAt hact hℓ hε γ c L W u v i,
    fun i => Programs.PreNorm.gradV_hasDerivAt hℓ γ c L W u v i,
    fun l hl i j => Programs.PreNorm.gradW_hasDerivAt hact hℓ hε γ c L W u v hl i j⟩

theorem prenorm_t_steps_limit_identity_holds : prenorm_t_steps_limit_identity := by
  refine ⟨fun act dact dl B c ηu ηW ηv γ s0 σv ε L T ha hd hB hl hε => ?_, Programs.PreNorm.tanh_logistic_prenorm_regular⟩
  have h := Programs.PreNorm.preT_limit (sc := Programs.NormNet.sN ε) c ηu ηW ηv γ s0 σv L T ha hd hB hl
    (Programs.NormNet.sN_lip hε)
  refine ⟨h.1, fun b hb ζ hζ => h.2 b hb ζ hζ,
    fun t ht ζ hζ => Programs.PreNorm.preExec_out_limit c ηu ηW ηv γ s0 σv ε L T ha hd hB hl hε ht ζ hζ,
    fun t ht l hlL ζ hζ => Programs.PreNorm.preExec_ms_limit c ηu ηW ηv γ s0 σv ε L T ha hd hB hl hε ht hlL ζ hζ, ?_⟩
  intro n Ws t ht l hlL
  exact Programs.PreNorm.preExec_norm_output_ms c ηu ηW ηv γ s0 σv ε L T Ws hε ht hlL

theorem prenorm_step_depth_uniform_identity_holds : prenorm_step_depth_uniform_identity := by
  intro act dact dl A Bd Bl hb
  refine ⟨?_, fun L n => Programs.PreNorm.blocks_opNorm_bad_le L n, fun L => Programs.PreNorm.blocks_opNorm_tendsto L,
    Programs.ResNet.bounds_relu_logistic, ?_, ?_⟩
  · intro ε γ c ηu ηW ηv L n W u v hε hW S Θ hS hΘ
    exact Programs.PreNorm.oneStep_uniform W u v hε hb hW hS hΘ
  · intro c0 η0 α hc0 hη0 L hL
    exact Programs.ResNet.engine_ray_theta c0 η0 α hc0 hη0 hL
  · intro c0 hc0 L hL
    exact Programs.ResNet.engine_ray_stream c0 hc0 hL

theorem prenorm_step_alpha1_uniform_identity_holds : prenorm_step_alpha1_uniform_identity := by
  intro act dact dl A Bd Bl hb
  refine ⟨?_, fun L n => Programs.PreNorm.blocks_opNorm_bad_le L n⟩
  intro ε γ c0 η0 ηv hε hc0 hη0 L hL n W u v hW
  exact Programs.PreNorm.oneStep_alpha1 W u v hε hb hW hc0 hη0 hL rfl rfl rfl

theorem prenorm_step_depth_uniform_scaled_identity_holds : prenorm_step_depth_uniform_scaled_identity := by
  intro act dact dl A Bd Bl hb
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro ε γ c ηu ηW ηv ρ L n W u v hε hρ hW hbase S Θ hS hΘ
    exact Programs.PreNorm.oneStep_uniform_scaled W u v hε hρ hb hW hbase hS hΘ
  · intro ε γ c ηu ηW ηv ρ L n W u v hε hρ hW S Θ hS hΘ hu
    exact Programs.PreNorm.oneStep_uniform_embed W u v hε hρ hb hW hS hΘ hu
  · intro act' c γ s0 σv ε L hε ha hL m hm0 hm
    exact Programs.PreNorm.scaled_event_tendsto act' c γ s0 σv ε L hε ha hL hm0 hm
  · intro act' c γ s0 σv ε L hε ha ρ hρ0 hρ
    exact Programs.PreNorm.base_scale_tendsto act' c γ s0 σv ε L hε ha hρ0 hρ

theorem prenorm_step_alpha1_uniform_scaled_identity_holds : prenorm_step_alpha1_uniform_scaled_identity := by
  intro act dact dl A Bd Bl hb
  intro ε γ c0 η0 ηv ρ hε hρ hc0 hη0 L hL n W u v hW hu
  exact Programs.PreNorm.oneStep_alpha1_scaled W u v hε hρ hb hW hc0 hη0 hL rfl rfl rfl hu

end TensorEngine
