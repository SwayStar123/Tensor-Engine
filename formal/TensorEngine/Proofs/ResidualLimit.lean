/- Proofs of the generated claim statements of area ResidualLimit (`TensorEngine/Generated/ResidualLimit.lean`, generated
   from `tensor_engine/claims/residual_limit.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/ResidualLimit/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.ResidualLimit
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.ResidualLimit.Stage1
import TensorEngine.Proofs.ResidualLimit.ExecLimit
import TensorEngine.Proofs.ResidualLimit.Grad
import TensorEngine.Proofs.ResidualLimit.OneStep
import TensorEngine.Proofs.ResidualLimit.Prob
import TensorEngine.Proofs.ResidualLimit.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem residual_init_limit_identity_holds : residual_init_limit_identity := by
  intro act s0 σw σv c L
  refine ⟨fun {n} l hl ω i => Programs.ResNet.execX_eq act s0 σw σv c L l hl ω i, rfl, fun l => rfl, ?_⟩
  intro La pa hLa hact l hl f Lf pf hLf hf ε hε
  exact Programs.ResNet.resInit_limit act s0 σw c L σv hLa hact l hl f Lf pf hLf hf ε hε

theorem residual_init_depth_identity_holds : residual_init_depth_identity := by
  refine ⟨?_, ?_, ?_, Programs.ResNet.pl1_relu, Programs.ResNet.fsq_relu_bounds⟩
  · intro act s0 σw c0 α C' C hlow hup hC' L hL l hl
    obtain ⟨h1, h2⟩ := Programs.ResNet.resQ_sandwich act s0 σw c0 α C' C hlow hup hC' hL hl
    exact ⟨h1, h2, fun hα => Programs.ResNet.resQ_bounded act s0 σw c0 α C' C hα hlow hup hC' hL hl⟩
  · intro act s0 σw c0 α C' hα hs0 hcσ hC' hlow B
    exact Programs.ResNet.resQ_diverges act s0 σw c0 α C' hα hs0 hcσ hC' hlow B
  · intro s0 σw c l
    exact Programs.ResNet.resQ_relu s0 σw c l

theorem residual_t_steps_executed_identity_holds : residual_t_steps_executed_identity := by
  intro act dact dl c ηu ηW ηv s0 σv L T n Ws t ht
  exact Programs.ResNet.rState_exec ht

theorem residual_sgd_gradients_identity_holds : residual_sgd_gradients_identity := by
  intro act dact dl ℓ hact hℓ c L n W u v
  exact ⟨fun i => Programs.ResNet.gradU_hasDerivAt hact hℓ c L W u v i,
    fun i => Programs.ResNet.gradV_hasDerivAt hℓ c L W u v i,
    fun l hl i j => Programs.ResNet.gradW_hasDerivAt hact hℓ c L W u v hl i j⟩

theorem residual_t_steps_limit_identity_holds : residual_t_steps_limit_identity := by
  refine ⟨fun act dact dl B c ηu ηW ηv s0 σv L T ha hd hB hl => ?_, Programs.ResNet.tanh_logistic_regular⟩
  have h := Programs.ResNet.resT_limit c ηu ηW ηv s0 σv L T ha hd hB hl
  exact ⟨h.1, fun b hb ε hε => h.2 b hb ε hε,
    fun t ht ε hε => Programs.ResNet.rExec_out_limit c ηu ηW ηv s0 σv L T ha hd hB hl ht ε hε⟩

theorem residual_step_depth_uniform_identity_holds : residual_step_depth_uniform_identity := by
  intro act dact dl A Bd Bl hb
  refine ⟨?_, fun L n => Programs.ResNet.blocks_opNorm_bad_le L n, fun L => Programs.ResNet.blocks_opNorm_tendsto L,
    Programs.ResNet.bounds_relu_logistic, ?_, ?_⟩
  · intro c ηu ηW ηv L n W u v hW S Θ hS hΘ
    exact Programs.ResNet.oneStep_uniform W u v hb hW hS hΘ
  · intro c0 η0 α hc0 hη0 L hL
    exact Programs.ResNet.engine_ray_theta c0 η0 α hc0 hη0 hL
  · intro c0 hc0 L hL
    exact Programs.ResNet.engine_ray_stream c0 hc0 hL

theorem residual_step_alpha1_uniform_identity_holds : residual_step_alpha1_uniform_identity := by
  intro act dact dl A Bd Bl hb
  refine ⟨?_, fun L n => Programs.ResNet.blocks_opNorm_bad_le L n⟩
  intro c0 η0 ηv hc0 hη0 L hL n W u v hW
  exact Programs.ResNet.oneStep_alpha1 hb c0 η0 ηv hc0 hη0 hL W u v hW

end TensorEngine
