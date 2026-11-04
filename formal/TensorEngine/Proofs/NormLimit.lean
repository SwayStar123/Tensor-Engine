/- Proofs of the generated claim statements of area NormLimit (`TensorEngine/Generated/NormLimit.lean`, generated
   from `tensor_engine/claims/norm_limit.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/NormLimit/`): `Defs` (the normalised MLP as a NETSOR⊤+ program), `PL` (jointly pseudo-Lipschitz),
   `Stab` (mean-square stable inputs, stable moment averages), `Limit` (the master theorem for the program), `Idx` / `Congr`
   / `Prog` / `Prog2` (the program's G-vars and moments as row functions), `NetDefs` / `NetGrad` / `NetGradU` (the executed
   network and its gradient), `Exec` (the program IS T executed SGD steps), `Scale` / `Final` / `Limits` (the executed
   network's forward and backward limits, the engine's norm rules in the limit), `InitScale` (the init limit), `Eps0` / `Eps0b` (ε = 0 at init), `Tau0A`-`Tau0D` (τ*_0 = 0, the backward bound attained at init), `L2` (the
   unit-L2 norm in the program's gauge). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.NormLimit
import TensorEngine.Proofs.NormLimit.NetGradU
import TensorEngine.Proofs.NormLimit.Tau0D

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem norm_mlp_t_steps_limit_identity_holds : norm_mlp_t_steps_limit_identity := by
  intro act dact dl s η γ T ha hd hl hB hs
  obtain ⟨B, hB⟩ := hB
  exact Programs.NormNet.normNet_limit ha hd hB hl hs η γ T

theorem norm_mlp_t_steps_executed_identity_holds : norm_mlp_t_steps_executed_identity := by
  intro act dact dl ε η γ T n Ws t htT
  exact Programs.NormNet.stateN_identity (Programs.NormNet.scaleOK_sN act dact dl ε η γ T Ws) htT

theorem norm_mlp_gradient_is_derivative_identity_holds : norm_mlp_gradient_is_derivative_identity := by
  intro act dact ℓ dl ε n hact hℓ g W U v x
  exact ⟨fun i => Programs.NormNet.netGradVN_hasDerivAt hℓ W U v x i,
    fun i j => Programs.NormNet.netGradWN_hasDerivAt hact hℓ W U v x i j,
    fun j => Programs.NormNet.netGradGN_hasDerivAt hact hℓ W U v x j,
    fun hn hpos i j => Programs.NormNet.netGradUN_hasDerivAt hact hℓ hn W U v x hpos i j⟩

theorem norm_mlp_init_scale_identity_holds : norm_mlp_init_scale_identity := by
  intro act dact dl s η γ T ha
  exact Programs.NormNet.momStarN_mu_zero act dact dl s η γ T ha

theorem norm_mlp_executed_limits_identity_holds : norm_mlp_executed_limits_identity := by
  intro act dact dl η γ ε T ha hd hB hl hε t htT
  obtain ⟨B, hB⟩ := hB
  exact Programs.NormNet.normNet_executed_limits ha hd hB hl hε η γ T htT

theorem norm_mlp_init_eps0_identity_holds : norm_mlp_init_eps0_identity := by
  intro act dact dl s η γ ha hd hB hl hne
  obtain ⟨B, hB⟩ := hB
  exact Programs.NormNet.normNet_init_eps0 ha hd hB hl hne η γ s

theorem norm_mlp_tanh_logistic_identity_holds : norm_mlp_tanh_logistic_identity := by
  obtain ⟨hd1, hd2, hl1, hl2, hl3, -, -, -⟩ := Programs.GenX.tanh_logistic_hyps
  refine ⟨⟨hd1, hd2, hl1, hl2, hl3, ⟨1, fun x => ?_⟩, Programs.GenX.tanh_ne_zero_somewhere,
    fun ε hε => Programs.NormNet.sN_lip hε⟩, ?_⟩
  · have := Programs.GenX.tanh_sq_le_one x
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (Real.tanh x)]
  · refine ⟨?_, ?_⟩
    · intro η γ ε T hε t htT
      refine (Programs.NormNet.normNet_executed_limits hl1 hl2 (B := 1) (fun x => ?_) hl3 hε η γ T htT).2.1
      have := Programs.GenX.tanh_sq_le_one x
      rw [abs_le]
      constructor <;> nlinarith [sq_nonneg (Real.tanh x)]
    · intro η γ ε T hε
      exact Programs.NormNet.momStarN_tau_zero _ _ _ _ η γ T hl1

theorem norm_mlp_init_backward_attained_identity_holds : norm_mlp_init_backward_attained_identity := by
  refine ⟨?_, ?_⟩
  · intro act dact dl η γ ε T ha hd hB hl hε
    obtain ⟨B, hB⟩ := hB
    exact Programs.NormNet.normNet_init_backward_attained ha hd hB hl hε η γ T
  · intro act dact dl s η γ ha hd hB hl hne
    obtain ⟨B, hB⟩ := hB
    exact Programs.NormNet.normNet_init_eps0_attained ha hd hB hl hne η γ s

theorem norm_l2_gauge_identity_holds : norm_l2_gauge_identity := by
  refine ⟨fun hn eps g x i => Programs.NormNet.l2normGain_eq_rms hn eps g x i,
    fun hn eps u x i => Programs.NormNet.l2normVjp_eq_rms hn eps u x i, ?_, ?_⟩
  · intro act dact dl ε n hn g W U v x i
    exact ⟨Programs.NormNet.netH2L_eq act ε g hn W U x i, Programs.NormNet.netDAL_eq act dact dl ε g hn W U v x i⟩
  · intro act dact dl s ε η γ T n hn Ws t
    exact Programs.NormNet.stateL_eq_stateN act dact dl s ε η γ T Ws hn t

end TensorEngine
