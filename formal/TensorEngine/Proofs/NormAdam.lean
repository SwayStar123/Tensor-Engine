/- Proofs of the generated claim statements of area NormAdam (`TensorEngine/Generated/NormAdam.lean`, generated from
   `tensor_engine/claims/norm_adam.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/NormAdam/`): `Defs` / `Run` / `Moments` / `Observables` (the executed Adam run of the
   normalised network with a trained gain), `Grad` (its gradients are the derivatives), `Construction` (the executed
   and ideal programs), `Congr` (causality), `Backward` / `Exec` (the run IS the executed program), `IdealPL` /
   `Outer` / `Consistent` (the limit outer functions), `IdealProg` / `CloseBase` / `CloseInd` (executed vs ideal),
   `Limit` (the limit theorems), `Rank` / `Pivots` (RankStableG from nonzero pivots, discharged), `Tanh` (tanh with
   the logistic loss). -/
import TensorEngine.Generated.NormAdam
import TensorEngine.Proofs.NormAdam.Grad
import TensorEngine.Proofs.NormAdam.Tanh

namespace TensorEngine

open Programs.NormAdamExec in
theorem norm_mlp_adam_t_steps_executed_identity_holds : norm_mlp_adam_t_steps_executed_identity := by
  intro c T n Ws
  refine ⟨fun k hk i => aA_col c T Ws hk i, fun i t _ => ⟨aZ_mu c T Ws i t, aZ_fwd c T Ws i t, aZ_out c T Ws i t,
    fun _ => ⟨aZ_bwd c T Ws i t, aZ_tau c T Ws i t⟩⟩, fun t ht => ?_⟩
  exact run_identity (c := c) (T := T) (Ws := Ws) ht

theorem norm_mlp_adam_outer_consistent_identity_holds : norm_mlp_adam_outer_consistent_identity := by
  intro c T hc
  exact ⟨(Programs.NormAdamExec.outerPL_star T hc).1, (Programs.NormAdamExec.outerPL_star T hc).2,
    Programs.NormAdamExec.consistent_star c T⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_t_steps_limit_identity_holds : norm_mlp_adam_t_steps_limit_identity := by
  intro c T hc hP
  have hRS := rankStable_of_pivots hc T (outerPL_star T hc).1 (outerPL_star T hc).2 hP
  exact ⟨fun t ht ε hε => norm_adam_out_limit hc hRS ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_net_avg_limit hc hRS sel hsel hf ε hε⟩

theorem norm_mlp_adam_pivots_identity_holds : norm_mlp_adam_pivots_identity := by
  intro c T hc hη hgain hzero hinj hd hd2 hdl hb0 hb1
  exact Programs.NormAdamExec.allPivots_star hc T hη hgain hzero hinj hd hd2 hdl hb0 hb1

open Programs.NormAdamExec in
theorem norm_mlp_adam_tanh_logistic_identity_holds : norm_mlp_adam_tanh_logistic_identity := by
  intro η β₁ β₂ εA εN γ T hη hγ hb0 hb1 hb2 hb2' hεA hεN
  obtain ⟨η₀, hη₀, hsmall⟩ := gain_small (reg_tanhCfg (η := η) (β₁ := β₁) (γ := γ) (ηG := 0) hb2 hb2' hεA hεN).adam
    T hγ
  refine ⟨η₀, hη₀, fun ηG hηG => ?_⟩
  intro c
  have hc : Reg c := reg_tanhCfg hb2 hb2' hεA hεN
  have hgain := hsmall ηG hηG
  have hRS := rankStable_tanhCfg T hη hb0 hb1 hb2 hb2' hεA hεN hgain
  exact ⟨hc, allPivots_tanhCfg T hη hb0 hb1 hb2 hb2' hεA hεN hgain,
    fun t ht ε hε => norm_adam_out_limit hc hRS ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_net_avg_limit hc hRS sel hsel hf ε hε⟩

theorem norm_mlp_adam_moments_executed_identity_holds : norm_mlp_adam_moments_executed_identity := by
  intro c n S₀ h₀ t
  exact Programs.NormAdam.run_moments c S₀ h₀ t

theorem norm_mlp_adam_parameters_executed_identity_holds : norm_mlp_adam_parameters_executed_identity := by
  intro c n S₀ t
  exact Programs.NormAdam.run_parameters c S₀ t

theorem norm_mlp_adam_gradient_factorization_identity_holds :
    norm_mlp_adam_gradient_factorization_identity := by
  intro c n S
  exact ⟨Programs.NormAdam.meanSquare_activation c S, Programs.NormAdam.gradient_factorization c S⟩

theorem norm_mlp_adam_gradient_is_derivative_identity_holds : norm_mlp_adam_gradient_is_derivative_identity := by
  intro c ℓ hact hℓ n S
  exact ⟨Programs.NormAdam.gradV_hasDerivAt S hℓ, Programs.NormAdam.gradW_hasDerivAt S hact hℓ,
    Programs.NormAdam.gradG_hasDerivAt S hact hℓ, fun hn hpos => Programs.NormAdam.gradU_hasDerivAt S hact hℓ hn hpos⟩

end TensorEngine
