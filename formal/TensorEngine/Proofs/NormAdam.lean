/- Proofs of the generated claim statements of area NormAdam (`TensorEngine/Generated/NormAdam.lean`, generated from
   `tensor_engine/claims/norm_adam.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/NormAdam/`): `Defs` / `Run` / `Moments` / `Observables` (the executed Adam run of the
   normalised network with a trained gain; its gradients are `NormNet`'s), `Construction` (the executed and ideal
   programs), `Congr` (causality), `Backward` / `Exec` (the run IS the executed program), `IdealPL` /
   `Outer` / `Consistent` (the limit outer functions), `IdealProg` / `CloseBase` / `CloseInd` (executed vs ideal),
   `Limit` (the limit theorems), `Rank` / `Pivots` (RankStableG from nonzero pivots, discharged), `Tanh` /
   `Sigmoid` (tanh, sigmoid with the logistic loss), `Eps0` (ε_norm ≥ 0 through clipped programs). -/
import TensorEngine.Generated.NormAdam

namespace TensorEngine

open Programs.NormAdamExec in
theorem norm_mlp_adam_t_steps_executed_identity_holds : norm_mlp_adam_t_steps_executed_identity := by
  intro c T n Ws
  refine ⟨fun k hk i => aA_col c T Ws hk i, fun i t _ => ⟨aZ_mu c T Ws i t, aZ_fwd c T Ws i t, aZ_out c T Ws i t,
    fun _ => ⟨aZ_bwd c T Ws i t, aZ_tau c T Ws i t⟩⟩, fun t ht => ?_⟩
  exact run_identity (scaleOK_ofNet T Ws c) ht

open Programs.NormAdamExec in
theorem norm_mlp_adam_outer_consistent_identity_holds : norm_mlp_adam_outer_consistent_identity := by
  intro c T ha hε
  have hc : Reg c := reg_ofNet_iff.2 ⟨ha, hε⟩
  exact ⟨(outerPL_star T hc).1, (outerPL_star T hc).2, consistent_star c T⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_t_steps_limit_identity_holds : norm_mlp_adam_t_steps_limit_identity := by
  intro c T ha hε hP
  have hc : Reg c := reg_ofNet_iff.2 ⟨ha, hε⟩
  have hRS := rankStable_of_pivots hc T (outerPL_star T hc).1 (outerPL_star T hc).2 hP
  exact ⟨fun t ht ε hε => norm_adam_out_limit hc hRS ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_net_avg_limit hc hRS sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_pivots_identity_holds : norm_mlp_adam_pivots_identity := by
  intro c T ha hε hη hγ hinj hd hd2 hdl hb0 hb1
  exact allPivots_star (reg_ofNet_iff.2 ⟨ha, hε⟩) T hη hγ hinj hd hd2 hdl hb0 hb1

open Programs.NormAdamExec in
theorem norm_mlp_adam_tanh_logistic_identity_holds : norm_mlp_adam_tanh_logistic_identity := by
  intro η β₁ β₂ εA εN γ ηG T hη hγ hb0 hb1 hb2 hb2' hεA hεN c
  have hc : Reg c := reg_tanhCfg hb2 hb2' hεA hεN
  have hRS := rankStable_tanhCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN
  exact ⟨hc.adam, allPivots_tanhCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN,
    fun t ht ε hε => norm_adam_out_limit hc hRS ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_net_avg_limit hc hRS sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_sigmoid_logistic_identity_holds : norm_mlp_adam_sigmoid_logistic_identity := by
  intro η β₁ β₂ εA εN γ ηG T hη hγ hb0 hb1 hb2 hb2' hεA hεN c
  have hc : Reg c := reg_sigmoidCfg hb2 hb2' hεA hεN
  have hRS := rankStable_sigmoidCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN
  exact ⟨hc.adam, allPivots_sigmoidCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN,
    fun t ht ε hε => norm_adam_out_limit hc hRS ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_net_avg_limit hc hRS sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_eps0_limit_identity_holds : norm_mlp_adam_eps0_limit_identity := by
  intro c T hc hε hact hP
  obtain ⟨δ₀, hδ₀, h⟩ := norm_adam_eps0_limit hc hε hact T hP
  refine ⟨δ₀, hδ₀, fun δ hδ hδδ₀ => ?_⟩
  obtain ⟨hμ, hbad, hout, havg⟩ := h δ hδ hδδ₀
  exact ⟨hμ, hbad, fun t ht ε hε => hout t ht ε hε, fun sel hsel f L hf ε hε => havg sel hsel hf ε hε⟩

theorem norm_mlp_adam_eps0_pivots_identity_holds : norm_mlp_adam_eps0_pivots_identity := by
  intro c T hc hε hη hγ hinj hd hd2 hdl hb0 hb1
  exact Programs.NormAdamExec.allPivots_clip hc hε T hη hγ hinj hd hd2 hdl hb0 hb1

theorem norm_mlp_adam_tanh_eps0_identity_holds : norm_mlp_adam_tanh_eps0_identity := by
  intro η β₁ β₂ εA εN γ ηG T hη hγ hb0 hb1 hb2 hb2' hεA hεN c
  obtain ⟨hc, hact, hP⟩ := Programs.NormAdamExec.tanh_eps0_hyps (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN
  exact norm_mlp_adam_eps0_limit_identity_holds c T hc hεN hact hP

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

end TensorEngine
