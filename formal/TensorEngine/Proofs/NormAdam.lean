/- Proofs of the generated claim statements of area NormAdam (`TensorEngine/Generated/NormAdam.lean`, generated from
   `tensor_engine/claims/norm_adam.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/NormAdam/`): `Defs` / `Run` / `Moments` / `Observables` (the executed Adam run of the
   normalised network with a trained gain; its gradients are `NormNet`'s), `Construction` (the executed and ideal
   programs), `Congr` (causality), `Backward` / `Exec` (the run IS the executed program), `IdealPL` /
   `Outer` / `Consistent` (the limit outer functions), `IdealProg` / `CloseBase` / `CloseInd` (executed vs ideal),
   `RowPW` / `IdealPW` (act' a piecewise expression: the frozen ideal program is piecewise and its rows obey the LLN
   with no pivot hypothesis), `Exist` (the constructed pair is Lipschitz), `Limit` (the limit theorems), `PivDefs` /
   `Pivots` (the limit pivots are nonzero), `Tanh` / `Sigmoid` (tanh, sigmoid with the logistic loss), `Eps0`
   (ε_norm ≥ 0 through clipped programs), `AdamLimit` / `ReluPos` / `ReluPiv` / `ReluNull` / `ReluLimit` (relu: the
   no-atom hypothesis is a theorem, for every program scale, so the relu limits hold at ε_norm > 0 and ε_norm ≥ 0). -/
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
  intro c T e ha hε he hde
  have hc : RegA c := regA_ofNet ha hε
  exact ⟨(outerPL_star hc he hde T).1, (outerPL_star hc he hde T).2, consistent_star c T⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_pw_limit_identity_holds : norm_mlp_adam_pw_limit_identity := by
  intro c T e ha hb he hde hN hk
  exact ⟨fun t ht ε hε => norm_adam_pw_out_limit ha hb he hde hN hk ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_pw_net_avg_limit ha hb he hde hN hk sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_t_steps_limit_identity_holds : norm_mlp_adam_t_steps_limit_identity := by
  intro c T ha hb hd hN
  exact ⟨fun t ht ε hε => norm_adam_out_limit ha hb hd hN ht ε hε,
    fun sel hsel f L hf ε hε => norm_adam_net_avg_limit ha hb hd hN sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_pivots_identity_holds : norm_mlp_adam_pivots_identity := by
  intro c T ha hε hη hγ hinj hd hd2 hdl hb0 hb1
  exact allPivots_star (reg_ofNet_iff.2 ⟨ha, hε⟩) T hη hγ hinj hd hd2 hdl hb0 hb1

open Programs.NormAdamExec in
theorem norm_mlp_adam_tanh_logistic_identity_holds : norm_mlp_adam_tanh_logistic_identity := by
  intro η β₁ β₂ εA εN γ ηG T hb2 hb2' hεA c
  exact ⟨Programs.AdamMlp.reg_tanhCfg hb2 hb2' hεA,
    fun hεN hη hγ hb0 hb1 => allPivots_tanhCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_sigmoid_logistic_identity_holds : norm_mlp_adam_sigmoid_logistic_identity := by
  intro η β₁ β₂ εA εN γ ηG T hb2 hb2' hεA c
  exact ⟨(reg_sigmoidCfg (η := η) (β₁ := β₁) (εN := 1) (γ := γ) (ηG := ηG) hb2 hb2' hεA one_pos).adam,
    fun hεN hη hγ hb0 hb1 => allPivots_sigmoidCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_pw_eps0_limit_identity_holds : norm_mlp_adam_pw_eps0_limit_identity := by
  intro c T e hc hb he hde hε hact hk
  obtain ⟨δ₀, hδ₀, h⟩ := norm_adam_pw_eps0_limit hc hb he hde hε hact T hk
  refine ⟨δ₀, hδ₀, fun δ hδ hδδ₀ => ?_⟩
  obtain ⟨hμ, hbad, hout, havg⟩ := h δ hδ hδδ₀
  exact ⟨hμ, hbad, fun t ht ε hε => hout t ht ε hε, fun sel hsel f L hf ε hε => havg sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_eps0_limit_identity_holds : norm_mlp_adam_eps0_limit_identity := by
  intro c T hc hb hd hε hact
  obtain ⟨δ₀, hδ₀, h⟩ := norm_adam_eps0_limit hc hb hd hε hact T
  refine ⟨δ₀, hδ₀, fun δ hδ hδδ₀ => ?_⟩
  obtain ⟨hμ, hbad, hout, havg⟩ := h δ hδ hδδ₀
  exact ⟨hμ, hbad, fun t ht ε hε => hout t ht ε hε, fun sel hsel f L hf ε hε => havg sel hsel hf ε hε⟩

theorem norm_mlp_adam_tanh_eps0_identity_holds : norm_mlp_adam_tanh_eps0_identity := by
  intro η β₁ β₂ εA εN γ ηG T hb2 hb2' hεA c
  exact Programs.NormAdamExec.tanh_eps0_hyps hb2 hb2' hεA

open Programs.NormAdamExec in
theorem norm_mlp_adam_relu_null_top_identity_holds : norm_mlp_adam_relu_null_top_identity := by
  intro p T hp hact hdact hne hη hγ hβ0 hβ1
  exact norm_adam_relu_nullTop p T hp hact hdact hne hη hγ hβ0 hβ1

open Programs.NormAdamExec in
theorem norm_mlp_adam_relu_limit_identity_holds : norm_mlp_adam_relu_limit_identity := by
  intro c T hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hεN
  obtain ⟨hout, havg⟩ := norm_adam_relu_limit c T hact hdact hdl hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hne hεN
  exact ⟨fun t ht ε hε => hout t ht ε hε, fun sel hsel f L hf ε hε => havg sel hsel hf ε hε⟩

open Programs.NormAdamExec in
theorem norm_mlp_adam_relu_eps0_limit_identity_holds : norm_mlp_adam_relu_eps0_limit_identity := by
  intro c T hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hεN
  obtain ⟨δ₀, hδ₀, h⟩ := norm_adam_relu_eps0_limit c T hact hdact hdl hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hne hεN
  refine ⟨δ₀, hδ₀, fun δ hδ hδδ₀ => ?_⟩
  obtain ⟨hμ, hbad, hout, havg⟩ := h δ hδ hδδ₀
  exact ⟨hμ, hbad, fun t ht ε hε => hout t ht ε hε, fun sel hsel f L hf ε hε => havg sel hsel hf ε hε⟩

theorem norm_mlp_adam_relu_logistic_identity_holds : norm_mlp_adam_relu_logistic_identity := by
  intro η β₁ β₂ εA εN γ ηG c
  exact Programs.NormAdamExec.reluCfg_hyps η β₁ β₂ εA εN γ ηG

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

theorem entry_norm_pw_avg_limit_identity_holds : entry_norm_pw_avg_limit_identity := by
  intro c p
  letI : Programs.AdamMlp.Plan c.adam := p
  intro T e hc hb he hde hk D sel hsel f L hf
  exact Programs.NormAdamExec.prog_pw_avg_limit hc hb he hde hk sel hsel hf

end TensorEngine
