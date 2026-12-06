/- Proofs of the generated claim statements of area AdamLimit (`TensorEngine/Generated/AdamLimit.lean`, generated
   from `tensor_engine/claims/adam_limit.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/Programs/Adam/`): `Defs` (configuration, Adam's update `adS`, layout, row functions, executed
   and ideal events, the executed Adam run), `Congr` (causality), `Exec` (the run IS the executed program),
   `AdamMap` (adS bounded and Lipschitz), `IdealPL` (pseudo-Lipschitz calculus; the ideal program is NETSOR⊤+),
   `Prob` / `VecClose` / `OuterClose` (convergence in probability, mean-square closeness, outer averages),
   `ThetaCongr` / `OuterDefs` / `Consistent` (the limit outer functions),
   `IdealProg` (the frozen ideal program at width n), `RowPW` / `IdealPW` (act' a piecewise expression: the frozen
   ideal program is piecewise and its rows obey the LLN with no pivot hypothesis), `Exist` (the constructed pair is
   Lipschitz), `CloseBase` / `CloseInd` (executed vs ideal: induction over the steps), `Limit` (the limit theorems),
   `Pivots` (the transposed pivots are nonzero), `TanhAdam` (tanh with the logistic loss), `Eps0` / `Eps0Pos` /
   `Eps0Limit` (Adam at ε = 0: the sign update, the first forward pivot, no limit in probability), `Eps0SignDefs` /
   `Eps0SignProg` / `Eps0SignStab` / `Eps0SignLimit` (one ε = 0 step at ℓ'(0) ≠ 0: the sign program, its kinks, its
   stability, the limit). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamLimit
import TensorEngine.Proofs.Programs.Adam.Eps0Limit
import TensorEngine.Proofs.Programs.Adam.Eps0SignLimit

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem adam_map_bounded_lipschitz_identity_holds : adam_map_bounded_lipschitz_identity := by
  intro c h1 h2 hε t
  exact ⟨Programs.AdamMlp.adS_bound h1 h2 hε t, Programs.AdamMlp.adS_lip h1 h2 hε t⟩

theorem adam_mlp_t_steps_executed_identity_holds : adam_mlp_t_steps_executed_identity := by
  intro c T n Ws
  refine ⟨fun k hk i => Programs.AdamMlp.aA_col c T Ws hk i, fun i t => ⟨Programs.AdamMlp.aZ_fwd c T Ws i t,
    Programs.AdamMlp.aZ_out c T Ws i t, Programs.AdamMlp.aZ_bwd c T Ws i t⟩, fun t ht => ?_⟩
  exact Programs.AdamMlp.run_identity (c := c) (T := T) (Ws := Ws) ht

theorem adam_outer_consistent_identity_holds : adam_outer_consistent_identity := by
  intro c T e hc he hde
  exact ⟨(Programs.AdamMlp.outerPL_star hc he hde T).1, (Programs.AdamMlp.outerPL_star hc he hde T).2,
    Programs.AdamMlp.consistent_star c T⟩

theorem adam_mlp_pw_limit_identity_holds : adam_mlp_pw_limit_identity := by
  intro c T e hc hb he hde hk
  exact ⟨fun t ht ε hε => Programs.AdamMlp.adam_pw_out_limit hc hb he hde hk ht ε hε,
    fun sel hsel f L hf ε hε => Programs.AdamMlp.adam_pw_net_avg_limit hc hb he hde hk sel hsel hf ε hε⟩

theorem adam_mlp_t_steps_limit_identity_holds : adam_mlp_t_steps_limit_identity := by
  intro c T hc hb hd
  exact ⟨fun t ht ε hε => Programs.AdamMlp.adam_out_limit hc hb hd ht ε hε,
    fun sel hsel f L hf ε hε => Programs.AdamMlp.adam_net_avg_limit hc hb hd sel hsel hf ε hε⟩

theorem adam_transposed_pivots_identity_holds : adam_transposed_pivots_identity := by
  intro c T hc hη hinj hd hd2 hdl hb0 hb1
  exact Programs.AdamMlp.pivot_bI_star hc hη hinj hd hd2 hdl hb0 hb1

theorem adam_mlp_tanh_logistic_identity_holds : adam_mlp_tanh_logistic_identity := by
  intro η β₁ β₂ e0 T hb2 hb2' he c
  exact ⟨Programs.AdamMlp.reg_tanhCfg hb2 hb2' he, fun hη hb0 hb1 => Programs.AdamMlp.pivots_tanhCfg T hη hb0 hb1 hb2 hb2' he⟩

theorem adam_eps0_sign_step_identity_holds : adam_eps0_sign_step_identity := by
  intro η β₁ β₂ ε hβ₁ hβ₂ c n θ i
  refine ⟨Programs.AdamMlp.run_one_v (c := c) hβ₁ hβ₂ θ i, ?_⟩
  rintro rfl
  exact Programs.AdamMlp.run_one_v_eps0 (η := η) hβ₁ hβ₂ θ i

theorem adam_eps0_degenerate_no_limit_identity_holds : adam_eps0_degenerate_no_limit_identity := by
  intro η β₁ β₂ c sel f
  exact ⟨Programs.AdamMlp.pl_eps0Test,
    fun hη hβ₁ hβ₂ L h => Programs.AdamMlp.eps0_no_limit_matsLaw hη hβ₁ hβ₂ L h,
    fun hβ₂ hβ₂' e he => Programs.AdamMlp.eps0_pos_limit_matsLaw hβ₂ hβ₂' he,
    fun hβ₁ hβ₂ n θ => Programs.AdamMlp.eps0Avg_tendsto hβ₁ hβ₂ θ⟩

theorem adam_eps0_network_law_identity_holds : adam_eps0_network_law_identity := by
  intro η β₁ β₂ c sel f
  exact ⟨fun hη hβ₁ hβ₂ L h => Programs.AdamMlp.eps0_no_limit_netLaw hη hβ₁ hβ₂ L h,
    fun hβ₂ hβ₂' e he => Programs.AdamMlp.eps0_pos_limit_netLaw hβ₂ hβ₂' he,
    fun hη hβ₁ hβ₂ => Programs.AdamMlp.eps0_test_sign hη hβ₁ hβ₂⟩

theorem adam_eps0_one_step_limit_identity_holds : adam_eps0_one_step_limit_identity := by
  refine ⟨fun c hc => ?_, fun η β₁ β₂ hβ₁ hβ₂ => Programs.AdamMlp.sgReg_tanh_logistic hβ₁ hβ₂⟩
  obtain ⟨h1, h2⟩ := Programs.AdamMlp.adam_eps0_one_step_limit hc
  obtain ⟨h3, h4⟩ := Programs.AdamMlp.adam_eps0_one_step_limit_netLaw hc
  exact ⟨h1, h2, h3, h4, Programs.AdamMlp.sg_f0 hc, fun t ht => Programs.AdamMlp.sgM_out hc ht⟩

theorem entry_mlp_pw_avg_limit_identity_holds : entry_mlp_pw_avg_limit_identity := by
  intro c p
  letI : Programs.AdamMlp.Plan c := p
  intro T e hc hb he hde hk D sel hsel f L hf
  exact Programs.AdamMlp.entry_pw_avg_limit hc hb he hde hk sel hsel hf

end TensorEngine
