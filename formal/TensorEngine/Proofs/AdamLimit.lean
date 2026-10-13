/- Proofs of the generated claim statements of area AdamLimit (`TensorEngine/Generated/AdamLimit.lean`, generated
   from `tensor_engine/claims/adam_limit.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/Programs/Adam/`): `Defs` (configuration, Adam's update `adS`, layout, row functions, executed
   and ideal events, the executed Adam run), `Congr` (causality), `Exec` (the run IS the executed program),
   `AdamMap` (adS bounded and Lipschitz), `IdealPL` (pseudo-Lipschitz calculus; the ideal program is NETSOR⊤+),
   `Prob` / `VecClose` / `OuterClose` (convergence in probability, mean-square closeness, outer averages),
   `MomLLN` (LLN with empirical moments), `ThetaCongr` / `OuterDefs` / `Consistent` (the limit outer functions),
   `IdealProg` (the ideal program at width n, LLN for its rows), `CloseBase` / `CloseInd` (executed vs ideal:
   induction over the steps), `Limit` (the limit theorems), `Rank` (RankStableG from the transposed pivots), `Pivots` (the transposed
   pivots are nonzero), `TanhAdam` (tanh with the logistic loss). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamLimit
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Programs.Adam.TanhAdam
import TensorEngine.Proofs.Programs.InProb.Bridge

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
  intro c T hc
  exact ⟨(Programs.AdamMlp.outerPL_star T hc).1, (Programs.AdamMlp.outerPL_star T hc).2,
    Programs.AdamMlp.consistent_star c T⟩

theorem adam_mlp_t_steps_limit_identity_holds : adam_mlp_t_steps_limit_identity := by
  intro c T hc hP
  have hRS := Programs.AdamMlp.rankStable_of_pivots hc T (Programs.AdamMlp.outerPL_star T hc).1
    (Programs.AdamMlp.outerPL_star T hc).2 hP
  refine ⟨fun t ht ε hε => Programs.AdamMlp.adam_out_limit hc hRS ht ε hε,
    fun sel hsel f L hf ε hε => Programs.AdamMlp.adam_net_avg_limit hc hRS sel hsel hf ε hε⟩

theorem adam_transposed_pivots_identity_holds : adam_transposed_pivots_identity := by
  intro c T hc hη hinj hd hd2 hdl hb0 hb1
  exact Programs.AdamMlp.pivot_bI_star hc hη hinj hd hd2 hdl hb0 hb1

theorem adam_mlp_tanh_logistic_identity_holds : adam_mlp_tanh_logistic_identity := by
  intro η β₁ β₂ e0 T hη hb0 hb1 hb2 hb2' he c
  exact ⟨Programs.AdamMlp.reg_tanhCfg hb2 hb2' he, Programs.AdamMlp.pivots_tanhCfg T hη hb0 hb1 hb2 hb2' he,
    fun t ht ε hε => Programs.AdamMlp.tanh_adam_out_limit T hη hb0 hb1 hb2 hb2' he ht ε hε,
    fun sel hsel f L hf ε hε => Programs.AdamMlp.tanh_adam_avg_limit T hη hb0 hb1 hb2 hb2' he sel hsel hf ε hε⟩

end TensorEngine
