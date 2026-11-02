/- Proofs of the generated claim statements of area BatchLimit (`TensorEngine/Generated/BatchLimit.lean`, generated
   from `tensor_engine/claims/batch_limit.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/BatchLimit/`:
   `Defs` (configuration, layout, row functions, program), `Idx` (index arithmetic), `PL` (the moments are jointly
   pseudo-Lipschitz), `Stab` (mean-square stability of the inputs, stability of the moment averages), `Congr`
   (causality of the row functions), `Net` (the executed network and batch step), `Prog` (the program's G-vars and
   moments are the executed ops), `Inv` / `InvStep` (the program IS T executed batch SGD steps), `Limit` (the
   limit theorems), `Trained` (averages of the trained quantities), `Grad` / `GradMean` (the executed backward map is
   the gradient of the mean loss), `ReluDefs` / `ReluEval` / `Relu` (the relu program as piecewise expressions and the
   relu theorems under no atom at the kinks), `ReluStab` / `ReluKinks` (stability along the frozen program, kinks at
   the horizon), `ReluFresh` / `ReluRow` / `ReluNull` / `ReluKinksOK` / `ReluNecessity` / `ReluOneStep` / `ReluWitness` /
   `ReluWitness2` / `ReluFreshLimit` (no atom at the kinks from nonzero inputs and freshness, at one step from nonzero
   inputs alone, the zero-input failure, witnesses for freshness, the last at B = 2 and T = 2, the limits without it), `TanhLogistic` (a concrete network with no remaining hypothesis). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.BatchLimit
import TensorEngine.Proofs.BatchLimit.GradMean
import TensorEngine.Proofs.BatchLimit.ReluFreshLimit

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem batch_mlp_gradient_identity_holds : batch_mlp_gradient_identity := by
  intro c ℓ hact hℓ n W U v
  exact ⟨fun i => c.stepV_gradient hℓ W U v i, fun i j => c.stepW_gradient hact hℓ W U v i j,
    fun i j => c.stepU_gradient hact hℓ W U v i j⟩

theorem batch_mlp_t_steps_executed_identity_holds : batch_mlp_t_steps_executed_identity := by
  intro c n Ws t ht
  exact ⟨c.tInv_all Ws t ht, fun b hb => c.tState_out Ws ht hb⟩

theorem batch_mlp_t_steps_free_identity_holds : batch_mlp_t_steps_free_identity := by
  intro c ha hd ⟨B, hB⟩ hl
  exact BatchLimit.Cfg.limit_free ha hd hB hl

theorem batch_mlp_t_steps_executed_free_identity_holds : batch_mlp_t_steps_executed_free_identity := by
  intro c ha hd ⟨B, hB⟩ hl t ht b hb ε hε
  exact BatchLimit.Cfg.exec_out_limit_free ha hd hB hl ht hb ε hε

theorem batch_mlp_trained_averages_identity_holds : batch_mlp_trained_averages_identity := by
  intro c ha hd ⟨B, hB⟩ hl t ht b hb φ hφ
  exact BatchLimit.Cfg.trained_avg_limit_free ha hd hB hl ht hb hφ

theorem batch_relu_mlp_t_steps_identity_holds : batch_relu_mlp_t_steps_identity := by
  intro c hact hdact hl
  refine ⟨BatchLimit.Cfg.pwFun_tPhiE hact hdact, BatchLimit.Cfg.pwFun_tPsiE hact hdact, fun hKO => ?_⟩
  obtain ⟨h1, h2, h3⟩ := BatchLimit.Cfg.relu_limit hact hdact hl hKO
  exact ⟨h1, h2, h3, fun hND => (BatchLimit.Cfg.relu_limit_of_pivots hact hdact hl hND hKO).1⟩

theorem batch_relu_trained_averages_identity_holds : batch_relu_trained_averages_identity := by
  intro c hact hdact hl hKO t ht b hb φ hφ
  exact BatchLimit.Cfg.relu_trained_avg hact hdact hl hKO ht hb hφ

theorem batch_relu_kinks_ok_identity_holds : batch_relu_kinks_ok_identity :=
  ⟨fun _ hact hdact hl hX hF hB => BatchLimit.Cfg.batch_relu_kinksOK hact hdact hl hX hF hB,
    fun _ hT _ hb h0 => BatchLimit.Cfg.not_kinksOK_of_zero_input hT hb h0,
    fun _ hND hlast => BatchLimit.Cfg.fresh_of_nonDegenerate hND hlast⟩

theorem batch_relu_mlp_t_steps_fresh_identity_holds : batch_relu_mlp_t_steps_fresh_identity :=
  fun _ hact hdact hl hX hF hB => BatchLimit.Cfg.relu_limit_fresh hact hdact hl hX hF hB

theorem batch_relu_trained_averages_fresh_identity_holds : batch_relu_trained_averages_fresh_identity := by
  intro c hact hdact hl hX hF hB t ht b hb φ hφ
  exact BatchLimit.Cfg.relu_trained_avg_fresh hact hdact hl hX hF hB ht hb hφ

theorem batch_relu_kinks_ok_one_step_identity_holds : batch_relu_kinks_ok_one_step_identity :=
  fun _ hT hact hdact hl => BatchLimit.Cfg.batch_relu_kinksOK_one_step hT hact hdact hl

theorem batch_relu_mlp_t_steps_one_step_identity_holds : batch_relu_mlp_t_steps_one_step_identity :=
  fun _ hT hact hdact hl hX => BatchLimit.Cfg.relu_limit_one_step hT hact hdact hl hX

theorem batch_relu_trained_averages_one_step_identity_holds : batch_relu_trained_averages_one_step_identity := by
  intro c hT hact hdact hl hX t ht b hb φ hφ
  exact BatchLimit.Cfg.relu_trained_avg_one_step hT hact hdact hl hX ht hb hφ

theorem batch_relu_fresh_witness_identity_holds : batch_relu_fresh_witness_identity :=
  ⟨fun dl η T hl hdl hη =>
      ⟨(BatchLimit.cfg1_fresh dl η T hl hdl hη).1, (BatchLimit.cfg1_fresh dl η T hl hdl hη).2,
        BatchLimit.cfg1_hyps dl η T hl⟩,
    BatchLimit.cfg1_two_fresh.1,
    BatchLimit.cfg1_two_fresh.2, BatchLimit.cfg1_two_bwdFresh_nonvacuous.1,
    BatchLimit.cfg1_two_bwdFresh_nonvacuous.2, BatchLimit.witCfg_fresh.1,
    BatchLimit.witCfg_fresh.2, BatchLimit.witCfg_bwdFresh_nonvacuous.1, BatchLimit.witCfg_bwdFresh_nonvacuous.2,
    BatchLimit.wit2Cfg_fresh.1, BatchLimit.wit2Cfg_fresh.2, rfl, rfl, BatchLimit.wit2Cfg_bwdFresh_nonvacuous.1,
    BatchLimit.wit2Cfg_bwdFresh_nonvacuous.2, BatchLimit.wit2Cfg_hyps⟩

theorem batch_mlp_tanh_logistic_identity_holds : batch_mlp_tanh_logistic_identity := by
  refine ⟨BatchLimit.hasDerivAt_logY, BatchLimit.lip_dlogY, ?_⟩
  intro d B E T hB X y η c t ht b hb ε hε
  exact BatchLimit.tanhLogistic_exec_out d B E T hB X y η ht hb ε hε

theorem batch_mlp_tanh_weighted_identity_holds : batch_mlp_tanh_weighted_identity := by
  refine ⟨fun c B hB σ s dl hE hle hagg hs hds =>
    ⟨fun Ws t => BatchLimit.Cfg.tState_exp hE hle hagg hs hds Ws t, ?_⟩, ?_⟩
  · intro ha hd ⟨L, hL⟩ hl t ht b hb ε hε
    exact BatchLimit.Cfg.exp_out_limit hE hle hagg hs hds ha hd hL hl ht hb ε hε
  · intro d B B' T hB hB' σ mult s ys κ X η hmap hsgn hκ hfiber hmult t ht b hb ε hε
    exact BatchLimit.tanh_weighted_out_limit hB hB' hmap hsgn hκ hfiber hmult ht hb ε hε

end TensorEngine
