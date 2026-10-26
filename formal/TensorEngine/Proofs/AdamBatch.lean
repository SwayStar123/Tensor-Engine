/- Proofs of the generated claim statements of area AdamBatch (`TensorEngine/Generated/AdamBatch.lean`, generated
   from `tensor_engine/claims/adam_batch.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/AdamBatch/`): `Net` (the batch network and its batch-mean gradients), `Defs` (configuration,
   layout, row functions, executed and ideal events, the executed Adam run), `Layout` (slots, instructions),
   `Congr` (causality), `Exec` (the run IS the executed program), `Grad` (the gradients are those of the batch-mean
   loss), `IdealPL` (pseudo-Lipschitz calculus; the ideal program is NETSOR⊤+), `OuterDefs` (the outer forms, regular),
   `Consistent` (the limit outer functions), `IdealProg` (the ideal program at width n, LLN for its rows),
   `CloseBase` / `CloseInd` (executed vs ideal: induction over the steps), `Limit` (the limit theorems), `Rank`
   (RankStableG from the transposed pivots). They generalize `Proofs/Programs/Adam/` (batch 1) to B inputs per step. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamBatch
import TensorEngine.Proofs.AdamBatch.DiagThm
import TensorEngine.Proofs.AdamBatch.GramThm

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem adam_batch_tanh_weighted_identity_holds : adam_batch_tanh_weighted_identity := by
  intro d B B' hB hB' σ mult ys xs η β₁ β₂ e0 hmap hfiber n S t
  exact Programs.AdamBatch.tanh_weighted_run_eq hB hB' σ mult ys xs η β₁ β₂ e0 hmap hfiber S t

theorem adam_batch_tanh_weighted_limit_identity_holds : adam_batch_tanh_weighted_limit_identity := by
  refine ⟨?_, Programs.AdamBatch.weighted_witness⟩
  intro d B B' hB hB' σ mult ys xs η β₁ β₂ e0 T hmap hfiber hmult hys hb2 hb2' he hη hb0 hb1 hx c ce
  refine ⟨fun t ht b hb => Programs.AdamBatch.sep_pivots_weightedTanhCfg T hys
      (fun u hu => Programs.AdamBatch.weight_ne_zero hB hB' (hmult u hu)) hb2 hb2' he hη hb0 hb1 hx t ht b hb,
    fun t ht b hb => Programs.AdamBatch.weighted_out_limit hB hB' T hmap hfiber hmult hys hb2 hb2' he hη hb0 hb1 hx
      ht hb,
    fun sel hsel hselB f L hf => Programs.AdamBatch.weighted_avg_limit hB hB' T hmap hfiber hmult hys hb2 hb2' he hη
      hb0 hb1 hx sel hsel hselB hf⟩

theorem adam_batch_gradient_identity_holds : adam_batch_gradient_identity := by
  intro d n B act dact xs ℓ dl hact hℓ W U v
  exact ⟨fun i => Programs.AdamBatch.gradV_hasDerivAt B xs hℓ W U v i,
    fun i j => Programs.AdamBatch.gradW_hasDerivAt hact B xs hℓ W U v i j,
    fun i j => Programs.AdamBatch.gradU_hasDerivAt hact B xs hℓ W U v i j⟩

theorem adam_batch_executed_identity_holds : adam_batch_executed_identity := by
  intro d c T n Ws
  refine ⟨fun k hk i => Programs.AdamBatch.aA_col c T Ws hk i, fun i t b hb =>
    ⟨Programs.AdamBatch.aZ_fwd c T Ws i hb, Programs.AdamBatch.aZ_out c T Ws i hb,
      Programs.AdamBatch.aZ_bwd c T Ws i hb⟩, fun t ht => ?_⟩
  exact Programs.AdamBatch.run_identity (c := c) (T := T) (Ws := Ws) ht

theorem adam_batch_outer_consistent_identity_holds : adam_batch_outer_consistent_identity := by
  intro d c T hc
  exact ⟨(Programs.AdamBatch.outerPL_star T hc).1, (Programs.AdamBatch.outerPL_star T hc).2,
    Programs.AdamBatch.consistent_star c T⟩

theorem adam_batch_limit_identity_holds : adam_batch_limit_identity := by
  intro d c T hc hP
  have hRS := Programs.AdamBatch.rankStable_of_pivots hc T (Programs.AdamBatch.outerPL_star T hc).1
    (Programs.AdamBatch.outerPL_star T hc).2 hP
  exact ⟨fun t ht b hb ε hε => Programs.AdamBatch.adam_out_limit hc hRS ht hb ε hε,
    fun sel hsel hselB f L hf ε hε => Programs.AdamBatch.adam_net_avg_limit hc hRS sel hsel hselB hf ε hε⟩

theorem adam_batch_pivots_identity_holds : adam_batch_pivots_identity := by
  intro d c T hc hd2 hdl hfwd
  exact Programs.AdamBatch.pivot_bI_of_fwd hc (Programs.AdamBatch.outerPL_star T hc).1
    (Programs.AdamBatch.outerPL_star T hc).2 hd2 hdl hfwd

theorem adam_batch_tanh_logistic_identity_holds : adam_batch_tanh_logistic_identity := by
  intro d B hB ys xs η β₁ β₂ e0 T hys hb2 hb2' he c
  have hreg := Programs.AdamBatch.reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hb2 hb2' he
  refine ⟨hreg, fun hfwd => ?_⟩
  have hRS := Programs.AdamBatch.rankStable_tanhCfg T hys hb2 hb2' he hfwd
  refine ⟨Programs.AdamBatch.pivots_tanhCfg T hys hb2 hb2' he hfwd,
    fun t ht b hb ε hε => Programs.AdamBatch.adam_out_limit hreg hRS ht hb ε hε,
    fun sel hsel hselB f L hf ε hε => Programs.AdamBatch.adam_net_avg_limit hreg hRS sel hsel hselB hf ε hε⟩

theorem adam_batch_diag_pivots_identity_holds : adam_batch_diag_pivots_identity := by
  intro d c T hc hdiag hη hinj hd hd2 hdl hb0 hb1 t ht b hb
  obtain ⟨σ, lam, hD⟩ := Programs.AdamBatch.DiagInputs.data (c := c) hdiag
  exact Programs.AdamBatch.diag_pivots hD hc (Programs.AdamBatch.outerPL_star T hc).1
    (Programs.AdamBatch.outerPL_star T hc).2 hη hinj hd hd2 hdl hb0 hb1 t ht b hb

theorem adam_batch_tanh_diag_identity_holds : adam_batch_tanh_diag_identity := by
  intro d B hB ys xs η β₁ β₂ e0 T hys hη hb0 hb1 hb2 hb2' he c hdiag
  have hreg := Programs.AdamBatch.reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hb2 hb2' he
  have hp := Programs.AdamBatch.diag_pivots_tanhCfg T hys hb2 hb2' he hη hb0 hb1 hdiag
  have hRS := Programs.AdamBatch.rankStable_of_pivots hreg T (Programs.AdamBatch.outerPL_star T hreg).1
    (Programs.AdamBatch.outerPL_star T hreg).2 (fun t ht b hb => (hp t ht b hb).2)
  exact ⟨hreg, fun t ht b hb => hp t ht b hb,
    fun t ht b hb ε hε => Programs.AdamBatch.adam_out_limit hreg hRS ht hb ε hε,
    fun sel hsel hselB f L hf ε hε => Programs.AdamBatch.adam_net_avg_limit hreg hRS sel hsel hselB hf ε hε⟩

theorem adam_batch_gram_pivots_identity_holds : adam_batch_gram_pivots_identity := by
  intro d c T hc hK hact hd hdn hd2 hdl hb0 hb1 t ht b hb
  exact Programs.AdamBatch.gram_pivots hc (Programs.AdamBatch.outerPL_star T hc).1
    (Programs.AdamBatch.outerPL_star T hc).2 hK hact hd hdn hd2 hdl hb0 hb1 t ht b hb

theorem adam_batch_sep_pivots_identity_holds : adam_batch_sep_pivots_identity := by
  intro d c T hc hsep hact hd hdn hd2 hdl hb0 hb1 t ht b hb
  exact Programs.AdamBatch.sep_pivots hc (Programs.AdamBatch.outerPL_star T hc).1
    (Programs.AdamBatch.outerPL_star T hc).2 hsep hact hd hdn hd2 hdl hb0 hb1 t ht b hb

theorem adam_batch_tanh_dependent_identity_holds : adam_batch_tanh_dependent_identity := by
  refine ⟨?_, Programs.AdamBatch.dep_witness⟩
  intro d B hB ys xs η β₁ β₂ e0 T hys hη hb0 hb1 hb2 hb2' he hx c
  have hreg := Programs.AdamBatch.reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hb2 hb2' he
  have hp := Programs.AdamBatch.sep_pivots_tanhCfg (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) T hys hb2 hb2'
    he hη hb0 hb1 hx
  have hRS := Programs.AdamBatch.rankStable_of_pivots hreg T (Programs.AdamBatch.outerPL_star T hreg).1
    (Programs.AdamBatch.outerPL_star T hreg).2 (fun t ht b hb => (hp t ht b hb).2)
  exact ⟨hreg, fun t ht b hb => hp t ht b hb,
    fun t ht b hb ε hε => Programs.AdamBatch.adam_out_limit hreg hRS ht hb ε hε,
    fun sel hsel hselB f L hf ε hε => Programs.AdamBatch.adam_net_avg_limit hreg hRS sel hsel hselB hf ε hε⟩

theorem adam_batch_dedup_identity_holds : adam_batch_dedup_identity := by
  intro d c c' σ h
  exact ⟨fun {n} S0 t => h.run_eq S0 t, fun hle T t b L hb hL => h.toConst hle T t hb hL,
    fun hle T t F L hL => h.observable_toConst hle T t F hL⟩

theorem adam_batch_dedup_quantities_identity_holds : adam_batch_dedup_quantities_identity := by
  intro d n c c' σ h S b hb hdl k i
  exact h.netQState_eq S hb hdl k i

theorem adam_batch_tanh_repeated_identity_holds : adam_batch_tanh_repeated_identity := by
  refine ⟨?_, Programs.AdamBatch.dep_witness.1⟩
  intro d B' m hm hB' ys xs η β₁ β₂ e0 T hys hb2 hb2' he hη hb0 hb1 hx t ht b hb
  exact Programs.AdamBatch.tanh_repeat_out_limit hm hB' T hys hb2 hb2' he hη hb0 hb1 hx ht hb

theorem adam_batch_tanh_repeated_avg_identity_holds : adam_batch_tanh_repeated_avg_identity := by
  intro d B' m hm hB' ys xs η β₁ β₂ e0 T hys hb2 hb2' he hη hb0 hb1 hx D sel hsel hselB f L hf
  exact Programs.AdamBatch.tanh_repeat_avg_limit hm hB' T hys hb2 hb2' he hη hb0 hb1 hx sel hsel hselB hf

end TensorEngine
