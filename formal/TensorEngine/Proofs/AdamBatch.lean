/- Proofs of the generated claim statements of area AdamBatch (`TensorEngine/Generated/AdamBatch.lean`, generated
   from `tensor_engine/claims/adam_batch.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/AdamBatch/`): `Net` (the batch network and its batch-mean gradients), `Defs` (configuration,
   layout, row functions, executed and ideal events, the executed Adam run), `Layout` (slots, instructions),
   `Congr` (causality), `Exec` (the run IS the executed program), `Grad` (the gradients are those of the batch-mean
   loss), `IdealPL` (pseudo-Lipschitz calculus; the ideal program is NETSOR⊤+), `OuterDefs` (the outer forms, regular),
   `Consistent` (the limit outer functions), `IdealProg` (the frozen ideal program at width n), `RowPW` / `IdealPW`
   (act' a piecewise expression: the frozen ideal program is piecewise and its rows obey the LLN with no rank
   hypothesis), `Exist` (the constructed pair is Lipschitz), `CloseBase` / `CloseInd` (executed vs ideal: induction
   over the steps), `Limit` (the limit theorems), `Pivots` and the pivot files (the limit pivots of the moment-reading ideal program). They generalize
   `Proofs/Programs/Adam/` (batch 1) to B inputs per step. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamBatch
import TensorEngine.Proofs.AdamBatch.DiagThm
import TensorEngine.Proofs.AdamBatch.GramThm

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- The ℓ' condition at the stated limit outputs is the one the pivot theorems read (`fLim_eq`). -/
lemma dl_fLim {d : ℕ} {c : Programs.AdamBatch.Cfg d} {T : ℕ} (hc : Programs.AdamBatch.Reg c)
    (hdl : ∀ t ≤ T, ∀ b < c.B, c.dl b (∫ ξ, Programs.AdamBatch.vv c
      (Programs.AdamBatch.uStar c T (Programs.AdamBatch.Fstar c T) (Programs.AdamBatch.Gstar c T) ξ)
      (Programs.AdamBatch.zStar c T (Programs.AdamBatch.Fstar c T) (Programs.AdamBatch.Gstar c T) ξ) t
      * c.act (Programs.AdamBatch.h2 c
        (Programs.AdamBatch.uStar c T (Programs.AdamBatch.Fstar c T) (Programs.AdamBatch.Gstar c T) ξ)
        (Programs.AdamBatch.zStar c T (Programs.AdamBatch.Fstar c T) (Programs.AdamBatch.Gstar c T) ξ) t b)
      ∂(Programs.stdPi (Programs.AdamBatch.K c.B d T))) ≠ 0) :
    ∀ t ≤ T, ∀ b < c.B, c.dl b (Programs.AdamBatch.fLim c T (Programs.AdamBatch.Fstar c T)
      (Programs.AdamBatch.Gstar c T) t b) ≠ 0 := fun t ht b hb => by
  rw [Programs.AdamBatch.fLim_eq hc (hc.outerPL_star T).1
    (hc.outerPL_star T).2 ht hb]
  exact hdl t ht b hb

theorem adam_batch_tanh_weighted_identity_holds : adam_batch_tanh_weighted_identity := by
  intro d B B' hB hB' σ mult s ys κ xs η β₁ β₂ e0 hmap hsgn hκ hfiber n S t
  exact Programs.AdamBatch.tanh_weighted_run_eq hB hB' σ mult s ys κ xs η β₁ β₂ e0 hmap hsgn hκ hfiber S t

theorem adam_batch_tanh_weighted_limit_identity_holds : adam_batch_tanh_weighted_limit_identity := by
  refine ⟨?_, Programs.GenX.signed_fibers_witness⟩
  intro d B B' hB hB' σ mult s ys κ xs η β₁ β₂ e0 T hmap hsgn hκ hfiber hmult hb2 hb2' he c ce D sel hsel hselB f L hf
  exact Programs.AdamBatch.weighted_avg_limit hB hB' T hmap hsgn hκ hfiber hmult hb2 hb2' he sel hsel hselB hf

theorem adam_batch_cancel_pivot_zero_identity_holds : adam_batch_cancel_pivot_zero_identity := by
  have neg : ∀ {d : ℕ} (c : Programs.AdamBatch.Cfg d) (T : ℕ), Programs.AdamBatch.Reg c → ∀ b < c.B, c.dl b 0 = 0 →
      ¬ Programs.AdamBatch.pPiv c T (Programs.AdamBatch.Fstar c T) (Programs.AdamBatch.Gstar c T)
        (Programs.AdamBatch.bI c.B d 0 b) := fun c T hc b hb h0 =>
    Programs.AdamBatch.bI0_pivot_zero hc (hc.outerPL_star T).1
      (hc.outerPL_star T).2 hb h0
  refine ⟨fun c T hc b hb => ⟨?_, fun h0 => not_not.1 (neg c T hc b hb h0)⟩, ?_, ?_, ?_, ?_, ?_⟩
  · exact (Programs.AdamBatch.fLim_eq hc (hc.outerPL_star T).1 (hc.outerPL_star T).2 (Nat.zero_le T) hb).symm.trans
      (Programs.AdamBatch.mom_out0 hc (hc.outerPL_star T).1
        (hc.outerPL_star T).2 hb (by simp [Programs.AdamBatch.oI, Programs.AdamBatch.bI]))
  · intro d B B' hB hB' σ s ys xs η β₁ β₂ e0 hmap hsgn hb2 hb2' he
    have hreg := Programs.AdamBatch.reg_aggTanhCfg (B := B) hB' σ s ys xs (η := η) (β₁ := β₁) hb2 hb2' he
    exact ⟨Programs.AdamBatch.dedup_tanh_agg hB hB' σ s ys xs η β₁ β₂ e0 hmap hsgn, hreg, fun u hu hcan T =>
      not_not.1 (neg _ T hreg u hu (Programs.AdamBatch.aggTanhCfg_dl_zero hB' σ s ys xs η β₁ β₂ e0 hcan))⟩
  · refine ⟨Programs.AdamBatch.dep_witness.1 2, fun η β₁ β₂ e0 T hb2 hb2' he => ?_⟩
    have hsgn : ∀ b < 3, (if b = 2 then (-1 : ℝ) else 1) = 1 ∨ (if b = 2 then (-1 : ℝ) else 1) = -1 ∨
        (if b = 2 then (-1 : ℝ) else 1) = 0 := fun b _ => by by_cases h : b = 2 <;> simp [h]
    have hmap : ∀ b < 3, (if b = 0 then 0 else 1) < 2 := fun b _ => by split_ifs <;> omega
    have hreg := Programs.AdamBatch.reg_aggTanhCfg (B := 3) two_pos (fun b => if b = 0 then 0 else 1)
      (fun b => if b = 2 then (-1 : ℝ) else 1) (fun _ => 1) Programs.AdamBatch.depXs (η := η) (β₁ := β₁) hb2 hb2' he
    have h1 := Programs.AdamBatch.aggTanhCfg_dl_zero (B := 3) two_pos (fun b => if b = 0 then 0 else 1)
      (fun b => if b = 2 then (-1 : ℝ) else 1) (fun _ => 1) Programs.AdamBatch.depXs η β₁ β₂ e0 (u := 1)
      (by norm_num [Finset.sum_filter, Finset.sum_range_succ])
    have h0 : (Programs.AdamBatch.aggTanhCfg 3 two_pos (fun b => if b = 0 then 0 else 1)
        (fun b => if b = 2 then (-1 : ℝ) else 1) (fun _ => 1) Programs.AdamBatch.depXs η β₁ β₂ e0).dl 0 0 ≠ 0 := by
      norm_num [Programs.AdamBatch.aggTanhCfg, Programs.GenX.ylogistic, Programs.GenX.dlogistic, Finset.sum_filter,
        Finset.sum_range_succ]
    exact ⟨Programs.AdamBatch.dedup_tanh_agg three_pos two_pos _ _ _ _ η β₁ β₂ e0 hmap hsgn, hreg, h0, h1,
      not_not.1 (neg _ T hreg 1 one_lt_two h1),
      Programs.AdamBatch.bI00_pivot_ne hreg (hreg.outerPL_star T).1
        (hreg.outerPL_star T).2 (fun z => by
          have := Real.tanh_lt_one z
          have := Real.neg_one_lt_tanh z
          show 1 - Real.tanh z ^ 2 ≠ 0
          nlinarith) h0⟩
  · intro d B B' hB hB' σ s ys xs η β₁ β₂ e0 T hmap hsgn hle hb2 hb2' he c t ht b hb ε hε
    exact Programs.AdamBatch.agg_out_limit hB hB' T hmap hsgn hb2 hb2' he hle ht hb ε hε
  · intro d B B' hB' σ s ys xs η β₁ β₂ e0 T hx hη hb0 hb1 hb2 hb2' he c hfl
    exact Programs.AdamBatch.agg_pivots hB' T hb2 hb2' he hη hb0 hb1 hx
      (dl_fLim (Programs.AdamBatch.reg_aggTanhCfg (B := B) hB' σ s ys xs (η := η) (β₁ := β₁) hb2 hb2' he) hfl)
  · intro d xs β₁ β₂ e0 T hb2 hb2' he
    obtain ⟨η₀, h0, h⟩ := Programs.AdamBatch.wS_avoid xs hb2 hb2' he T
    exact ⟨η₀, h0, fun η hη => ⟨by norm_num [Finset.sum_range_succ, Programs.AdamBatch.wS], h η hη⟩⟩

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
  intro d c T e hc he hde
  exact ⟨(Programs.AdamBatch.outerPL_star hc he hde T).1, (Programs.AdamBatch.outerPL_star hc he hde T).2,
    Programs.AdamBatch.consistent_star c T⟩

theorem adam_batch_pw_limit_identity_holds : adam_batch_pw_limit_identity := by
  intro d c T e hc hdb he hde hk
  exact ⟨fun t ht b hb ε hε => Programs.AdamBatch.adam_pw_out_limit hc hdb he hde hk ht hb ε hε,
    fun sel hsel hselB f L hf ε hε =>
      Programs.AdamBatch.adam_pw_net_avg_limit hc hdb he hde hk sel hsel hselB hf ε hε⟩

theorem adam_batch_limit_identity_holds : adam_batch_limit_identity := by
  intro d c T hc hdb hd
  exact ⟨fun t ht b hb ε hε => Programs.AdamBatch.adam_out_limit hc hdb hd ht hb ε hε,
    fun sel hsel hselB f L hf ε hε => Programs.AdamBatch.adam_net_avg_limit hc hdb hd sel hsel hselB hf ε hε⟩

theorem adam_batch_relu_limit_identity_holds : adam_batch_relu_limit_identity := by
  intro d c T hact hdact hdl hβ₂ hβ₂' hε hN
  obtain ⟨h1, h2⟩ := Programs.AdamBatch.adam_batch_relu_limit hact hdact hdl hβ₂ hβ₂' hε hN
  exact ⟨fun t ht b hb ε hε => h1 t ht b hb ε hε, fun sel hsel hselB f L hf ε hε => h2 sel hsel hselB f L hf ε hε⟩

theorem adam_batch_relu_null_top_identity_holds : adam_batch_relu_null_top_identity := by
  intro d c T hact hdact hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε hx hdisj
  exact Programs.AdamBatch.adam_batch_relu_nullTop ⟨hact, hdact, hdl, hη, hβ0, hβ1, hβ₂, hβ₂', hε, hx, hdisj⟩ hne

theorem adam_batch_relu_limit_disjoint_identity_holds : adam_batch_relu_limit_disjoint_identity := by
  intro d c T hact hdact hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε hx hdisj
  obtain ⟨h1, h2⟩ := Programs.AdamBatch.adam_batch_relu_limit_disjoint
    ⟨hact, hdact, hdl, hη, hβ0, hβ1, hβ₂, hβ₂', hε, hx, hdisj⟩ hne
  exact ⟨fun t ht b hb ε hε => h1 t ht b hb ε hε, fun sel hsel hselB f L hf ε hε => h2 sel hsel hselB f L hf ε hε⟩

theorem adam_batch_relu_witness_identity_holds : adam_batch_relu_witness_identity := by
  have R := Programs.AdamBatch.reluDisj_reluBatchCfg
  refine ⟨Programs.AdamBatch.reluBatchCfg, rfl, fun b hb j => ?_, R.act, R.dact, R.dl,
    fun _ _ _ b _ => Programs.AdamBatch.reluBatchCfg_dl_ne b _, R.η, R.β₁0, R.β₁lt, R.β₂pos, R.β₂lt, R.εpos, R.x,
    R.disj⟩
  simp only [Programs.AdamBatch.reluBatchCfg]
  split_ifs <;> simp

theorem adam_batch_pivots_identity_holds : adam_batch_pivots_identity := by
  intro d c T hc hd2 hdl hfwd
  exact Programs.AdamBatch.pivot_bI_of_fwd hc (hc.outerPL_star T).1
    (hc.outerPL_star T).2 hd2 (dl_fLim hc hdl) hfwd

theorem adam_batch_tanh_logistic_identity_holds : adam_batch_tanh_logistic_identity := by
  intro d B hB ys xs η β₁ β₂ e0 hb2 hb2' he
  exact Programs.AdamBatch.reg_tanhCfg hb2 hb2' he

theorem adam_batch_diag_pivots_identity_holds : adam_batch_diag_pivots_identity := by
  intro d c T hc hdiag hη hinj hd hd2 hdl hb0 hb1 t ht b hb
  obtain ⟨σ, lam, hD⟩ := Programs.AdamBatch.DiagInputs.data (c := c) hdiag
  exact Programs.AdamBatch.diag_pivots hD hc (hc.outerPL_star T).1
    (hc.outerPL_star T).2 hη hinj hd hd2 (dl_fLim hc hdl) hb0 hb1 t ht b hb

theorem adam_batch_gram_pivots_identity_holds : adam_batch_gram_pivots_identity := by
  intro d c T hc hK hact hd hdn hd2 hdl hb0 hb1 t ht b hb
  exact Programs.AdamBatch.gram_pivots hc (hc.outerPL_star T).1
    (hc.outerPL_star T).2 hK hact hd hdn hd2 (dl_fLim hc hdl) hb0 hb1 t ht b hb

theorem adam_batch_sep_pivots_identity_holds : adam_batch_sep_pivots_identity := by
  intro d c T hc hsep hact hd hdn hd2 hdl hb0 hb1 t ht b hb
  exact Programs.AdamBatch.sep_pivots hc (hc.outerPL_star T).1
    (hc.outerPL_star T).2 hsep hact hd hdn hd2 (dl_fLim hc hdl) hb0 hb1 t ht b hb

theorem adam_batch_tanh_dependent_identity_holds : adam_batch_tanh_dependent_identity := by
  refine ⟨?_, Programs.AdamBatch.dep_witness⟩
  intro d B hB ys xs η β₁ β₂ e0 T hys hη hb0 hb1 hb2 hb2' he hx c
  exact Programs.AdamBatch.sep_pivots_tanhCfg (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) T hys hb2 hb2'
    he hη hb0 hb1 hx

theorem adam_batch_dedup_identity_holds : adam_batch_dedup_identity := by
  intro d c c' σ s h
  exact ⟨fun {n} S0 t => h.run_eq S0 t, fun hle T t b L hb hL => h.toConst hle T t hb hL,
    fun hle T t F L hL => h.observable_toConst hle T t F hL⟩

theorem adam_batch_dedup_quantities_identity_holds : adam_batch_dedup_quantities_identity := by
  intro d n c c' σ s h S b hb r hdl k i
  exact h.netQState_eq S hb r hdl k i

theorem entry_batch_pw_avg_limit_identity_holds : entry_batch_pw_avg_limit_identity := by
  intro d c p
  letI : Programs.AdamMlp.Plan c.ad := p
  intro T e hc hb he hde hk D sel hsel hsample f L hf
  exact Programs.AdamBatch.entry_pw_avg_limit hc hb he hde hk sel hsel hsample hf

end TensorEngine
