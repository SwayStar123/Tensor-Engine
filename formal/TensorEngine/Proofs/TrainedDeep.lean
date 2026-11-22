/- Proofs of the generated claim statements of area TrainedDeep (`TensorEngine/Generated/TrainedDeep.lean`, generated
   from `tensor_engine/claims/trained_deep.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedDeep/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.TrainedDeep
import TensorEngine.Proofs.TrainedDeep.Alpha

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem prenorm_prop_alpha_identity_holds : prenorm_prop_alpha_identity :=
  ⟨Rules.PreNorm.prop_delta_half_independent, Rules.PreNorm.prop_delta_half_aligned⟩

theorem prenorm_adam_trained_alpha_one_identity_holds : prenorm_adam_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_one_natural hr H0 hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo).imp_left
      fun h => ⟨Rules.PreNorm.evaluates, h⟩

theorem prenorm_adam_trained_alpha_half_identity_holds : prenorm_adam_trained_alpha_half_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg Hh hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_half_natural hr H0 hg hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb hindo
      hlawo Hh).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

theorem prenorm_stream_uniform_alpha_one_identity_holds : prenorm_stream_uniform_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg _ _ _ _ _ _ _ _ =>
    ⟨Rules.PreNorm.evaluates, fun i hi => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
      rcases hi with rfl | rfl <;>
        exact ⟨_, rfl, Rules.TrainedDeep.changeR_qStream _
          (Rules.TrainedDeep.prenorm_stream_uniform_one_natural hr H0 hg)⟩⟩

theorem prenorm_stream_uniform_alpha_half_identity_holds : prenorm_stream_uniform_alpha_half_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg Hh hme hma hmb hmo _ _ _ _ _ _ _ _ =>
    ⟨Rules.PreNorm.evaluates_half, fun i hi => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
      rcases hi with rfl | rfl <;>
        exact ⟨_, rfl, Rules.TrainedDeep.changeR_qStream _
          (Rules.TrainedDeep.prenorm_stream_uniform_half_natural hr H0 hg hme hma hmb hmo Hh)⟩⟩

theorem prenorm_trained_nonvacuous_identity_holds : prenorm_trained_nonvacuous_identity :=
  ⟨Rules.TrainedDeep.Witness.net1_base0, Rules.TrainedDeep.Witness.netH_base0,
    Rules.TrainedDeep.Witness.wnet_isGauss _ _, Rules.TrainedDeep.Witness.wnet_isGauss _ _,
    Rules.TrainedDeep.Witness.netH_half0, Rules.TrainedDeep.Witness.theta_n, Rules.TrainedDeep.Witness.theta_L,
    by rw [Rules.TrainedDeep.Witness.val_width]; norm_num, by rw [Rules.TrainedDeep.Witness.val_depth]; norm_num,
    ⟨Rules.PreNorm.evaluates, Rules.TrainedDeep.Witness.witness_one.1⟩,
    ⟨Rules.PreNorm.evaluates_half, Rules.TrainedDeep.Witness.witness_half.1⟩⟩

theorem prenorm_trained_nonvacuous_history_identity_holds : prenorm_trained_nonvacuous_history_identity :=
  fun _ _ _ hb1 hb1' hb2 hb2' hε t ht c =>
    ⟨Rules.TrainedDeep.Witness.histNet_base0 hb1 hb1' hb2 hb2' hε ht c,
      Rules.TrainedDeep.Witness.wnet_isGauss _ _,
      fun hc _ hN => Rules.TrainedDeep.Witness.hist_adam_nonzero hb1 hb1' hb2 hb2' hε ht hc hN,
      ⟨Rules.PreNorm.evaluates, (Rules.TrainedDeep.Witness.witness_one_hist hb1 hb1' hb2 hb2' hε ht c).1⟩⟩

theorem prenorm_hdepth_from_symmetry_identity_holds : prenorm_hdepth_from_symmetry_identity :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ h => by
      obtain ⟨τ, hτ⟩ := h
      exact Rules.TrainedDeep.horth_of_sym hτ,
    fun _ _ _ _ _ _ _ _ _ hmeas hEm heps N L hsym Bw hBw hbw j hj =>
      (Rules.TrainedDeep.E_ms_Sw hmeas hEm heps N hsym hBw hbw j hj).2,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hs hX heps G => Rules.TrainedDeep.pnHalf_of_sym Hs hX heps G⟩

theorem prenorm_adam_trained_alpha_half_sym_identity_holds : prenorm_adam_trained_alpha_half_sym_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb hindo
      hlawo =>
    (Rules.TrainedDeep.prenorm_trained_half_sym_natural hr H0 hg hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb
      hindo hlawo hmeas hsym).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

theorem prenorm_trained_nonvacuous_history_half_identity_holds : prenorm_trained_nonvacuous_history_half_identity :=
  fun _ _ _ hb1 hb1' hb2 hb2' hε t ht c =>
    ⟨Rules.TrainedDeep.Witness.histNetH_base0 hb1 hb1' hb2 hb2' hε ht c,
      Rules.TrainedDeep.Witness.wnet_isGauss _ _,
      fun hc _ hN => Rules.TrainedDeep.Witness.histHalf_nonzero hb1 hb1' hb2 hb2' hε ht hc hN,
      fun N l hl => Rules.TrainedDeep.Witness.wnet_bsym _ _ N l hl,
      Rules.TrainedDeep.Witness.histNetH_half0 hb1 hb1' hb2 hb2' hε ht c,
      ⟨Rules.PreNorm.evaluates_half,
        (Rules.TrainedDeep.Witness.witness_half_hist hb1 hb1' hb2 hb2' hε ht c).1⟩⟩

theorem prenorm_adam_trained_alpha_half_gauss_identity_holds : prenorm_adam_trained_alpha_half_gauss_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg hmeas hmZ hJ =>
    (Rules.TrainedDeep.prenorm_trained_half_gauss_natural hr H0 hg hmeas hmZ hJ).imp_left
      fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

theorem prenorm_trained_nonvacuous_history_half_gauss_identity_holds :
    prenorm_trained_nonvacuous_history_half_gauss_identity :=
  fun _ _ _ hb1 hb1' hb2 hb2' hε _ ht c =>
    have W := Rules.TrainedDeep.Witness.witness_half_gauss (c := c) hb1 hb1' hb2 hb2' hε ht
    ⟨Rules.TrainedDeep.Witness.drawNet_base0 hb1 hb1' hb2 hb2' hε ht, Rules.TrainedDeep.Witness.drawNet_isGauss,
      Rules.TrainedDeep.Witness.drawNet_measM.toAE, Rules.TrainedDeep.Witness.measurable_initZ_w,
      Rules.TrainedDeep.Witness.drawNet_jointLaw,
      fun hc _ hN _ hω => Rules.TrainedDeep.Witness.drawNet_step_ne hb1 hb1' hb2 hb2' hε ht hc hN hω,
      fun hc _ hN E _ hl => Rules.TrainedDeep.Witness.drawNet_not_bsym hb1 hb1' hb2 hb2' hε ht hc hN E hl,
      ⟨Rules.PreNorm.evaluates_half, W.1⟩, W.2⟩

theorem prenorm_independent_end_coherent_own_identity_holds : prenorm_independent_end_coherent_own_identity :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ hp ho hIL hI0 hd hg => Rules.TrainedDeep.half_unstable hp ho hIL hI0 hd hg,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ G huS heps hk h => h.toAdd G huS heps hk,
    Rules.PreNorm.evaluates_ind, rfl, Rules.TrainedDeep.Witness.cohNet_base0,
    fun N ω l i j => Rules.TrainedDeep.Witness.cohNet_data N ω l i j,
    fun _ hN => Rules.TrainedDeep.Witness.cohEvent_compl_le hN,
    fun _ hE hP => ⟨_, rfl, Rules.TrainedDeep.Witness.cohNet_not_changeR hE hP _ _⟩⟩

end TensorEngine
