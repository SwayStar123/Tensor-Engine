/- Proofs of the generated claim statements of area TrainedStack (`TensorEngine/Generated/TrainedStack.lean`, generated
   from `tensor_engine/claims/trained_stack.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedStack/`. -/
import TensorEngine.Generated.TrainedStack
import TensorEngine.Proofs.TrainedDeep.Model

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem muon_step_opbound_identity_holds : muon_step_opbound_identity :=
  fun _ _ _ _ _ _ _ _ _ _ h hε ht ηm hη N ω => Rules.TrainedDeep.muonStep_opBound h hε ht ηm hη N ω

theorem prenorm_muon_trained_alpha_one_identity_holds : prenorm_muon_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_one_muon_natural hr H0 hM hg hinde hlawe hinda hlawa hindb hlawb hindo
      hlawo).imp_left fun h => ⟨Rules.PreNorm.evaluates, h⟩

theorem prenorm_muon_trained_alpha_half_identity_holds : prenorm_muon_trained_alpha_half_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg Hh hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_half_muon_natural hr H0 hM hg hme hma hmb hmo hinde hlawe hinda hlawa hindb
      hlawb hindo hlawo Hh).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

theorem prenorm_muon_trained_alpha_half_sym_identity_holds : prenorm_muon_trained_alpha_half_sym_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb
      hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_half_muon_sym_natural hr H0 hM hg hme hma hmb hmo hinde hlawe hinda hlawa hindb
      hlawb hindo hlawo hmeas hsym).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

open Rules.TrainedDeep.Witness in
theorem prenorm_muon_trained_nonvacuous_identity_holds : prenorm_muon_trained_nonvacuous_identity :=
  fun ks ε hε t ht c =>
    ⟨muonNet_core0 ks ε t c, muonNetH_core0 ks ε t c, wnet_isGauss _ _, wnet_isGauss _ _,
      ⟨(wnet_measM _ _).toAE, measurableSet_evH, fun N l hl => wnet_bsym _ _ N l hl⟩,
      muonNet_muon ks hε ht c, muonNetH_muon ks hε ht c, fun hc a N hN => hist_muon_nonzero ks hε t hc a hN,
      ⟨Rules.PreNorm.evaluates, (witness_one_muon ks hε ht c).1⟩,
      ⟨Rules.PreNorm.evaluates_half, (witness_half_muon ks hε ht c).1⟩⟩

theorem prenorm_gain_adam_trained_alpha_one_identity_holds : prenorm_gain_adam_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg gb gf hgain hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_one_gain_natural hr H0 hgain hg hinde hlawe hinda hlawa hindb hlawb hindo
      hlawo).imp_left fun h => ⟨Rules.PreNorm.evaluates, h⟩

theorem prenorm_gain_adam_trained_alpha_half_identity_holds : prenorm_gain_adam_trained_alpha_half_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg gb gf hgain Hh hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb hindo
      hlawo =>
    (Rules.TrainedDeep.prenorm_trained_half_gain_natural hr H0 hgain hg hme hma hmb hmo hinde hlawe hinda hlawa hindb
      hlawb hindo hlawo Hh).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

theorem prenorm_gain_adam_trained_alpha_half_sym_identity_holds : prenorm_gain_adam_trained_alpha_half_sym_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg gb gf hgain hme hma hmb hmo hmeas hgm hfm hsym hinde hlawe hinda hlawa
      hindb hlawb hindo hlawo =>
    (Rules.TrainedDeep.prenorm_trained_half_sym_gain_natural hr H0 hgain hg hme hma hmb hmo hinde hlawe hinda hlawa
      hindb hlawb hindo hlawo hmeas hgm hfm hsym).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩

theorem prenorm_gain_muon_trained_identity_holds : prenorm_gain_muon_trained_identity :=
  ⟨fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM gb gf hgain Ze Za Zb Zo hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
      (Rules.TrainedDeep.prenorm_trained_one_muon_gain_natural hr H0 hM hgain hg hinde hlawe hinda hlawa hindb hlawb
        hindo hlawo).imp_left fun h => ⟨Rules.PreNorm.evaluates, h⟩,
    fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM gb gf hgain Ze Za Zb Zo hg Hh hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb
        hindo hlawo =>
      (Rules.TrainedDeep.prenorm_trained_half_muon_gain_natural hr H0 hM hgain hg hme hma hmb hmo hinde hlawe hinda
        hlawa hindb hlawb hindo hlawo Hh).imp_left fun h => ⟨Rules.PreNorm.evaluates_half, h⟩,
    fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM gb gf hgain Ze Za Zb Zo hg hme hma hmb hmo hmeas hgm hfm hsym hinde hlawe hinda
        hlawa hindb hlawb hindo hlawo =>
      (Rules.TrainedDeep.prenorm_trained_half_muon_sym_gain_natural hr H0 hM hgain hg hme hma hmb hmo hinde hlawe
        hinda hlawa hindb hlawb hindo hlawo hmeas hgm hfm hsym).imp_left
        fun h => ⟨Rules.PreNorm.evaluates_half, h⟩⟩

theorem prenorm_gain_trained_nonvacuous_identity_holds : prenorm_gain_trained_nonvacuous_identity :=
  fun b1 b2 ε hb1 hb hb2 hε t ht c =>
    ⟨fun hc N hN => ⟨Rules.TrainedDeep.Witness.gain_nonzero hb1 hb hb2 hε ht hc 0 hN,
        Rules.TrainedDeep.Witness.gain_nonzero hb1 hb hb2 hε ht hc (-(1 / 2)) hN⟩,
      (Rules.TrainedDeep.Witness.witness_one_gain hb1 hb hb2 hε ht c).imp_left
        fun h => ⟨Rules.PreNorm.evaluates, h⟩,
      (Rules.TrainedDeep.Witness.witness_half_gain hb1 hb hb2 hε ht c).imp_left
        fun h => ⟨Rules.PreNorm.evaluates_half, h⟩,
      fun ks εm hεm => ⟨(Rules.TrainedDeep.Witness.witness_one_muon_gain hb1 hb hb2 hε ht c ks hεm).imp_left
          fun h => ⟨Rules.PreNorm.evaluates, h⟩,
        (Rules.TrainedDeep.Witness.witness_half_muon_gain hb1 hb hb2 hε ht c ks hεm).imp_left
          fun h => ⟨Rules.PreNorm.evaluates_half, h⟩⟩⟩

open Rules.TrainedDeep.Witness in
theorem prenorm_hdepth_trained_nonvacuous_identity_holds : prenorm_hdepth_trained_nonvacuous_identity :=
  fun ks εm hεm b1 b2 ε hb1 hb hb2 hε t ht c => by
    have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
    have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
    exact ⟨muonNetH_core0 ks εm t c, muonNetH_muon ks hεm ht c, wnet_isGauss _ _,
      histNetH_base0 hb1 hb1' hb2' hb2 hε ht c, wnet_isGauss _ _, pngainH hb1 hb hb2 hε ht c,
      muonNetH_half0 ks hεm ht c, histNetH_halfG0 hb1 hb hb2 hε ht c, muonNetH_halfG0 hb1 hb hb2 hε ht c ks hεm,
      fun hc N hN => by
        obtain ⟨m1, m2, m3, m4, -⟩ := hist_muon_nonzero ks hεm t hc (-(1 / 2)) hN
        obtain ⟨a1, a2, a3, a4, -⟩ := histHalf_nonzero hb1 hb1' hb2' hb2 hε ht hc hN
        exact ⟨m1, m2, m3, m4, a1, a2, a3, a4, (gain_nonzero hb1 hb hb2 hε ht hc (-(1 / 2)) hN).1⟩,
      ⟨Rules.PreNorm.evaluates_half, (witness_half_muon_hdepth ks hεm ht c).1⟩,
      ⟨Rules.PreNorm.evaluates_half, (witness_half_gain_hdepth hb1 hb hb2 hε ht c).1⟩,
      ⟨Rules.PreNorm.evaluates_half, (witness_half_muon_gain_hdepth hb1 hb hb2 hε ht c ks hεm).1⟩⟩

theorem substack_stream_bound_identity_holds : substack_stream_bound_identity :=
  ⟨fun _ _ S k x0 s0 _ _ _ _ _ _ _ L hL hU0 hU1 hΛ hc1 hc2 hS hOK =>
      Rules.TrainedDeep.substack_ss_uniform S k x0 s0 L hL hU0 hU1 hΛ hc1 hc2 hS hOK,
    fun _ _ S k x0 s0 _ _ _ _ L hF hOK _ hj => Rules.TrainedDeep.substack_xs_bound S k x0 s0 L hF hOK hj⟩

theorem attention_ops_global_identity_holds : attention_ops_global_identity :=
  ⟨fun n eps heps x y => Rules.TrainedDeep.ms_rmsnorm_lip n eps heps x y,
    fun _ i a d m M hd => Rules.TrainedDeep.csr_l1_osc i a d m M hd⟩

theorem attention_score_features_identity_holds : attention_score_features_identity :=
  ⟨fun _ => ⟨Rules.TrainedDeep.featG_id, Rules.TrainedDeep.featS_id⟩,
    fun _ _ _ e _ heps _ _ _ _ hγ hδ => ⟨Rules.TrainedDeep.featG_qkNorm e heps hγ, Rules.TrainedDeep.featS_qkNorm e heps hδ⟩⟩

theorem attention_sublayer_bounds_identity_holds : attention_sublayer_bounds_identity :=
  fun _ _ _ _ c e θ θ' _ hE x s i =>
    ⟨fun a => Rules.TrainedDeep.attnSub_sum c e θ θ' x s i a, Rules.TrainedDeep.attn_bounds (e := e) hE x s i⟩

theorem mlp_sublayer_bounds_identity_holds : mlp_sublayer_bounds_identity :=
  ⟨⟨Rules.TrainedDeep.actOK_relu, Rules.TrainedDeep.actOK_gelu⟩,
    fun _ _ _ c φ θ θ' _ hE => ⟨fun x s i a => Rules.TrainedDeep.mlpSub_sum c φ θ θ' x s i a,
      Rules.TrainedDeep.mlpSub_bound hE⟩⟩

theorem prenorm_transformer_trained_alpha_one_identity_holds : prenorm_transformer_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ _ _ _ Ht _ hg hz Cx => Rules.TrainedDeep.tf_trained_one_natural hr Ht hg hz Cx

theorem prenorm_transformer_hypotheses_satisfiable_identity_holds : prenorm_transformer_hypotheses_satisfiable_identity :=
  fun H hH _ _ _ hb1 hb hb2 hε _ ht c w _ hqk _ _ hφ Cx =>
    Rules.TrainedDeep.TfWitness.tf_hypotheses_satisfiable H c w hH hb1 hb hb2 hε ht hqk hφ Cx

theorem substack_nonvacuous_identity_holds : substack_nonvacuous_identity :=
  fun T n L hL _ heps c x0 s0 => Rules.TrainedDeep.substack_normSub T n L hL heps c x0 s0

theorem prenorm_transformer_alpha_half_reduction_identity_holds : prenorm_transformer_alpha_half_reduction_identity :=
  fun _ _ _ _ _ _ Mt N ω _ X L hL _ _ _ _ _ hK0 hR0 hKE hown hQ hR => Mt.tf_trained_half_of N ω X L hL hK0 hR0 hKE hown hQ hR

theorem alpha_half_certificate_depth_identity_holds : alpha_half_certificate_depth_identity :=
  fun _ _ L hL u _ _ hβ htr hcert => Rules.TrainedDeep.certificate_depth_le L hL u hβ htr hcert

theorem alpha_half_prefix_from_cross_identity_holds : alpha_half_prefix_from_cross_identity :=
  fun _ _ S k x0 s0 v _ hL _ _ ha hb hm hc => Rules.TrainedDeep.prefix_of_cross S k x0 s0 v hL ha hb hm hc

theorem prenorm_transformer_alpha_half_trained_identity_holds : prenorm_transformer_alpha_half_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ _ _ _ _ _ _ _ Ht hop Cx c2 K hK => Rules.TrainedDeep.tf_trained_half_prefix hr Ht hop Cx c2 K hK

theorem prenorm_transformer_alpha_half_sym_prefix_identity_holds : prenorm_transformer_alpha_half_sym_prefix_identity :=
  fun _ _ _ _ _ _ _ Mt N E hE _ X i J L a τ hτ hτE hsym hm hi hs hdiag =>
    Rules.TrainedDeep.PNTf.sym_prefix Mt N E hE X i J L a τ hτ hτE hsym hm hi hs hdiag

theorem prenorm_transformer_alpha_half_conditional_bound_identity_holds : prenorm_transformer_alpha_half_conditional_bound_identity :=
  fun H hH _ _ _ hb1 hb hb2 hε _ ht c w h0 h2 _ hqk _ _ hφ g Cx c2 K hK =>
    ⟨Rules.TrainedDeep.TfWitness.netHalf_adam H c w hH hb1 hb hb2 hε ht ⟨h0, h2⟩ hqk hφ g,
      Rules.TrainedDeep.TfWitness.tf_half_conditional_bound H c w hH hb1 hb hb2 hε ht ⟨h0, h2⟩ hqk hφ g Cx c2 K hK⟩

theorem prenorm_stream_init_part_one_identity_holds : prenorm_stream_init_part_one_identity :=
  ⟨fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb hindo
      hlawo =>
    Rules.TrainedDeep.prenorm_stream_init_part_one_natural hr H0 hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa
      hindb hlawb hindo hlawo,
    fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb
      hindo hlawo =>
    Rules.TrainedDeep.prenorm_stream_init_part_one_muon_natural hr H0 hM hg hmeas hsym hme hma hmb hmo hinde hlawe hinda
      hlawa hindb hlawb hindo hlawo,
    fun _ _ _ hb1 hb1' hb2 hb2' hε _ ht c =>
      Rules.TrainedDeep.Witness.witness_stream_init_hist hb1 hb1' hb2 hb2' hε ht c⟩

end TensorEngine
