/- Proofs of the generated claim statements of area TrainedStack (`TensorEngine/Generated/TrainedStack.lean`, generated
   from `tensor_engine/claims/trained_stack.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedStack/`. -/
import TensorEngine.Generated.TrainedStack
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.TrainedStack.Witness
import TensorEngine.Proofs.TrainedStack.GainThm
import TensorEngine.Proofs.TrainedStack.WitnessGain
import TensorEngine.Proofs.TrainedStack.MixedStack
import TensorEngine.Proofs.TrainedStack.SubWitness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem muon_step_opbound_identity_holds : muon_step_opbound_identity :=
  fun _ _ _ _ _ _ _ _ _ _ h hε ht ηm hη N ω => Rules.TrainedDeep.muonStep_opBound h hε ht ηm hη N ω

theorem prenorm_muon_trained_alpha_one_identity_holds : prenorm_muon_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    Rules.TrainedDeep.prenorm_trained_one_muon_natural hr H0 hM hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo

theorem prenorm_muon_trained_alpha_half_sym_identity_holds : prenorm_muon_trained_alpha_half_sym_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM Ze Za Zb Zo hg hmeas hsym hme hma hmb hmo hinde hlawe hinda hlawa hindb hlawb
      hindo hlawo =>
    Rules.TrainedDeep.prenorm_trained_half_muon_sym_natural hr H0 hM hg hme hma hmb hmo hinde hlawe hinda hlawa hindb
      hlawb hindo hlawo hmeas hsym

theorem prenorm_muon_trained_nonvacuous_identity_holds : prenorm_muon_trained_nonvacuous_identity :=
  ⟨Rules.TrainedDeep.Witness.witness_one_muon_nonzero.1, Rules.TrainedDeep.Witness.witness_half_muon.1,
    Rules.TrainedDeep.Witness.muon_nonzero_history⟩

theorem prenorm_gain_adam_trained_alpha_one_identity_holds : prenorm_gain_adam_trained_alpha_one_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg gb gf hgain hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
    Rules.TrainedDeep.prenorm_trained_one_gain_natural hr H0 hgain hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo

theorem prenorm_gain_adam_trained_alpha_half_sym_identity_holds : prenorm_gain_adam_trained_alpha_half_sym_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Lb H0 Ze Za Zb Zo hg gb gf hgain hme hma hmb hmo hmeas hgm hfm hsym hinde hlawe hinda hlawa
      hindb hlawb hindo hlawo =>
    Rules.TrainedDeep.prenorm_trained_half_sym_gain_natural hr H0 hgain hg hme hma hmb hmo hinde hlawe hinda hlawa hindb
      hlawb hindo hlawo hmeas hgm hfm hsym

theorem prenorm_gain_muon_trained_identity_holds : prenorm_gain_muon_trained_identity :=
  ⟨fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM gb gf hgain Ze Za Zb Zo hg hinde hlawe hinda hlawa hindb hlawb hindo hlawo =>
      Rules.TrainedDeep.prenorm_trained_one_muon_gain_natural hr H0 hM hgain hg hinde hlawe hinda hlawa hindb hlawb hindo
        hlawo,
    fun _ _ hr _ _ _ _ _ _ _ M Lb H0 hM gb gf hgain Ze Za Zb Zo hg hme hma hmb hmo hmeas hgm hfm hsym hinde hlawe hinda
        hlawa hindb hlawb hindo hlawo =>
      Rules.TrainedDeep.prenorm_trained_half_muon_sym_gain_natural hr H0 hM hgain hg hme hma hmb hmo hinde hlawe hinda
        hlawa hindb hlawb hindo hlawo hmeas hgm hfm hsym⟩

theorem prenorm_gain_trained_nonvacuous_identity_holds : prenorm_gain_trained_nonvacuous_identity :=
  fun b1 b2 ε hb1 hb hb2 hε t ht c =>
    ⟨fun hc N hN => ⟨Rules.TrainedDeep.Witness.gain_nonzero hb1 hb hb2 hε ht hc 0 hN,
        Rules.TrainedDeep.Witness.gain_nonzero hb1 hb hb2 hε ht hc (-(1 / 2)) hN⟩,
      Rules.TrainedDeep.Witness.witness_one_gain hb1 hb hb2 hε ht c,
      Rules.TrainedDeep.Witness.witness_half_gain hb1 hb hb2 hε ht c,
      Rules.TrainedDeep.Witness.witness_one_muon_gain hb1 hb hb2 hε ht c,
      Rules.TrainedDeep.Witness.witness_half_muon_gain hb1 hb hb2 hε ht c⟩

theorem substack_stream_bound_identity_holds : substack_stream_bound_identity :=
  ⟨fun _ S k x0 s0 _ _ _ _ _ _ _ L hL hU0 hU1 hΛ hc1 hc2 hS hOK =>
      Rules.TrainedDeep.substack_ss_uniform S k x0 s0 L hL hU0 hU1 hΛ hc1 hc2 hS hOK,
    fun _ S k x0 s0 _ _ _ _ L hF hOK _ hj => Rules.TrainedDeep.substack_xs_bound S k x0 s0 L hF hOK hj⟩

theorem prenorm_attn_mixed_stream_identity_holds : prenorm_attn_mixed_stream_identity :=
  ⟨fun _ _ _ _ _ M heps _ ω X k x0 s0 L _ _ _ _ _ _ _ _ _ _ _ hg hFa hU0a hU1a hΛa hU0 hU1 hG hS hX =>
      Rules.TrainedDeep.mixed_ss_bound M heps ω X k x0 s0 L hg hFa hU0a hU1a hΛa hU0 hU1 hG hS hX,
    fun _ _ _ _ _ M heps _ ω X k x0 s0 L _ _ _ _ _ _ _ _ _ _ _ hg hFa hU0a hU1a hΛa hU0 hU1 hG hS hX hgg _ hj =>
      Rules.TrainedDeep.mixed_xs_bound M heps ω X k x0 s0 L hg hFa hU0a hU1a hΛa hU0 hU1 hG hS hX hgg hj⟩

theorem substack_nonvacuous_identity_holds : substack_nonvacuous_identity :=
  fun n L hL _ heps c x0 s0 => Rules.TrainedDeep.substack_normSub n L hL heps c x0 s0

end TensorEngine
