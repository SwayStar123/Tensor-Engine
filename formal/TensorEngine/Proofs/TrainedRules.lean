/- Proofs of the generated claim statements of area TrainedRules (`TensorEngine/Generated/TrainedRules.lean`, generated
   from `tensor_engine/claims/trained_rules.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedRules/`. -/
import TensorEngine.Generated.TrainedRules
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.TrainedRules.NaturalThm
import TensorEngine.Proofs.TrainedRules.Witness
import TensorEngine.Proofs.TrainedRules.InProbMlp
import TensorEngine.Proofs.TrainedRules.InProb
import TensorEngine.Proofs.TrainedRules.WitnessHist6

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem trained_opnorm_gain_identity_holds : trained_opnorm_gain_identity :=
  fun _ _ hm hnn k C W hW u => Rules.Trained.ms_linear_le_of_opBound hm hnn k C W hW u

theorem trained_gaussian_event_identity_holds : trained_gaussian_event_identity :=
  fun _ _ _ _ _ Z hind hlaw sd N =>
    ⟨fun ω hω => Rules.Trained.opBound_of_gaussEv Z sd N ω hω, Rules.Trained.measure_gaussEv_compl Z hind hlaw N,
      Comp3.nine_exp_lt_one⟩

theorem trained_propagation_gain_identity_holds : trained_propagation_gain_identity :=
  fun _ _ _ _ ha h => Rules.Trained.propagationGain_ge ha h

theorem trained_conditioning_identity_holds : trained_conditioning_identity :=
  fun E =>
    ⟨fun h => Rules.Trained.cond_isProb E h, fun hE f => Rules.Trained.integral_cond_eq E hE f,
      fun hE f hf B δ hB hδ hEc => Rules.Trained.cond_integral_le E hE f hf B δ hB hδ hEc,
      fun f g hfg hg0 hgi B t hB0 ht hB => Rules.Trained.measure_ge_le_of_trunc f g E hfg hg0 hgi B t hB0 ht hB⟩

theorem trained_in_probability_identity_holds : trained_in_probability_identity :=
  fun A r _ _ _ _ X X' E hag hX' _ hU => Rules.Trained.inProb_of_upper (A := A) (r := r) X X' E hag hX' hU

theorem rule_model_mlp2_trained_identity_holds : rule_model_mlp2_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ E M hop hM => Rules.Trained.mlp2_relu_adam_trained hr M hop hM

theorem rule_model_mlp2_trained_gaussian_identity_holds : rule_model_mlp2_trained_gaussian_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Z1 Z2 Z3 hi1 hl1 hi2 hl2 hi3 hl3 hg hM =>
    Rules.Trained.mlp2_relu_adam_trained_gaussian hr M Z1 Z2 Z3 hi1 hl1 hi2 hl2 hi3 hl3 hg hM

theorem rule_model_mlp2_adam_trained_identity_holds : rule_model_mlp2_adam_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ E M hop hM hvan hAd => Rules.Trained.mlp2_relu_adam_trained_adam hr M hop hM hvan hAd

theorem rule_model_mlp2_muon_trained_identity_holds : rule_model_mlp2_muon_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ E M hop hM hvan hMu => Rules.Trained.mlp2_relu_muon_trained hr M hop hM hvan hMu

theorem rule_model_mlp2_adam_trained_gaussian_identity_holds : rule_model_mlp2_adam_trained_gaussian_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hAd hM =>
    Rules.Trained.mlp2_relu_adam_trained_natural hr M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hAd hM

theorem rule_model_mlp2_muon_trained_gaussian_identity_holds : rule_model_mlp2_muon_trained_gaussian_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hMu hM =>
    Rules.Trained.mlp2_relu_muon_trained_natural hr M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hMu hM

theorem trained_nonvacuous_identity_holds : trained_nonvacuous_identity :=
  ⟨Rules.Trained.Witness.witness_tbase, Rules.Trained.Witness.witness_adam, Rules.Trained.Witness.witness_muon,
    Rules.Trained.Witness.net_isGauss, Rules.Trained.Witness.theta_n1,
    by rw [Rules.Trained.Witness.val_width]; norm_num, Rules.Trained.Witness.witness_natural.1⟩

theorem trained_nonvacuous_history_identity_holds : trained_nonvacuous_history_identity :=
  fun b1 b2 ε hb1 hb hb2 hε t ht c =>
    ⟨Rules.Trained.Witness.histAdamE_tbase hb1 hb hb2 hε ht c, Rules.Trained.Witness.histAdamE_adam hb1 hb hb2 hε ht c,
      Rules.Trained.Witness.histAdamE_isGauss b1 b2 ε t c,
      (Rules.Trained.Witness.witness_hist_adam hb1 hb hb2 hε ht c).1,
      fun hc N hN => Rules.Trained.Witness.histAdamE_nonzero hb1 hb hb2 hε ht c hc N hN⟩

theorem trained_nonvacuous_history_muon_identity_holds : trained_nonvacuous_history_muon_identity :=
  fun ks eps heps t ht c =>
    ⟨Rules.Trained.Witness.histMuonE_tbase heps ht c, Rules.Trained.Witness.histMuonE_muon heps ht c,
      Rules.Trained.Witness.histMuonE_isGauss ks eps t c, (Rules.Trained.Witness.witness_hist_muon heps ht c).1,
      fun hc N hN => Rules.Trained.Witness.histMuonE_nonzero heps c hc N hN⟩

theorem trained_output_in_probability_identity_holds : trained_output_in_probability_identity :=
  fun A r _ _ _ _ _ _ _ E M T hag hMs hT =>
    Rules.Trained.mlp2_output_change_inProb (A := A) (r := r) E M T hag hMs hT

end TensorEngine
