/- Proofs of the generated claim statements of area TrainedRules (`TensorEngine/Generated/TrainedRules.lean`, generated
   from `tensor_engine/claims/trained_rules.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedRules/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.TrainedRules
import TensorEngine.Proofs.Blocks.RectZdot.Gain
import TensorEngine.Proofs.TrainedRules.InProbMlp
import TensorEngine.Proofs.TrainedRules.PropagationKurtosis
import TensorEngine.Proofs.TrainedRules.PropagationSpectral
import TensorEngine.Proofs.TrainedRules.PropagationSplit
import TensorEngine.Proofs.TrainedRules.SplitNodeB
import TensorEngine.Proofs.TrainedRules.SplitTight
import TensorEngine.Proofs.TrainedRules.SplitWitness
import TensorEngine.Proofs.TrainedRules.WitnessHist3ModelClaims
import TensorEngine.Proofs.TrainedRules.WitnessHist4ModelClaims
import TensorEngine.Proofs.TrainedRules.WitnessHist6

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem trained_opnorm_gain_identity_holds : trained_opnorm_gain_identity :=
  fun _ _ hm hnn k C W hW u => Rules.Trained.ms_linear_le_of_opBound hm hnn k C W hW u

theorem trained_gaussian_event_identity_holds : trained_gaussian_event_identity :=
  fun _ _ _ _ _ Z hind hlaw sd N =>
    ⟨fun ω hω => Rules.Trained.opBound_of_gaussEv Z sd N ω hω, Rules.Trained.measure_gaussEv_compl Z hind hlaw N,
      Comp3.nine_exp_lt_one⟩

theorem propagation_split_identity_holds : propagation_split_identity := by
  refine ⟨?_, Rules.Trained.canonical_b_kurtosis⟩
  intro Ω _ _ m p hm hp k Z b e hZm hZi hZlaw hb he hind
  exact Rules.Trained.propagation_split_of_envelope hm hp k Z b e hZm hZi hZlaw hb he hind
    (Comp3.gaussian_sq_envelope hm hp Z hZi hZlaw)

theorem propagation_split_scaling_holds : propagation_split_scaling := by
  intro N κ σ fi fo ε ς K hN _ _ hs hK
  have hn : 0 < N := by linarith
  let F := (N ^ κ) ^ 2 * (N ^ σ) ^ 2
  let A := N ^ fi * N ^ fi / N ^ fo * (N ^ (ε + ς)) ^ 2
  let B := N ^ fi * (N ^ ε) ^ 2
  let C := N ^ fi * (N ^ (ε + ς)) ^ 2
  have hA : (N ^ (1 * σ + 1 * fi + (-1 / 2) * fo + 1 * ε + 1 * κ + 1 * ς)) ^ 2 = F * A := by
    dsimp [F, A]
    simp only [rpow_sq_eq hn, ← Real.rpow_add hn, ← Real.rpow_sub hn]
    congr 1
    ring
  have hB : (N ^ (1 * σ + (1 / 2) * fi + 1 * ε + 1 * κ)) ^ 2 = F * B := by
    dsimp [F, B]
    simp only [rpow_sq_eq hn, ← Real.rpow_add hn]
    congr 1
    ring
  rw [hA, hB]
  have hC : C ≤ B := by
    dsimp [C, B]
    gcongr
    linarith
  have heq : (N ^ fi * N ^ fi / N ^ fo + N ^ fi) * (N ^ (ε + ς)) ^ 2 = A + C :=
    add_mul _ _ _
  simp only [mul_assoc (68 * Real.sqrt K), heq]
  change F * A + F * B ≤ F * (68 * Real.sqrt K * (A + C) + 2 * B) ∧
    F * (68 * Real.sqrt K * (A + C) + 2 * B) ≤ (68 * Real.sqrt K + 2) * (F * A + F * B)
  have ha : 0 ≤ A := by dsimp [A]; positivity
  have hb : 0 ≤ B := by dsimp [B]; positivity
  have hc : 0 ≤ C := by dsimp [C]; positivity
  have hf : 0 ≤ F := by dsimp [F]; positivity
  have hk : 1 ≤ 68 * Real.sqrt K := by
    have := Real.sqrt_le_sqrt hK
    rw [Real.sqrt_one] at this
    linarith
  rw [← mul_add, mul_left_comm (68 * Real.sqrt K + 2)]
  constructor <;> apply mul_le_mul_of_nonneg_left _ hf
  · have := mul_le_mul_of_nonneg_right hk (add_nonneg ha hc)
    linarith
  · have := mul_le_mul_of_nonneg_left hC (le_trans (by norm_num) hk)
    nlinarith

theorem propagation_zdot_identity_holds : propagation_zdot_identity := by
  intro D S hPL hlab K k hk
  refine ⟨Blocks.rect_zdot_bessel S hPL hlab hk, Blocks.rect_zdot_gain S hPL hlab hk,
    ⟨fun t htk ht hind => Blocks.rect_zdot_gia S hPL hlab hk htk ht hind,
      fun hind => Blocks.rect_zdot_gia_all S hPL hlab hk hind⟩, fun m hm hd ho => ?_⟩
  have hd' : (0 : ℝ) < S.dI (S.mat k) := by exact_mod_cast hd
  have ho' : (0 : ℝ) < S.outD k := by exact_mod_cast ho
  refine ⟨?_, ?_⟩
  · rw [div_pow, Real.sq_sqrt (by positivity)]
    field_simp
  · field_simp

theorem propagation_zdot_scaling_holds : propagation_zdot_scaling := by
  intro N κ σ fi fo ε ς hN
  rw [← Real.rpow_sub hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN,
    ← Real.rpow_add hN, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  ring

theorem propagation_split_nonvacuous_identity_holds : propagation_split_nonvacuous_identity := by
  intro m p hm hp k hk
  exact ⟨Rules.Trained.Witness.SIdx m p → ℝ, inferInstance, inferInstance, Rules.Trained.Witness.zS,
    Rules.Trained.Witness.bS k, Rules.Trained.Witness.eS, Rules.Trained.Witness.zS_measurable,
    Rules.Trained.Witness.zS_indep, Rules.Trained.Witness.zS_law, Rules.Trained.Witness.bS_memLp k,
    Rules.Trained.Witness.eS_memLp, Rules.Trained.Witness.zS_eS_indep, Rules.Trained.Witness.bS_sq k,
    Rules.Trained.Witness.eS_sq, fun j i => Rules.Trained.Witness.zS_not_indep k hk i j⟩

theorem trained_propagation_gain_identity_holds : trained_propagation_gain_identity :=
  fun _ _ _ _ h => Rules.Trained.propagationGain_ge h

theorem trained_conditioning_identity_holds : trained_conditioning_identity :=
  fun E =>
    ⟨fun h => Rules.Trained.cond_isProb E h, fun hE f => Rules.Trained.integral_cond_eq E hE f,
      fun hE f hf B δ hB hδ hEc => Rules.Trained.cond_integral_le E hE f hf B δ hB hδ hEc,
      fun f g hfg hg0 hgi B t hB0 ht hB => Rules.Trained.measure_ge_le_of_trunc f g E hfg hg0 hgi B t hB0 ht hB⟩

theorem trained_in_probability_identity_holds : trained_in_probability_identity :=
  fun A r _ _ _ _ X X' E hag hX' _ hU => Rules.Trained.inProb_of_upper (A := A) (r := r) X X' E hag hX' hU

theorem rule_model_mlp2_trained_identity_holds : rule_model_mlp2_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ E M hop hM => ⟨Rules.Mlp2.evaluates, Rules.Trained.mlp2_relu_adam_trained hr M hop hM⟩

theorem rule_model_mlp2_trained_gaussian_identity_holds : rule_model_mlp2_trained_gaussian_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Z1 Z2 Z3 hi1 hl1 hi2 hl2 hi3 hl3 hg hM =>
    (Rules.Trained.mlp2_relu_adam_trained_gaussian hr M Z1 Z2 Z3 hi1 hl1 hi2 hl2 hi3 hl3 hg hM).imp_left
      fun h => ⟨Rules.Mlp2.evaluates, h⟩

theorem rule_model_mlp2_adam_trained_identity_holds : rule_model_mlp2_adam_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ E M hop hM hvan hAd =>
    ⟨Rules.Mlp2.evaluates, Rules.Trained.mlp2_relu_adam_trained_adam hr M hop hM hvan hAd⟩

theorem rule_model_mlp2_muon_trained_identity_holds : rule_model_mlp2_muon_trained_identity :=
  fun _ _ hr _ _ _ _ _ _ _ E M hop hM hvan hMu =>
    ⟨Rules.MlpMuon.evaluates, Rules.Trained.mlp2_relu_muon_trained hr M hop hM hvan hMu⟩

theorem rule_model_mlp2_adam_trained_gaussian_identity_holds : rule_model_mlp2_adam_trained_gaussian_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hAd hM =>
    (Rules.Trained.mlp2_relu_adam_trained_natural hr M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hAd hM).imp_left
      fun h => ⟨Rules.Mlp2.evaluates, h⟩

theorem rule_model_mlp2_muon_trained_gaussian_identity_holds : rule_model_mlp2_muon_trained_gaussian_identity :=
  fun _ _ hr _ _ _ _ _ _ _ M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hMu hM =>
    (Rules.Trained.mlp2_relu_muon_trained_natural hr M Z1 Z2 Z3 hm1 hm2 hm3 hi1 hl1 hi2 hl2 hi3 hl3 hg hMu hM).imp_left
      fun h => ⟨Rules.MlpMuon.evaluates, h⟩

theorem trained_nonvacuous_identity_holds : trained_nonvacuous_identity :=
  ⟨Rules.Trained.Witness.witness_tbase, Rules.Trained.Witness.witness_adam, Rules.Trained.Witness.witness_muon,
    Rules.Trained.Witness.net_isGauss, Rules.Trained.Witness.theta_n1,
    by rw [Rules.Trained.Witness.val_width]; norm_num,
    ⟨Rules.Mlp2.evaluates, Rules.Trained.Witness.witness_natural.1⟩⟩

theorem trained_nonvacuous_history_identity_holds : trained_nonvacuous_history_identity :=
  fun b1 b2 ε hb1 hb hb2 hε t ht c =>
    ⟨Rules.Trained.Witness.histAdamE_tbase hb1 hb hb2 hε ht c, Rules.Trained.Witness.histAdamE_adam hb1 hb hb2 hε ht c,
      Rules.Trained.Witness.histAdamE_isGauss b1 b2 ε t c,
      ⟨Rules.Mlp2.evaluates, (Rules.Trained.Witness.witness_hist_adam hb1 hb hb2 hε ht c).1⟩,
      fun hc N hN => Rules.Trained.Witness.histAdamE_nonzero hb1 hb hb2 hε ht c hc N hN⟩

theorem trained_nonvacuous_history_muon_identity_holds : trained_nonvacuous_history_muon_identity :=
  fun ks eps heps t ht c =>
    ⟨Rules.Trained.Witness.histMuonE_tbase heps ht c, Rules.Trained.Witness.histMuonE_muon heps ht c,
      Rules.Trained.Witness.histMuonE_isGauss ks eps t c,
      ⟨Rules.MlpMuon.evaluates, (Rules.Trained.Witness.witness_hist_muon heps ht c).1⟩,
      fun hc N hN => Rules.Trained.Witness.histMuonE_nonzero heps c hc N hN⟩

theorem trained_output_in_probability_identity_holds : trained_output_in_probability_identity :=
  fun A r _ _ _ _ _ _ _ E M T hag hMs hT =>
    have h8 : 8 < Rules.Mlp2.vals.length := by decide
    ⟨h8, Rules.Trained.mlp2_output_change_inProb (A := A) (r := r) E M T hag hMs (hT 8 h8)⟩

end TensorEngine
