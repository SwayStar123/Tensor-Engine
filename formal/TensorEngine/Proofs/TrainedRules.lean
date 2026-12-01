/- Proofs of the generated claim statements of area TrainedRules (`TensorEngine/Generated/TrainedRules.lean`, generated
   from `tensor_engine/claims/trained_rules.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedRules/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.TrainedRules
import TensorEngine.Proofs.Blocks.RectZdot.Gain
import TensorEngine.Proofs.TrainedRules.InProbMlp
import TensorEngine.Proofs.TrainedRules.SplitExact
import TensorEngine.Proofs.TrainedRules.SplitNodeB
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
  intro Ω _ _ m p hm hp k Z hZm hZind hZlaw
  exact ⟨fun b e hb he hind => Rules.Trained.propagation_split_bound hm hp k Z b e hZm hZind hZlaw hb he hind,
    fun v e he hind hemean => Rules.Trained.propagation_split_exact hm hp k Z hZind hZlaw v e he hind hemean⟩

theorem propagation_split_scaling_holds : propagation_split_scaling := by
  refine ⟨fun N κ σ fi fo ε ς hN1 hM hP hς => ?_, fun N κ σ fi fo ε ς c hN1 hM => ?_⟩
  swap
  · have hN : 0 < N := by linarith
    have hF : (0 : ℝ) < N ^ fi := by linarith
    have e0 : (N ^ ((1 : ℝ) * σ + (1 : ℝ) * fi + ((-1 : ℝ) / 2) * fo + (1 : ℝ) * ε + (1 : ℝ) * κ
        + (1 : ℝ) * ς)) ^ 2 = (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ fi * N ^ fi / N ^ fo) * (N ^ (ε + ς)) ^ 2 := by
      have e : N ^ fi * N ^ fi / N ^ fo = N ^ (fi + fi - fo) := by rw [Real.rpow_sub hN, Real.rpow_add hN]
      rw [e, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN,
        ← Real.rpow_add hN]
      congr 1; ring
    have e1 : (N ^ ((1 : ℝ) * σ + ((1 : ℝ) / 2) * fi + (1 : ℝ) * ε + (1 : ℝ) * κ)) ^ 2
        = (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ fi * (N ^ ε) ^ 2) := by
      rw [rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN,
        ← Real.rpow_add hN]
      congr 1; ring
    refine ⟨by rw [e0, e1]; ring, by have := one_div_nonneg.2 hF.le; linarith, ?_⟩
    have : 1 / N ^ fi ≤ 1 := (div_le_one hF).2 hM
    linarith
  have hN : 0 < N := by linarith
  have e0 : (N ^ ((1 : ℝ) * σ + (1 : ℝ) * fi + ((-1 : ℝ) / 2) * fo + (1 : ℝ) * ε + (1 : ℝ) * κ + (1 : ℝ) * ς)) ^ 2
      = (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ fi * N ^ fi / N ^ fo) * (N ^ (ε + ς)) ^ 2 := by
    have e : N ^ fi * N ^ fi / N ^ fo = N ^ (fi + fi - fo) := by rw [Real.rpow_sub hN, Real.rpow_add hN]
    rw [e, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN,
      ← Real.rpow_add hN]
    congr 1; ring
  have e1 : (N ^ ((1 : ℝ) * σ + ((1 : ℝ) / 2) * fi + (1 : ℝ) * ε + (1 : ℝ) * κ)) ^ 2
      = (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ fi * (N ^ ε) ^ 2) := by
    rw [rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN,
      ← Real.rpow_add hN]
    congr 1; ring
  rw [e0, e1]
  set A := (N ^ κ) ^ 2 * (N ^ σ) ^ 2 with hA
  set F := N ^ fi with hF
  set P := N ^ fo with hPdef
  set C := (N ^ ε) ^ 2 with hC
  set B := (N ^ (ε + ς)) ^ 2 with hB
  have hA0 : 0 < A := by positivity
  have hF0 : 0 < F := by linarith
  have hP0 : 0 < P := by linarith
  have hC0 : 0 ≤ C := by positivity
  have hB0 : 0 ≤ B := by positivity
  have hBC : B ≤ C := by
    have : N ^ (ε + ς) ≤ N ^ ε := Real.rpow_le_rpow_of_exponent_le hN1 (by linarith)
    exact pow_le_pow_left₀ (by positivity) this 2
  have hQ0 : 0 ≤ F * F / P := by positivity
  constructor
  · nlinarith [mul_nonneg hA0.le (mul_nonneg hQ0 hB0), mul_nonneg hA0.le (mul_nonneg hF0.le hB0),
      mul_nonneg hA0.le (mul_nonneg hF0.le hC0)]
  · nlinarith [mul_nonneg hA0.le (mul_nonneg hQ0 hB0), mul_nonneg hA0.le (mul_nonneg hF0.le (sub_nonneg.2 hBC)),
      mul_nonneg hA0.le (mul_nonneg hF0.le hC0)]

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
    Rules.Trained.Witness.eS_sq, fun j i => Rules.Trained.Witness.zS_not_indep k hk i j,
    Rules.Trained.Witness.bS_canonical k, Rules.Trained.Witness.eS_mean⟩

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
