/- Proofs of the generated claim statements of area TrainedAttention (`TensorEngine/Generated/TrainedAttention.lean`, generated
   from `tensor_engine/claims/trained_attention.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainedAttention/`.

   Map of the development (namespace `TensorEngine.Rules.TrainedAttn`):
   * `Det`, `NormDet`: deterministic lemmas (mean squares of sums, a bounded-entry matrix on any vector, heads, the score
     contraction, the softmax row's change, attention by Cauchy-Schwarz / Jensen, the RMS norm's change);
   * `Net`: one realisation `Inst` of the block with its training state (the model's channel decomposition);
   * `Local`, `Local2`, `Local3`: each op's bound for one realisation, in the shape of the rule model's per-op claims;
   * `ModelHd`: the rule model's soundness for the head_dim-growing block (`attnHd_adam_bounds`) and the prefix
     (`attn_prefix_bounds`); `Quant`, `Quant2`, `Quant3`: the quantities `qAll` along a ray and the realisation bounded by
     them; `Upk`, `Claims1` ... `Claims6`: the per-op claims for `qAll` from the parameters' scales;
   * `Final`: the theorems `attnHd_adam_trained` (bounded heads, per-head conditions derived) and
     `attn_plain_adam_trained` (heads growing, per-head conditions hypotheses); `Finding`: why; `Natural`: Adam and
     Gaussian init, `Cond` derived;
   * rounds 6 and 7 (the Gaussian witness, `Gauss*.lean`, namespace `Gw`, for every shape `Cfg`: T ≥ 2 distinct tokens,
     H ≥ 2 heads): `GaussLin` (the second moment of a linear form in independent Gaussians whose coefficients do not
     depend on them), `GaussChi` (the chi-square lower tail), `GaussNet` (the network: six independent Gaussian arrays,
     nonzero history), `GaussMeas` (measurability of every quantity), `GaussScales` (`Scales`, `Struct`, `AdamNet`,
     `GaussInit`), `GaussBounds` (deterministic bounds), `GaussClt` (E q², E S², E logits² by `glin`), `GaussBase` (the
     event, `Cond` on it, pointwise bounds), `GaussZ` (the attention output is O(1/T): the T embedding columns are
     near-orthogonal), `GaussFwd` (`BaseOnly`), `GaussFinal` (the theorem), `GaussRes` (exact second moments for the
     probability: ⟨h, o⟩ and the scores), `GaussProb` (the probability of the event), `GaussHalf` (where it crosses 1/2). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.TrainedAttention
import TensorEngine.Proofs.TrainedAttention.GaussFinal
import TensorEngine.Proofs.TrainedAttention.GaussHalf
import TensorEngine.Proofs.TrainedAttention.WitnessModelClaims
import TensorEngine.Proofs.TrainedAttention.Concentration

open MeasureTheory ProbabilityTheory
open scoped Classical

namespace TensorEngine

theorem trained_attention_adam_entries_identity_holds : trained_attention_adam_entries_identity :=
  fun _ _ _ _ b1 b2 ε t η h hb1 hb hb2 hε ht ηm hη =>
    Rules.TrainedAttn.adamMat_entries h hb1 hb hb2 hε ht ηm hη

theorem trained_attention_score_consts_identity_holds : trained_attention_score_consts_identity :=
  fun _ _ hr _ _ _ _ _ _ _ S β hβ => Rules.TrainedAttn.score_consts hr S β hβ

theorem trained_attention_heads_finding_identity_holds : trained_attention_heads_finding_identity :=
  fun _ _ hH hD s hs => Rules.TrainedAttn.heads_concentration hH hD s hs

theorem rule_model_attn_hd_adam_trained_identity_holds : rule_model_attn_hd_adam_trained_identity := by
  intro A r hr Ω _ _ p V H D T net E β KS KZ KU S R hH
  obtain ⟨M0, M1, h1, h2, h3⟩ := Rules.TrainedAttn.attnHd_adam_trained hr S R hH
  exact ⟨M0, M1, h1, h2, _, Rules.AttnHd.evaluates, h3⟩

theorem rule_model_attn_hd_adam_trained_natural_identity_holds : rule_model_attn_hd_adam_trained_natural_identity := by
  intro A r hr Ω _ _ p V H D T net Ze Zq Zk Zv Zo Zu β KS KZ KU S hS hA hG E hmeas hE hB hH
  obtain ⟨M0, M1, h1, h2, h3⟩ := Rules.TrainedAttn.attnHd_adam_trained_natural net hr S hS hA hG hmeas hE hB hH
  exact ⟨M0, M1, h1, h2, _, Rules.AttnHd.evaluates, h3⟩

theorem trained_attention_gaussian_event_identity_holds : trained_attention_gaussian_event_identity := by
  intro Ω _ _ V H D Ze Zq Zk Zv Zo Zu hindE hlawE hindQ hlawQ hindK hlawK hindV hlawV hindO hlawO hindU hlawU N
  exact Rules.TrainedAttn.gaussAll_compl_le hindE hlawE hindQ hlawQ hindK hlawK hindV hlawV hindO hlawO hindU hlawU N

theorem rule_model_attn_plain_adam_trained_identity_holds : rule_model_attn_plain_adam_trained_identity := by
  intro A r hr Ω _ _ p V H D T net E β KS KZ KU S R M0 M1 hM0 hM1
  obtain ⟨h1, h2, h3⟩ := Rules.TrainedAttn.attn_plain_adam_trained hr S R M0 M1 hM0 hM1
  exact ⟨h1, h2, _, Rules.Attn.evaluates, h3⟩

theorem rule_model_attn_plain_adam_trained_natural_identity_holds :
    rule_model_attn_plain_adam_trained_natural_identity := by
  intro A r hr Ω _ _ p V H D T net Ze Zq Zk Zv Zo Zu β KS KZ KU S hS hA hG E hmeas hE hB hhead M0 M1 hM0 hM1
  obtain ⟨h1, h2, h3⟩ :=
    Rules.TrainedAttn.attn_plain_adam_trained_natural net hr S hS hA hG hmeas hE hB hhead M0 M1 hM0 hM1
  exact ⟨h1, h2, _, Rules.Attn.evaluates, h3⟩

theorem trained_attention_nonvacuous_identity_holds : trained_attention_nonvacuous_identity :=
  ⟨Rules.TrainedAttn.Witness.scales, Rules.TrainedAttn.Witness.randBase, Rules.TrainedAttn.Witness.struct,
    Rules.TrainedAttn.Witness.adamNet, Rules.TrainedAttn.Witness.hH, Rules.TrainedAttn.Witness.sizeTheta_D,
    by rw [Rules.TrainedAttn.Witness.val_w]; norm_num,
    Rules.TrainedAttn.Witness.witness_conclusion.imp fun _ => Exists.imp fun _ h =>
      ⟨h.1, h.2.1, _, Rules.AttnHd.evaluates, h.2.2⟩⟩

theorem trained_attention_chi_lower_identity_holds : trained_attention_chi_lower_identity := by
  intro Ω _ μ _ n Z hind hmeas hlaw
  exact Rules.TrainedAttn.Chi.chi_lower hind hmeas hlaw

theorem trained_attention_glin_identity_holds : trained_attention_glin_identity := by
  intro ι _ _ α _ _ idx hinj c hm h2 hdep
  exact Rules.TrainedAttn.Gw.glin idx hinj c hm h2 hdep

theorem trained_attention_gaussian_witness_identity_holds : trained_attention_gaussian_witness_identity := by
  intro c
  exact ⟨Rules.TrainedAttn.Gw.scales, Rules.TrainedAttn.Gw.struct, Rules.TrainedAttn.Gw.adamNet,
    Rules.TrainedAttn.Gw.gaussInit, fun N => Rules.Trained.Witness.iIndep_coord,
    fun N a => Rules.Trained.Witness.hasLaw_coord a, Rules.TrainedAttn.Gw.measurableSet_Ev,
    fun N ⟨_, hω⟩ => hω.1, Rules.TrainedAttn.Gw.baseOnly, Rules.TrainedAttn.Gw.hH_le,
    Rules.TrainedAttn.Gw.witness_natural.imp fun _ => Exists.imp fun _ h =>
      ⟨h.1, h.2.1, _, Rules.AttnHd.evaluates, h.2.2⟩⟩

theorem trained_attention_lower_event_identity_holds : trained_attention_lower_event_identity := by
  intro c
  exact ⟨fun N => rfl, fun N hN => Rules.TrainedAttn.Gw.ev_compl_le N hN, Rules.TrainedAttn.Gw.probBound_tendsto,
    fun N hN => ⟨Rules.TrainedAttn.Gw.probBound_le_half N hN, (Rules.TrainedAttn.Gw.ev_prob_half N hN).1,
      (Rules.TrainedAttn.Gw.ev_prob_half N hN).2⟩⟩

end TensorEngine
