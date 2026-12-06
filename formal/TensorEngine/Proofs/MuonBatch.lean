/- Claims for the Muon instance of the batch span program and its pivot conditions. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.MuonBatch
import TensorEngine.Proofs.MuonBatch.DedupThm
import TensorEngine.Proofs.SpanBatch.Grad

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem muon_batch_gradient_identity_holds : muon_batch_gradient_identity := by
  intro C act dact ℓ dl hact hℓ n W U v
  exact ⟨fun i => Programs.GenX.SpanBatch.bGradV_hasDerivAt hℓ C W U v i,
    fun i j => Programs.GenX.SpanBatch.bGradW_hasDerivAt hact hℓ C W U v i j,
    fun i j => Programs.GenX.SpanBatch.bGradU_hasDerivAt hact hℓ C W U v i j⟩

theorem muon_batch_executed_identity_holds : muon_batch_executed_identity := by
  intro C μ ks act dact dl η lam ε0 n Ws hB t ht b hb
  exact Programs.GenX.MuonBatch.muState_out ht hb

theorem muon_batch_limit_identity_holds : muon_batch_limit_identity := by
  intro C μ ks act dact dl η lam ε0 hB ha hd hl ⟨Bd, hdB⟩ hε hτ
  exact Programs.GenX.MuonBatch.muon_frozen_limit ha hd hdB hl hε hτ hB

theorem muon_batch_pivots_identity_holds : muon_batch_pivots_identity := by
  exact ⟨fun C μ ks act dact dl η lam ε0 hB hin ha hd hl hε hη hdact hdact2 hdl hbd hμ =>
    Programs.GenX.MuonBatch.muon_exec_limit_full ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ,
    fun T B => Programs.AdamBatch.ridgeSep_tanh _ (Programs.AdamBatch.dep_witness.1 B), Programs.GenX.hasDerivAt_tanh,
    fun T => Programs.AdamBatch.dep_witness.2⟩

theorem muon_batch_trained_averages_identity_holds : muon_batch_trained_averages_identity := by
  intro C μ ks act dact dl η lam ε0 hB ha hd hl ⟨Bd, hdB⟩ hε hτ t ht b hb k φ hφ
  exact Programs.GenX.MuonBatch.trained_avg_limit ha hd hdB hl hε hτ hB ht hb k hφ

theorem muon_batch_witness_identity_holds : muon_batch_witness_identity := by
  intro T B hB
  obtain ⟨hinj, hd, hd2, hdl, hbd⟩ := Programs.GenX.tanh_logistic_T_hyps
  exact ⟨Programs.GenX.MuonBatch.witnessCfg T B, rfl, rfl, hB, Programs.GenX.MuonBatch.witness_gram_det,
    Programs.GenX.lip_tanh, Programs.GenX.lip_dtanh, fun _ => Programs.GenX.lip_dlogistic, hinj, hd, hd2,
    fun _ _ => hdl, hbd, ⟨1, Programs.GenX.abs_dtanh_le_one⟩, zero_le_one, zero_lt_one, le_rfl, one_ne_zero, by norm_num⟩

theorem muon_rank_cap_identity_holds : muon_rank_cap_identity := by
  intro m n steps eps heps g
  refine ⟨fun R hR => Rules.Actions.RankCap.orthogonalise_frobenius_le steps eps heps g R hR,
    fun _ => Rules.Actions.exists_orth_diag _ (by simp), fun _ => Rules.Actions.exists_orth_diag _ (by simp),
    fun hmn hk V d hV hB => Rules.Actions.RankCap.orthogonalise_frobenius_ge_wide hmn steps hk eps heps g d hV hB,
    fun hmn hk V d hV hB => Rules.Actions.RankCap.orthogonalise_frobenius_ge_tall hmn steps hk eps heps g d hV hB⟩

theorem muon_batch_repeated_identity_holds : muon_batch_repeated_identity := by
  refine ⟨fun C B σ s dl dl' act dact hB hle hagg hs hds μ ks η lam ε0 {n} Ws t =>
    Programs.GenX.MuonBatch.muState_exp hB hle hagg hs hds μ ks η lam ε0 Ws t, ?_, ?_⟩
  · intro C μ ks act dact dl η lam ε0 m hm hB ha hd hl ⟨Bd, hdB⟩ hε hτ t ht b hb ε hε'
    exact Programs.GenX.MuonBatch.muon_rep_output_limit ha hd hdB hl hε hτ hB hm ht hb ε hε'
  · intro T B' m hB' hm
    exact ⟨Programs.GenX.MuonBatch.witness_gram_det,
      Programs.GenX.MuonBatch.rep_gram_singular hm _ hB'⟩

theorem muon_batch_tanh_weighted_identity_holds : muon_batch_tanh_weighted_identity := by
  refine ⟨?_, fun T => ⟨Programs.AdamBatch.dep_witness.2, Programs.GenX.signed_fibers_witness⟩⟩
  intro C B σ mult s ys κ μ ks η lam ε0 hmap hsgn hκ hfiber hmult hB hε hτ t ht b hb ε hε'
  exact Programs.GenX.MuonBatch.muon_tanh_weighted_output_limit hmap hsgn hκ hfiber hmult hB hε hτ ht hb ε hε'

end TensorEngine
