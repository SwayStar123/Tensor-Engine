/- Proofs of the generated claim statements of area MuonBatch (`TensorEngine/Generated/MuonBatch.lean`, generated
   from `tensor_engine/claims/muon_batch.py`). One `<claim>_identity_holds` per claim. Lemmas under
   `Proofs/MuonBatch/` (namespace `Programs.GenX.MuonBatch`):

   `Layout` (instruction layout: initial instructions, blocks, classes of the uses of W), `Defs` (configuration, the
   program: cores over the (w + 1) B columns of the first w + 1 steps, row functions), `Sums`, `Rows` / `RowsProg`
   (causality, the program's G-vars and moments), `Cols` (the columns of one step), `Net` (the executed network, batch
   gradients, `muState`), `Exec` / `ExecStep` / `ExecFinal` (the program IS the executed training: round 3's
   `orthogonalise_core` with K = (w + 1) B columns), `Grad` (the backward maps are the gradients of the batch-mean
   loss), `PL` (joint pseudo-Lipschitz regularity), `Limit` (clipped program, executed program), `PivotGen`
   (pivot from two rows, triangular moves), `Shift` / `PivotsMu` / `PivotsFwd` / `Pivots` (nondegeneracy, the forward
   pivots from a nonsingular Gram matrix of the inputs), `PivotsRel` (the forward pivots for inputs act' separates,
   any rank), `Gram` / `Tau` (τ*_w > 0), `Final` / `FinalLimit` (the limit
   with the clip internal). They generalize `Proofs/Programs/Muon/` (batch 1) to B inputs per step. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.MuonBatch
import TensorEngine.Proofs.MuonBatch.DedupThm
import TensorEngine.Proofs.MuonBatch.Grad

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem muon_batch_gradient_identity_holds : muon_batch_gradient_identity := by
  intro C act dact ℓ dl hact hℓ n W U v
  exact ⟨fun i => Programs.GenX.MuonBatch.bGradV_hasDerivAt hℓ C W U v i,
    fun i j => Programs.GenX.MuonBatch.bGradW_hasDerivAt hact hℓ C W U v i j,
    fun i j => Programs.GenX.MuonBatch.bGradU_hasDerivAt hact hℓ C W U v i j⟩

theorem muon_batch_executed_identity_holds : muon_batch_executed_identity := by
  intro C μ ks act dact dl η lam ε0 n Ws hB t ht b hb
  exact Programs.GenX.MuonBatch.muState_out hB ht hb

theorem muon_batch_limit_identity_holds : muon_batch_limit_identity := by
  intro C μ ks act dact dl η lam ε0 hB hK ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ
  exact Programs.GenX.MuonBatch.muon_exec_limit_full ha hd hl hε hB (Or.inl ⟨hK, hinj⟩) hη hdact hdact2 hdl hbd hμ

theorem muon_batch_dependent_identity_holds : muon_batch_dependent_identity := by
  refine ⟨fun C μ ks act dact dl η lam ε0 hB hsep hact ha hd hl hε hη hdact hdact2 hdl hbd hμ =>
    Programs.GenX.MuonBatch.muon_exec_limit_full ha hd hl hε hB (Or.inr ⟨hsep, hact⟩) hη hdact hdact2 hdl hbd hμ,
    fun T B => Programs.AdamBatch.ridgeSep_tanh _ (Programs.AdamBatch.dep_witness.1 B), Programs.GenX.hasDerivAt_tanh,
    fun T => Programs.AdamBatch.dep_witness.2⟩

theorem muon_batch_trained_averages_identity_holds : muon_batch_trained_averages_identity := by
  intro C μ ks act dact dl η lam ε0 hB hin ha hd hl hε hη hdact hdact2 hdl hbd hμ t ht b hb k φ hφ
  exact Programs.GenX.MuonBatch.trained_avg_limit ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ ht hb k hφ

theorem muon_batch_witness_identity_holds : muon_batch_witness_identity := by
  intro T B hB
  obtain ⟨hinj, hd, hd2, hdl, hbd⟩ := Programs.GenX.tanh_logistic_T_hyps
  exact ⟨Programs.GenX.MuonBatch.witnessCfg T B, rfl, rfl, hB, Programs.GenX.MuonBatch.witness_gram_det,
    Programs.GenX.lip_tanh, Programs.GenX.lip_dtanh, fun _ => Programs.GenX.lip_dlogistic, hinj, hd, hd2,
    fun _ _ => hdl, hbd,
    le_rfl, one_ne_zero, by norm_num⟩

theorem muon_rank_cap_identity_holds : muon_rank_cap_identity := by
  intro m n steps eps heps g
  refine ⟨fun R hR => Rules.Actions.RankCap.orthogonalise_frobenius_le steps eps heps g R hR, fun _ => ?_,
    fun hmn hk V d hV hB => Rules.Actions.RankCap.orthogonalise_frobenius_ge_wide hmn steps hk eps heps g d hV hB,
    fun hmn hk V d hV hB => Rules.Actions.RankCap.orthogonalise_frobenius_ge_tall hmn steps hk eps heps g d hV hB⟩
  exact Rules.Actions.exists_orth_diag _ (by simp)

theorem muon_batch_repeated_identity_holds : muon_batch_repeated_identity := by
  refine ⟨fun C B σ dl dl' hB hle hagg μ ks act dact η lam ε0 {n} Ws t =>
    Programs.GenX.MuonBatch.muState_exp hB hle hagg act dact μ ks η lam ε0 Ws t, ?_, ?_⟩
  · intro C μ ks act dact dl η lam ε0 m hm hB hin ha hd hl hε hη hdact hdact2 hdl hbd hμ t ht b hb ε hε'
    exact Programs.GenX.MuonBatch.muon_rep_output_limit ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ hm ht hb ε hε'
  · intro T B' m hB' hm
    exact ⟨Programs.GenX.MuonBatch.witness_gram_det,
      Programs.GenX.MuonBatch.rep_gram_singular hm _ hB'⟩

theorem muon_batch_tanh_weighted_identity_holds : muon_batch_tanh_weighted_identity := by
  refine ⟨?_, fun T => ?_⟩
  swap
  · have hB : (Programs.GenX.MuonBatch.depCfg T 2).B = 2 := rfl
    simp only [hB]
    exact ⟨by decide, by decide, by decide, by decide, Programs.AdamBatch.dep_witness.1 2,
      Programs.AdamBatch.dep_witness.2⟩
  intro C B σ mult ys μ ks η lam ε0 hmap hfiber hmult hys hB hx hη hε hμ t ht b hb ε hε'
  exact Programs.GenX.MuonBatch.muon_tanh_weighted_output_limit hmap hfiber hmult hys hB hx hη hε hμ ht hb ε hε'

end TensorEngine
