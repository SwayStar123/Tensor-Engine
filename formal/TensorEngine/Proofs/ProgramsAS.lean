/- Proofs of the generated claim statements of area ProgramsAS (`TensorEngine/Generated/ProgramsAS.lean`, generated
   from `tensor_engine/claims/programs_as.py`). One `<claim>_identity_holds` per claim.

   The rate-ideal infrastructure is under `Programs/Rate/` (namespace `Rate`; the in-probability theorems of
   area Programs are its instances I = `ProbRate`: the `CvP` calculus, `lln_rows`, `lln_param`, `cholRec_cvp_deg`,
   `netsorGenM_master_deg`, ...): `Defs` (rate ideals), `Ideal` (the three instances), `CvI` (convergence with bad
   events in a rate ideal), `Fourth` (fourth-moment LLN, rate n⁻²), `Rows` / `Param` (LLNs over the rows, with a
   parameter; Cholesky continuity), `Master` (`RankStableI`, parameters, master theorem, moments), `Rank` (rank
   stability in a rate ideal), `Frozen` (the frozen program), `Stab` (operator-norm events, stability induction).

   The claim-level lemmas (`ProgramsAS/`): `Coupling` (Borel–Cantelli under any coupling and under the product
   coupling), `Cor` / `Exec` (general NETSOR⊤, MLP training, executed networks), `Block` (block programs),
   `StableDefs` / `StableLip` / `StableCalc` / `Stable` (the Lipschitz-stable class, its calculus and estimates, the
   rank-free master theorem), `StableMlp` / `StableCor` (the MLP programs are in that class; the rank-free a.s.
   corollaries), `WitnessDefs` / `Witness` (the strictness witnesses), `YangDefs` / `Yang` (Yang's
   `assm:asRankStab`, TP3's and TP1/TP2's forms, gives the rank hypotheses; `YangWitness`, a program it covers beyond
   `DegMomentFree`), `Initial` (Gaussian initial vectors and BP-like programs with input G-vars, via
   `Programs/Initial/`), `ScalarDefs` / `Scalar` (width-dependent scalars, rank-free route). -/
import TensorEngine.Proofs.Programs.Degenerate.BPLikeWitness
import TensorEngine.Proofs.Programs.NoRank.SquareMom
import TensorEngine.Proofs.ProgramsAS.Block
import TensorEngine.Proofs.ProgramsAS.Complete
import TensorEngine.Proofs.ProgramsAS.CompleteMom
import TensorEngine.Proofs.ProgramsAS.Initial
import TensorEngine.Proofs.ProgramsAS.Scalar
import TensorEngine.Proofs.ProgramsAS.StableCor
import TensorEngine.Proofs.ProgramsAS.Witness
import TensorEngine.Proofs.ProgramsAS.YangWitness

namespace TensorEngine

theorem as_rate_ideals_identity_holds : as_rate_ideals_identity :=
  ⟨Rate.rateIdeal_probRate, Rate.rateIdeal_summableRate, Rate.rateIdeal_invSqRate,
    fun _ hI _ h1 => ⟨fun ⟨_, hC, h⟩ => hI.of_inv_sq h1 hC h, hI.null⟩⟩

theorem as_coupling_identity_holds : as_coupling_identity :=
  ⟨fun _ _ _ hX _ _ P W hW hlaw => ProgramsAS.ae_tendsto_of_summable hX P W hW hlaw,
    fun _ _ _ _ hX => ProgramsAS.ae_tendsto_product_iff hX⟩

theorem netsor_general_master_as_identity_holds : netsor_general_master_as_identity :=
  ProgramsAS.netsor_general_master_as

theorem netsor_bplike_master_as_identity_holds : netsor_bplike_master_as_identity :=
  ProgramsAS.netsor_bplike_master_as

theorem netsor_bplike_witness_identity_holds : netsor_bplike_witness_identity :=
  ⟨Programs.bplike_witness, Programs.not_fwdThenBwd_witness, Programs.pl_witPhi, Programs.bplike_witness2,
    Programs.not_fwdThenBwd_witness2, Programs.pl_wit2Phi⟩

theorem netsor_moment_master_rate_identity_holds : netsor_moment_master_rate_identity :=
  ProgramsAS.netsor_moment_master_rate

theorem netsor_moment_master_stable_as_identity_holds : netsor_moment_master_stable_as_identity :=
  ProgramsAS.netsor_moment_master_stable_as

theorem netsor_moment_master_complete_identity_holds : netsor_moment_master_complete_identity :=
  fun mat tr σ φ ψ hφ hψ K =>
    have hB := Programs.NoRank.netsor_moment_mom_bdd_jointPL mat tr σ φ ψ hφ hψ K
    ⟨ProgramsAS.master_complete_of_momBdd mat tr σ φ ψ hφ hψ K hB,
      fun {_Ω} _ P W hW hlaw => ProgramsAS.master_as_of_momBdd mat tr σ φ ψ hφ hψ K hB P W hW hlaw⟩

theorem netsor_moment_norm_complete_identity_holds : netsor_moment_norm_complete_identity :=
  fun mat tr σ φ ψ hφ hψ K _ hq =>
    ProgramsAS.normRpow_complete mat tr σ φ ψ hφ hψ K
      (Programs.NoRank.netsor_moment_mom_bdd_jointPL mat tr σ φ ψ hφ hψ K) hq

theorem netsor_rank_stability_rate_identity_holds : netsor_rank_stability_rate_identity :=
  fun mat tr σ φ ψ hφ hψ K =>
    ⟨Iff.rfl, fun _ hI =>
      ⟨Rate.rankStableI_of_nonDegenerate mat tr σ,
        Rate.rankStableI_of_degMomentFree mat tr σ hI hφ hψ,
        fun hMF => Rate.rankStableI_of_degMomentFree mat tr σ hI hφ hψ
          (Programs.GenX.degMomentFree_of_momentFree mat tr σ φ ψ hMF K),
        Rate.rankStableG_of_rankStableI mat tr σ hI⟩⟩

theorem netsor_asrankstab_bridge_identity_holds : netsor_asrankstab_bridge_identity :=
  fun mat tr σ _ _ hφ hψ _ => ⟨fun P _ W hW hlaw hY => ProgramsAS.rankStableG_of_yang hφ hψ P W hW hlaw hY,
    ProgramsAS.rankStableI_summable_of_yang hφ hψ, ProgramsAS.rankStableI_summable_of_yangCond mat tr σ hφ hψ⟩

theorem netsor_asrankstab_witness_identity_holds : netsor_asrankstab_witness_identity :=
  ⟨ProgramsAS.not_degMomentFree_yw.1, ProgramsAS.not_degMomentFree_yw.2, ProgramsAS.jointPL_ywPhi,
    ProgramsAS.jointPL_ywPsi, fun P W K => ⟨ProgramsAS.yangRankStable_yw P W K, ProgramsAS.yangRankStableCond_yw P W K⟩,
    ProgramsAS.rankStable_yw.1, ProgramsAS.rankStable_yw.2⟩

theorem netsor_mlp_sgd_step_rate_identity_holds : netsor_mlp_sgd_step_rate_identity :=
  ProgramsAS.netsor_mlp_sgd_step_rate

theorem netsor_mlp_t_steps_as_identity_holds : netsor_mlp_t_steps_as_identity :=
  ProgramsAS.netsor_mlp_t_steps_as

theorem netsor_mlp_t_steps_executed_as_identity_holds : netsor_mlp_t_steps_executed_as_identity :=
  ProgramsAS.netsor_mlp_t_steps_executed_as

theorem netsor_mlp_sgd_step_free_as_identity_holds : netsor_mlp_sgd_step_free_as_identity :=
  ProgramsAS.netsor_mlp_sgd_step_free_as

theorem netsor_mlp_t_steps_free_as_identity_holds : netsor_mlp_t_steps_free_as_identity :=
  ProgramsAS.netsor_mlp_t_steps_free_as

theorem netsor_mlp_t_steps_executed_free_as_identity_holds : netsor_mlp_t_steps_executed_free_as_identity :=
  ProgramsAS.netsor_mlp_t_steps_executed_free_as

theorem netsor_mlp_tanh_logistic_as_identity_holds : netsor_mlp_tanh_logistic_as_identity :=
  ProgramsAS.netsor_mlp_tanh_logistic_as

theorem netsor_mlp_step_executed_free_as_identity_holds : netsor_mlp_step_executed_free_as_identity :=
  ProgramsAS.netsor_mlp_step_executed_free_as

theorem rank_stability_witness_identity_holds : rank_stability_witness_identity :=
  ⟨ProgramsAS.Witness.witness_strict, ProgramsAS.Witness.witness_rank_fails⟩

theorem block_master_rate_identity_holds : block_master_rate_identity := ProgramsAS.block_master_rate

theorem netsor_initial_vectors_identity_holds : netsor_initial_vectors_identity :=
  ProgramsAS.netsor_initial_vectors

theorem netsor_bplike_inputs_identity_holds : netsor_bplike_inputs_identity :=
  ProgramsAS.netsor_bplike_inputs

theorem netsor_initial_scalars_identity_holds : netsor_initial_scalars_identity :=
  ProgramsAS.netsor_initial_scalars

end TensorEngine
