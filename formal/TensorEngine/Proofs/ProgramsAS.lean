/- Proofs of the generated claim statements of area ProgramsAS (`TensorEngine/Generated/ProgramsAS.lean`, generated
   from `tensor_engine/claims/programs_as.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`ProgramsAS/`): `Defs` (rate ideals), `Ideal` (the three instances), `Coupling` (Borel–Cantelli under
   any coupling and under the product coupling), `Fourth` (fourth-moment LLN, rate n⁻²), `CvI` (convergence with bad
   events in a rate ideal), `Rows` / `Param` (LLNs over the rows, with a parameter; Cholesky continuity), `Master`
   (`RankStableI`, parameters, master theorem, moments), `Rank` (rank stability in a rate ideal), `Cor` / `Exec`
   (general NETSOR⊤, MLP training, executed networks), `Block` (block programs), `StableDefs` / `StableLip` / `Stable`
   (the Lipschitz-stable class, its estimates, the rank-free master theorem), `StableMlp` / `StableCor` (the MLP programs
   are in that class; the rank-free a.s. corollaries). The in-probability theorems of area
   Programs are the instances I = `ProbRate` (the `CvP` calculus, `lln_rows`, `lln_param`, `cholRec_cvp_deg`,
   `netsorGenM_master_deg`, ...). -/
import TensorEngine.Proofs.ProgramsAS.Block
import TensorEngine.Proofs.ProgramsAS.StableCor

namespace TensorEngine

theorem as_rate_ideals_identity_holds : as_rate_ideals_identity :=
  ⟨ProgramsAS.rateIdeal_probRate, ProgramsAS.rateIdeal_summableRate, ProgramsAS.rateIdeal_invSqRate,
    fun _ hI _ h1 => ⟨fun ⟨_, hC, h⟩ => hI.of_inv_sq h1 hC h, hI.null⟩⟩

theorem as_coupling_identity_holds : as_coupling_identity :=
  ⟨fun _ _ _ hX _ _ P W hW hlaw => ProgramsAS.ae_tendsto_of_summable hX P W hW hlaw,
    fun _ _ _ _ hX => ProgramsAS.ae_tendsto_product_iff hX⟩

theorem netsor_general_master_as_identity_holds : netsor_general_master_as_identity :=
  ProgramsAS.netsor_general_master_as

theorem netsor_moment_master_rate_identity_holds : netsor_moment_master_rate_identity :=
  ProgramsAS.netsor_moment_master_rate

theorem netsor_moment_master_stable_as_identity_holds : netsor_moment_master_stable_as_identity :=
  ProgramsAS.netsor_moment_master_stable_as

theorem netsor_rank_stability_rate_identity_holds : netsor_rank_stability_rate_identity :=
  fun mat tr σ φ ψ hφ hψ K =>
    ⟨Iff.rfl, fun _ hI =>
      ⟨ProgramsAS.rankStableI_of_nonDegenerate mat tr σ,
        ProgramsAS.rankStableI_of_degMomentFree mat tr σ hI hφ hψ,
        fun hMF => ProgramsAS.rankStableI_of_degMomentFree mat tr σ hI hφ hψ
          (Programs.GenX.degMomentFree_of_momentFree mat tr σ φ ψ hMF K),
        ProgramsAS.rankStableG_of_rankStableI mat tr σ hI⟩⟩

theorem netsor_mlp_sgd_step_rate_identity_holds : netsor_mlp_sgd_step_rate_identity :=
  ProgramsAS.netsor_mlp_sgd_step_rate

theorem netsor_mlp_t_steps_rate_identity_holds : netsor_mlp_t_steps_rate_identity :=
  ProgramsAS.netsor_mlp_t_steps_rate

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

end TensorEngine
