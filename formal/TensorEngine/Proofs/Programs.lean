/- Proofs of the generated claim statements of area Programs (`TensorEngine/Generated/Programs.lean`, generated
   from `tensor_engine/claims/programs.py`). One `<claim>_identity_holds` per claim;
   `TensorEngine/Axioms/Programs.lean` checks they use no `sorry`.

   The lemmas (`Proofs/Programs/`): `Defs` (the program with reused matrices, `cholRec`, the resampled program,
   the limit), `Gauss` (iid Gaussian families: independence of orthogonal linear maps, rank-one conditioning),
   `Plumbing` (fibrewise equality of push-forwards, columns of an iid array, the LLN in any space,
   convergence in probability and continuous mapping), `Chol` (the Cholesky map: equations, measurability,
   continuity in probability), `GS` (Gram-Schmidt of vectors = Cholesky of their Gram matrix), `Resample` and
   `ResampleLaw` (part I: exact resampling), `Master` and `MasterThm` (part II: LLN with a random coefficient
   matrix, convergence of the coefficients, the master theorem), `Kernel` (the limit covariance is Yang's
   kernel), `Examples` (a heavily reused program satisfying `NonDegenerate` at every horizon); `Transpose/` (stage 3,
   one forward and one transposed use per matrix: `Defs`, `ResampleT` (column splitting, masks), `AlgebraT`,
   `ResampleTLaw` (exact resampling), `LocPL` (LLN with a random parameter), `MasterT`); `Stein` (Gaussian integration
   by parts; Yang's Ż formula b*_t = E[∂x̃^t/∂Ẑ_s]), `K4` (the used-once theorem `Limits.netsor_master` as a special
   case); `General/` (general NETSOR⊤, any number of forward and transposed uses per matrix in any order: `Defs`,
   `Algebra`, `Split` (column splitting with a projection), `Answers` (the program is a function of its answers),
   `Umat` (the unrevealed part Π_Y W Π_X), `LawG` (exact resampling), `RowBasic` / `RowAlg` (the resampled
   program is the row map with empirical parameters), `RowLoc` (the row map is locally uniformly
   pseudo-Lipschitz), `RowCvp` (convergence of the parameters, the master theorem), `Special` (stages 2 and 3
   as special cases), `Example` (the hypotheses are satisfiable; GIA fails under them); `General/X/` (NETSOR⊤+,
   scalar moments as coefficients: `Base`..`LawG` (exact resampling for an abstract measurable input map),
   `MDefs`, `MMom` (moments), `MRowBasic` / `MRowAlg` (row map with stored moments), `MRowLoc`, `MRowCvp` (the
   NETSOR⊤+ master theorem and moment convergence), `MlpDefs` / `MlpStep` (first-of-class pivots; one μP SGD step
   of an MLP with an n x n hidden matrix; the hypotheses are weakened to act' ≢ 0, ℓ'(0) ≠ 0), `MlpNet` (the program IS
   the executed SGD step: gradients by HasDerivAt, forward and backward through `Ops.linear` / `Ops.linearT`),
   `MlpTanh` (tanh with the logistic or squared loss discharges every hypothesis; the executed output converges),
   `MStein` (Stein form of the Ż coefficients, any number of uses), `MPivot` (causality of the row map, Gram-Schmidt
   in L², the later-use pivot lemma), `MlpTDefs` / `MlpT` (T SGD steps of the MLP, U, W and v trained: nondegeneracy by
   first- and later-use pivots, the limit), `MYang` (Yang's form of the Ż coefficients), `MZdotDefs` / `MZdotId`
   (Lean's limit satisfies Yang's definition of Z at every program, zero pivots included), `MlpTExec` (the T-step
   program is T executed SGD steps));
   `Degenerate/` (round 3: no nondegeneracy hypotheses: `Defs` (`empPivot`, `RankStableG`, `MomentFree`), `Chol`
   (continuity of `cholRec` with zero pivots), `Cvp` (convergence of the parameters and the NETSOR⊤+ master theorem
   under rank stability), `GS` (Gram-Schmidt for a positive semidefinite form, zero pivots allowed), `Exact` /
   `Rank` (moment-free programs: a zero limit pivot is an exact linear relation at every width), `RankAny` (rank
   and zero stability for any continuous vectors: every executed row is a limit row), `Bridge` (general NETSOR⊤ is
   the moment-free case of NETSOR⊤+), `Special` (no transposes), `Transpose` (class FwdThenBwd),
   `Kernel` (Yang's kernel with zero pivots), `FrozenDefs` / `FrozenStab` / `Frozen` (NETSOR⊤+ with mean-square stable
   nonlinearities, no rank hypothesis, via the frozen-moment program), `FrozenRows` / `FrozenClose` (row functionals
   of a frozen program: LLN, and closeness of an executed program to it), `FrozenMlp` / `FrozenMlpLimit` (the MLP
   training programs without pivot hypotheses))). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Programs
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit
import TensorEngine.Proofs.Programs.Degenerate.RankAny
import TensorEngine.Proofs.Programs.Degenerate.Transpose
import TensorEngine.Proofs.Programs.Examples
import TensorEngine.Proofs.Programs.General.Example
import TensorEngine.Proofs.Programs.General.X.MYang
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.ResampleLaw
import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw
import TensorEngine.Proofs.Programs.Training.AdamMoveLimit
import TensorEngine.Proofs.Programs.Training.AdamStep
import TensorEngine.Proofs.Programs.Training.Claims

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem netsor_resample_law_identity_holds : netsor_resample_law_identity := by
  intro M mat σ φ hφ n k
  exact Programs.resample_law mat σ hφ k

theorem netsor_reuse_master_theorem_identity_holds : netsor_reuse_master_theorem_identity := by
  intro M mat σ φ hφ k ψ L p hψ ε hε
  exact Programs.netsor_master_reuse_free mat σ φ hφ k ψ L p hψ ε hε

theorem netsor_reuse_limit_kernel_identity_holds : netsor_reuse_limit_kernel_identity := by
  intro M mat σ φ hφ k a b
  exact ⟨Programs.limit_kernel_free mat σ φ hφ k a b,
    fun ε hε => Programs.netsor_reuse_second_moments_free mat σ φ hφ k a b hε⟩

theorem netsor_transpose_resample_law_identity_holds : netsor_transpose_resample_law_identity := by
  intro M mat tr σ φ hφ n k hFB
  exact Programs.resampleT_law (σ := σ) hφ k hFB

theorem netsor_transpose_master_theorem_identity_holds : netsor_transpose_master_theorem_identity := by
  intro M mat tr σ φ hφ k hFB ψ L p hψ
  exact ⟨fun ε hε => Programs.netsorT_master_free mat tr σ φ hφ k hFB ψ L p hψ ε hε,
    fun h => Programs.limit_gia mat tr σ φ k h ψ⟩

theorem gaussian_stein_identity_holds : gaussian_stein_identity :=
  ⟨fun v _ _ hf _ _ h1 h2 => Programs.stein_gaussianReal v hf h1 h2,
    fun _ j _ _ hf _ _ h1 h2 => Programs.stein_stdPi j hf h1 h2⟩

theorem netsor_transpose_zdot_identity_holds : netsor_transpose_zdot_identity := by
  intro M mat tr σ φ hφ hφd s t hst hm htr hFB
  exact ⟨Programs.zdot_stein' mat tr σ φ hφ hφd hst hm htr hFB,
    fun ha => Programs.zdot_stein mat tr σ φ hφ hφd hst hm htr hFB ha,
    fun hind => Programs.zdot_eq_zero_of_indep mat tr σ φ hφ hφd hst hm htr hFB hind,
    fun ha hφt => Programs.zdot_of_input_eq_out mat tr σ φ hφ hφd hst hm htr hFB ha hφt⟩

theorem netsor_used_once_from_reuse_identity_holds : netsor_used_once_from_reuse_identity := by
  intro σ φ hφ
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  refine ⟨fun mat k hinj => ⟨fun n => Programs.progLaw_map_gvars mat σ hφc n k hinj,
    Programs.limStage_used_once mat σ φ hφ k hinj,
    fun ψ L p hψ => Programs.integral_limStage_used_once mat σ φ hφ k hinj hψ⟩,
    fun k ψ L p hψ ε hε => Programs.netsor_master_of_reuse σ φ hφ k ψ L p hψ ε hε⟩

theorem netsor_general_resample_law_identity_holds : netsor_general_resample_law_identity := by
  intro M mat tr σ φ hφ n k
  exact Programs.resampleGen_law mat tr σ φ hφ k

theorem netsor_general_master_theorem_identity_holds : netsor_general_master_theorem_identity := by
  intro M mat tr σ φ hφ K ψ L p hψ ε hε
  exact Programs.netsorGen_master_free mat tr σ φ hφ K ψ L p hψ ε hε

theorem netsor_general_special_cases_identity_holds : netsor_general_special_cases_identity := by
  intro M mat σ φ hφ
  exact ⟨fun K => ⟨fun n => Programs.gvarsT_false mat σ φ n K, fun ξ => Programs.zG_false_free mat σ φ hφ K le_rfl ξ⟩,
    fun tr K hFB ξ => (congrFun (Programs.zG_eq_genX mat tr σ φ K) ξ).trans
      (congrFun (Programs.zG_eq_phiT mat tr σ φ hφ hFB K le_rfl) ξ)⟩

theorem netsor_hypotheses_satisfiable_identity_holds : netsor_hypotheses_satisfiable_identity :=
  ⟨fun σ φ h0 h1 hσ0 hσ1 => Programs.nonDegenerateG_example σ φ h0 h1 hσ0 hσ1,
    fun σ φ h0 h1 h2 hσ0 hσ1 => Programs.gia_fails_example σ φ h0 h1 h2 hσ0 hσ1⟩

theorem netsor_moment_master_theorem_identity_holds : netsor_moment_master_theorem_identity := by
  intro M mat tr σ φ ψ hφ hψ K hRS
  have hOK := Programs.GenX.pivotsOK_of_rankStable mat tr σ hRS K
  exact ⟨fun f L p hf ε hε => Programs.GenX.netsorGenM_master_deg mat tr σ hφ hψ le_rfl hOK f L p hf ε hε,
    fun b hb ε hε => Programs.GenX.netsorGenM_moments_deg mat tr σ hφ hψ K hOK hb ε hε⟩

theorem netsor_moment_master_stable_identity_holds : netsor_moment_master_stable_identity := by
  intro M mat tr σ φ ψ K hφS hψS
  exact Programs.GenX.netsorGenM_master_frozen mat tr σ hφS hψS

theorem netsor_mlp_sgd_step_limit_free_identity_holds : netsor_mlp_sgd_step_limit_free_identity := by
  refine ⟨fun act dact dl ρ s η ha hd hl ⟨B, hB⟩ => Programs.GenX.mlp_step_limit_free ha hd hB hl ρ s η,
    fun x => ?_⟩
  have h1 := Programs.GenX.tanh_sq_le_one x
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (Real.tanh x)]

theorem netsor_mlp_t_steps_executed_free_identity_holds : netsor_mlp_t_steps_executed_free_identity := by
  intro act dact dl η T ha hd hl ⟨B, hB⟩ t ht ε hε
  exact Programs.GenX.tExec_out_limit_free ha hd hB hl ht ε hε

theorem netsor_mlp_t_steps_free_identity_holds : netsor_mlp_t_steps_free_identity := by
  intro act dact dl η T ha hd hl ⟨B, hB⟩
  exact Programs.GenX.mlpT_limit_free ha hd hB hl η T

theorem netsor_rank_stability_identity_holds : netsor_rank_stability_identity := by
  intro M mat tr σ φ ψ hφ hψ K
  exact ⟨Programs.GenX.rankStable_of_nonDegenerate mat tr σ,
    fun hMF => ⟨fun u hu h0 => Programs.GenX.exact_of_momentFree mat tr σ hφ hψ hMF u hu h0,
      Programs.GenX.rankStableG_of_degMomentFree mat tr σ hφ hψ K hMF⟩,
    fun hMF => Programs.GenX.rankStableG_of_momentFree mat tr σ hφ hψ hMF K⟩

theorem netsor_rank_stability_general_identity_holds : netsor_rank_stability_general_identity :=
  ⟨fun mat tr σ _ _ hφ hψ _ hMF =>
    ⟨fun n Ws j => Programs.GenX.rows_mem_range mat tr σ hφ hψ hMF n Ws j,
      fun _ y f b hy hf hZ n Ws j => Programs.GenX.rank_stability_any mat tr σ hφ hψ hMF y f b hy hf hZ n Ws j,
      fun _ _ _ hf h0 havg n Ws j => Programs.GenX.zero_stability mat tr σ hφ hψ hMF hf h0 havg n Ws j⟩,
    fun mat tr σ φ hφ _ =>
      ⟨fun _ y f b hy hf hZ n Ws j => Programs.netsorGen_rank_stability mat tr σ φ hφ y f b hy hf hZ n Ws j,
        fun _ _ _ hf h0 havg n Ws j => Programs.netsorGen_zero_stability mat tr σ φ hφ hf h0 havg n Ws j⟩⟩

theorem netsor_first_use_pivot_identity_holds : netsor_first_use_pivot_identity := by
  intro M mat tr σ φ ψ hφ K u hfirst
  exact Programs.GenX.pivot_first_ne_iff mat tr σ φ ψ hφ hfirst

theorem netsor_moment_zdot_stein_identity_holds : netsor_moment_zdot_stein_identity := by
  intro M mat tr σ φ ψ hφ K k t htk hc
  exact ⟨Programs.GenX.zdotStar_eq_cov mat tr σ ψ hφ htk hc,
    fun hφd => Programs.GenX.zdotGM_stein mat tr σ ψ hφ hφd htk hc⟩

theorem netsor_mlp_sgd_step_limit_identity_holds : netsor_mlp_sgd_step_limit_identity := by
  intro act dact dl ρ s η ha hd hl hact hdact hdl
  exact Programs.GenX.mlp_step_limit ρ s η ha hd hl hact hdact hdl

theorem netsor_mlp_sgd_step_executed_identity_holds : netsor_mlp_sgd_step_executed_identity := by
  intro act dact dl ℓ ρ s η hact hℓ
  exact ⟨fun W U v x => ⟨fun i => Programs.GenX.netGradV_hasDerivAt hℓ W U v x i,
      fun i j => Programs.GenX.netGradW_hasDerivAt hact hℓ W U v x i j,
      fun i j => Programs.GenX.netGradU_hasDerivAt hact hℓ W U v x i j⟩,
    fun Ws => Programs.GenX.net_step_eq_program act dact dl ρ s η Ws⟩

theorem netsor_later_use_pivot_identity_holds : netsor_later_use_pivot_identity := by
  intro M mat tr σ φ ψ hφ K u hu hprev
  exact ⟨Programs.GenX.pivot_sq_eq mat tr σ ψ hφ hu hprev,
    fun hju hj hdep => Programs.GenX.pivot_ne_of_dep mat tr σ ψ hφ hu hju hprev hj hdep⟩

theorem netsor_mlp_t_steps_identity_holds : netsor_mlp_t_steps_identity :=
  ⟨fun act dact dl η T ha hd hl hη hinj hdact hdact2 hdl hbd =>
    Programs.GenX.mlpT_limit ha hd hl hη hinj hdact hdact2 hdl hbd, Programs.GenX.tanh_logistic_T_hyps⟩

theorem netsor_yang_zdot_identity_holds : netsor_yang_zdot_identity := by
  intro M mat tr σ φ ψ hφ K k hK hpiv
  exact ⟨fun i hi hic j => Programs.GenX.yangW_dual hpiv hi hic j,
    fun t ht htc => Programs.GenX.zdotC_eq_sum hpiv ht htc,
    fun ξ => Programs.GenX.yang_form hφ hK hpiv ξ,
    fun j hj hjc => Programs.GenX.yangA_eq_cov hφ hpiv hj hjc,
    fun hφd j hj hjc => Programs.GenX.yangA_eq_deriv hφ hφd hpiv hj hjc⟩

theorem netsor_zdot_identification_identity_holds : netsor_zdot_identification_identity :=
  fun mat tr σ φ ψ hφ K => Programs.GenX.zdot_identification mat tr σ ψ hφ K

theorem netsor_mlp_t_steps_executed_identity_holds : netsor_mlp_t_steps_executed_identity := by
  intro act dact dl η T
  exact ⟨fun Ws t ht => Programs.GenX.tState_out ht,
    fun ha hd hl hη hinj hdact hdact2 hdl hbd t ht ε hε =>
      Programs.GenX.tExec_out_limit ha hd hl hη hinj hdact hdact2 hdl hbd ht ε hε⟩

theorem netsor_mlp_tanh_logistic_identity_holds : netsor_mlp_tanh_logistic_identity :=
  ⟨Programs.GenX.tanh_logistic_hyps, fun y hy => Programs.GenX.squared_loss_hyps y hy,
    fun ρ s η ε hε => Programs.GenX.tanh_logistic_out_after_limit ρ s η ε hε⟩

theorem training_step_exact_identity_holds : training_step_exact_identity :=
  Programs.Training.training_step_exact

theorem training_step_mup_limit_identity_holds : training_step_mup_limit_identity :=
  Programs.Training.training_step_mup_limit

theorem training_step_ntk_contrast_identity_holds : training_step_ntk_contrast_identity :=
  Programs.Training.training_step_ntk_contrast

theorem training_multistep_mup_limit_identity_holds : training_multistep_mup_limit_identity :=
  Programs.Training.training_multistep_mup_limit

theorem training_adam_step_limit_identity_holds : training_adam_step_limit_identity :=
  Programs.Training.training_adam_step_limit

theorem training_adam_feature_positivity_identity_holds : training_adam_feature_positivity_identity := by
  intro d φ φ' dloss Lφ M β₁ β₂ η ε ξ hφ hφ' hM hℓ hβ₁ hβ₂ hη hε hχ hξ hsupp
  exact Programs.Training.adam_feature_limit_pos_of_input_support
    hφ hφ' hM hℓ hβ₁ hβ₂ hη hε hχ hξ hsupp

theorem training_batch_sgd_limit_identity_holds : training_batch_sgd_limit_identity :=
  Programs.Training.training_batch_sgd_limit

theorem training_adam_multistep_limit_identity_holds : training_adam_multistep_limit_identity :=
  Programs.Training.training_adam_multistep_limit

end TensorEngine
