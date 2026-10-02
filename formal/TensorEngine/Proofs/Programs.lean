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
   first- and later-use pivots, the limit), `MYang` (Yang's form of the Ż coefficients), `MlpTExec` (the T-step program is T executed SGD steps))). -/
import TensorEngine.Generated.Programs
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Programs.Examples
import TensorEngine.Proofs.Programs.Transpose.MasterT
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.General.Example
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.MStein
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.Programs.General.X.MYang
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.Programs.Training.Claims

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem netsor_resample_law_identity_holds : netsor_resample_law_identity := by
  intro M mat σ φ hφ n k
  exact Programs.resample_law mat σ hφ k

theorem netsor_reuse_master_theorem_identity_holds : netsor_reuse_master_theorem_identity := by
  intro M mat σ φ hφ k hND ψ L p hψ ε hε
  exact Programs.netsor_master_reuse mat σ φ hφ k hND ψ L p hψ ε hε

theorem netsor_reuse_limit_kernel_identity_holds : netsor_reuse_limit_kernel_identity := by
  intro M mat σ φ hφ k hND a b
  exact ⟨Programs.limit_kernel mat σ φ hφ k hND a b,
    fun ε hε => Programs.netsor_reuse_second_moments mat σ φ hφ k hND a b hε⟩

theorem netsor_transpose_resample_law_identity_holds : netsor_transpose_resample_law_identity := by
  intro M mat tr σ φ hφ n k hFB
  exact Programs.resampleT_law (σ := σ) hφ k hFB

theorem netsor_transpose_master_theorem_identity_holds : netsor_transpose_master_theorem_identity := by
  intro M mat tr σ φ hφ k hFB hND ψ L p hψ
  exact ⟨fun ε hε => Programs.netsorT_master mat tr σ φ hφ k hFB hND ψ L p hψ ε hε,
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
  intro M mat tr σ φ hφ K hND ψ L p hψ ε hε
  exact Programs.netsorGen_master mat tr σ φ hφ K hND ψ L p hψ ε hε

theorem netsor_general_special_cases_identity_holds : netsor_general_special_cases_identity := by
  intro M mat σ φ hφ
  exact ⟨fun K hND => Programs.netsorGen_reduces_to_reuse mat σ φ hφ hND,
    fun tr K hFB hNDT hNDG ψ L p hψ => Programs.netsorGen_agrees_fwdThenBwd mat tr σ φ hφ hFB hNDT hNDG ψ L p hψ⟩

theorem netsor_hypotheses_satisfiable_identity_holds : netsor_hypotheses_satisfiable_identity :=
  ⟨fun σ φ h0 h1 hσ0 hσ1 => Programs.nonDegenerateG_example σ φ h0 h1 hσ0 hσ1,
    fun σ φ h0 h1 h2 hσ0 hσ1 => Programs.gia_fails_example σ φ h0 h1 h2 hσ0 hσ1⟩

theorem netsor_moment_master_theorem_identity_holds : netsor_moment_master_theorem_identity := by
  intro M mat tr σ φ ψ hφ hψ K hND
  exact ⟨fun f L p hf ε hε => Programs.GenX.netsorGenM_master mat tr σ hφ hψ K hND f L p hf ε hε,
    fun b hb ε hε => Programs.GenX.netsorGenM_moments mat tr σ hφ hψ K hND hb ε hε⟩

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

theorem training_batch_sgd_limit_identity_holds : training_batch_sgd_limit_identity :=
  Programs.Training.training_batch_sgd_limit

theorem training_adam_multistep_limit_identity_holds : training_adam_multistep_limit_identity :=
  Programs.Training.training_adam_multistep_limit

end TensorEngine
