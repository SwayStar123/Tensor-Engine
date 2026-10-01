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
   as special cases), `Example` (the hypotheses are satisfiable; GIA fails under them)). -/
import TensorEngine.Generated.Programs
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Programs.Examples
import TensorEngine.Proofs.Programs.Transpose.MasterT
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.General.Example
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

theorem training_step_exact_identity_holds : training_step_exact_identity :=
  Programs.Training.training_step_exact

theorem training_step_mup_limit_identity_holds : training_step_mup_limit_identity :=
  Programs.Training.training_step_mup_limit

theorem training_step_ntk_contrast_identity_holds : training_step_ntk_contrast_identity :=
  Programs.Training.training_step_ntk_contrast

end TensorEngine
