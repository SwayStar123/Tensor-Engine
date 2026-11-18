/- Proofs of the generated claim statements of area Stability (`TensorEngine/Generated/Stability.lean`, generated
   from `tensor_engine/claims/stability.py`). One `<claim>_identity_holds` per claim. The work is in
   `Proofs/Programs/Stability/` (`OpNorm.lean`, `Perturb.lean`, `Transfer.lean`, `Program.lean`, `Inputs.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Stability
import TensorEngine.Proofs.Programs.Stability.Inputs
import TensorEngine.Proofs.Programs.Stability.Program

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem gaussian_matrix_operator_norm_identity_holds : gaussian_matrix_operator_norm_identity :=
  fun M w => ⟨Programs.Stab.opNorm_bad_le M w, Programs.Stab.opNormBoundC_eight M w⟩

theorem program_stability_identity_holds : program_stability_identity :=
  ⟨fun mat tr X X' K hin =>
    Programs.Stab.gvars_msClose (Programs.Stab.opNormBound_holds _) mat tr (fun _ _ => X) (fun _ _ => X') K hin,
   fun G G' hd hb _f _L hf => Programs.Stab.avg_transfer G G' hd hb hf⟩

theorem program_stability_quantitative_identity_holds : program_stability_quantitative_identity :=
  fun mat tr X X' K θ hin => Programs.Stab.gvars_msApprox64 mat tr X X' K θ hin

theorem program_stability_inputs_identity_holds : program_stability_inputs_identity :=
  ⟨fun mat tr X X' K φ L hφ hX herr =>
      Programs.Stab.gvars_msClose (Programs.Stab.opNormBound_holds _) mat tr (fun _ _ => X) (fun _ _ => X') K
        (Programs.Stab.hin_rowwise mat tr X X' K φ L hφ hX herr),
   fun φ _L hφ G G' hd => Programs.Stab.msToZero_rowwise φ hφ G G' hd,
   fun b _B _L hbB hbL c G G' hd hui => Programs.Stab.msToZero_bddLip_mul b hbB hbL c G G' hd hui,
   fun A cR h hc => Programs.Stab.empUI_of_tendsto A cR h hc,
   fun c R => Programs.Stab.pseudoLipschitz_cutoff c R,
   fun _μ _f hf => Programs.Stab.exists_cutoff_integral_lt hf⟩

end TensorEngine
