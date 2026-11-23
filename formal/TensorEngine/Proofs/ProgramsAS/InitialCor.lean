/- Programs with initial vectors at the claim level (`netsor_initial_vectors`, from `iv_master_complete`); composed
   with the BP-like Gaussian limit, TP2's master theorem with input G-vars (`netsor_bplike_inputs`). -/
import TensorEngine.Generated.ProgramsAS
import TensorEngine.Proofs.Programs.Initial.BPLike
import TensorEngine.Proofs.ProgramsAS.Initial

open MeasureTheory Filter Topology
open scoped MatrixOrder ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate Programs
open Limits (PseudoLipschitz)

/-- **Master theorem with Gaussian initial vectors.** -/
theorem netsor_initial_vectors : netsor_initial_vectors_identity := by
  intro M d mat tr σ φ ψ μ S K
  refine ⟨fun n => ?_, fun n Ws => IV.gvarsT_enc mat tr σ φ ψ μ (CFC.sqrt S) Ws K,
    IV.zV_init mat tr σ φ ψ μ (CFC.sqrt S) K, IV.zV_congr mat tr σ φ ψ μ (CFC.sqrt S) K, fun hφ hψ => ?_⟩
  · rw [IV.map_encSplit, IV.ivLaw]
    simp only [IV.ivRow_eq]
  have hC := iv_master_complete mat tr σ μ S K hφ hψ
  refine ⟨⟨?_, ?_, ?_⟩, fun P q hq hlaw => ⟨?_, ?_, ?_⟩⟩
  · exact hC.1
  · exact hC.2.1
  · exact hC.2.2
  · exact fun f L p hf => ae_tendsto_of_invSq (hC.1 f L p hf) P q hq hlaw
  · exact fun h L p hh => ae_tendsto_of_invSq (hC.2.1 h L p hh) P q hq hlaw
  · exact ae_all_tendsto_of_invSq (X := fun b n q => IV.momV ψ q.1 (IV.gvarsV mat tr σ φ ψ n q.1 K q.2) b) hC.2.2
      P q hq hlaw

/-- **TP2's BP-like master theorem with Gaussian input G-vars**, and TP1's transpose-free case. -/
theorem netsor_bplike_inputs : netsor_bplike_inputs_identity := by
  refine ⟨fun tr φ K htr => IV.bplikeV_of_tr_false tr φ htr, ?_⟩
  intro M d mat tr σ φ μ S ro K hφ hS hμ hro hBP
  have hE := IV.bplike_enc mat tr φ hμ (IV.sqrt_block ro hro) hBP
  have hz := IV.zV_eq_zBP mat tr σ φ hφ hE
  have hIV := (netsor_initial_vectors mat tr σ (IV.liftV φ) IV.zeroV μ S K).2.2.2.2 (IV.jointPLV_liftV φ hφ)
    IV.jointPLV_zeroV
  have hsym : ∀ i j, CFC.sqrt S j i = CFC.sqrt S i j := fun i j => by
    simpa using (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg S)).isHermitian.apply i j
  refine ⟨IV.zBP_affine mat tr σ φ μ (CFC.sqrt S) K, fun i j => ?_, IV.cov_cross mat tr σ φ hφ,
    IV.cov_gvars mat tr σ φ hφ, fun I hI f L p hf ε hε => ?_, fun P q hq hlaw f L p hf => ?_⟩
  · rw [IV.cov_inputs mat tr σ φ hφ hE]
    conv_rhs => rw [← CFC.sqrt_mul_sqrt_self S hS.nonneg]
    rw [Matrix.mul_apply]
    exact Finset.sum_congr rfl fun l _ => by rw [hsym l j]
  · obtain ⟨C, hC, hb⟩ := hIV.1.1 f L p hf ε hε
    have h := hI.of_inv_sq (fun n => prob_le_one) hC hb
    simp only [hz] at h
    exact h
  · have h := (hIV.2 P q hq hlaw).1 f L p hf
    simp only [hz] at h
    exact h

end TensorEngine.ProgramsAS
