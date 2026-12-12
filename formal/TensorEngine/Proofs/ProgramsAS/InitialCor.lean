/- Programs with initial vectors at the claim level (`netsor_initial_vectors`, from `iv_master_complete`); composed
   with the BP-like Gaussian limit, TP2's master theorem with input G-vars (`netsor_bplike_inputs`). -/
import TensorEngine.Generated.ProgramsAS
import TensorEngine.Proofs.ProgramsAS.InitialBP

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
  have hC := iv_master_complete mat tr σ μ S K Rate.rateIdeal_invSqRate hφ hψ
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
  exact fun mat tr σ φ μ S ro K hφ hS hμ hro hBP => bplike_inputs 2 mat tr σ φ μ S ro K hφ hS hμ hro hBP

end TensorEngine.ProgramsAS
