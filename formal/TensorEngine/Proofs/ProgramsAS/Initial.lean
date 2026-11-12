/- Programs with initial vectors at the claim level (`netsor_initial_vectors`): the law of the encoding, the exact
   encoding, the rate-ideal master theorem (`IV.iv_master_I`) and a.s. convergence under any coupling. -/
import TensorEngine.Generated.ProgramsAS
import TensorEngine.Proofs.Programs.Initial.Limit
import TensorEngine.Proofs.Programs.Initial.Master
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate Programs

/-- **Master theorem with Gaussian initial vectors.** -/
theorem netsor_initial_vectors : netsor_initial_vectors_identity := by
  intro M d mat tr σ φ ψ μ S K
  refine ⟨fun n => ?_, fun n Ws => IV.gvarsT_enc mat tr σ φ ψ μ (CFC.sqrt S) Ws K,
    IV.zV_init mat tr σ φ ψ μ (CFC.sqrt S) K, IV.zV_congr mat tr σ φ ψ μ (CFC.sqrt S) K, fun hφ hψ => ?_⟩
  · rw [IV.map_encSplit, IV.ivLaw]
    simp only [IV.ivRow_eq]
  have hR : ∀ I, RateIdeal I →
      (IV.MomentFreeV φ ∨ RankStableI I (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d)
        (IV.encPhi μ (CFC.sqrt S) φ) (IV.encPsi μ (CFC.sqrt S) ψ) (d + K)) →
      RankStableI I (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) (IV.encPhi μ (CFC.sqrt S) φ)
        (IV.encPsi μ (CFC.sqrt S) ψ) (d + K) :=
    fun I hI h => h.elim (fun hMF => IV.iv_rankStableI_of_momentFree mat tr σ μ _ hI hφ hψ hMF K) id
  refine ⟨fun I hI h => IV.iv_master_I mat tr σ μ hI hφ hψ S K (hR I hI h), fun h Ω _ P q hq hlaw => ?_⟩
  have hM := IV.iv_master_I mat tr σ μ rateIdeal_summableRate hφ hψ S K (hR _ rateIdeal_summableRate h)
  refine ⟨fun f L p hf => ae_tendsto_of_summable (μ := fun n => IV.ivLaw M n μ S) (hM.1 f L p hf) P q hq hlaw, ?_⟩
  refine ae_all_iff.2 fun b => ?_
  by_cases hb : b ≤ K
  · exact (ae_tendsto_of_summable (μ := fun n => IV.ivLaw M n μ S) (hM.2 b hb) P q hq hlaw).mono
      fun ω h _ => h
  · exact Eventually.of_forall fun ω h => absurd h hb

end TensorEngine.ProgramsAS
