/- Programs with initial vectors at the claim level (`netsor_initial_vectors`): the law of the encoding, the exact
   encoding, the rate-ideal master theorem (`IV.iv_master_I`) and a.s. convergence under any coupling; composed
   with the BP-like Gaussian limit, TP2's master theorem with input G-vars (`netsor_bplike_inputs`). -/
import TensorEngine.Generated.ProgramsAS
import TensorEngine.Proofs.Programs.Initial.BPLike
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
  · have h := (hIV.1 I hI (Or.inl (IV.momentFreeV_liftV φ))).1 f L p hf ε hε
    simp only [hz] at h
    exact h
  · have h := (hIV.2 (Or.inl (IV.momentFreeV_liftV φ)) P q hq hlaw).1 f L p hf
    simp only [hz] at h
    exact h

end TensorEngine.ProgramsAS
