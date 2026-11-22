import TensorEngine.Generated.BPLikePlus
import TensorEngine.Proofs.Programs.BPLikePlus.SquareMaster

namespace TensorEngine

open scoped MatrixOrder

theorem netsor_bplike_plus_master_as_identity_holds : netsor_bplike_plus_master_as_identity := by
  intro M d mat tr σ φ ψ μ S K ro hS hμ hro hφ hψ hBP
  exact ProgramsAS.netsor_bplike_plus_master_as mat tr σ φ ψ μ S K ro hS hμ hro hφ hψ hBP

open Programs.IV.SquareWitness in
theorem netsor_bplike_plus_witness_identity_holds : netsor_bplike_plus_witness_identity := by
  let mat : ℕ → Fin 1 := fun _ => 0
  let σ : ℕ → ℝ := fun _ => 1
  let S : Matrix (Fin 2) (Fin 2) ℝ := 1
  let α := Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) 2
  have hμ (i : Fin 2) : ro i = true → μ i = 0 := by fin_cases i <;> simp [μ, ro]
  have hro (i j : Fin 2) : ro i ≠ ro j → S i j = 0 := by
    fin_cases i <;> fin_cases j <;> simp [S, ro, Matrix.one_apply]
  obtain ⟨hφ, hψ⟩ := regular
  have hBP := Programs.IV.bplikeFeedback_of_signed mat tr σ φ ψ μ S ro (fun _ => false) 2 signed
  -- The witness uses the moment rates, so its discarded coupling clause can use universe zero.
  obtain ⟨K, hK, hreg, _, _, hm, _⟩ := ProgramsAS.netsor_bplike_plus_master_as.{0}
    mat tr σ φ ψ μ S 2 ro Matrix.PosSemidef.one hμ hro hφ hψ hBP
  obtain ⟨hθ, hforward, hback, henergy⟩ :
      α 0 = 2 ∧ K 2 2 = 2 ∧ K 3 3 = 18 ∧ α 2 = 18 := by
    sorry
  refine ⟨hφ, hψ, hBP, ?_, ⟨K, hK, hforward, hback⟩, hθ, henergy, ?_, ?_⟩
  · norm_num [φ]
  · simpa only [← hθ] using hm 0 (by decide)
  · simpa only [← henergy] using hm 2 le_rfl

end TensorEngine
