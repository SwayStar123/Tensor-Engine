/- TP2's BP-like master theorem with Gaussian input G-vars as a plain theorem (`bplike_inputs`), for users that must
   not rebuild with the claim file; the claim `netsor_bplike_inputs` is in `InitialCor`. -/
import TensorEngine.Proofs.Programs.Initial.BPLike
import TensorEngine.Proofs.ProgramsAS.Initial

open MeasureTheory Filter Topology
open scoped MatrixOrder ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate Programs
open Limits (PseudoLipschitz)

/-- BP-like programs with Gaussian input G-vars have the centred Gaussian limit, in every rate ideal and a.s. -/
theorem bplike_inputs {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
    (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool) (K : ℕ)
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (hS : S.PosSemidef)
    (hμ : ∀ i, ro i = true → μ i = 0) (hro : ∀ i j, ro i ≠ ro j → S i j = 0) (hBP : Programs.IV.BPLikeV tr φ ro K) :
    (∃ B : Fin (d + K) → Fin (d + K) → ℝ, ∀ ξ, Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ = Fin.append μ 0 + Programs.mv B ξ) ∧
    (∀ i j : Fin d, ∫ ξ, (Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.castAdd K i) - μ i) * (Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.castAdd K j) - μ j)
      ∂(Programs.stdPi (d + K)) = S i j) ∧
    (∀ (i : Fin d) (t : Fin K), ∫ ξ, (Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.castAdd K i) - μ i) * Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.natAdd d t)
      ∂(Programs.stdPi (d + K)) = 0) ∧
    (∀ s t : Fin K, ∫ ξ, Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.natAdd d s) * Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.natAdd d t) ∂(Programs.stdPi (d + K))
      = if mat s = mat t ∧ tr s = tr t then σ s * σ t
        * ∫ ξ, φ s (fun c => Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le d) c))
          * φ t (fun c => Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le d) c)) ∂(Programs.stdPi (d + K))
        else 0) ∧
    (∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I → ∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
      I (fun n => Programs.IV.ivLaw M n μ S {q | ε ≤ |(∑ j, f (Fin.append (q.1 j) (Programs.IV.gvarsV mat tr σ (Programs.IV.liftV φ) Programs.IV.zeroV n q.1 K q.2 j))) / n - ∫ ξ, f (Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ) ∂(Programs.stdPi (d + K))|})) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
      (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
      ∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ j, f (Fin.append ((q n ω).1 j) (Programs.IV.gvarsV mat tr σ (Programs.IV.liftV φ) Programs.IV.zeroV n (q n ω).1 K (q n ω).2 j))) / n) Filter.atTop (nhds (∫ ξ, f (Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K ξ) ∂(Programs.stdPi (d + K)))) := by
  have hE := IV.bplike_enc mat tr φ hμ (IV.sqrt_block ro hro) hBP
  have hz := IV.zV_eq_zBP mat tr σ φ hφ hE
  have hC := iv_master_complete mat tr σ μ S K (IV.jointPLV_liftV φ hφ) IV.jointPLV_zeroV
  have hsym : ∀ i j, CFC.sqrt S j i = CFC.sqrt S i j := fun i j => by
    simpa using (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg S)).isHermitian.apply i j
  refine ⟨IV.zBP_affine mat tr σ φ μ (CFC.sqrt S) K, fun i j => ?_, IV.cov_cross mat tr σ φ hφ,
    IV.cov_gvars mat tr σ φ hφ, fun I hI f L p hf ε hε => ?_, fun P q hq hlaw f L p hf => ?_⟩
  · rw [IV.cov_inputs mat tr σ φ hφ hE]
    conv_rhs => rw [← CFC.sqrt_mul_sqrt_self S hS.nonneg]
    rw [Matrix.mul_apply]
    exact Finset.sum_congr rfl fun l _ => by rw [hsym l j]
  · obtain ⟨C, hC', hb⟩ := hC.1 f L p hf ε hε
    have h := hI.of_inv_sq (fun n => prob_le_one) hC' hb
    simp only [hz] at h
    exact h
  · have h := ae_tendsto_of_invSq (hC.1 f L p hf) P q hq hlaw
    simp only [hz] at h
    exact h

end TensorEngine.ProgramsAS
