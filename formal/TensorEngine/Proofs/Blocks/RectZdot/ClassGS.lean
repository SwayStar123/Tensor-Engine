/- Rectangular-class Ż: Gram-Schmidt identities with zero pivots. The residual of the block input of use s at channel c is
   `bChol c s s * bDir c s` pointwise (a zero pivot makes the residual a continuous function of zero second moment,
   hence zero), so every input is the Cholesky combination of the directions of its class, and the Gram matrix is
   reconstructed by the Cholesky factor (`bGram_eq_sum`). -/
import TensorEngine.Proofs.Blocks.RectZdot.Gain

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-- A pseudo-Lipschitz function with zero second moment under the Gaussian row vanishes everywhere. -/
lemma eq_zero_of_integral_sq {N : ℕ} {f : (Fin N → ℝ) → ℝ} (hf : Plx f)
    (h : ∫ ξ, f ξ * f ξ ∂(stdPi N) = 0) (ξ : Fin N → ℝ) : f ξ = 0 := by
  by_contra hne
  obtain ⟨L, p, hpl⟩ := hf.pl
  have := isOpenPosMeasure_stdPi N
  have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi N) (x := ξ)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hne hne)
  simp only [Pi.mul_apply] at hp
  linarith

/-- The Gram-Schmidt recursion of `bDir`, as a statement about `gsVec` in the L² module. -/
lemma gsVec_hD (hPL : BlockPL S) (K : ℕ) (b : Fin D) (m : ℕ) (c : Fin (2 * S.M)) :
    ∀ s < m, cls S.mat S.tr s = c →
      gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) s =
        (cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s s)⁻¹ •
        (bInpPL S hPL K s b - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
            gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) t else 0 :
              plSub (K * (D * D)))) := by
  intro s _ _
  rw [gsVec_eq]
  congr 3
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with h
  · rw [h]
  · rfl

/-- **The residual of a use is its pivot times its direction** (no nondegeneracy). -/
lemma bRes_eq_chol_mul_dir (hPL : BlockPL S) (K s : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    bRes S K s b ξ = bChol S K b s s * bDir S K b ξ s := by
  by_cases h0 : bChol S K b s s = 0
  · rw [h0, zero_mul]
    obtain ⟨-, -, hR, -⟩ := gs_bilin0 (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) l2Form_symm
      l2Form_nonneg (u := s) (fun s' => gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b)
        (cls S.mat S.tr s') s') (fun s' hs' hc => by
          rw [← hc]
          exact gsVec_hD S hPL K b (s + 1) (cls S.mat S.tr s') s' (by omega) rfl)
    have h3 := hR s le_rfl rfl
    have hL : cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s s = 0 := h0
    rw [hL] at h3
    set res : plSub (K * (D * D)) := bInpPL S hPL K s b - ∑ t : Fin s, if cls S.mat S.tr t = cls S.mat S.tr s then
      cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
        gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) t else 0 with hres
    have hfun : ∀ ξ, (res : (Fin (K * (D * D)) → ℝ) → ℝ) ξ = bRes S K s b ξ := by
      intro ξ
      simp only [hres, Submodule.coe_sub, Pi.sub_apply, Submodule.coe_sum, Finset.sum_apply, bRes]
      congr 1
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with hc
      · simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
        rw [← hc, gsVec_bDir S hPL K b t ξ]
        rfl
      · rfl
    have hint : ∫ ξ, bRes S K s b ξ * bRes S K s b ξ ∂(stdPi (K * (D * D))) = 0 := by
      have := h3
      rw [l2Form_apply] at this
      simp only [hfun] at this
      rw [this]
      ring
    exact eq_zero_of_integral_sq (plx_bRes S hPL K s b) hint ξ
  · rw [bDir.eq_1, bRes, ← mul_assoc, mul_inv_cancel₀ h0, one_mul]
    rfl

/-- **The input of a use is the Cholesky combination of the directions of its class.** -/
lemma bInp_eq_sum_dir (hPL : BlockPL S) (K s : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    bInp S K s b ξ = (∑ t : Fin s, if cls S.mat S.tr t = cls S.mat S.tr s then
        bChol S K b s t * bDir S K b ξ t else 0) + bChol S K b s s * bDir S K b ξ s := by
  rw [← bRes_eq_chol_mul_dir S hPL K s b ξ, bRes]
  ring

end TensorEngine.Blocks
