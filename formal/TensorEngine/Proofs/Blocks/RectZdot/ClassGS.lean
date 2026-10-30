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

/-- A nonzero Cholesky entry has a nonzero pivot in its column. -/
lemma cholRec_pivot_ne_zero {M : ℕ} (c : ℕ → Fin M) (Γ : ℕ → ℕ → ℝ) {u t : ℕ} (h : cholRec c Γ u t ≠ 0) :
    cholRec c Γ t t ≠ 0 := by
  intro h0
  rcases lt_trichotomy t u with htu | rfl | htu
  · by_cases hc : c t = c u
    · rw [cholRec_lt_same c Γ htu hc, h0, div_zero] at h
      exact h rfl
    · exact h (cholRec_lt_ne c Γ htu hc)
  · exact h h0
  · exact h (cholRec_gt c Γ htu)

/-- The input of a use as a sum over any prefix of the uses. -/
lemma bInp_eq_sum_fin (hPL : BlockPL S) (K : ℕ) {s m : ℕ} (hm : s < m) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    bInp S K s b ξ = ∑ w : Fin m, (if cls S.mat S.tr w = cls S.mat S.tr s then
      bChol S K b s w * bDir S K b ξ w else 0) := by
  rw [sum_fin_upto (f := fun w => if cls S.mat S.tr w = cls S.mat S.tr s then
      bChol S K b s w * bDir S K b ξ w else 0) hm
    (fun w hw => by simp only [bChol, cholRec_gt _ _ hw, zero_mul, ite_self]), bInp_eq_sum_dir S hPL K s b ξ]
  simp

/-- E[D_t Σ_w v_w D_w] over directions of one class: the weights at the nonzero pivots. -/
lemma integral_dir_comb (hPL : BlockPL S) (K : ℕ) (b : Fin D) {t m : ℕ} (v : Fin m → ℝ)
    (hv : ∀ w : Fin m, v w ≠ 0 → cls S.mat S.tr w = cls S.mat S.tr t) :
    ∫ ξ, bDir S K b ξ t * ∑ w : Fin m, v w * bDir S K b ξ w ∂(stdPi (K * (D * D)))
      = ∑ w : Fin m, if t = w ∧ bChol S K b t t ≠ 0 then v w else 0 := by
  have hint : ∀ w : Fin m, Integrable (fun ξ => bDir S K b ξ t * bDir S K b ξ w) (stdPi (K * (D * D))) :=
    fun w => integrable_mul_plx (plx_bDir S hPL K b t) (plx_bDir S hPL K b w)
  simp only [Finset.mul_sum]
  rw [integral_finsetSum _ fun w _ => (hint w).const_mul (v w)] 
  refine Finset.sum_congr rfl fun w _ => ?_
  have e : ∀ ξ, bDir S K b ξ t * (v w * bDir S K b ξ w) = v w * (bDir S K b ξ t * bDir S K b ξ w) :=
    fun ξ => by ring
  simp only [e]
  rw [integral_const_mul]
  by_cases hw : v w = 0
  · simp [hw]
  · rw [bDir_orth0 S hPL K b (hv w hw).symm]
    split_ifs <;> simp

/-- E[D_t x̃_u] is the Cholesky entry L_ut, for two uses of one class. -/
lemma integral_dir_inp (hPL : BlockPL S) (K : ℕ) (b : Fin D) {t u : ℕ}
    (htu : cls S.mat S.tr t = cls S.mat S.tr u) :
    ∫ ξ, bDir S K b ξ t * bInp S K u b ξ ∂(stdPi (K * (D * D))) = bChol S K b u t := by
  have hm : u < t + u + 1 := by omega
  have e : ∀ ξ, bInp S K u b ξ = ∑ w : Fin (t + u + 1), (if cls S.mat S.tr w = cls S.mat S.tr u then
      bChol S K b u w else 0) * bDir S K b ξ w := fun ξ => by
    rw [bInp_eq_sum_fin S hPL K hm b ξ]
    exact Finset.sum_congr rfl fun w _ => by split_ifs <;> simp
  simp only [e]
  rw [integral_dir_comb S hPL K b _ (fun w hw => by
    by_contra hne
    exact hw (by simp [show ¬ cls S.mat S.tr w = cls S.mat S.tr u from fun h => hne (h.trans htu.symm)]))]
  rw [Finset.sum_eq_single ⟨t, by omega⟩]
  · by_cases hp : bChol S K b t t ≠ 0
    · simp [hp, ← htu]
    · simp only [ne_eq, not_not] at hp
      have : bChol S K b u t = 0 := by
        by_contra hne
        exact cholRec_pivot_ne_zero _ _ hne hp
      simp [this]
  · intro w _ hw
    have : ¬ t = (w : ℕ) := fun h => hw (Fin.ext h.symm)
    simp [this]
  · simp

/-- **Cholesky reconstruction of the per-channel Gram** (zero pivots allowed). -/
lemma bGram_eq_sum (hPL : BlockPL S) (K : ℕ) (b : Fin D) {u j : ℕ} (huj : cls S.mat S.tr u = cls S.mat S.tr j) {m : ℕ}
    (hu : u < m) :
    bGram S K b u j = ∑ w : Fin m, if cls S.mat S.tr w = cls S.mat S.tr u then
      bChol S K b u w * bChol S K b j w else 0 := by
  have e : ∀ ξ, bInp S K u b ξ = ∑ w : Fin m, (if cls S.mat S.tr w = cls S.mat S.tr u then
      bChol S K b u w else 0) * bDir S K b ξ w := fun ξ => by
    rw [bInp_eq_sum_fin S hPL K hu b ξ]
    exact Finset.sum_congr rfl fun w _ => by split_ifs <;> simp
  have hint : ∀ w : Fin m, Integrable (fun ξ => bDir S K b ξ w * bInp S K j b ξ) (stdPi (K * (D * D))) :=
    fun w => integrable_mul_plx (plx_bDir S hPL K b w) (bInpPL S hPL K j b).2
  unfold bGram
  simp only [e, Finset.sum_mul]
  rw [integral_finsetSum _ fun w _ => (hint w).const_mul _]
  refine Finset.sum_congr rfl fun w _ => ?_
  have e2 : ∀ ξ, (if cls S.mat S.tr w = cls S.mat S.tr u then bChol S K b u w else 0) * bDir S K b ξ w
      * bInp S K j b ξ = (if cls S.mat S.tr w = cls S.mat S.tr u then bChol S K b u w else 0)
      * (bDir S K b ξ w * bInp S K j b ξ) := fun ξ => by ring
  simp only [e2]
  rw [integral_const_mul]
  split_ifs with hw
  · rw [integral_dir_inp S hPL K b (hw.trans huj)]
  · simp

end TensorEngine.Blocks
