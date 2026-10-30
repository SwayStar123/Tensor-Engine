/- Rectangular-class Ż: Gram-Schmidt identities with zero pivots. The residual of the block input of use s at channel c is
   `bChol c s s * bDir c s` pointwise (a zero pivot makes the residual a continuous function of zero second moment,
   hence zero), so every input is the Cholesky combination of the directions of its class, and the Gram matrix is
   reconstructed by the Cholesky factor (`bGram_eq_sum`). -/
import TensorEngine.Proofs.Blocks.RectZdot.Gain
import TensorEngine.Proofs.Programs.General.X.MYang

set_option linter.deprecated false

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

/-- The Gram-Schmidt recursion of the L² directions, with every direction taken in its own class. -/
lemma gsVec_hD (hPL : BlockPL S) (K : ℕ) (b : Fin D) (s : ℕ) :
    gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) s =
      (cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s s)⁻¹ •
      (bInpPL S hPL K s b - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
          gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr t) t else 0 :
            plSub (K * (D * D)))) := by
  rw [gsVec_eq]
  have hsum : (∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
          gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) t else 0 :
            plSub (K * (D * D))))
      = ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
          gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr t) t else 0 :
            plSub (K * (D * D))) := by
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with h
    · rw [h]
    · rfl
  rw [hsum]

/-- The residual function of the L² Gram-Schmidt step is `bRes`. -/
lemma coe_res (hPL : BlockPL S) (K s : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    ((bInpPL S hPL K s b - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
          gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr t) t else 0 :
            plSub (K * (D * D))) : plSub (K * (D * D))) : (Fin (K * (D * D)) → ℝ) → ℝ) ξ = bRes S K s b ξ := by
  simp only [Submodule.coe_sub, Pi.sub_apply, Submodule.coe_sum, Finset.sum_apply, bRes]
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with hc
  · simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
    rw [gsVec_bDir S hPL K b t ξ]
    rfl
  · rfl

/-- **The residual of a use is its pivot times its direction** (no nondegeneracy). -/
lemma bRes_eq_chol_mul_dir (hPL : BlockPL S) (K s : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    bRes S K s b ξ = bChol S K b s s * bDir S K b ξ s := by
  by_cases h0 : bChol S K b s s = 0
  · rw [h0, zero_mul]
    obtain ⟨-, -, hR, -⟩ := gs_bilin0 (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) l2Form_symm
      l2Form_nonneg (u := s) (fun s' => gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b)
        (cls S.mat S.tr s') s') (fun s' _ hc => by
          rw [← hc]
          exact gsVec_hD S hPL K b s')
    have h3 := hR s le_rfl rfl
    have hL : cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s s = 0 := h0
    rw [hL, l2Form_apply] at h3
    have hint : ∫ ξ, bRes S K s b ξ * bRes S K s b ξ ∂(stdPi (K * (D * D))) = 0 := by
      have h4 : ∫ ξ, bRes S K s b ξ * bRes S K s b ξ ∂(stdPi (K * (D * D))) = 0 ^ 2 := by
        rw [← h3]
        congr 1
        funext ξ
        rw [coe_res S hPL K s b ξ]
      rw [h4]
      norm_num
    exact eq_zero_of_integral_sq (plx_bRes S hPL K s b) hint ξ
  · rw [bDir.eq_1, bRes, ← mul_assoc, mul_inv_cancel₀ h0, one_mul]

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
  have e : ∀ ξ, bDir S K b ξ t * ∑ w : Fin m, v w * bDir S K b ξ w
      = ∑ w : Fin m, v w * (bDir S K b ξ t * bDir S K b ξ w) := fun ξ => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun w _ => by ring
  simp only [e]
  rw [integral_finsetSum _ fun w _ => (hint w).const_mul (v w)]
  refine Finset.sum_congr rfl fun w _ => ?_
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
  have e2 : ∀ ξ, bInp S K u b ξ * bInp S K j b ξ = ∑ w : Fin m, (if cls S.mat S.tr w = cls S.mat S.tr u then
      bChol S K b u w else 0) * (bDir S K b ξ w * bInp S K j b ξ) := fun ξ => by
    rw [e ξ, Finset.sum_mul]
    exact Finset.sum_congr rfl fun w _ => by ring
  simp only [e2]
  rw [integral_finsetSum _ fun w _ => (hint w).const_mul _]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [integral_const_mul]
  split_ifs with hw
  · rw [integral_dir_inp S hPL K b (hw.trans huj)]
  · simp

/-! ### The class-normalised directions -/

lemma gsVec_hDc (hPL : BlockPL S) (K k s : ℕ) :
    gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr s) s =
      (cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s s)⁻¹ •
      (cInpPL S hPL K k s - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s t •
          gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr t) t else 0 :
            Fin (S.outD k) → plSub (K * (D * D)))) := by
  rw [gsVec_eq]
  have hsum : (∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s t •
          gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr s) t else 0 :
            Fin (S.outD k) → plSub (K * (D * D))))
      = ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
        cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s t •
          gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr t) t else 0 :
            Fin (S.outD k) → plSub (K * (D * D))) := by
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with h
    · rw [h]
    · rfl
  rw [hsum]

lemma plx_cDir (hPL : BlockPL S) (K k : ℕ) (a : Fin (S.outD k)) (s : ℕ) :
    Plx fun ξ => cDir S K k (S.chO k a) ξ s := by
  have h : (fun ξ => cDir S K k (S.chO k a) ξ s) = ((gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr)
      (cInpPL S hPL K k) (cls S.mat S.tr s) s a : plSub (K * (D * D))) : (Fin (K * (D * D)) → ℝ) → ℝ) :=
    funext fun ξ => (gsVec_cDir S hPL K k s a ξ).symm
  rw [h]
  exact (gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr s) s a).2

/-- **The class-normalised directions of one class are orthonormal or zero** (no pivot hypothesis). -/
lemma cDir_orth0 (hPL : BlockPL S) (K k : ℕ) {t u : ℕ} (htu : cls S.mat S.tr t = cls S.mat S.tr u) :
    (∑ a : Fin (S.outD k), ∫ ξ, cDir S K k (S.chO k a) ξ t * cDir S K k (S.chO k a) ξ u
      ∂(stdPi (K * (D * D)))) / S.outD k = if t = u ∧ cChol S K k t t ≠ 0 then 1 else 0 := by
  have h := gs_orth_class (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) cForm_symm
    cForm_nonneg (k := t + u + 1) (w := cls S.mat S.tr u)
    (fun s => gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr s) s)
    (fun s _ _ => gsVec_hDc S hPL K k s) t (by omega) htu u (by omega) rfl
  rw [gram_cForm] at h
  simp only [cForm_apply, l2Form_apply] at h
  have e : ∑ a : Fin (S.outD k), ∫ ξ, cDir S K k (S.chO k a) ξ t * cDir S K k (S.chO k a) ξ u
        ∂(stdPi (K * (D * D)))
      = ∑ a : Fin (S.outD k), ∫ ξ, (gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k)
          (cls S.mat S.tr t) t a : (Fin (K * (D * D)) → ℝ) → ℝ) ξ *
        (gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k)
          (cls S.mat S.tr u) u a : (Fin (K * (D * D)) → ℝ) → ℝ) ξ ∂(stdPi (K * (D * D))) := by
    refine Finset.sum_congr rfl fun a _ => ?_
    congr 1
    funext ξ
    rw [gsVec_cDir S hPL K k t a ξ, gsVec_cDir S hPL K k u a ξ]
  rw [e, div_eq_inv_mul]
  exact h

/-- The input of a use with a nonzero class pivot is the Cholesky combination of the class directions. -/
lemma bInp_eq_sum_cDir (K k : ℕ) {s m : ℕ} (hm : s < m) (hs : cChol S K k s s ≠ 0) (a : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    bInp S K s a ξ = ∑ w : Fin m, if cls S.mat S.tr w = cls S.mat S.tr s then
      cChol S K k s w * cDir S K k a ξ w else 0 := by
  rw [sum_fin_upto (f := fun w => if cls S.mat S.tr w = cls S.mat S.tr s then
      cChol S K k s w * cDir S K k a ξ w else 0) hm
    (fun w hw => by simp only [cChol, cholRec_gt _ _ hw, zero_mul, ite_self]), if_pos rfl, cDir.eq_1,
    ← mul_assoc, mul_inv_cancel₀ hs, one_mul]
  simp

/-- E[(Σ_w x_w D^C_w)(Σ_w y_w D^C_w)] under the class form: the weights at the nonzero class pivots. -/
lemma class_integral_comb (hPL : BlockPL S) (K k : ℕ) {m : ℕ} (c0 : Fin (2 * S.M)) (x y : Fin m → ℝ)
    (hx : ∀ w : Fin m, x w ≠ 0 → cls S.mat S.tr w = c0) (hy : ∀ w : Fin m, y w ≠ 0 → cls S.mat S.tr w = c0) :
    (∑ a : Fin (S.outD k), ∫ ξ, (∑ w : Fin m, x w * cDir S K k (S.chO k a) ξ w) *
        (∑ w : Fin m, y w * cDir S K k (S.chO k a) ξ w) ∂(stdPi (K * (D * D)))) / S.outD k
      = ∑ w : Fin m, if cChol S K k w w ≠ 0 then x w * y w else 0 := by
  have hint : ∀ (a : Fin (S.outD k)) (w w' : Fin m), Integrable
      (fun ξ => cDir S K k (S.chO k a) ξ w * cDir S K k (S.chO k a) ξ w') (stdPi (K * (D * D))) :=
    fun a w w' => integrable_mul_plx (plx_cDir S hPL K k a w) (plx_cDir S hPL K k a w')
  have e1 : ∀ a : Fin (S.outD k), ∫ ξ, (∑ w : Fin m, x w * cDir S K k (S.chO k a) ξ w) *
        (∑ w : Fin m, y w * cDir S K k (S.chO k a) ξ w) ∂(stdPi (K * (D * D)))
      = ∑ w : Fin m, ∑ w' : Fin m, x w * y w' *
          ∫ ξ, cDir S K k (S.chO k a) ξ w * cDir S K k (S.chO k a) ξ w' ∂(stdPi (K * (D * D))) := by
    intro a
    have : ∀ ξ, (∑ w : Fin m, x w * cDir S K k (S.chO k a) ξ w) * (∑ w : Fin m, y w * cDir S K k (S.chO k a) ξ w)
        = ∑ w : Fin m, ∑ w' : Fin m, x w * y w' * (cDir S K k (S.chO k a) ξ w * cDir S K k (S.chO k a) ξ w') :=
      fun ξ => by
        rw [Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun w' _ => by ring
    simp only [this]
    rw [integral_finsetSum _ fun w _ => integrable_finsetSum _ fun w' _ => (hint a w w').const_mul _]
    refine Finset.sum_congr rfl fun w _ => ?_
    rw [integral_finsetSum _ fun w' _ => (hint a w w').const_mul _]
    exact Finset.sum_congr rfl fun w' _ => by rw [integral_const_mul]
  simp only [e1]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [Finset.sum_comm, Finset.sum_div]
  have hterm : ∀ w' : Fin m, (∑ a : Fin (S.outD k), x w * y w' *
        ∫ ξ, cDir S K k (S.chO k a) ξ w * cDir S K k (S.chO k a) ξ w' ∂(stdPi (K * (D * D)))) / S.outD k
      = if w = w' ∧ cChol S K k w w ≠ 0 then x w * y w' else 0 := by
    intro w'
    by_cases h0 : x w * y w' = 0
    · simp [h0]
    · have hxw : x w ≠ 0 := left_ne_zero_of_mul h0
      have hyw : y w' ≠ 0 := right_ne_zero_of_mul h0
      rw [← Finset.mul_sum, mul_div_assoc, cDir_orth0 S hPL K k ((hx w hxw).trans (hy w' hyw).symm)]
      simp only [Fin.val_inj]
      split_ifs <;> simp
  simp only [hterm]
  rw [Finset.sum_eq_single w]
  · by_cases hp : cChol S K k w w ≠ 0 <;> simp [hp]
  · intro w' _ hw'
    have : ¬ w = w' := fun h => hw' h.symm
    simp [this]
  · simp

/-- **Cholesky reconstruction of the class Gram** (nonzero class pivots). -/
lemma cGram_eq_sum (hPL : BlockPL S) (K k : ℕ) {u j m : ℕ} (huj : cls S.mat S.tr u = cls S.mat S.tr j)
    (hu : u < m) (hj : j < m) (hpu : cChol S K k u u ≠ 0) (hpj : cChol S K k j j ≠ 0) :
    cGram S K k u j = ∑ w : Fin m, if cls S.mat S.tr w = cls S.mat S.tr u then
      cChol S K k u w * cChol S K k j w else 0 := by
  have h := class_integral_comb S hPL K k (m := m) (cls S.mat S.tr u)
    (fun w => if cls S.mat S.tr w = cls S.mat S.tr u then cChol S K k u w else 0)
    (fun w => if cls S.mat S.tr w = cls S.mat S.tr u then cChol S K k j w else 0)
    (fun w hw => by
      by_contra hne
      exact hw (by simp [hne])) (fun w hw => by
      by_contra hne
      exact hw (by simp [hne]))
  have e : ∀ (a : Fin (S.outD k)) ξ,
      bInp S K u (S.chO k a) ξ * bInp S K j (S.chO k a) ξ
        = (∑ w : Fin m, (if cls S.mat S.tr w = cls S.mat S.tr u then cChol S K k u w else 0) *
            cDir S K k (S.chO k a) ξ w) *
          (∑ w : Fin m, (if cls S.mat S.tr w = cls S.mat S.tr u then cChol S K k j w else 0) *
            cDir S K k (S.chO k a) ξ w) := by
    intro a ξ
    rw [bInp_eq_sum_cDir S K k hu hpu (S.chO k a) ξ, bInp_eq_sum_cDir S K k hj hpj (S.chO k a) ξ, ← huj]
    congr 1 <;> exact Finset.sum_congr rfl fun w _ => by split_ifs <;> simp
  unfold cGram
  simp only [e]
  rw [h]
  refine Finset.sum_congr rfl fun w _ => ?_
  by_cases hw : cls S.mat S.tr w = cls S.mat S.tr u
  · by_cases hpw : cChol S K k w w = 0
    · have h1 : cChol S K k u w = 0 := by
        by_contra hne
        exact cholRec_pivot_ne_zero _ _ hne hpw
      simp [hw, hpw, h1]
    · simp [hw, hpw]
  · simp [hw]

end TensorEngine.Blocks
