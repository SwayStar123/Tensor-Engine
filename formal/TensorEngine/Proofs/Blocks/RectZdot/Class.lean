/- Rectangular-class Ż: the class-normalised recursion. By `bZdot_eq_span` the Ż term of every output channel is
   Σ_j κ_j bInp_j(a) with κ independent of a. Under nonzero class pivots the inputs are the Cholesky combination of the
   class directions `cDir`, so the Ż term is Σ_w (Lᵀκ)_w cDir_w(a); the normal equations of the residual against the
   class Gaussians (`bGauss`, whose covariance is the class Gram, Cholesky-reconstructed) identify Lᵀκ with the class
   coefficients `cZdotC` (`rect_zdot_class`). -/
import TensorEngine.Proofs.Blocks.RectZdot.ClassSpan

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-! ### The normal equations of the residual against the Gaussian parts -/

/-- E[Ẑ_u(b) res_k(b)] for the Gaussian part of an opposite use u, from the pair projections. -/
lemma int_bGauss_res (hPL : BlockPL S) (hlab : LabInj S) {K k u : ℕ} (hk : k < K) (hu : u < k) (huo : OppUse S u k)
    (b : Fin (S.inD k)) :
    ∫ ξ, bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D)))
      = ∑ a : Fin (S.outD k), ∑ w : Fin k, if OppUse S w k then
          (Real.sqrt (S.dI (S.mat k)))⁻¹ * bChol S K (S.chO k a) u w * bProj S K k w (S.chO k a) (S.chI k b) else 0 := by
  have hint : ∀ (a : Fin (S.outD k)) (w : Fin k), Integrable (fun ξ : Fin (K * (D * D)) → ℝ =>
      rd ξ (eIdx w (S.chI k b) (S.chO k a)) * bRes S K k (S.chI k b) ξ) (stdPi (K * (D * D))) :=
    fun a w => integrable_mul_plx (plx_rd _ _) (plx_bRes S hPL K k (S.chI k b))
  have e : ∀ ξ : Fin (K * (D * D)) → ℝ, bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ
      = ∑ a : Fin (S.outD k), ∑ w : Fin k,
        ((Real.sqrt (S.dI (S.mat k)))⁻¹ * (if cls S.mat S.tr w = cls S.mat S.tr u then
          bChol S K (S.chO k a) u w else 0)) *
          (rd ξ (eIdx w (S.chI k b) (S.chO k a)) * bRes S K k (S.chI k b) ξ) := fun ξ => by
    rw [bGauss_eq_lin S hPL hlab hk hu huo b ξ, Fintype.sum_prod_type, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun w _ => by ring
  simp only [e]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun w _ => (hint a w).const_mul _]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun w _ => (hint a w).const_mul _]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [integral_const_mul]
  have hiff : cls S.mat S.tr w = cls S.mat S.tr u ↔ OppUse S w k := by
    rw [show cls S.mat S.tr (u : ℕ) = oppClass S.mat S.tr k from huo]
  by_cases hw : OppUse S w k
  · rw [ite_eq_left (hiff.2 hw), ite_eq_left hw, bProj]
  · rw [ite_eq_right (mt hiff.1 hw), ite_eq_right hw]
    ring

/-- Summed over the input channels, the projections are the block coefficients. -/
lemma sum_bGauss_res (hPL : BlockPL S) (hlab : LabInj S) {K k u : ℕ} (hk : k < K) (hu : u < k) (huo : OppUse S u k) :
    ∑ b : Fin (S.inD k), ∫ ξ, bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D)))
      = ∑ a : Fin (S.outD k), ∑ w : Fin k,
          if OppUse S w k then bChol S K (S.chO k a) u w * bZdotC S K k w (S.chO k a) else 0 := by
  simp only [int_bGauss_res S hPL hlab hk hu huo]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun w _ => ?_
  by_cases hw : OppUse S w k
  · simp only [ite_eq_left hw]
    rw [(rect_zdot_coef S hPL hlab hk a).2 w w.isLt hw]
    simp only [Finset.sum_div, Finset.mul_sum]
    exact Finset.sum_congr rfl fun b _ => by ring
  · simp [hw]

/-- E[Ż(a) x̃_u(a)] = Σ_w L_uw bZdotC_w(a). -/
lemma integral_bZdot_inp (hPL : BlockPL S) (hlab : LabInj S) {K k u : ℕ} (hk : k < K) (huo : OppUse S u k)
    (a : Fin (S.outD k)) :
    ∫ ξ, bZdot S K k (S.chO k a) ξ * bInp S K u (S.chO k a) ξ ∂(stdPi (K * (D * D)))
      = ∑ w : Fin k, if OppUse S w k then bChol S K (S.chO k a) u w * bZdotC S K k w (S.chO k a) else 0 := by
  have hint : ∀ w : Fin k, Integrable (fun ξ : Fin (K * (D * D)) → ℝ =>
      bDir S K (S.chO k a) ξ w * bInp S K u (S.chO k a) ξ) (stdPi (K * (D * D))) :=
    fun w => integrable_mul_plx (plx_bDir S hPL K _ w) (bInpPL S hPL K u _).2
  have e : ∀ ξ : Fin (K * (D * D)) → ℝ, bZdot S K k (S.chO k a) ξ * bInp S K u (S.chO k a) ξ
      = ∑ w : Fin k, if OppUse S w k then bZdotC S K k w (S.chO k a) *
          (bDir S K (S.chO k a) ξ w * bInp S K u (S.chO k a) ξ) else 0 := fun ξ => by
    rw [(rect_zdot_coef S hPL hlab hk a).1 ξ, Finset.sum_mul]
    refine Finset.sum_congr rfl fun w _ => ?_
    split_ifs
    · ring
    · simp
  simp only [e]
  rw [integral_finsetSum _ fun w _ => ?_]
  · refine Finset.sum_congr rfl fun w _ => ?_
    by_cases hw : OppUse S w k
    · simp only [ite_eq_left hw]
      rw [integral_const_mul, integral_dir_inp S hPL K (S.chO k a) (hw.trans huo.symm)]
      ring
    · simp [hw]
  · by_cases hw : OppUse S w k
    · simp only [ite_eq_left hw]
      exact (hint w).const_mul _
    · simp only [ite_eq_right hw]
      exact integrable_zero _ _ _

/-! ### The class coefficients -/

/-- The standardised Gaussian part of an opposite use is the Cholesky combination of the class Gaussians. -/
lemma gauss_eq_sum_cXi (K k : ℕ) {u m : ℕ} (hm : u < m) (hu : cChol S K k u u ≠ 0) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K u b ξ
      = ∑ w : Fin m, if cls S.mat S.tr w = cls S.mat S.tr u then cChol S K k u w * cXi S K k b ξ w else 0 := by
  rw [sum_fin_upto (f := fun w => if cls S.mat S.tr w = cls S.mat S.tr u then
      cChol S K k u w * cXi S K k b ξ w else 0) hm
    (fun w hw => by simp only [cChol, cholRec_gt _ _ hw, zero_mul, ite_self]), ite_eq_left rfl, cXi.eq_1,
    ← mul_assoc, mul_inv_cancel₀ hu, one_mul]
  simp

/-- The class coefficients solve the class normal equations of the residual. -/
lemma cChol_cZdotC (hPL : BlockPL S) {K k u : ℕ} (hu : u < k) (huo : OppUse S u k)
    (hpu : cChol S K k u u ≠ 0) (a : Fin (S.outD k)) :
    ∑ w : Fin k, (if OppUse S w k then cChol S K k u w * cZdotC S K k w else 0)
      = (∑ b : Fin (S.inD k), ∫ ξ, bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ
          ∂(stdPi (K * (D * D)))) / S.outD k := by
  have hout : 0 < S.outD k := a.pos
  rcases Nat.eq_zero_or_pos (S.inD k) with hin | hin
  · have : ∀ w : Fin k, cZdotC S K k w = 0 := fun w => by simp [cZdotC, hin]
    simp [this, hin]
  have hd : 0 < S.dI (S.mat k) := S.dI_pos_of hout hin
  have hsd : 0 < Real.sqrt (S.dI (S.mat k)) := Real.sqrt_pos.2 (by exact_mod_cast hd)
  have hso : 0 < Real.sqrt (S.outD k) := Real.sqrt_pos.2 (by exact_mod_cast hout)
  have hiff : ∀ w : Fin k, cls S.mat S.tr w = cls S.mat S.tr u ↔ OppUse S w k := fun w => by
    rw [show cls S.mat S.tr (u : ℕ) = oppClass S.mat S.tr k from huo]
  have hint : ∀ (b : Fin (S.inD k)) (w : Fin k), Integrable (fun ξ : Fin (K * (D * D)) → ℝ =>
      cXi S K k (S.chI k b) ξ w * bRes S K k (S.chI k b) ξ) (stdPi (K * (D * D))) :=
    fun b w => integrable_mul_plx (plx_cXi S K k _ w) (plx_bRes S hPL K k _)
  have h1 : ∀ b : Fin (S.inD k), Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) *
      ∫ ξ, bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D)))
      = ∑ w : Fin k, if OppUse S w k then cChol S K k u w *
          ∫ ξ, cXi S K k (S.chI k b) ξ w * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D))) else 0 := by
    intro b
    rw [← integral_const_mul]
    have e : ∀ ξ : Fin (K * (D * D)) → ℝ, Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) *
        (bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ)
        = ∑ w : Fin k, if OppUse S w k then cChol S K k u w *
            (cXi S K k (S.chI k b) ξ w * bRes S K k (S.chI k b) ξ) else 0 := fun ξ => by
      rw [← mul_assoc, gauss_eq_sum_cXi S K k hu hpu (S.chI k b) ξ, Finset.sum_mul]
      refine Finset.sum_congr rfl fun w _ => ?_
      by_cases hw : OppUse S w k
      · rw [ite_eq_left ((hiff w).2 hw), ite_eq_left hw]
        ring
      · rw [ite_eq_right (mt (hiff w).1 hw), ite_eq_right hw]
        ring
    simp only [e]
    rw [integral_finsetSum _ fun w _ => ?_]
    · refine Finset.sum_congr rfl fun w _ => ?_
      by_cases hw : OppUse S w k
      · simp only [ite_eq_left hw]
        rw [integral_const_mul]
      · simp only [ite_eq_right hw, integral_zero]
    · by_cases hw : OppUse S w k
      · simp only [ite_eq_left hw]
        exact (hint b w).const_mul _
      · simp only [ite_eq_right hw]
        exact integrable_zero _ _ _
  have h2 : Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) *
      ∑ b : Fin (S.inD k), ∫ ξ, bGauss S K u (S.chI k b) ξ * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D)))
      = Real.sqrt (S.dI (S.mat k)) * Real.sqrt (S.outD k) *
        ∑ w : Fin k, if OppUse S w k then cChol S K k u w * cZdotC S K k w else 0 := by
    rw [Finset.mul_sum]
    simp only [h1]
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun w _ => ?_
    by_cases hw : OppUse S w k
    · simp only [ite_eq_left hw]
      rw [← Finset.mul_sum, cZdotC]
      field_simp
    · simp [hw]
  have hsq : Real.sqrt (S.outD k) ^ 2 = S.outD k := Real.sq_sqrt (Nat.cast_nonneg _)
  field_simp at h2
  rw [hsq] at h2
  rw [eq_div_iff (Nat.cast_ne_zero.2 hout.ne')]
  linarith [h2]

/-- **The class-normalised Gram-Schmidt recursion.** If the earlier opposite uses have nonzero class pivots, the Ż term
    of channel a of k is Σ_t c_t D^C_t(a) (`cZdotC`, `cDir`): the same coefficients for every channel a, c_t =
    (1/√(dI w · outD k)) Σ_b E[ξ^C_t(b) res_k(b)]. -/
theorem rect_zdot_class (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hpiv : ∀ t < k, OppUse S t k → cChol S K k t t ≠ 0) :
    ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ), bZdot S K k (S.chO k a) ξ
      = ∑ t : Fin k, if OppUse S t k then cZdotC S K k t * cDir S K k (S.chO k a) ξ t else 0 := by
  intro a ξ
  obtain ⟨κ, hκ⟩ := bZdot_eq_span S hPL hlab hk
  have hout : 0 < S.outD k := a.pos
  let lam : ℕ → ℝ := fun w => ∑ j : Fin k, if OppUse S j k then κ j * cChol S K k j w else 0
  have hiff : ∀ (j : Fin k) (w : ℕ), OppUse S j k →
      (cls S.mat S.tr w = cls S.mat S.tr j ↔ OppUse S w k) := fun j w hj => by
    rw [show cls S.mat S.tr (j : ℕ) = oppClass S.mat S.tr k from hj]
  have hE : ∀ u : Fin k, OppUse S u k →
      ∑ w : Fin k, (if OppUse S w k then cChol S K k u w * cZdotC S K k w else 0)
        = ∑ w : Fin k, (if OppUse S w k then cChol S K k u w * lam w else 0) := by
    intro u huo
    rw [cChol_cZdotC S hPL u.isLt huo (hpiv u u.isLt huo) a, sum_bGauss_res S hPL hlab hk u.isLt huo]
    have h3 : ∀ a' : Fin (S.outD k), ∑ w : Fin k, (if OppUse S w k then
        bChol S K (S.chO k a') u w * bZdotC S K k w (S.chO k a') else 0)
        = ∑ j : Fin k, if OppUse S j k then κ j * bGram S K (S.chO k a') j u else 0 := by
      intro a'
      rw [← integral_bZdot_inp S hPL hlab hk huo a']
      have e : ∀ ξ : Fin (K * (D * D)) → ℝ, bZdot S K k (S.chO k a') ξ * bInp S K u (S.chO k a') ξ
          = ∑ j : Fin k, if OppUse S j k then κ j * (bInp S K j (S.chO k a') ξ * bInp S K u (S.chO k a') ξ)
            else 0 := fun ξ => by
        rw [hκ a' ξ, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs
        · ring
        · simp
      simp only [e]
      have hi : ∀ j : Fin k, Integrable (fun ξ : Fin (K * (D * D)) → ℝ =>
          if OppUse S j k then κ j * (bInp S K j (S.chO k a') ξ * bInp S K u (S.chO k a') ξ) else 0)
          (stdPi (K * (D * D))) := by
        intro j
        by_cases hj : OppUse S j k
        · simp only [ite_eq_left hj]
          exact (integrable_mul_plx (bInpPL S hPL K j _).2 (bInpPL S hPL K u _).2).const_mul _
        · simp only [ite_eq_right hj]
          exact integrable_zero _ _ _
      rw [integral_finsetSum _ fun j _ => hi j]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hj : OppUse S j k
      · simp only [ite_eq_left hj]
        rw [integral_const_mul]
        rfl
      · simp [hj]
    simp only [h3]
    have h4 : ∀ j : Fin k, (∑ a' : Fin (S.outD k), if OppUse S j k then κ j * bGram S K (S.chO k a') j u else 0)
        / S.outD k = if OppUse S j k then κ j * cGram S K k j u else 0 := by
      intro j
      by_cases hj : OppUse S j k
      · simp only [ite_eq_left hj]
        rw [← Finset.mul_sum, mul_div_assoc]
        rfl
      · simp [hj]
    rw [Finset.sum_comm, Finset.sum_div]
    rw [show (∑ j : Fin k, (∑ a' : Fin (S.outD k), if OppUse S j k then κ j * bGram S K (S.chO k a') j u else 0)
        / S.outD k) = ∑ j : Fin k, if OppUse S j k then κ j * cGram S K k j u else 0 from
      Finset.sum_congr rfl fun j _ => h4 j]
    have key : ∀ j : Fin k, OppUse S j k → cGram S K k j u
        = ∑ w : Fin k, if OppUse S w k then cChol S K k u w * cChol S K k j w else 0 := by
      intro j hj
      rw [cGram_eq_sum S hPL K k (hu := j.isLt) (hj := u.isLt) (m := k)
        ((hj.trans huo.symm)) (hpiv j j.isLt hj) (hpiv u u.isLt huo)]
      refine Finset.sum_congr rfl fun w _ => ?_
      by_cases hw : OppUse S w k
      · rw [ite_eq_left ((hiff j w hj).2 hw), ite_eq_left hw]
        ring
      · rw [ite_eq_right (mt (hiff j w hj).1 hw), ite_eq_right hw]
    have hL : (∑ j : Fin k, if OppUse S j k then κ j * cGram S K k j u else 0)
        = ∑ j : Fin k, ∑ w : Fin k, if OppUse S j k ∧ OppUse S w k then
            κ j * (cChol S K k u w * cChol S K k j w) else 0 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hj : OppUse S j k
      · rw [ite_eq_left hj, key j hj, Finset.mul_sum]
        refine Finset.sum_congr rfl fun w _ => ?_
        by_cases hw : OppUse S w k
        · rw [ite_eq_left hw, ite_eq_left ⟨hj, hw⟩]
        · rw [ite_eq_right hw, ite_eq_right (fun h => hw h.2)]
          ring
      · rw [ite_eq_right hj]
        symm
        exact Finset.sum_eq_zero fun w _ => ite_eq_right (fun h => hj h.1)
    have hR : (∑ w : Fin k, if OppUse S w k then cChol S K k u w * lam w else 0)
        = ∑ j : Fin k, ∑ w : Fin k, if OppUse S j k ∧ OppUse S w k then
            κ j * (cChol S K k u w * cChol S K k j w) else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun w _ => ?_
      by_cases hw : OppUse S w k
      · rw [ite_eq_left hw]
        simp only [lam, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        by_cases hj : OppUse S j k
        · rw [ite_eq_left hj, ite_eq_left ⟨hj, hw⟩]
          ring
        · rw [ite_eq_right hj, ite_eq_right (fun h => hj h.1)]
          ring
      · rw [ite_eq_right hw]
        symm
        exact Finset.sum_eq_zero fun j _ => ite_eq_right (fun h => hw h.2)
    rw [hL, hR]
  have hε : ∀ n : ℕ, ∀ hn : n < k, OppUse S n k → cZdotC S K k n = lam n := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
    intro hn hno
    have h := hE ⟨n, hn⟩ hno
    have h0 : ∑ w : Fin k, (if OppUse S w k then cChol S K k n w * (cZdotC S K k w - lam w) else 0) = 0 := by
      have : ∀ w : Fin k, (if OppUse S w k then cChol S K k n w * (cZdotC S K k w - lam w) else 0)
          = (if OppUse S w k then cChol S K k n w * cZdotC S K k w else 0)
            - (if OppUse S w k then cChol S K k n w * lam w else 0) := fun w => by
        split_ifs <;> ring
      simp only [this, Finset.sum_sub_distrib]
      exact sub_eq_zero.2 h
    rw [sum_fin_upto (f := fun w => if OppUse S w k then cChol S K k n w * (cZdotC S K k w - lam w) else 0) hn
      (fun w hw => by simp only [cChol, cholRec_gt _ _ hw, zero_mul, ite_self])] at h0
    have h1 : ∑ w : Fin n, (if OppUse S w k then cChol S K k n w * (cZdotC S K k w - lam w) else 0) = 0 :=
      Finset.sum_eq_zero fun w _ => by
        by_cases hw : OppUse S w k
        · rw [ite_eq_left hw, ih w w.isLt (w.isLt.trans hn) hw, sub_self, mul_zero]
        · rw [ite_eq_right hw]
    rw [h1, zero_add, ite_eq_left hno] at h0
    have := (mul_eq_zero.1 h0).resolve_left (hpiv n hn hno)
    exact sub_eq_zero.1 this
  have hbi : ∀ j : Fin k, OppUse S j k →
      bInp S K j (S.chO k a) ξ = ∑ w : Fin k, if cls S.mat S.tr w = cls S.mat S.tr j then
        cChol S K k j w * cDir S K k (S.chO k a) ξ w else 0 :=
    fun j hj => bInp_eq_sum_cDir S K k j.isLt (hpiv j j.isLt hj) (S.chO k a) ξ
  rw [hκ a ξ]
  have hl : ∀ j : Fin k, (if OppUse S j k then κ j * bInp S K j (S.chO k a) ξ else 0)
      = ∑ w : Fin k, if OppUse S j k ∧ OppUse S w k then κ j * (cChol S K k j w * cDir S K k (S.chO k a) ξ w)
        else 0 := by
    intro j
    by_cases hj : OppUse S j k
    · rw [ite_eq_left hj, hbi j hj, Finset.mul_sum]
      refine Finset.sum_congr rfl fun w _ => ?_
      by_cases hw : OppUse S w k
      · rw [ite_eq_left ((hiff j w hj).2 hw), ite_eq_left ⟨hj, hw⟩]
      · rw [ite_eq_right (mt (hiff j w hj).1 hw), ite_eq_right (fun h => hw h.2)]
        ring
    · rw [ite_eq_right hj]
      symm
      exact Finset.sum_eq_zero fun w _ => ite_eq_right (fun h => hj h.1)
  simp only [hl]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun w _ => ?_
  by_cases hw : OppUse S w k
  · rw [ite_eq_left hw, hε w w.isLt hw]
    simp only [lam, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hj : OppUse S j k
    · rw [ite_eq_left ⟨hj, hw⟩, ite_eq_left hj]
      ring
    · rw [ite_eq_right (fun h => hj h.1), ite_eq_right hj]
      ring
  · rw [ite_eq_right hw]
    exact Finset.sum_eq_zero fun j _ => ite_eq_right (fun h => hw h.2)

end TensorEngine.Blocks
