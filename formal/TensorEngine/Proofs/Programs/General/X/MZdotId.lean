/- Lean's NETSOR⊤+ limit is Yang's Z (TP4 Def 7.3 with Remark F.2), zero pivots included.

   Stage K, ξ ~ N(0, I_K), limit parameters θ = `thetaStarG K K`, x̃^a = `xStar`, L = `cholK K K`, Ẑ_j = `zHat`.
   * `zHat_cov`: Ẑ is centred Gaussian with Cov(Ẑ_i, Ẑ_j) = [same class] E x̃^i x̃^j (Cholesky with zero pivots).
   * `zdot_span`: Ż_k = Z_k − Ẑ_k is a fixed combination of the x̃^t, t < k of the opposite class (`zG_decomp` and
     `GenX.dir_mem_span`).
   * `zdot_adjoint`: E[x̃^t Ż_k] = E[Ẑ_t x̃^k] for those t (Gram-Schmidt across the class, `gs_bilin0_cross`).
   * `zdot_unique`: every coefficient vector a solving Σ_t' a_t' E[x̃^t x̃^t'] = E[Ẑ_t x̃^k] gives Ż_k at every row; Rem
     F.2's a = C⁺b is one (b ∈ range C by `zdot_span`, `zdot_adjoint`). -/
import TensorEngine.Proofs.Programs.General.X.MZdotDefs
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MLinPivot
import TensorEngine.Proofs.Programs.Degenerate.Kernel

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

section GSCross

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ} {N : ℕ} {c : ℕ → Fin N} {X : ℕ → E}

/-- **Gram-Schmidt across a class** (positive semidefinite B, zero pivots allowed): B(X_a, D_t) = L_at for every
    pair a, t < m of members of the class w, in either order. -/
theorem gs_bilin0_cross (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {m : ℕ} {w : Fin N} (D : ℕ → E)
    (hD : ∀ s < m, c s = w → D s = (cholRec c (gramB B X) s s)⁻¹ •
      (X s - ∑ t : Fin s, if c t = w then cholRec c (gramB B X) s t • D t else 0)) :
    ∀ a < m, c a = w → ∀ t < m, c t = w → B (X a) (D t) = cholRec c (gramB B X) a t := by
  set L := cholRec c (gramB B X) with hL
  set res : ℕ → E := fun s => X s - ∑ t : Fin s, if c t = w then L s t • D t else 0 with hres
  have hDt : ∀ t < m, c t = w → ∀ s < t, c s = c t → D s = (cholRec c (gramB B X) s s)⁻¹ •
      (X s - ∑ r : Fin s, if c r = c t then cholRec c (gramB B X) s r • D r else 0) := by
    intro t ht htc s hs hsc
    rw [htc] at hsc ⊢
    exact hD s (hs.trans ht) hsc
  have hLz : ∀ s a, s < a → c s = c a → L s s = 0 → L a s = 0 := fun s a hsa hc h0 => by
    rw [hL, cholRec_lt_same c _ hsa hc]
    simp [← hL, h0]
  have hDres : ∀ t < m, c t = w → D t = (L t t)⁻¹ • res t := fun t ht htc => hD t ht htc
  -- the residual of t is orthogonal to the earlier directions of the class
  have hF1 : ∀ t < m, c t = w → ∀ r < t, c r = w → B (D r) (res t) = 0 := by
    intro t ht htc r hr hrc
    obtain ⟨hA, hO, -, -⟩ := gs_bilin0 B c X hB hpos (u := t) D (hDt t ht htc)
    simp only [← hL, htc] at hA hO
    have horth : ∀ t1 < t, c t1 = w → ∀ t2 < t, c t2 = w → B (D t1) (D t2) = if t1 = t2 ∧ L t1 t1 ≠ 0 then 1 else 0 :=
      fun t1 h1 hc1 t2 h2 hc2 => hO t2 h2 hc2 t1 h1 hc1
    have h2 := bil_orth_sum0 (B := B) (c := c) D (fun r => L r r ≠ 0) hr hrc horth (L t)
    show B (D r) (X t - ∑ t' : Fin t, if c t' = w then L t t' • D t' else 0) = 0
    rw [map_sub, h2, hB, hA r hr hrc t le_rfl htc hr]
    by_cases h0 : L r r = 0
    · simp [h0, hLz r t hr (hrc.trans htc.symm) h0]
    · simp [h0]
  -- the residual of t has B-square L_tt²
  have hF2 : ∀ t < m, c t = w → B (res t) (res t) = L t t ^ 2 := by
    intro t ht htc
    obtain ⟨-, -, hR, -⟩ := gs_bilin0 B c X hB hpos (u := t) D (hDt t ht htc)
    simp only [← hL, htc] at hR
    exact hR t le_rfl htc
  have hF4 : ∀ a < m, c a = w → ∀ y, B (res a) y = L a a * B (D a) y := by
    intro a ha hac y
    by_cases h0 : L a a = 0
    · have hnull : B (res a) (res a) = 0 := by rw [hF2 a ha hac, h0]; ring
      rw [hB, psd_orth B hB hpos hnull y, h0, zero_mul]
    · rw [hDres a ha hac, map_smul, LinearMap.smul_apply, smul_eq_mul]
      field_simp
  have hX : ∀ a, X a = res a + ∑ r : Fin a, if c r = w then L a r • D r else 0 := fun a => by
    simp only [hres, sub_add_cancel]
  intro a ha hac t ht htc
  rcases lt_trichotomy t a with hta | rfl | hat
  · obtain ⟨hA, -, -, -⟩ := gs_bilin0 B c X hB hpos (u := a) D (hDt a ha hac)
    simp only [← hL, hac] at hA
    exact hA t hta htc a le_rfl hac hta
  · have hsum : B (∑ r : Fin t, if c r = w then L t r • D r else 0) (D t) = 0 := by
      rw [bil_sum_ite_l]
      refine Finset.sum_eq_zero fun r _ => ?_
      split_ifs with hrc
      · rw [hDres t ht htc, map_smul, smul_eq_mul, hF1 t ht htc r r.isLt hrc, mul_zero, mul_zero]
      · rfl
    rw [hX t, map_add, LinearMap.add_apply, hsum, add_zero, hDres t ht htc, map_smul, smul_eq_mul,
      hF2 t ht htc]
    by_cases h0 : L t t = 0
    · simp [h0]
    · field_simp
  · have hXr : B (X a) (res t) = 0 := by
      rw [hX a, map_add, LinearMap.add_apply, bil_sum_ite_l, hF4 a ha hac, hF1 t ht htc a hat hac, mul_zero,
        zero_add]
      refine Finset.sum_eq_zero fun r _ => ?_
      split_ifs with hrc
      · rw [hF1 t ht htc r (r.isLt.trans hat) hrc, mul_zero]
      · rfl
    rw [hDres t ht htc, map_smul, smul_eq_mul, hXr, mul_zero, hL, cholRec_gt c _ hat]

end GSCross

namespace GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (hφ : JointPL φ)
include hφ

/-- x̃^a as an element of the pseudo-Lipschitz functions of the row. -/
def xP (K a : ℕ) : plSub K :=
  ⟨xStar mat tr σ φ ψ K a, by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K K) a).pl_at
    exact LocPL.of_pl h⟩

/-- The limit direction dir_s as an element of the pseudo-Lipschitz functions of the row. -/
def dP (K s : ℕ) : plSub K :=
  ⟨fun ξ => sg (stG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) 1 s, by
    obtain ⟨L, p, h⟩ := locPL_sg_star mat tr σ ψ hφ K K s
    exact LocPL.of_pl h⟩

omit hφ in
lemma l2_symm (K : ℕ) : ∀ f g : plSub K, l2Form K f g = l2Form K g f := fun f g => by
  simp only [l2Form_apply]
  congr 1
  funext ξ
  ring

omit hφ in
lemma l2_pos (K : ℕ) : ∀ f : plSub K, 0 ≤ l2Form K f f := fun f => by
  rw [l2Form_apply]
  exact integral_nonneg fun ξ => mul_self_nonneg _

lemma gramB_xP (K : ℕ) : gramB (l2Form K) (xP mat tr σ ψ hφ K) = gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) :=
  rfl

/-- E[x̃^a dir_t] = L_at for every pair a, t < k of the class opposite to k (zero pivots included). -/
theorem int_x_dir {K k : ℕ} (hk : k < K) :
    ∀ a < k, cls mat tr a = oppClass mat tr k → ∀ t < k, cls mat tr t = oppClass mat tr k →
      l2Form K (xP mat tr σ ψ hφ K a) (dP mat tr σ ψ hφ K t) = cholK mat tr σ φ ψ K K a t := by
  set θ := thetaStarG mat tr σ φ ψ K K with hθ
  have hD : ∀ s < k, cls mat tr s = oppClass mat tr k → dP mat tr σ ψ hφ K s
      = (cholRec (cls mat tr) (gramB (l2Form K) (xP mat tr σ ψ hφ K)) s s)⁻¹ •
        (xP mat tr σ ψ hφ K s - ∑ t : Fin s, if cls mat tr t = oppClass mat tr k then
          cholRec (cls mat tr) (gramB (l2Form K) (xP mat tr σ ψ hφ K)) s t • dP mat tr σ ψ hφ K t else 0) := by
    intro s hs hsc
    have hsK : s < K := hs.trans hk
    have hl : usedLater mat K s := usedLater_of mat hs hk ((cls_eq_opp_iff mat tr).1 hsc).1.symm
    rw [gramB_xP]
    apply Subtype.ext
    funext ξ
    simp only [xP, dP, xStar, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
      Finset.sum_apply, smul_eq_mul]
    rw [sg_dir_rec mat tr σ φ hsK θ ξ, pg_star_lam mat tr σ φ ψ hφ hsK, if_pos hl,
      pg_star_chol mat tr σ ψ hφ hsK le_rfl]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [hsc]
    split_ifs with htc
    · rw [pg_star_chol mat tr σ ψ hφ hsK t.isLt.le]
      rfl
    · simp
  intro a ha hac t ht htc
  have h := gs_bilin0_cross (l2_symm K) (l2_pos K) (dP mat tr σ ψ hφ K) hD a ha hac t ht htc
  rw [h, gramB_xP]
  rfl

/-- Ẑ_k is the Gaussian part of the row map's G-var k. -/
lemma zHat_eq {K k : ℕ} (hk : k < K) (ξ : Fin K → ℝ) :
    zHat mat tr σ φ ψ K k ξ
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
            pg (thetaStarG mat tr σ φ ψ K K) 0 k s * eg ξ s else 0)
        + pg (thetaStarG mat tr σ φ ψ K K) 0 k k * eg ξ k := by
  rw [sum_fin_lt hk.le (fun s => if cls mat tr s = cls mat tr k then
      pg (thetaStarG mat tr σ φ ψ K K) 0 k s * eg ξ s else 0), eg_fin ξ hk, ← sum_ite_coord hk ξ, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  unfold zHat
  refine Finset.sum_congr rfl fun j _ => ?_
  rcases lt_trichotomy (j : ℕ) k with hjk | hjk | hjk
  · simp only [if_pos hjk, if_neg (Nat.ne_of_lt hjk), zero_mul, mul_zero, add_zero, eg_fin ξ j.isLt,
      pg_star_chol mat tr σ ψ hφ hk hjk.le]
    split_ifs <;> simp [cholK]
  · have hj : j = ⟨k, hk⟩ := Fin.ext hjk
    subst hj
    simp [pg_star_chol mat tr σ ψ hφ hk le_rfl, cholK]
  · simp only [if_neg (show ¬ (j : ℕ) < k by omega), if_neg (Nat.ne_of_gt hjk), zero_mul, mul_zero, add_zero]
    simp [cholK, cholRec_gt (cls mat tr) _ hjk]

/-- Ż_k = Σ_(t<k, opposite class) E[ξ_t x̃^k] dir_t, as an element of the pseudo-Lipschitz functions. -/
def zdP (K k : ℕ) : plSub K :=
  ∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then cxU mat tr σ φ ψ K K k t else 0) • dP mat tr σ ψ hφ K t

lemma zdP_apply {K k : ℕ} (hk : k < K) (ξ : Fin K → ℝ) :
    (zdP mat tr σ ψ hφ K k : (Fin K → ℝ) → ℝ) ξ
      = zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩ - zHat mat tr σ φ ψ K k ξ := by
  rw [zHat_eq mat tr σ ψ hφ hk ξ, zG_decomp mat tr σ φ ψ hφ le_rfl hk ξ]
  simp only [zdP, dP, Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [add_sub_cancel_left]
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs <;> simp

/-- **Adjunction**: E[x̃^t Ż_k] = Σ_(t' opposite) E[ξ_t' x̃^k] L_tt' = E[Ẑ_t x̃^k]. -/
theorem zdot_adjoint {K k : ℕ} (hk : k < K) {t : ℕ} (ht : t < k) (htc : cls mat tr t = oppClass mat tr k) :
    l2Form K (xP mat tr σ ψ hφ K t) (zdP mat tr σ ψ hφ K k)
      = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ ∂(stdPi K) := by
  have htK : t < K := ht.trans hk
  obtain ⟨Lx, px, hx⟩ := (xP mat tr σ ψ hφ K k).2.pl
  have hint : ∀ s : Fin K, Integrable (fun ξ : Fin K → ℝ => ξ s * xStar mat tr σ φ ψ K k ξ) (stdPi K) :=
    fun s => integrable_coord_mul_pl s hx
  have hR : ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ ∂(stdPi K)
      = ∑ s : Fin K, (if cls mat tr s = cls mat tr t then cholK mat tr σ φ ψ K K t s else 0)
          * cxU mat tr σ φ ψ K K k s := by
    unfold zHat
    simp_rw [Finset.sum_mul, mul_assoc]
    rw [integral_finsetSum _ fun s _ => (hint s).const_mul _]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [integral_const_mul]
    congr 1
    unfold cxU
    simp only [eg_fin _ s.isLt, Fin.eta]
    rfl
  rw [hR, zdP, map_sum, sum_fin_lt hk.le (fun s => l2Form K (xP mat tr σ ψ hφ K t)
    ((if cls mat tr s = oppClass mat tr k then cxU mat tr σ φ ψ K K k s else 0) • dP mat tr σ ψ hφ K s))]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hsk : (s : ℕ) < k
  · rw [if_pos hsk, map_smul, smul_eq_mul, htc]
    split_ifs with hsc
    · rw [int_x_dir mat tr σ ψ hφ hk t ht htc s hsk hsc]
      ring
    · simp
  · rw [if_neg hsk, cholK, cholRec_gt (cls mat tr) _ (show t < s by omega)]
    simp

omit hφ in
/-- The pseudo-Lipschitz function f with E f² = 0 vanishes at every row. -/
lemma eq_zero_of_l2 {K : ℕ} (f : plSub K) (h : l2Form K f f = 0) (ξ : Fin K → ℝ) :
    (f : (Fin K → ℝ) → ℝ) ξ = 0 := by
  obtain ⟨Lr, p, hpl⟩ := f.2.pl
  by_contra hy
  have := isOpenPosMeasure_stdPi K
  have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi K) (x := ξ)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
  rw [l2Form_apply] at h
  simp only [Pi.mul_apply] at hp
  linarith

/-- Ż_k lies in the span of the x̃^t, t < k of the opposite class. -/
theorem zdot_span {K k : ℕ} (hk : k < K) :
    ∃ b : ℕ → ℝ, zdP mat tr σ ψ hφ K k
      = ∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then b t else 0) • xP mat tr σ ψ hφ K t := by
  set g : Fin k → ((Fin K → ℝ) → ℝ) := fun r =>
    if cls mat tr r = oppClass mat tr k then xStar mat tr σ φ ψ K r else 0 with hg
  have hmem : ((zdP mat tr σ ψ hφ K k : plSub K) : (Fin K → ℝ) → ℝ) ∈ Submodule.span ℝ (Set.range g) := by
    simp only [zdP, dP, Submodule.coe_sum, Submodule.coe_smul]
    refine Submodule.sum_mem _ fun t _ => ?_
    split_ifs with htc
    · refine Submodule.smul_mem _ _ (Submodule.span_mono ?_
        (GenX.dir_mem_span mat tr σ (thetaStarG mat tr σ φ ψ K K) t (t.isLt.trans hk)))
      rintro f ⟨r, hr, hrc, rfl⟩
      refine ⟨⟨r, lt_of_le_of_lt hr t.isLt⟩, ?_⟩
      simp only [hg, hrc.trans htc, if_true]
      rfl
    · rw [zero_smul]
      exact Submodule.zero_mem _
  obtain ⟨f, hf⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hmem
  refine ⟨fun r => if h : r < k then f ⟨r, h⟩ else 0, Subtype.ext ?_⟩
  rw [← hf]
  simp only [Submodule.coe_sum, Submodule.coe_smul, xP, hg]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [Fin.is_lt, dif_pos, Fin.eta]
  split_ifs <;> simp

/-- **Uniqueness (Remark F.2's form)**: any a solving the normal equations of the adjunction gives Ż_k at every row. -/
theorem zdot_unique {K k : ℕ} (hk : k < K) (a : ℕ → ℝ)
    (ha : ∀ t < k, cls mat tr t = oppClass mat tr k →
      ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
          a t' * gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) t t' else 0)
        = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ ∂(stdPi K)) :
    zdP mat tr σ ψ hφ K k
      = ∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then a t else 0) • xP mat tr σ ψ hφ K t := by
  obtain ⟨b, hb⟩ := zdot_span mat tr σ ψ hφ hk
  set Ż := zdP mat tr σ ψ hφ K k
  set A := ∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then a t else 0) • xP mat tr σ ψ hφ K t
  have horth : ∀ t : Fin k, cls mat tr t = oppClass mat tr k → l2Form K (xP mat tr σ ψ hφ K t) (Ż - A) = 0 := by
    intro t htc
    rw [map_sub, zdot_adjoint mat tr σ ψ hφ hk t.isLt htc, ← ha t t.isLt htc, map_sum]
    rw [sub_eq_zero]
    refine Finset.sum_congr rfl fun t' _ => ?_
    rw [map_smul, smul_eq_mul]
    split_ifs <;> simp [l2Form_apply, xP, gramG, xStar]
  have hsq : l2Form K (Ż - A) (Ż - A) = 0 := by
    have hdiff : Ż - A = ∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then b t - a t else 0)
        • xP mat tr σ ψ hφ K t := by
      rw [hb, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun t _ => ?_
      apply Subtype.ext
      funext ξ
      simp only [Submodule.coe_sub, Submodule.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      split_ifs <;> ring
    rw [show l2Form K (Ż - A) (Ż - A) = l2Form K (∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then
        b t - a t else 0) • xP mat tr σ ψ hφ K t) (Ż - A) from congrArg (fun x => l2Form K x (Ż - A)) hdiff,
      map_sum, LinearMap.sum_apply]
    refine Finset.sum_eq_zero fun t _ => ?_
    rw [map_smul, LinearMap.smul_apply, smul_eq_mul]
    split_ifs with htc
    · rw [horth t htc, mul_zero]
    · rw [zero_mul]
  exact sub_eq_zero.1 (Subtype.ext (funext fun ξ => eq_zero_of_l2 _ hsq ξ))

/-- **Yang's covariance of Ẑ**: Cov(Ẑ_i, Ẑ_j) = [same class] E x̃^i x̃^j (zero pivots allowed). -/
theorem zHat_cov {K i j : ℕ} (hi : i < K) (hj : j < K) :
    ∫ ξ, zHat mat tr σ φ ψ K i ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
      = if cls mat tr i = cls mat tr j then gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) i j else 0 := by
  set Γ := gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) with hΓ
  set L' : Fin K → Fin K → ℝ := fun a s =>
    if cls mat tr s = cls mat tr a then cholK mat tr σ φ ψ K K a s else 0 with hL'
  have hmv : ∀ (a : ℕ) (ha : a < K) (ξ : Fin K → ℝ), zHat mat tr σ φ ψ K a ξ = mv L' ξ ⟨a, ha⟩ := fun a ha ξ => rfl
  simp_rw [hmv i hi, hmv j hj]
  rw [integral_mv_mul]
  have hL0 : ∀ (a : ℕ) (s : Fin K), (if cls mat tr s = cls mat tr a then cholK mat tr σ φ ψ K K a s else 0)
      = cholK mat tr σ φ ψ K K a s := fun a s => by
    split_ifs with h
    · rfl
    · exact (cholRec_eq_zero_of_ne (cls mat tr) _ h).symm
  have hsym : ∀ x y, Γ x y = Γ y x := fun x y => by
    simp only [hΓ, gramG]
    congr 1
    funext ξ
    ring
  have hB := l2_symm K
  have hP := l2_pos K
  by_cases hc : cls mat tr i = cls mat tr j
  · rw [if_pos hc]
    simp only [hL', hL0]
    rcases lt_trichotomy j i with hji | rfl | hij
    · exact cholRec_inner_offdiag0 (cls mat tr) (l2Form K) (xP mat tr σ ψ hφ K) hB hP hji hi hc.symm
    · exact cholRec_inner_diag (cls mat tr) _ hi
        (gram_radicand_nonneg (l2Form K) (cls mat tr) (xP mat tr σ ψ hφ K) hB hP j)
    · simp_rw [mul_comm (cholK mat tr σ φ ψ K K i _)]
      rw [hsym]
      exact cholRec_inner_offdiag0 (cls mat tr) (l2Form K) (xP mat tr σ ψ hφ K) hB hP hij hj hc
  · rw [if_neg hc]
    refine Finset.sum_eq_zero fun s _ => ?_
    simp only [hL']
    split_ifs with h1 h2
    · exact absurd (h1.symm.trans h2) hc
    · rw [mul_zero]
    · rw [zero_mul]
    · rw [zero_mul]

omit hφ in
/-- **Stein for Ẑ** (singular covariances included): for Φ differentiable and pseudo-Lipschitz,
    E[Ẑ_t Φ(Ẑ_<k)] = Σ_(j<k) Cov(Ẑ_t, Ẑ_j) E[∂_j Φ(Ẑ_<k)]. -/
theorem zHat_stein {K k t : ℕ} (hk : k ≤ K) (ht : t < K) (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {L : ℝ}
    {p : ℕ} (hpl : PseudoLipschitz Φ L p) :
    ∫ ξ, zHat mat tr σ φ ψ K t ξ * Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ) ∂(stdPi K)
      = ∑ j : Fin k, (∫ ξ, zHat mat tr σ φ ψ K t ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K))
          * ∫ ξ, fderiv ℝ Φ (fun i : Fin k => zHat mat tr σ φ ψ K i ξ) (Pi.single j 1) ∂(stdPi K) := by
  set A : Fin k → Fin K → ℝ := fun j s =>
    if cls mat tr s = cls mat tr j then cholK mat tr σ φ ψ K K j s else 0 with hA
  set c : Fin K → ℝ := fun s => if cls mat tr s = cls mat tr t then cholK mat tr σ φ ψ K K t s else 0 with hc
  set G : (Fin K → ℝ) →L[ℝ] (Fin k → ℝ) := LinearMap.toContinuousLinearMap (Matrix.mulVecLin (Matrix.of A))
  have hG : ∀ ξ, (fun j : Fin k => zHat mat tr σ φ ψ K j ξ) = G ξ := fun ξ => by
    funext j
    simp [G, Matrix.mulVec, dotProduct, zHat, hA]
  have hGs : ∀ s : Fin K, G (Pi.single s 1) = fun j => A j s := fun s => by
    funext j
    simp [G, Matrix.mulVec, dotProduct, Pi.single_apply]
  simp_rw [hG]
  have hz : ∀ j : Fin k, Plx (zHat mat tr σ φ ψ K j) := fun j => by
    unfold zHat
    exact LocPL.finset_sum _ fun s _ => (LocPL.const _).mul (LocPL.of_pl (pseudoLipschitz_coord s))
  obtain ⟨LF, pF, hFpl⟩ := (LocPL.comp_pl hpl (F := fun j (_ : ℝ) e => zHat mat tr σ φ ψ K j e) hz).pl_at
  simp only [hG] at hFpl
  have hFd : Differentiable ℝ fun ξ => Φ (G ξ) := hd.comp G.differentiable
  have hdec : ∀ (x : Fin k → ℝ) (y : Fin k → ℝ), fderiv ℝ Φ x y = ∑ j, y j * fderiv ℝ Φ x (Pi.single j 1) := by
    intro x y
    conv_lhs => rw [show y = ∑ j, y j • (Pi.single j (1 : ℝ) : Fin k → ℝ) by
      funext i
      simp [Pi.single_apply]]
    simp [map_sum, map_smul]
  have hderiv : ∀ ξ (s : Fin K), fderiv ℝ (fun ξ => Φ (G ξ)) ξ (Pi.single s 1)
      = ∑ j, A j s * fderiv ℝ Φ (G ξ) (Pi.single j 1) := by
    intro ξ s
    have h := ((hd (G ξ)).hasFDerivAt.comp ξ G.hasFDerivAt).fderiv
    rw [show (fun ξ => Φ (G ξ)) = Φ ∘ G from rfl, h, ContinuousLinearMap.comp_apply, hGs, hdec]
  -- the partial derivatives are integrable
  have hint : ∀ j : Fin k, Integrable (fun ξ => fderiv ℝ Φ (G ξ) (Pi.single j 1)) (stdPi K) := by
    intro j
    refine integrable_stdPi_of_growth
      ((measurable_fderiv_apply_const ℝ Φ _).comp G.continuous.measurable).aestronglyMeasurable
      (C := |L| * 2 ^ p * max 1 ‖G‖ ^ p) (r := p) fun ξ => ?_
    have h1 := (fderiv ℝ Φ (G ξ)).le_opNorm (Pi.single j 1)
    have h2 := norm_fderiv_le_of_pl hpl (G ξ)
    have h3 : 1 + ‖G ξ‖ ≤ max 1 ‖G‖ * (1 + ‖ξ‖) := by
      have := G.le_opNorm ξ
      have := le_max_left 1 ‖G‖
      have := le_max_right 1 ‖G‖
      nlinarith [norm_nonneg ξ, norm_nonneg G]
    have h4 : ‖(Pi.single j (1 : ℝ) : Fin k → ℝ)‖ ≤ 1 := by
      rw [pi_norm_le_iff_of_nonneg zero_le_one]
      intro i
      by_cases h : i = j <;> simp [h, Pi.single_apply]
    rw [← Real.norm_eq_abs]
    calc ‖fderiv ℝ Φ (G ξ) (Pi.single j 1)‖ ≤ ‖fderiv ℝ Φ (G ξ)‖ * ‖(Pi.single j (1 : ℝ) : Fin k → ℝ)‖ := h1
      _ ≤ |L| * 2 ^ p * (1 + ‖G ξ‖) ^ p * 1 := by gcongr
      _ ≤ |L| * 2 ^ p * (max 1 ‖G‖ * (1 + ‖ξ‖)) ^ p * 1 := by gcongr
      _ = |L| * 2 ^ p * max 1 ‖G‖ ^ p * (1 + ‖ξ‖) ^ p := by rw [mul_pow]; ring
  have hcov : ∀ j : Fin k, ∫ ξ, zHat mat tr σ φ ψ K t ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
      = ∑ s, c s * A j s := by
    intro j
    set L' : Fin K → Fin K → ℝ := fun a s =>
      if cls mat tr s = cls mat tr a then cholK mat tr σ φ ψ K K a s else 0
    have hmv : ∀ (a : ℕ) (ha : a < K) (ξ : Fin K → ℝ), zHat mat tr σ φ ψ K a ξ = mv L' ξ ⟨a, ha⟩ :=
      fun a ha ξ => rfl
    simp_rw [hmv t ht, hmv j (lt_of_lt_of_le j.isLt hk)]
    rw [integral_mv_mul]
  have hlhs : ∀ ξ, zHat mat tr σ φ ψ K t ξ * Φ (G ξ) = ∑ s, c s * (ξ s * Φ (G ξ)) := fun ξ => by
    unfold zHat
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun s _ => ?_
    ring
  simp_rw [hlhs]
  rw [integral_finsetSum _ fun s _ => (integrable_coord_mul_pl s hFpl).const_mul _]
  simp_rw [integral_const_mul, stein_stdPi_pl _ hFpl hFd, hderiv, hcov]
  have hsum : ∀ s : Fin K, ∫ ξ, ∑ j, A j s * fderiv ℝ Φ (G ξ) (Pi.single j 1) ∂(stdPi K)
      = ∑ j, A j s * ∫ ξ, fderiv ℝ Φ (G ξ) (Pi.single j 1) ∂(stdPi K) := fun s => by
    rw [integral_finsetSum _ fun j _ => (hint j).const_mul _]
    simp_rw [integral_const_mul]
  simp_rw [hsum, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun s _ => ?_
  ring

lemma sum_xP_apply {K k : ℕ} (c : ℕ → ℝ) (ξ : Fin K → ℝ) :
    ((∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then c t else 0) • xP mat tr σ ψ hφ K t : plSub K) :
        (Fin K → ℝ) → ℝ) ξ
      = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then c t * xStar mat tr σ φ ψ K t ξ else 0 := by
  simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs <;> simp [xP]

/-- **Lean's limit is Yang's Z** (TP4 Def 7.3, Remark F.2), every program, zero pivots included. -/
theorem zdot_identification (K : ℕ) :
    (∀ i j : ℕ, i < K → j < K →
      ∫ ξ, zHat mat tr σ φ ψ K i ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
        = if cls mat tr i = cls mat tr j then gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) i j else 0) ∧
    ∀ k (hk : k < K),
      (∃ b : ℕ → ℝ, ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
          = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              b t * xStar mat tr σ φ ψ K t ξ else 0) ∧
      (∀ t < k, cls mat tr t = oppClass mat tr k →
        ∫ ξ, xStar mat tr σ φ ψ K t ξ
            * (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩ - zHat mat tr σ φ ψ K k ξ) ∂(stdPi K)
          = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ ∂(stdPi K)) ∧
      (∀ a : ℕ → ℝ, (∀ t < k, cls mat tr t = oppClass mat tr k →
          ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
              a t' * gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) t t' else 0)
            = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ ∂(stdPi K)) →
        ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
          = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              a t * xStar mat tr σ φ ψ K t ξ else 0) ∧
      (∀ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ → (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) →
        (∀ ξ, xStar mat tr σ φ ψ K k ξ = Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ)) →
        ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
          = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              (∫ η, fderiv ℝ Φ (fun j : Fin k => zHat mat tr σ φ ψ K j η) (Pi.single t 1) ∂(stdPi K))
                * xStar mat tr σ φ ψ K t ξ else 0) := by
  have hU : ∀ k (hk : k < K) (a : ℕ → ℝ), (∀ t < k, cls mat tr t = oppClass mat tr k →
      ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
          a t' * gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) t t' else 0)
        = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ ∂(stdPi K)) →
      ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
        = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            a t * xStar mat tr σ φ ψ K t ξ else 0 := fun k hk a ha ξ => by
    have h := congrArg (fun f : plSub K => (f : (Fin K → ℝ) → ℝ) ξ) (zdot_unique mat tr σ ψ hφ hk a ha)
    simp only [zdP_apply mat tr σ ψ hφ hk ξ, sum_xP_apply] at h
    linarith
  refine ⟨fun i j hi hj => zHat_cov mat tr σ ψ hφ hi hj,
    fun k hk => ⟨?_, fun t ht htc => ?_, hU k hk, fun Φ hd hpl hΦ => ?_⟩⟩
  · obtain ⟨b, hb⟩ := zdot_span mat tr σ ψ hφ hk
    refine ⟨b, fun ξ => ?_⟩
    have h := congrArg (fun f : plSub K => (f : (Fin K → ℝ) → ℝ) ξ) hb
    simp only [zdP_apply mat tr σ ψ hφ hk ξ, sum_xP_apply] at h
    linarith
  · rw [← zdot_adjoint mat tr σ ψ hφ hk ht htc, l2Form_apply]
    congr 1
    funext ξ
    rw [zdP_apply mat tr σ ψ hφ hk ξ]
    rfl
  · obtain ⟨L, p, hpl⟩ := hpl
    set D : Fin k → ℝ := fun j =>
      ∫ η, fderiv ℝ Φ (fun i : Fin k => zHat mat tr σ φ ψ K i η) (Pi.single j 1) ∂(stdPi K)
    have h := hU k hk (fun t => if h : t < k then D ⟨t, h⟩ else 0) fun t ht htc => ?_
    · intro ξ
      rw [h ξ]
      congr 1
      refine Finset.sum_congr rfl fun t _ => ?_
      simp only [Fin.is_lt, dif_pos, Fin.eta, D]
    · have hx : (fun ξ => xStar mat tr σ φ ψ K k ξ) = fun ξ => Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ) :=
        funext hΦ
      rw [show (fun ξ => zHat mat tr σ φ ψ K t ξ * xStar mat tr σ φ ψ K k ξ)
          = fun ξ => zHat mat tr σ φ ψ K t ξ * Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ) by
        funext ξ
        rw [hΦ ξ],
        zHat_stein mat tr σ ψ hk.le (ht.trans hk) Φ hd hpl]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [zHat_cov mat tr σ ψ hφ (ht.trans hk) (j.isLt.trans hk), htc]
      simp only [Fin.is_lt, dif_pos, Fin.eta, D]
      by_cases hj : cls mat tr j = oppClass mat tr k
      · rw [if_pos hj, if_pos hj.symm]
        ring
      · rw [if_neg hj, if_neg (Ne.symm hj), zero_mul]

end GenX

end TensorEngine.Programs
