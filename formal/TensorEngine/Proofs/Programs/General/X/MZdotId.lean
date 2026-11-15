/- Lean's NETSOR⊤+ limit satisfies Yang's definition of Z (TP4 Def 7.3 with Remark F.2), zero pivots included.

   Stage K, ξ ~ N(0, I_K), limit parameters θ = `thetaStarG K K`, x̃^a = `xStar`, L = `cholK K K`, Ẑ_j = `zHat`
   (a linear image of ξ, `zHatL`).
   * `zHat_cov`, `zHat_indep`: Cov(Ẑ_i, Ẑ_j) = [same class] E x̃^i x̃^j (Cholesky with zero pivots); the Ẑ of one class
     are independent of the others (disjoint coordinates of ξ).
   * `zdot_span` / `zG_span`: Ż_k = Z_k − Ẑ_k is a fixed combination of the x̃^t, t < k of the opposite class.
   * `zdot_adjoint`: E[x̃^t Ż_k] = E[Ẑ_t x̃^k] for those t (Gram-Schmidt across the class, `gs_bilin0_cross`).
   * `zdot_unique`: every a solving Σ_t' a_t' E[x̃^t x̃^t'] = E[Ẑ_t x̃^k] gives Ż_k at every row; Rem F.2's a = C⁺b
     is one (b ∈ range C by `zdot_span`, `zdot_adjoint`).
   * `zHat_stein`: E[Ẑ_t Φ(Ẑ_<k)] = Σ_j Cov(Ẑ_t, Ẑ_j) E[∂_jΦ], singular covariances included; so every
     differentiable pseudo-Lipschitz unwinding x̃^k = Φ(Ẑ_<k) gives Ż_k = Σ_t E[∂_tΦ] x̃^t (eqn:Zdot).
   * `unwinding_exists`: for φ differentiable in the row such a Φ exists (Z_<k is a function of Ẑ_<k, `zG_congr`;
     Φ = x̃^k ∘ R with R a linear generalised inverse of ξ ↦ Ẑ_<k). -/
import TensorEngine.Proofs.Programs.General.X.MZdotDefs
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MLinPivot
import TensorEngine.Proofs.Programs.Degenerate.Kernel

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs


namespace GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (hφ : JointPL φ)
include hφ

/-- x̃^a as an element of the pseudo-Lipschitz functions of the row. -/
def xP (K a : ℕ) : plSub K :=
  ⟨xStar mat tr σ ψ (φ := φ) K a, by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K K) a).pl_at
    exact LocPL.of_pl h⟩

/-- The limit direction dir_s as an element of the pseudo-Lipschitz functions of the row. -/
def dP (K s : ℕ) : plSub K :=
  ⟨fun ξ => sg (stG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) 1 s, by
    obtain ⟨L, p, h⟩ := locPL_sg_star mat tr σ ψ hφ K K s
    exact LocPL.of_pl h⟩

lemma gramB_xP (K : ℕ) : gramB (l2Form K) (xP mat tr σ ψ hφ K) = gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) :=
  rfl

/-- The direction recursion of a use whose matrix is used again: dir_s = L_ss⁻¹ (x̃^s − Σ_(t<s, class) L_st dir_t). -/
lemma dP_rec {K s : ℕ} (hs : s < K) (hl : usedLater mat K s) :
    dP mat tr σ ψ hφ K s = (cholRec (cls mat tr) (gramB (l2Form K) (xP mat tr σ ψ hφ K)) s s)⁻¹ •
      (xP mat tr σ ψ hφ K s - ∑ t : Fin s, if cls mat tr t = cls mat tr s then
        cholRec (cls mat tr) (gramB (l2Form K) (xP mat tr σ ψ hφ K)) s t • dP mat tr σ ψ hφ K t else 0) := by
  rw [gramB_xP]
  apply Subtype.ext
  funext ξ
  simp only [xP, dP, xStar, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
    Finset.sum_apply, smul_eq_mul]
  rw [sg_dir_rec mat tr σ φ hs _ ξ, pg_star_lam mat tr σ φ ψ hφ hs, if_pos hl, pg_star_chol mat tr σ ψ hφ hs le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with htc
  · rw [pg_star_chol mat tr σ ψ hφ hs t.isLt.le]
    rfl
  · simp

/-- E[x̃^a dir_t] = L_at for every pair a, t < k of the class opposite to k (zero pivots included). -/
theorem int_x_dir {K k : ℕ} (hk : k < K) :
    ∀ a < k, cls mat tr a = oppClass mat tr k → ∀ t < k, cls mat tr t = oppClass mat tr k →
      l2Form K (xP mat tr σ ψ hφ K a) (dP mat tr σ ψ hφ K t) = cholK mat tr σ φ ψ K K a t := by
  have hD : ∀ s < k, cls mat tr s = oppClass mat tr k → dP mat tr σ ψ hφ K s
      = (cholRec (cls mat tr) (gramB (l2Form K) (xP mat tr σ ψ hφ K)) s s)⁻¹ •
        (xP mat tr σ ψ hφ K s - ∑ t : Fin s, if cls mat tr t = oppClass mat tr k then
          cholRec (cls mat tr) (gramB (l2Form K) (xP mat tr σ ψ hφ K)) s t • dP mat tr σ ψ hφ K t else 0) := by
    intro s hs hsc
    rw [dP_rec mat tr σ ψ hφ (hs.trans hk) (usedLater_of mat hs hk ((cls_eq_opp_iff mat tr).1 hsc).1.symm), hsc]
  intro a ha hac t ht htc
  rw [gs_bilin0_cross (l2Form_symm K) (l2Form_self_nonneg K) (dP mat tr σ ψ hφ K) hD a ha hac t ht htc, gramB_xP]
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
      = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K) := by
  have htK : t < K := ht.trans hk
  obtain ⟨Lx, px, hx⟩ := (xP mat tr σ ψ hφ K k).2.pl
  have hint : ∀ s : Fin K, Integrable (fun ξ : Fin K → ℝ => ξ s * xStar mat tr σ ψ (φ := φ) K k ξ) (stdPi K) :=
    fun s => integrable_coord_mul_pl s hx
  have hR : ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K)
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

/-- Ż_k lies in the span of the x̃^t, t < k of the opposite class. -/
theorem zdot_span {K k : ℕ} (hk : k < K) :
    ∃ b : ℕ → ℝ, zdP mat tr σ ψ hφ K k
      = ∑ t : Fin k, (if cls mat tr t = oppClass mat tr k then b t else 0) • xP mat tr σ ψ hφ K t := by
  set g : Fin k → ((Fin K → ℝ) → ℝ) := fun r =>
    if cls mat tr r = oppClass mat tr k then xStar mat tr σ ψ (φ := φ) K r else 0 with hg
  have hmem : ((zdP mat tr σ ψ hφ K k : plSub K) : (Fin K → ℝ) → ℝ) ∈ Submodule.span ℝ (Set.range g) := by
    simp only [zdP, dP, Submodule.coe_sum, Submodule.coe_smul]
    refine Submodule.sum_mem _ fun t _ => ?_
    split_ifs with htc
    · refine Submodule.smul_mem _ _ (Submodule.span_mono ?_
        (GenX.dir_mem_span mat tr σ (thetaStarG mat tr σ φ ψ K K) t (t.isLt.trans hk)))
      rintro f ⟨r, hr, hrc, rfl⟩
      refine ⟨⟨r, lt_of_le_of_lt hr t.isLt⟩, ?_⟩
      simp only [hg, hrc.trans htc, if_true]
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
        = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K)) :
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
  obtain ⟨Ld, pd, hd⟩ := (Ż - A).2.pl
  rw [l2Form_apply] at hsq
  exact sub_eq_zero.1 (Subtype.ext (funext fun ξ => eq_zero_of_integral_mul_self hd hsq ξ))

omit hφ in
/-- E[Ẑ_i Ẑ_j] = Σ_s L'_is L'_js for the class-restricted coefficients L'. -/
lemma zHat_cov_sum {K i j : ℕ} (hi : i < K) (hj : j < K) :
    ∫ ξ, zHat mat tr σ φ ψ K i ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
      = ∑ s : Fin K, (if cls mat tr s = cls mat tr i then cholK mat tr σ φ ψ K K i s else 0)
          * (if cls mat tr s = cls mat tr j then cholK mat tr σ φ ψ K K j s else 0) := by
  set L' : Fin K → Fin K → ℝ := fun a s =>
    if cls mat tr s = cls mat tr a then cholK mat tr σ φ ψ K K a s else 0
  have hmv : ∀ (a : ℕ) (ha : a < K) (ξ : Fin K → ℝ), zHat mat tr σ φ ψ K a ξ = mv L' ξ ⟨a, ha⟩ := fun a ha ξ => rfl
  simp_rw [hmv i hi, hmv j hj]
  exact integral_mv_mul L' _ _

omit hφ in
/-- Ẑ_j = Σ_s L_js ξ_s (L_js = 0 off j's class). -/
lemma zHat_eq_sum (K j : ℕ) (ξ : Fin K → ℝ) :
    zHat mat tr σ φ ψ K j ξ = ∑ s : Fin K, cholK mat tr σ φ ψ K K j s * ξ s := by
  unfold zHat
  refine Finset.sum_congr rfl fun s _ => ?_
  split_ifs with h
  · rfl
  · rw [cholK, cholRec_eq_zero_of_ne (cls mat tr) _ h]

/-- **Yang's covariance of Ẑ**: Cov(Ẑ_i, Ẑ_j) = [same class] E x̃^i x̃^j (zero pivots allowed). -/
theorem zHat_cov {K i j : ℕ} (hi : i < K) (hj : j < K) :
    ∫ ξ, zHat mat tr σ φ ψ K i ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
      = if cls mat tr i = cls mat tr j then gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) i j else 0 := by
  set Γ := gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) with hΓ
  rw [zHat_cov_sum mat tr σ ψ hi hj]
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
  have hB := l2Form_symm K
  have hP := l2Form_self_nonneg K
  by_cases hc : cls mat tr i = cls mat tr j
  · rw [if_pos hc]
    simp only [hL0]
    rcases lt_trichotomy j i with hji | rfl | hij
    · exact cholRec_inner_offdiag0 (cls mat tr) (l2Form K) (xP mat tr σ ψ hφ K) hB hP hji hi hc.symm
    · exact cholRec_inner_diag (cls mat tr) _ hi
        (gram_radicand_nonneg (l2Form K) (cls mat tr) (xP mat tr σ ψ hφ K) hB hP j)
    · simp_rw [mul_comm (cholK mat tr σ φ ψ K K i _)]
      rw [hsym]
      exact cholRec_inner_offdiag0 (cls mat tr) (l2Form K) (xP mat tr σ ψ hφ K) hB hP hij hj hc
  · rw [if_neg hc]
    refine Finset.sum_eq_zero fun s _ => ?_
    split_ifs with h1 h2
    · exact absurd (h1.symm.trans h2) hc
    · rw [mul_zero]
    · rw [zero_mul]
    · rw [zero_mul]

omit hφ in
/-- **Ẑ is independent across classes**: the Ẑ of class c are functions of the coordinates ξ_s, s in c, the others of
    the remaining coordinates. -/
theorem zHat_indep (K : ℕ) (c : Fin (2 * M)) :
    IndepFun (fun ξ (j : Fin K) => if cls mat tr j = c then zHat mat tr σ φ ψ K j ξ else 0)
      (fun ξ (j : Fin K) => if cls mat tr j = c then 0 else zHat mat tr σ φ ψ K j ξ) (stdPi K) := by
  classical
  set S : Finset (Fin K) := univ.filter fun s => cls mat tr s = c
  set T : Finset (Fin K) := univ.filter fun s => cls mat tr s ≠ c
  have hST : Disjoint S T := Finset.disjoint_filter.2 fun s _ h1 h2 => h2 h1
  have hI : iIndepFun (fun i (ξ : Fin K → ℝ) => ξ i) (stdPi K) := by
    unfold stdPi
    exact iIndepFun_pi (X := fun _ x => x) fun _ => aemeasurable_id
  have h := hI.indepFun_finset S T hST fun i => measurable_pi_apply i
  set f : (S → ℝ) → Fin K → ℝ := fun y j =>
    if cls mat tr j = c then ∑ s : S, cholK mat tr σ φ ψ K K j s * y s else 0
  set g : (T → ℝ) → Fin K → ℝ := fun y j =>
    if cls mat tr j = c then 0 else ∑ s : T, cholK mat tr σ φ ψ K K j s * y s
  have hf : Measurable f := measurable_pi_iff.2 fun j => by
    by_cases hj : cls mat tr j = c
    · simp only [f, hj, if_true]
      fun_prop
    · simp only [f, hj, if_false]
      fun_prop
  have hg : Measurable g := measurable_pi_iff.2 fun j => by
    by_cases hj : cls mat tr j = c
    · simp only [g, hj, if_true]
      fun_prop
    · simp only [g, hj, if_false]
      fun_prop
  -- each Ẑ_j reads only the coordinates of its class
  have hsub : ∀ (P : Fin K → Prop) [DecidablePred P] (j : Fin K) (ξ : Fin K → ℝ),
      (∀ s : Fin K, cls mat tr s = cls mat tr j → P s) →
      zHat mat tr σ φ ψ K j ξ = ∑ s : (univ.filter P : Finset (Fin K)), cholK mat tr σ φ ψ K K j s * ξ s := by
    intro P _ j ξ hP
    rw [zHat_eq_sum, Finset.sum_coe_sort (univ.filter P) (fun s => cholK mat tr σ φ ψ K K j s * ξ s),
      Finset.sum_filter]
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : P s
    · rw [if_pos hs]
    · rw [if_neg hs, cholK, cholRec_eq_zero_of_ne (cls mat tr) _ (fun h => hs (hP s h)), zero_mul]
  have e1 : (fun ξ (j : Fin K) => if cls mat tr j = c then zHat mat tr σ φ ψ K j ξ else 0)
      = f ∘ fun ξ (i : S) => ξ i := by
    funext ξ j
    simp only [f, Function.comp_apply]
    split_ifs with hj
    · exact hsub _ j ξ fun s hs => hs.trans hj
    · rfl
  have e2 : (fun ξ (j : Fin K) => if cls mat tr j = c then 0 else zHat mat tr σ φ ψ K j ξ)
      = g ∘ fun ξ (i : T) => ξ i := by
    funext ξ j
    simp only [g, Function.comp_apply]
    split_ifs with hj
    · rfl
    · exact hsub _ j ξ fun s hs => hs.trans_ne hj
  rw [e1, e2]
  exact h.comp hf hg

variable (φ) in
/-- ξ ↦ (Ẑ_j(ξ))_(j<k) as a continuous linear map. -/
def zHatL (K k : ℕ) : (Fin K → ℝ) →L[ℝ] (Fin k → ℝ) :=
  LinearMap.toContinuousLinearMap (Matrix.mulVecLin (Matrix.of fun (j : Fin k) (s : Fin K) =>
    if cls mat tr s = cls mat tr j then cholK mat tr σ φ ψ K K j s else 0))

omit hφ in
lemma zHatL_apply (K k : ℕ) (ξ : Fin K → ℝ) :
    zHatL mat tr σ φ ψ K k ξ = fun j : Fin k => zHat mat tr σ φ ψ K j ξ := by
  funext j
  simp [zHatL, Matrix.mulVec, dotProduct, zHat]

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
  set G := zHatL mat tr σ φ ψ K k
  have hG : ∀ ξ, (fun j : Fin k => zHat mat tr σ φ ψ K j ξ) = G ξ := fun ξ => (zHatL_apply mat tr σ ψ K k ξ).symm
  have hGs : ∀ s : Fin K, G (Pi.single s 1) = fun j => A j s := fun s => by
    funext j
    simp [G, zHatL, Matrix.mulVec, dotProduct, Pi.single_apply, hA]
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
  have hint : ∀ j : Fin k, Integrable (fun ξ => fderiv ℝ Φ (G ξ) (Pi.single j 1)) (stdPi K) :=
    fun j => integrable_fderiv_comp_clm hpl G (Pi.single j 1)
  have hcov : ∀ j : Fin k, ∫ ξ, zHat mat tr σ φ ψ K t ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
      = ∑ s, c s * A j s := fun j => zHat_cov_sum mat tr σ ψ ht (lt_of_lt_of_le j.isLt hk)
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
      = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then c t * xStar mat tr σ ψ (φ := φ) K t ξ else 0 := by
  simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs <;> simp [xP]

/-- Ż_k is a fixed combination of the x̃^t, t < k of the opposite class, at every row. -/
theorem zG_span {K k : ℕ} (hk : k < K) :
    ∃ b : ℕ → ℝ, ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
      = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          b t * xStar mat tr σ ψ (φ := φ) K t ξ else 0 := by
  obtain ⟨b, hb⟩ := zdot_span mat tr σ ψ hφ hk
  refine ⟨b, fun ξ => ?_⟩
  have h := congrArg (fun f : plSub K => (f : (Fin K → ℝ) → ℝ) ξ) hb
  simp only [zdP_apply mat tr σ ψ hφ hk ξ, sum_xP_apply] at h
  linarith

omit hφ in
lemma inpM_congr {m K a : ℕ} (θ : ParG m) {v v' : Fin K → ℝ} (h : ∀ c : Fin K, (c : ℕ) < a → v c = v' c) :
    inpM σ φ θ K a v = inpM σ φ θ K a v' := by
  unfold inpM
  split_ifs with ha
  · congr 2
    funext c
    exact h _ c.isLt
  · rfl

/-- **Ẑ determines Z**: rows with the same Ẑ_<k have the same G-vars Z_<k. -/
theorem zG_congr {K k : ℕ} (hk : k ≤ K) {ξ ξ' : Fin K → ℝ}
    (h : ∀ j : Fin k, zHat mat tr σ φ ψ K j ξ = zHat mat tr σ φ ψ K j ξ') :
    ∀ j (hj : j < k), zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨j, lt_of_lt_of_le hj hk⟩
      = zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ' ⟨j, lt_of_lt_of_le hj hk⟩ := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  obtain ⟨b, hb⟩ := zG_span mat tr σ ψ hφ (lt_of_lt_of_le hj hk)
  rw [hb ξ, hb ξ', h ⟨j, hj⟩]
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs
  · congr 1
    exact inpM_congr σ _ fun c hc => ih c (hc.trans t.isLt) ((hc.trans t.isLt).trans hj)
  · rfl

/-- **Unwinding**: for φ differentiable in the row, x̃^k = Φ(Ẑ_<k) with Φ differentiable and pseudo-Lipschitz
    (Φ = x̃^k ∘ R, R a linear generalised inverse of ξ ↦ Ẑ_<k). -/
theorem unwinding_exists (hφd : ∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) {K k : ℕ} (hk : k < K) :
    ∃ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) ∧
      ∀ ξ, xStar mat tr σ ψ (φ := φ) K k ξ = Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ) := by
  set A : (Fin K → ℝ) →ₗ[ℝ] (Fin k → ℝ) := (zHatL mat tr σ φ ψ K k : (Fin K → ℝ) →ₗ[ℝ] (Fin k → ℝ))
  obtain ⟨R, hR⟩ : ∃ R : (Fin k → ℝ) →ₗ[ℝ] (Fin K → ℝ), ∀ ξ, A (R (A ξ)) = A ξ := by
    obtain ⟨S, hS⟩ := A.rangeRestrict.exists_rightInverse_of_surjective (LinearMap.range_rangeRestrict A)
    obtain ⟨C, hC⟩ := Submodule.exists_isCompl (LinearMap.range A)
    refine ⟨S ∘ₗ Submodule.projectionOnto _ C hC, fun ξ => ?_⟩
    have h1 : Submodule.projectionOnto _ C hC (A ξ) = ⟨A ξ, LinearMap.mem_range_self A ξ⟩ :=
      Submodule.projectionOnto_apply_left hC ⟨A ξ, LinearMap.mem_range_self A ξ⟩
    have h2 := congrArg Subtype.val (LinearMap.congr_fun hS ⟨A ξ, LinearMap.mem_range_self A ξ⟩)
    simp only [LinearMap.coe_comp, Function.comp_apply, LinearMap.id_apply] at h2
    rw [LinearMap.comp_apply, h1]
    exact h2
  set Rc := LinearMap.toContinuousLinearMap R
  have hXd : Differentiable ℝ (xStar mat tr σ ψ (φ := φ) K k) := by
    unfold xStar zG
    exact (differentiable_inpM σ φ hφd _ K k).comp
      (differentiable_pi.2 fun j => differentiable_stGM mat tr σ φ hφd K _ j 0)
  obtain ⟨Lx, px, hx⟩ := (xP mat tr σ ψ hφ K k).2.pl
  have hRc : ∀ i : Fin K, LocPL (Θ := ℝ) (fun _ u => R u i) 0 := by
    intro i
    have e : (fun (_ : ℝ) (u : Fin k → ℝ) => R u i)
        = fun _ u => ∑ j, R (fun j' => if j = j' then 1 else 0) i * u j := by
      funext _ u
      conv_lhs => rw [pi_eq_sum_univ u]
      simp [map_sum, map_smul, mul_comm]
    rw [e]
    exact LocPL.finset_sum _ fun j _ => (LocPL.const _).mul (LocPL.of_pl (pseudoLipschitz_coord j))
  obtain ⟨L, p, hpl⟩ := (LocPL.comp_pl hx (F := fun i _ u => R u i) hRc).pl_at
  refine ⟨fun u => xStar mat tr σ ψ (φ := φ) K k (R u), hXd.comp Rc.differentiable, ⟨L, p, hpl⟩, fun ξ => ?_⟩
  refine inpM_congr σ _ fun c hc => zG_congr mat tr σ ψ hφ hk.le (fun j => ?_) c hc
  have h := congrFun (hR ξ) j
  simp only [A, ContinuousLinearMap.coe_coe, zHatL_apply] at h
  exact h.symm

/-- **Lean's limit is Yang's Z** (TP4 Def 7.3, Remark F.2), every program, zero pivots included. -/
theorem zdot_identification (K : ℕ) :
    (∀ i j : ℕ, i < K → j < K →
      ∫ ξ, zHat mat tr σ φ ψ K i ξ * zHat mat tr σ φ ψ K j ξ ∂(stdPi K)
        = if cls mat tr i = cls mat tr j then gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) i j else 0) ∧
    (∀ c : Fin (2 * M),
      IndepFun (fun ξ (j : Fin K) => if cls mat tr j = c then zHat mat tr σ φ ψ K j ξ else 0)
        (fun ξ (j : Fin K) => if cls mat tr j = c then 0 else zHat mat tr σ φ ψ K j ξ) (stdPi K)) ∧
    ∀ k (hk : k < K),
      (∃ b : ℕ → ℝ, ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
          = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              b t * xStar mat tr σ ψ (φ := φ) K t ξ else 0) ∧
      (∀ t < k, cls mat tr t = oppClass mat tr k →
        ∫ ξ, xStar mat tr σ ψ (φ := φ) K t ξ
            * (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩ - zHat mat tr σ φ ψ K k ξ) ∂(stdPi K)
          = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K)) ∧
      (∀ a : ℕ → ℝ, (∀ t < k, cls mat tr t = oppClass mat tr k →
          ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
              a t' * gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) t t' else 0)
            = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K)) →
        ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
          = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              a t * xStar mat tr σ ψ (φ := φ) K t ξ else 0) ∧
      (∀ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ → (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) →
        (∀ ξ, xStar mat tr σ ψ (φ := φ) K k ξ = Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ)) →
        ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
          = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
              (∫ η, fderiv ℝ Φ (fun j : Fin k => zHat mat tr σ φ ψ K j η) (Pi.single t 1) ∂(stdPi K))
                * xStar mat tr σ ψ (φ := φ) K t ξ else 0) ∧
      ((∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) →
        ∃ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) ∧
          ∀ ξ, xStar mat tr σ ψ (φ := φ) K k ξ = Φ (fun j : Fin k => zHat mat tr σ φ ψ K j ξ)) := by
  have hU : ∀ k (hk : k < K) (a : ℕ → ℝ), (∀ t < k, cls mat tr t = oppClass mat tr k →
      ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
          a t' * gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) t t' else 0)
        = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K)) →
      ∀ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
        = zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            a t * xStar mat tr σ ψ (φ := φ) K t ξ else 0 := fun k hk a ha ξ => by
    have h := congrArg (fun f : plSub K => (f : (Fin K → ℝ) → ℝ) ξ) (zdot_unique mat tr σ ψ hφ hk a ha)
    simp only [zdP_apply mat tr σ ψ hφ hk ξ, sum_xP_apply] at h
    linarith
  refine ⟨fun i j hi hj => zHat_cov mat tr σ ψ hφ hi hj, zHat_indep mat tr σ ψ K,
    fun k hk => ⟨zG_span mat tr σ ψ hφ hk, fun t ht htc => ?_, hU k hk, fun Φ hd hpl hΦ => ?_,
      fun hφd => unwinding_exists mat tr σ ψ hφ hφd hk⟩⟩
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
    · rw [show (fun ξ => zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ)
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
