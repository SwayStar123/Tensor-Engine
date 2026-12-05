/- The adjunction and TP3's eq:ExpectationPartialDer for the Borel limit row (gap G5a).

   With R_k = x_k − Σ_(t ∈ S) c*_t x_t (`resL`): E[x_t R_k] = 0 for the earlier inputs of k's class (`l2B_xL_resL`), d_*
   solves E[x_t D] = E[Z_t R_k] on the retained opposite inputs (`normal_dStar`), and E[ξ_s R_k] = 0 for s ≥ k
   (`l2B_coordL_resL`: R_k reads ξ_<k). These give Σ_(t ∈ O) d*_t E[x_a x_t] = E[Ẑ_a R_k] for every a of the opposite
   class (`base`): with γ_s = Σ_t d*_t L_ts − E[ξ_s R_k] both sides differ by Σ_s L_as γ_s, which vanishes for a ∈ O
   (Ż_a is a combination of inputs orthogonal to R_k), so γ vanishes on the nonzero pivots (`cholRec_tri_zero`), and the
   other columns of L are zero. By induction over k through `dotL_rec` this is the adjunction E[x_a Ż_k] = E[Ẑ_a x_k]
   for every a of the opposite class (`adjoint`). Every solution of the normal equations C a = b gives Ż_k a.s.
   (`dot_ae_eq_of_normal`), and C⁺b is one (`dot_ae_eq_pinv`). -/
import TensorEngine.Proofs.Programs.Measurable.IdentifyHat
import TensorEngine.Proofs.VardimReal.CfcPinv

open Finset MeasureTheory ProbabilityTheory
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs
open TensorEngine.Programs.GenX (restrRow measurable_restrRow oppClass_eq_of_cls opp_of_opp eg_fin)

/-- E[ξ_s G(ξ_<k)] = 0 for s ≥ k. -/
lemma integral_coord_mul_restrRow {k K : ℕ} (h : k ≤ K) (s : Fin K) (hs : k ≤ s) {G : (Fin k → ℝ) → ℝ}
    (hG : Measurable G) : ∫ ξ, ξ s * G (restrRow h ξ) ∂(stdPi K) = 0 := by
  classical
  have hI : iIndepFun (fun i (ξ : Fin K → ℝ) => ξ i) (stdPi K) := iIndepFun_pi (X := fun _ x => x) fun _ =>
    aemeasurable_id
  set T : Finset (Fin K) := univ.filter fun i => (i : ℕ) < k
  have hT (j : Fin k) : Fin.castLE h j ∈ T := mem_filter.2 ⟨mem_univ _, j.isLt⟩
  have hdisj : Disjoint ({s} : Finset (Fin K)) T :=
    disjoint_singleton_left.2 fun hsT => absurd (mem_filter.1 hsT).2 (not_lt.2 hs)
  have hind := (hI.indepFun_finset {s} T hdisj fun i => measurable_pi_apply i).comp
    (measurable_pi_apply (⟨s, mem_singleton_self s⟩ : ({s} : Finset (Fin K))))
    (hG.comp (measurable_pi_iff.2 fun j => measurable_pi_apply (⟨Fin.castLE h j, hT j⟩ : T)))
  calc ∫ ξ, ξ s * G (restrRow h ξ) ∂(stdPi K)
      = (∫ ξ, ξ s ∂(stdPi K)) * ∫ ξ, G (restrRow h ξ) ∂(stdPi K) :=
        hind.integral_fun_mul_eq_mul_integral (measurable_pi_apply s).aestronglyMeasurable
          (hG.comp (measurable_restrRow h)).aestronglyMeasurable
    _ = 0 := by rw [integral_coord, zero_mul]

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
include hφm hφ

variable (mat tr σ) in
/-- The regression residual R_k = x_k − Σ_(t ∈ S) c*_t x_t in L². -/
def resL (K k : ℕ) : l2Fun K :=
  xL mat tr σ hφm hφ K k - ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k),
    cStar mat tr σ φ (limLaw mat tr σ φ k) t • xL mat tr σ hφm hφ K t

lemma resL_apply {K k : ℕ} (hk : k ≤ K) (ξ : Fin K → ℝ) :
    (resL mat tr σ hφm hφ K k : (Fin K → ℝ) → ℝ) ξ
      = resStar mat tr σ φ (limLaw mat tr σ φ k) (restrRow hk (zRow mat tr σ φ K ξ)) := by
  simp only [resL, xL, Submodule.coe_sub, Submodule.coe_sum, Submodule.coe_smul, Pi.sub_apply, Finset.sum_apply,
    Pi.smul_apply, smul_eq_mul, resStar, xRow]
  rw [inp_restrRow hk le_rfl]
  exact congrArg _ (sum_congr rfl fun t ht => by rw [inp_restrRow hk (mem_retained_iff.1 ht).1.le])

/-- E[x_t R_k] = 0 for the earlier inputs of k's class. -/
lemma l2B_xL_resL {K k t : ℕ} (hk : k ≤ K) (ht : t < k) (hc : cls mat tr t = cls mat tr k) :
    l2B K (xL mat tr σ hφm hφ K t) (resL mat tr σ hφm hφ K k) = 0 := by
  rw [l2B_apply]
  simp_rw [resL_apply hφm hφ hk]
  simp only [xL, xRow]
  simp_rw [inp_restrRow hk ht.le]
  exact (integral_restrRow_zRow hφm hk (f := fun u => inp σ φ k t u * resStar mat tr σ φ (limLaw mat tr σ φ k) u)
    ((measurable_inp hφm k t).mul (measurable_resStar hφm))).trans
    (integral_inp_mul_resStar (memLp_inp_limLaw hφm hφ k) ht hc)

/-- E[ξ_s R_k] = 0 for s ≥ k. -/
lemma l2B_coordL_resL {K k : ℕ} (hk : k ≤ K) (s : Fin K) (hs : k ≤ s) :
    l2B K (coordL s) (resL mat tr σ hφm hφ K k) = 0 := by
  rw [l2B_apply]
  simp_rw [resL_apply hφm hφ hk, restrRow_zRow hk]
  exact integral_coord_mul_restrRow hk s hs ((measurable_resStar hφm).comp (measurable_zRow hφm k))

/-- d_* solves the normal equations on the retained opposite inputs: Σ_j d*_j E[x_t x_j] = E[Z_t R_k]. -/
lemma normal_dStar {K k : ℕ} (hk : k ≤ K) {t : ℕ}
    (ht : t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) :
    ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k),
      dStar mat tr σ φ (limLaw mat tr σ φ k) j * l2B K (xL mat tr σ hφm hφ K t) (xL mat tr σ hφm hφ K j)
      = l2B K (zL mat tr σ hφm hφ K t) (resL mat tr σ hφm hφ K k) := by
  have htk := (mem_retained_iff.1 ht).1
  have h := sum_mul_solveMat (isUnit_det_gramMat_retained (memLp_inp_limLaw hφm hφ k) subset_rfl)
    (fun t => ∫ u, eg u t * resStar mat tr σ φ (limLaw mat tr σ φ k) u ∂(limLaw mat tr σ φ k)) ht
  refine (sum_congr rfl fun j hj => ?_).trans (h.trans ?_)
  · rw [mul_comm, popGram_eq_integral hφm hk htk.le (mem_retained_iff.1 hj).1.le]
    rfl
  · have h1 : ∫ ξ, eg (restrRow hk (zRow mat tr σ φ K ξ)) t
          * resStar mat tr σ φ (limLaw mat tr σ φ k) (restrRow hk (zRow mat tr σ φ K ξ)) ∂(stdPi K)
        = ∫ u, eg u t * resStar mat tr σ φ (limLaw mat tr σ φ k) u ∂(limLaw mat tr σ φ k) :=
      integral_restrRow_zRow hφm hk (f := fun u => eg u t * resStar mat tr σ φ (limLaw mat tr σ φ k) u)
        ((measurable_eg k t).mul (measurable_resStar hφm))
    rw [l2B_apply, ← h1]
    simp_rw [eg_restrRow hk htk, ← resL_apply hφm hφ hk]
    rfl

omit hφm hφ in
/-- Ẑ_a in the coordinates: E[Ẑ_a f] = Σ_s L_as E[ξ_s f]. -/
lemma l2B_hatL (K a : ℕ) (f : l2Fun K) :
    l2B K (hatL mat tr σ φ K a) f = ∑ s : Fin K, cholStar mat tr σ φ K a s * l2B K (coordL s) f := by
  rw [hatL_eq_sum, map_sum, LinearMap.sum_apply]
  simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]

/-- **The base identity**: Σ_(t ∈ O) d*_t E[x_a x_t] = E[Ẑ_a R_k] for every a of the class opposite to k. -/
theorem base {K k : ℕ} (hk : k < K) {a : ℕ} (ha : a < K) (hac : cls mat tr a = oppClass mat tr k) :
    ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k),
      dStar mat tr σ φ (limLaw mat tr σ φ k) t * l2B K (xL mat tr σ hφm hφ K a) (xL mat tr σ hφm hφ K t)
      = l2B K (hatL mat tr σ φ K a) (resL mat tr σ hφm hφ K k) := by
  have hO (t : ℕ) (ht : t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) :
      t < k ∧ cls mat tr t = oppClass mat tr k := ⟨(mem_retained_iff.1 ht).1, (mem_retained_iff.1 ht).2.1⟩
  -- γ_u = Σ_t d*_t L_tu − E[ξ_u R_k]
  let γ : ℕ → ℝ := fun u => ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k),
      dStar mat tr σ φ (limLaw mat tr σ φ k) t * cholStar mat tr σ φ K t u
    - if h : u < K then l2B K (coordL ⟨u, h⟩) (resL mat tr σ hφm hφ K k) else 0
  -- both sides differ by Σ_u L_bu γ_u for every b of the opposite class
  have hdiff (b : ℕ) (hb : b < K) (hbc : cls mat tr b = oppClass mat tr k) :
      ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k),
          dStar mat tr σ φ (limLaw mat tr σ φ k) t * l2B K (xL mat tr σ hφm hφ K b) (xL mat tr σ hφm hφ K t)
        - l2B K (hatL mat tr σ φ K b) (resL mat tr σ hφm hφ K k)
        = ∑ u ∈ range K, cholStar mat tr σ φ K b u * γ u := by
    have hx (t : ℕ) (ht : t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) :
        l2B K (xL mat tr σ hφm hφ K b) (xL mat tr σ hφm hφ K t)
          = ∑ u ∈ range K, cholStar mat tr σ φ K b u * cholStar mat tr σ φ K t u := by
      rw [l2B_xL, ← popGram_eq_integral hφm le_rfl hb.le ((hO t ht).1.trans hk).le, ← sum_fin_eq_range]
      exact (sum_cholRec_popGram (memLp_inp_limLaw hφm hφ K) ((hO t ht).1.trans hk)
        (hbc.trans (hO t ht).2.symm)).symm
    have he : l2B K (hatL mat tr σ φ K b) (resL mat tr σ hφm hφ K k) = ∑ u ∈ range K, cholStar mat tr σ φ K b u
        * if h : u < K then l2B K (coordL ⟨u, h⟩) (resL mat tr σ hφm hφ K k) else 0 := by
      rw [l2B_hatL, ← sum_fin_eq_range]
      exact sum_congr rfl fun u _ => by rw [dite_eq_left u.isLt]
    rw [sum_congr rfl fun t ht => by rw [hx t ht], he]
    simp only [γ, mul_sub, sum_sub_distrib, mul_sum]
    rw [sum_comm]
    exact congrArg (· - _) (sum_congr rfl fun u _ => sum_congr rfl fun t _ => by ring)
  -- γ vanishes on the nonzero pivots below k
  have hγ : ∀ u < k, cls mat tr u = oppClass mat tr k → cholStar mat tr σ φ K u u ≠ 0 → γ u = 0 := by
    refine cholRec_tri_zero fun t ht htc hp => ?_
    have htO : t ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k) :=
      (mem_retained_stage hφm hk.le).2 ⟨ht, htc, hp⟩
    have hdot : l2B K (dotL mat tr σ hφm hφ K t) (resL mat tr σ hφm hφ K k) = 0 := by
      refine l2B_eq_zero_of_mem_span (dotL_mem_oppSpan hφm hφ t (ht.trans hk)) ?_
      rintro _ ⟨i, rfl⟩
      exact l2B_xL_resL hφm hφ hk.le (i.1.isLt.trans ht) (i.2.trans (opp_of_opp mat tr htc).symm)
    show ∑ u ∈ range (t + 1), cholStar mat tr σ φ K t u * γ u = 0
    rw [sum_subset (range_subset_range.2 (Nat.succ_le_of_lt (ht.trans hk))) fun u _ hu => by
      rw [cholStar_gt (by simpa using hu), zero_mul], ← hdiff t (ht.trans hk) htc,
      normal_dStar hφm hφ hk.le htO, ← LinearMap.sub_apply, ← map_sub]
    exact hdot
  rw [← sub_eq_zero, hdiff a ha hac]
  refine sum_eq_zero fun u hu => ?_
  have huK := mem_range.1 hu
  by_cases hc : cls mat tr u = cls mat tr a
  swap
  · rw [cholStar_of_ne hc, zero_mul]
  by_cases hp : cholStar mat tr σ φ K u u = 0
  · rw [show cholStar mat tr σ φ K a u = 0 from cholRec_of_pivot_zero hp a, zero_mul]
  by_cases huk : u < k
  · rw [hγ u huk (hc.trans hac) hp, mul_zero]
  · have h0 : γ u = 0 := by
      simp only [γ, dite_eq_left huK]
      rw [sum_eq_zero fun t ht => by rw [cholStar_gt ((hO t ht).1.trans_le (not_lt.1 huk)), mul_zero],
        l2B_coordL_resL hφm hφ hk.le ⟨u, huK⟩ (not_lt.1 huk), sub_zero]
    rw [h0, mul_zero]

/-- **The adjunction** E[x_a Ż_k] = E[Ẑ_a x_k] for every a of the class opposite to k (TP3 `lemma:DtrxAdjunction`). -/
theorem adjoint {K : ℕ} : ∀ k < K, ∀ a < K, cls mat tr a = oppClass mat tr k →
    l2B K (xL mat tr σ hφm hφ K a) (dotL mat tr σ hφm hφ K k)
      = l2B K (hatL mat tr σ φ K a) (xL mat tr σ hφm hφ K k) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk a ha hac
  have hx : xL mat tr σ hφm hφ K k = resL mat tr σ hφm hφ K k + ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ k)
      (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ k) t • xL mat tr σ hφm hφ K t := by
    rw [resL, sub_add_cancel]
  rw [dotL_rec hφm hφ hk, hx]
  simp only [map_add, map_sum, map_smul, smul_eq_mul]
  rw [sum_congr rfl fun t ht => by
      rw [ih t (mem_retained_iff.1 ht).1 ((mem_retained_iff.1 ht).1.trans hk) a ha
        (hac.trans (oppClass_eq_of_cls mat tr (mem_retained_iff.1 ht).2.1).symm)],
    base hφm hφ hk ha hac]
  ring

/-- (C a)_t = E[x_t Σ_t' a_t' x_t'] for TP3's C_tt' = E x_t x_t'. -/
lemma gram_mulVec {K k : ℕ} (a : oppIdx mat tr k → ℝ) (t : oppIdx mat tr k) :
    ((Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, xRow mat tr σ φ K t ξ * xRow mat tr σ φ K t' ξ ∂(stdPi K)) *ᵥ a) t
      = l2B K (xL mat tr σ hφm hφ K t) (∑ t', a t' • xL mat tr σ hφm hφ K t') := by
  simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, map_sum, map_smul, smul_eq_mul, l2B_xL]
  exact sum_congr rfl fun t' _ => mul_comm _ _

/-- Ż_k as a function of the row. -/
lemma coe_dotL {K : ℕ} (k : Fin K) (ξ : Fin K → ℝ) :
    (dotL mat tr σ hφm hφ K k : (Fin K → ℝ) → ℝ) ξ = zRow mat tr σ φ K ξ k - zHat mat tr σ φ K k ξ := by
  show eg (zRow mat tr σ φ K ξ) k - zHat mat tr σ φ K k ξ = _
  rw [eg_fin _ k.isLt]

/-- **Ż_k is a combination of the earlier inputs of the opposite class**, at every row. -/
theorem zRow_eq_zHat_add {K : ℕ} (k : Fin K) :
    ∃ b : oppIdx mat tr k → ℝ, ∀ ξ,
      zRow mat tr σ φ K ξ k = zHat mat tr σ φ K k ξ + ∑ t, b t * xRow mat tr σ φ K t ξ := by
  obtain ⟨b, hb⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1
    (dotL_mem_oppSpan (mat := mat) (tr := tr) (σ := σ) hφm hφ k k.isLt)
  refine ⟨b, fun ξ => ?_⟩
  have h := congrFun (congrArg Subtype.val hb) ξ
  simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, coe_xL] at h
  rw [coe_dotL] at h
  linarith

/-- **TP3 eq:ExpectationPartialDer** [N:222-231]: every solution a of C a = b (C_tt' = E x_t x_t', b_t = E Ẑ_t x_k over
    the earlier uses of the opposite class) gives Ż_k = Σ_t a_t x_t a.s. -/
theorem dot_ae_eq_of_normal {K : ℕ} (k : Fin K) (a : oppIdx mat tr k → ℝ)
    (ha : (Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, xRow mat tr σ φ K t ξ * xRow mat tr σ φ K t' ξ ∂(stdPi K)) *ᵥ a
      = fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ K t ξ * xRow mat tr σ φ K k ξ ∂(stdPi K)) :
    (fun ξ => zRow mat tr σ φ K ξ k - zHat mat tr σ φ K k ξ) =ᵐ[stdPi K]
      fun ξ => ∑ t, a t * xRow mat tr σ φ K t ξ := by
  have hV : dotL mat tr σ hφm hφ K k - ∑ t, a t • xL mat tr σ hφm hφ K t ∈ oppSpan mat tr σ hφm hφ K k :=
    Submodule.sub_mem _ (dotL_mem_oppSpan hφm hφ k k.isLt)
      (Submodule.sum_mem _ fun t _ => Submodule.smul_mem _ _ (Submodule.subset_span ⟨t, rfl⟩))
  obtain ⟨V, hVdef⟩ : ∃ V, V = dotL mat tr σ hφm hφ K k - ∑ t, a t • xL mat tr σ hφm hφ K t := ⟨_, rfl⟩
  rw [← hVdef] at hV
  have hsq := l2B_eq_zero_of_mem_span hV (g := V) <| by
    rintro _ ⟨t, rfl⟩
    rw [hVdef, map_sub, adjoint hφm hφ k k.isLt t (t.1.isLt.trans k.isLt) t.2, ← gram_mulVec, ha]
    exact sub_eq_zero.2 rfl
  rw [l2B_apply] at hsq
  filter_upwards [(integral_eq_zero_iff_of_nonneg (f := fun ξ => (V : (Fin K → ℝ) → ℝ) ξ * (V : (Fin K → ℝ) → ℝ) ξ)
    (fun ξ => mul_self_nonneg _) ((memLp_l2Fun V).integrable_mul (memLp_l2Fun V))).1 hsq] with ξ hξ
  have h := mul_self_eq_zero.1 hξ
  rw [hVdef, Submodule.coe_sub, Pi.sub_apply, coe_dotL, Submodule.coe_sum, Finset.sum_apply] at h
  simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul] at h
  exact sub_eq_zero.1 h

/-- C⁺ = cfc (·⁻¹) C, the Moore–Penrose inverse of the symmetric PSD Gram matrix C, solves C a = b at a = C⁺b. -/
theorem gram_mulVec_pinv {K : ℕ} (k : Fin K) :
    (Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, xRow mat tr σ φ K t ξ * xRow mat tr σ φ K t' ξ ∂(stdPi K)) *ᵥ
      (cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun t t' : oppIdx mat tr k =>
        ∫ ξ, xRow mat tr σ φ K t ξ * xRow mat tr σ φ K t' ξ ∂(stdPi K)) *ᵥ
          fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ K t ξ * xRow mat tr σ φ K k ξ ∂(stdPi K))
      = fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ K t ξ * xRow mat tr σ φ K k ξ ∂(stdPi K) := by
  obtain ⟨w, hw⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1
    (dotL_mem_oppSpan (mat := mat) (tr := tr) (σ := σ) hφm hφ k k.isLt)
  have hC : IsSelfAdjoint (Matrix.of fun t t' : oppIdx mat tr k =>
      ∫ ξ, xRow mat tr σ φ K t ξ * xRow mat tr σ φ K t' ξ ∂(stdPi K)) := by
    ext t t'
    simp only [Matrix.star_apply, Matrix.of_apply, star_trivial, mul_comm]
  have h := VardimReal.mulVec_cfc_inv_normal hC (b := fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ K t ξ
    * xRow mat tr σ φ K k ξ ∂(stdPi K)) (w := w) (funext fun t => by
      rw [gram_mulVec hφm hφ, hw, adjoint hφm hφ k k.isLt t (t.1.isLt.trans k.isLt) t.2]
      rfl) 1
  simpa only [one_smul] using h

/-- **TP3's a = C⁺b** (rem:ExpectationPartialDer [N:222-231]) gives Ż_k = Σ_t a_t x_t a.s. -/
theorem dot_ae_eq_pinv {K : ℕ} (k : Fin K) :
    (fun ξ => zRow mat tr σ φ K ξ k - zHat mat tr σ φ K k ξ) =ᵐ[stdPi K]
      fun ξ => ∑ t, (cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun t t' : oppIdx mat tr k =>
        ∫ ξ, xRow mat tr σ φ K t ξ * xRow mat tr σ φ K t' ξ ∂(stdPi K)) *ᵥ
          fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ K t ξ * xRow mat tr σ φ K k ξ ∂(stdPi K)) t
        * xRow mat tr σ φ K t ξ :=
  dot_ae_eq_of_normal hφm hφ k _ (gram_mulVec_pinv hφm hφ k)

end TensorEngine.Programs.Measurable
