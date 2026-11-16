/- Population Gram–Schmidt in L²(ν) (P76 §2: bases chosen from the population law; gap G5a).

   For a family X in a real inner product space with Gram matrix Γ: a zero `cholRec` pivot puts X_s in the span of
   the earlier members of its class with a nonzero pivot (`mem_span_retSet_of_pivot_zero`), and the Gram matrix of
   members of one class with nonzero pivots is positive definite (`posDef_gramMat`). For the inputs in L²(ν) under a
   prefix law ν (Γ = `popGram`): x_s = Σ_(j retained, j < s) β_j x_j ν-a.e. with β = C⁻¹b
   (`inp_ae_eq_of_pivot_zero`), and every retained Gram matrix is positive definite (`posDef_gramMat_retained`). -/
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Programs.Degenerate.GS
import Mathlib.MeasureTheory.Function.L2Space

open Finset Matrix MeasureTheory
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- The normal equations: Σ_(j∈S) Γ_ij ((Γ|_S)⁻¹b)_j = b_i on S. -/
lemma sum_mul_solveMat {Γ : ℕ → ℕ → ℝ} {S : Finset ℕ} (hS : IsUnit (gramMat Γ S).det) (b : ℕ → ℝ) {i : ℕ}
    (hi : i ∈ S) : ∑ j ∈ S, Γ i j * solveMat Γ S b j = b i := by
  have h : (gramMat Γ S * (gramMat Γ S)⁻¹) *ᵥ (fun i : S => b i) = fun i : S => b i := by
    rw [mul_nonsing_inv _ hS, one_mulVec]
  rw [← mulVec_mulVec] at h
  rw [← sum_coe_sort S, ← congrFun h ⟨i, hi⟩]
  refine sum_congr rfl fun j _ => ?_
  rw [solveMat, dite_eq_left j.2]
  rfl

section Abstract

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ} {c : ℕ → Fin N} {X : ℕ → E}

/-- The members before t of class w with a nonzero pivot. -/
def retSet (c : ℕ → Fin N) (Γ : ℕ → ℕ → ℝ) (w : Fin N) (t : ℕ) : Set ℕ :=
  {j | j < t ∧ c j = w ∧ cholRec c Γ j j ≠ 0}

lemma innerₗ_symm (x y : E) : innerₗ E x y = innerₗ E y x := real_inner_comm y x

lemma innerₗ_self_nonneg (x : E) : 0 ≤ innerₗ E x x := real_inner_self_nonneg

/-- **A zero pivot is a relation**: X_t lies in the span of the earlier members of its class with a nonzero pivot. -/
theorem mem_span_retSet_of_pivot_zero : ∀ t, cholRec c (gramB (innerₗ E) X) t t = 0 →
    X t ∈ Submodule.span ℝ (X '' retSet c (gramB (innerₗ E) X) (c t) t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro h0
  set Γ := gramB (innerₗ E) X
  set D := gsVec (innerₗ E) c X (c t)
  have hD : ∀ s < t, c s = c t → D s = (cholRec c Γ s s)⁻¹ •
      (X s - ∑ r : Fin s, if c r = c t then cholRec c Γ s r • D r else 0) :=
    fun s _ _ => gsVec_eq (innerₗ E) c X (c t) s
  obtain ⟨-, -, hR, -⟩ := gs_bilin0 (innerₗ E) c X innerₗ_symm innerₗ_self_nonneg D hD
  have hres : X t - ∑ r : Fin t, (if c r = c t then cholRec c Γ t r • D r else 0) = 0 := by
    have h := hR t le_rfl rfl
    rw [h0, zero_pow two_ne_zero] at h
    exact inner_self_eq_zero.1 h
  rw [sub_eq_zero.1 hres]
  refine Submodule.sum_mem _ fun r _ => ?_
  split_ifs with hrc
  · refine Submodule.smul_mem _ _ (Submodule.span_le.2 ?_ (dir_mem_span c X (cholRec c Γ)
      (fun s => (cholRec c Γ s s)⁻¹) D hD r r.isLt hrc))
    rintro _ ⟨r', rfl⟩
    dsimp only
    split_ifs with hc
    · by_cases hp : cholRec c Γ r' r' = 0
      · have h := ih r' r'.isLt hp
        rw [hc] at h
        refine Submodule.span_mono (Set.image_mono fun j (hj : j ∈ retSet c Γ (c t) r') => ?_) h
        exact ⟨hj.1.trans r'.isLt, hj.2⟩
      · exact Submodule.subset_span ⟨r', ⟨r'.isLt, hc, hp⟩, rfl⟩
    · exact Submodule.zero_mem _
  · exact Submodule.zero_mem _

/-- A member in the span of earlier members of its class has a zero pivot. -/
lemma pivot_zero_of_mem_span {m : ℕ} {A : Set ℕ} (hA : ∀ j ∈ A, j < m ∧ c j = c m)
    (h : X m ∈ Submodule.span ℝ (X '' A)) : cholRec c (gramB (innerₗ E) X) m m = 0 := by
  have hle : Submodule.span ℝ (X '' A)
      ≤ Submodule.span ℝ (Set.range fun t : Fin m => if c t = c m then X t else 0) := by
    refine Submodule.span_le.2 ?_
    rintro _ ⟨j, hj, rfl⟩
    exact Submodule.subset_span ⟨⟨j, (hA j hj).1⟩, by simp [(hA j hj).2]⟩
  obtain ⟨f, hf⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 (hle h)
  refine pivot_zero_of_span (innerₗ E) c X innerₗ_symm innerₗ_self_nonneg
    (fun t => if ht : t < m then f ⟨t, ht⟩ else 0) ?_
  rw [← hf]
  refine sum_congr rfl fun t _ => ?_
  simp only [Fin.is_lt, dite_eq_left, Fin.eta]
  split_ifs <;> simp

/-- **Retained Grams are positive definite**: members of one class with nonzero pivots. -/
theorem posDef_gramMat {S : Finset ℕ} {w : Fin N} (hS : ∀ j ∈ S, c j = w ∧ cholRec c (gramB (innerₗ E) X) j j ≠ 0) :
    (gramMat (gramB (innerₗ E) X) S).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · ext i j
    exact real_inner_comm (X i) (X j)
  have hq : star x ⬝ᵥ (gramMat (gramB (innerₗ E) X) S *ᵥ x) = ⟪∑ j, x j • X j, ∑ j, x j • X j⟫ := by
    simp only [dotProduct, mulVec, gramMat, gramB, of_apply, star_trivial, sum_inner, inner_sum,
      real_inner_smul_left, real_inner_smul_right, innerₗ_apply_apply, mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by
      rw [real_inner_comm]
      ring
  rw [hq]
  refine real_inner_self_pos.2 fun hv => ?_
  obtain ⟨j0, hj0⟩ := Function.ne_iff.1 hx
  obtain ⟨m, hm, hmax⟩ := exists_max_image (univ.filter fun j : S => x j ≠ 0) (fun j => (j : ℕ))
    ⟨j0, mem_filter.2 ⟨mem_univ _, hj0⟩⟩
  have hxm : x m ≠ 0 := (mem_filter.1 hm).2
  apply (hS m m.2).2
  refine pivot_zero_of_mem_span (A := {j | j < m ∧ j ∈ S})
    (fun j hj => ⟨hj.1, ((hS j hj.2).1).trans (hS m m.2).1.symm⟩) ?_
  rw [← add_sum_erase _ _ (mem_univ m), add_eq_zero_iff_eq_neg] at hv
  have hXm : X m = (x m)⁻¹ • -∑ j ∈ univ.erase m, x j • X j := by
    rw [← hv, smul_smul, inv_mul_cancel₀ hxm, one_smul]
  rw [hXm]
  refine Submodule.smul_mem _ _ (Submodule.neg_mem _ (Submodule.sum_mem _ fun j hj => ?_))
  by_cases hxj : x j = 0
  · rw [hxj, zero_smul]
    exact Submodule.zero_mem _
  have hlt : (j : ℕ) < m := (hmax j (mem_filter.2 ⟨mem_univ _, hxj⟩)).lt_of_ne
    fun h => (mem_erase.1 hj).1 (Subtype.ext h)
  exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, ⟨hlt, j.2⟩, rfl⟩)

end Abstract

section Pop

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {k : ℕ}
  {ν : Measure (Fin k → ℝ)} (hL2 : ∀ a, MemLp (inp σ φ k a) 2 ν)

/-- The inputs as elements of L²(ν). -/
def inpL2 (a : ℕ) : Lp ℝ 2 ν := (hL2 a).toLp _

include hL2

lemma gramB_inpL2 : gramB (innerₗ _) (inpL2 hL2) = popGram σ φ ν := by
  funext a b
  show ⟪inpL2 hL2 a, inpL2 hL2 b⟫ = _
  rw [L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [(hL2 a).coeFn_toLp, (hL2 b).coeFn_toLp] with u ha hb
  simp only [inpL2] at ha hb ⊢
  rw [ha, hb, real_inner_eq_re_inner, RCLike.inner_apply, conj_trivial, RCLike.re_to_real, mul_comm]

/-- **Population retained Grams are positive definite** (P76 §2): any S ⊆ retained bases of class w. -/
theorem posDef_gramMat_retained {S : Finset ℕ} {w : Fin (2 * M)} (hS : S ⊆ retained mat tr σ φ ν w) :
    (gramMat (popGram σ φ ν) S).PosDef := by
  rw [← gramB_inpL2 hL2]
  refine posDef_gramMat (c := cls mat tr) (w := w) fun j hj => ?_
  have h := hS hj
  simp only [retained, mem_filter, mem_range] at h
  rw [gramB_inpL2 hL2]
  exact h.2

lemma isUnit_det_gramMat_retained {S : Finset ℕ} {w : Fin (2 * M)} (hS : S ⊆ retained mat tr σ φ ν w) :
    IsUnit (gramMat (popGram σ φ ν) S).det :=
  (isUnit_iff_isUnit_det _).1 (posDef_gramMat_retained hL2 hS).isUnit

omit hL2 in
lemma coeFn_sum_smul {ι : Type*} (S : Finset ι) (β : ι → ℝ) (F : ι → Lp ℝ 2 ν) :
    ⇑(∑ j ∈ S, β j • F j) =ᵐ[ν] fun u => ∑ j ∈ S, β j * F j u := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    filter_upwards [Lp.coeFn_zero ℝ 2 ν] with u hu
    simpa using hu
  | insert a S ha ih =>
    rw [sum_insert ha]
    filter_upwards [Lp.coeFn_add (β a • F a) (∑ j ∈ S, β j • F j), Lp.coeFn_smul (β a) (F a), ih] with u h1 h2 h3
    rw [h1, Pi.add_apply, h2, h3, sum_insert ha, Pi.smul_apply, smul_eq_mul]

variable {hL2} in
lemma inner_inpL2 (a b : ℕ) : ⟪inpL2 hL2 a, inpL2 hL2 b⟫ = popGram σ φ ν a b := congrFun (congrFun (gramB_inpL2 hL2) a) b

/-- The population regression residual x_s − Σ_(j∈R) β_j x_j in L²(ν), β = (Γ|_R)⁻¹(Γ_js)_j. -/
def residL2 (R : Finset ℕ) (s : ℕ) : Lp ℝ 2 ν :=
  inpL2 hL2 s - ∑ j ∈ R, solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j • inpL2 hL2 j

lemma residL2_ae (R : Finset ℕ) (s : ℕ) : ⇑(residL2 hL2 R s) =ᵐ[ν] fun u =>
    inp σ φ k s u - ∑ j ∈ R, solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j * inp σ φ k j u := by
  filter_upwards [Lp.coeFn_sub (inpL2 hL2 s) (∑ j ∈ R, solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j •
    inpL2 hL2 j), (hL2 s).coeFn_toLp, coeFn_sum_smul R _ (inpL2 hL2), ae_all_iff.2 fun j => (hL2 j).coeFn_toLp]
    with u hsub hs hsum hj
  rw [residL2, hsub, Pi.sub_apply, hsum]
  exact congrArg₂ _ hs (sum_congr rfl fun j _ => congrArg _ (hj j))

/-- The normal equations: the residual is orthogonal to the regressors. -/
lemma inner_residL2 {R : Finset ℕ} (hR : IsUnit (gramMat (popGram σ φ ν) R).det) (s : ℕ) {i : ℕ} (hi : i ∈ R) :
    ⟪residL2 hL2 R s, inpL2 hL2 i⟫ = 0 := by
  have hn := sum_mul_solveMat hR (fun j => popGram σ φ ν j s) hi
  simp only [residL2, inner_sub_left, sum_inner, real_inner_smul_left, inner_inpL2]
  rw [popGram, ← popGram, show popGram σ φ ν s i = popGram σ φ ν i s by simp only [popGram, mul_comm], ← hn,
    sub_eq_zero]
  exact sum_congr rfl fun j _ => by rw [mul_comm, show popGram σ φ ν j i = popGram σ φ ν i j by simp only [popGram, mul_comm]]

/-- E(x_s − Σ_(j∈R) β_j x_j)² = Γ_ss − Σ_(j∈R) β_j Γ_js. -/
theorem integral_resid_sq {R : Finset ℕ} (hR : IsUnit (gramMat (popGram σ φ ν) R).det) (s : ℕ) :
    ∫ u, (inp σ φ k s u - ∑ j ∈ R, solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j * inp σ φ k j u) ^ 2 ∂ν
      = popGram σ φ ν s s - ∑ j ∈ R, solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j * popGram σ φ ν j s := by
  have h : ⟪residL2 hL2 R s, residL2 hL2 R s⟫ = ⟪residL2 hL2 R s, inpL2 hL2 s⟫ := by
    calc ⟪residL2 hL2 R s, residL2 hL2 R s⟫ = ⟪residL2 hL2 R s, inpL2 hL2 s - ∑ j ∈ R,
          solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j • inpL2 hL2 j⟫ := rfl
      _ = _ := by
        rw [inner_sub_right, inner_sum, sum_eq_zero fun j hj => by
          rw [real_inner_smul_right, inner_residL2 hL2 hR s hj, mul_zero], sub_zero]
  have hint : ⟪residL2 hL2 R s, residL2 hL2 R s⟫ = ∫ u, (inp σ φ k s u - ∑ j ∈ R,
      solveMat (popGram σ φ ν) R (fun j => popGram σ φ ν j s) j * inp σ φ k j u) ^ 2 ∂ν := by
    rw [L2.inner_def]
    refine integral_congr_ae ?_
    filter_upwards [residL2_ae hL2 R s] with u hu
    rw [real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs, hu]
  rw [← hint, h, residL2, inner_sub_left, sum_inner]
  simp only [real_inner_smul_left, inner_inpL2]

/-- **A zero population pivot is an a.e. relation** (P76 §2): x_s = Σ_(j retained, j < s) β_j x_j ν-a.e. with
    β = (Γ|_R)⁻¹(Γ_js)_j the population regression coefficients on R = retained ∩ {j < s}. -/
theorem inp_ae_eq_of_pivot_zero {s : ℕ} (hs : s < k) (h0 : cholRec (cls mat tr) (popGram σ φ ν) s s = 0) :
    inp σ φ k s =ᵐ[ν] fun u => ∑ j ∈ (retained mat tr σ φ ν (cls mat tr s)).filter (· < s),
      solveMat (popGram σ φ ν) ((retained mat tr σ φ ν (cls mat tr s)).filter (· < s))
        (fun j => popGram σ φ ν j s) j * inp σ φ k j u := by
  set Γ := popGram σ φ ν
  set R := (retained mat tr σ φ ν (cls mat tr s)).filter (· < s)
  set X := inpL2 hL2
  have hΓ : gramB (innerₗ _) X = Γ := gramB_inpL2 hL2
  have hR : retSet (cls mat tr) Γ (cls mat tr s) s = ↑R := by
    ext j
    simp only [retSet, R, retained, coe_filter, mem_filter, mem_range, Set.mem_ofPred_eq]
    exact ⟨fun h => ⟨⟨h.1.trans hs, h.2⟩, h.1⟩, fun h => ⟨h.2, h.1.2⟩⟩
  have hspan : X s ∈ Submodule.span ℝ (X '' ↑R) := by
    have h := mem_span_retSet_of_pivot_zero (X := X) (c := cls mat tr) s (by rwa [hΓ])
    rwa [hΓ, hR] at h
  have hunit := isUnit_det_gramMat_retained hL2 (filter_subset (· < s) (retained mat tr σ φ ν (cls mat tr s)))
  set v := residL2 hL2 R s
  have hv : v = 0 := by
    have hle : Submodule.span ℝ (X '' ↑R) ≤ (ℝ ∙ v)ᗮ := Submodule.span_le.2 fun _ ⟨i, hi, hXi⟩ =>
      hXi ▸ Submodule.mem_orthogonal_singleton_iff_inner_right.2 (inner_residL2 hL2 hunit s hi)
    have hvv : v ∈ (ℝ ∙ v)ᗮ := hle (Submodule.sub_mem _ hspan
      (Submodule.sum_mem _ fun j hj => Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, hj, rfl⟩)))
    exact inner_self_eq_zero.1 (Submodule.mem_orthogonal_singleton_iff_inner_right.1 hvv)
  filter_upwards [residL2_ae hL2 R s, Lp.coeFn_zero ℝ 2 ν] with u hu h0'
  rw [← sub_eq_zero, ← hu, show residL2 hL2 R s = 0 from hv]
  exact h0'

end Pop

end TensorEngine.Programs.Measurable
