/- Population Cholesky identities of one regression step (P76 (2.2)–(2.3); gap G5a).

   For a family in an inner product space, Σ_(s<K) L_as L_bs = Γ_ab within a class (`cholesky_inner_of_gram`). For the
   inputs in L²(ν) with Gram Γ = `popGram` and Cholesky factor L: the regression residual R = x_k − c_*ᵀX is
   orthogonal to every earlier input of its class, retained or not (`inpL2_mem_orthogonal`), so L_ks = Σ_(t ∈ S) c*_t L_ts
   for s < k (`cholRec_eq_sum_cStar`) and q_* = L_kk² (`qStar_eq_cholRec_sq`). A zero pivot zeroes its column
   (`cholRec_of_pivot_zero`), and a triangular system in L vanishes on the nonzero pivots (`cholRec_tri_zero`). -/
import TensorEngine.Proofs.Programs.Measurable.PopGS
import TensorEngine.Proofs.Programs.Kernel

open Finset MeasureTheory
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section Algebra

variable {N : ℕ} {c : ℕ → Fin N}

/-- Σ_(s<K) L_as L_bs = Γ_ab for members a, b of one class with b < K. -/
theorem cholesky_inner_of_gram {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (c : ℕ → Fin N)
    (X : ℕ → E) {a b K : ℕ} (hb : b < K) (hc : c a = c b) :
    ∑ s : Fin K, cholRec c (gramB (innerₗ E) X) a s * cholRec c (gramB (innerₗ E) X) b s =
      gramB (innerₗ E) X a b := by
  let B := innerₗ E
  let L := cholRec c (gramB B X)
  let D := gsVec B c X (c b)
  let P := ∑ s : Fin b, if c s = c b then L b s • D s else 0
  obtain ⟨-, -, hR, -⟩ := gs_bilin0 B c X innerₗ_symm innerₗ_self_nonneg (u := b) D
    (fun s _ _ => gsVec_eq B c X (c b) s)
  have hnorm : ⟪X b - P, X b - P⟫ = L b b ^ 2 := hR b le_rfl rfl
  have hres : X b - P = L b b • D b := by
    by_cases h0 : L b b = 0
    · rw [h0, zero_smul]
      exact inner_self_eq_zero.1 (by simpa only [h0, zero_pow two_ne_zero] using hnorm)
    · have hD : D b = (L b b)⁻¹ • (X b - P) := gsVec_eq B c X (c b) b
      rw [hD, smul_smul, mul_inv_cancel₀ h0, one_smul]
  have hX : X b = L b b • D b + P := sub_eq_iff_eq_add.1 hres
  have hd (s : ℕ) (hs : s ≤ b) (hsc : c s = c b) : ⟪X a, D s⟫ = L a s :=
    gs_bilin0_cross (B := B) (c := c) (X := X) innerₗ_symm innerₗ_self_nonneg
      (m := max a b + 1) D (fun t _ _ => gsVec_eq B c X (c b) t)
      a (Nat.lt_succ_of_le (le_max_left _ _)) hc s
      (Nat.lt_succ_of_le (hs.trans (le_max_right _ _))) hsc
  have hP : ⟪X a, P⟫ = ∑ s : Fin b, L a s * L b s := by
    change B (X a) (∑ s : Fin b, if c s = c b then L b s • D s else 0) = _
    rw [bil_sum_ite_r (B := B) (c := c) (s := b) D (X a) (L b) (c b)]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : c (s : ℕ) = c b
    · rw [ite_eq_left hs]
      change L b s * ⟪X a, D s⟫ = _
      rw [hd s s.isLt.le hs, mul_comm]
    · rw [ite_eq_right hs, show L b s = 0 from cholRec_eq_zero_of_ne c _ hs, mul_zero]
  change (∑ s : Fin K, L a s * L b s) = ⟪X a, X b⟫
  calc
    _ = ∑ s ∈ range (b + 1), L a s * L b s := by
      rw [sum_fin_eq_range (fun s => L a s * L b s)]
      symm
      refine sum_subset (range_subset_range.2 (Nat.succ_le_of_lt hb)) fun s _ hs => ?_
      have hbs : b < s := Nat.lt_of_succ_le (Nat.le_of_not_gt fun h => hs (mem_range.2 h))
      rw [show L b s = 0 from cholRec_gt c _ hbs, mul_zero]
    _ = ⟪X a, L b b • D b + P⟫ := by
      rw [sum_range_succ, ← sum_fin_eq_range (K := b) (fun s => L a s * L b s),
        inner_add_right, real_inner_smul_right, hd b le_rfl rfl, hP]
      ring
    _ = _ := congrArg (fun x => ⟪X a, x⟫) hX.symm

/-- A zero pivot zeroes its column. -/
lemma cholRec_of_pivot_zero {Γ : ℕ → ℕ → ℝ} {s : ℕ} (h0 : cholRec c Γ s s = 0) (a : ℕ) : cholRec c Γ a s = 0 := by
  rcases lt_trichotomy s a with h | rfl | h
  · by_cases hm : c s = c a
    · rw [cholRec_lt_same c Γ h hm, h0, div_zero]
    · exact cholRec_lt_ne c Γ h hm
  · exact h0
  · exact cholRec_gt c Γ h

/-- A lower-triangular system in a Cholesky factor vanishes on its nonzero pivots. -/
lemma cholRec_tri_zero {Γ : ℕ → ℕ → ℝ} {k : ℕ} {w : Fin N} {γ : ℕ → ℝ}
    (h : ∀ t < k, c t = w → cholRec c Γ t t ≠ 0 → ∑ u ∈ range (t + 1), cholRec c Γ t u * γ u = 0) :
    ∀ u < k, c u = w → cholRec c Γ u u ≠ 0 → γ u = 0 := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  intro hu hw hn
  have h0 : ∑ u' ∈ range u, cholRec c Γ u u' * γ u' = 0 := sum_eq_zero fun u' hu' => by
    have hlt := mem_range.1 hu'
    by_cases hm : c u' = c u
    · by_cases hn' : cholRec c Γ u' u' = 0
      · rw [cholRec_of_pivot_zero hn', zero_mul]
      · rw [ih u' hlt (hlt.trans hu) (hm.trans hw) hn', mul_zero]
    · rw [cholRec_eq_zero_of_ne c Γ hm, zero_mul]
  have := h u hu hw hn
  rw [sum_range_succ, h0, zero_add] at this
  exact (mul_eq_zero.1 this).resolve_left hn

end Algebra

section Pop

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {k : ℕ}
  {ν : Measure (Fin k → ℝ)} (hL2 : ∀ a, MemLp (inp σ φ k a) 2 ν)
include hL2

/-- Σ_(s<K) L_as L_bs = Γ_ab within a class (b < K) for the population Gram matrix. -/
theorem sum_cholRec_popGram {a b K : ℕ} (hb : b < K) (hc : cls mat tr a = cls mat tr b) :
    ∑ s : Fin K, cholRec (cls mat tr) (popGram σ φ ν) a s * cholRec (cls mat tr) (popGram σ φ ν) b s =
      popGram σ φ ν a b := by
  simpa only [gramB_inpL2 hL2] using cholesky_inner_of_gram (cls mat tr) (inpL2 hL2) hb hc

/-- The regression residual is orthogonal to every earlier input of its class, retained or not. -/
theorem inpL2_mem_orthogonal {t : ℕ} (ht : t < k) (hc : cls mat tr t = cls mat tr k) :
    inpL2 hL2 t ∈ (ℝ ∙ residL2 hL2 (retained mat tr σ φ ν (cls mat tr k)) k)ᗮ := by
  set S := retained mat tr σ φ ν (cls mat tr k)
  have hΓ : gramB (innerₗ _) (inpL2 hL2) = popGram σ φ ν := gramB_inpL2 hL2
  have hret (i : ℕ) (hi : i ∈ S) : inpL2 hL2 i ∈ (ℝ ∙ residL2 hL2 S k)ᗮ :=
    Submodule.mem_orthogonal_singleton_iff_inner_right.2
      (inner_residL2 hL2 (isUnit_det_gramMat_retained hL2 subset_rfl) k hi)
  by_cases hp : cholRec (cls mat tr) (popGram σ φ ν) t t = 0
  · have hspan := mem_span_retSet_of_pivot_zero (X := inpL2 hL2) (c := cls mat tr) t (by rw [hΓ]; exact hp)
    apply (Submodule.span_le.2 ?_) hspan
    rintro _ ⟨i, hi, rfl⟩
    obtain ⟨hit, hic, hip⟩ := hi
    rw [hΓ] at hip
    exact hret i (mem_retained_iff.2 ⟨hit.trans ht, hic.trans hc, hip⟩)
  · exact hret t (mem_retained_iff.2 ⟨ht, hc, hp⟩)

/-- E[x_t R] = 0 for every earlier input of the class. -/
theorem integral_inp_mul_resStar {t : ℕ} (ht : t < k) (hc : cls mat tr t = cls mat tr k) :
    ∫ u, inp σ φ k t u * resStar mat tr σ φ ν u ∂ν = 0 := by
  have h := Submodule.mem_orthogonal_singleton_iff_inner_right.1 (inpL2_mem_orthogonal hL2 ht hc)
  rw [L2.inner_def] at h
  rw [← h]
  refine integral_congr_ae ?_
  filter_upwards [residL2_ae hL2 (retained mat tr σ φ ν (cls mat tr k)) k, (hL2 t).coeFn_toLp] with u h1 h2
  simp only [inpL2] at h2 ⊢
  rw [h1, h2, real_inner_eq_re_inner, RCLike.inner_apply, conj_trivial, RCLike.re_to_real]
  rfl

/-- **L_ks = Σ_(t ∈ S) c*_t L_ts** for s < k. -/
theorem cholRec_eq_sum_cStar {s : ℕ} (hs : s < k) :
    cholRec (cls mat tr) (popGram σ φ ν) k s = ∑ t ∈ retained mat tr σ φ ν (cls mat tr k),
      cStar mat tr σ φ ν t * cholRec (cls mat tr) (popGram σ φ ν) t s := by
  set c := cls mat tr
  set L := cholRec c (popGram σ φ ν)
  set S := retained mat tr σ φ ν (c k)
  set X := inpL2 hL2
  have hΓ : gramB (innerₗ _) X = popGram σ φ ν := gramB_inpL2 hL2
  set D := gsVec (innerₗ _) c X (c k)
  have hD := gsVec_eq (innerₗ _) c X (c k)
  have hcross (t : ℕ) (ht : t ≤ k) (hc : c t = c k) (hsc : c s = c k) : ⟪X t, D s⟫ = L t s := by
    have h := gs_bilin0_cross (B := innerₗ _) (c := c) (X := X) innerₗ_symm innerₗ_self_nonneg
      (m := k + 1) D (fun a _ _ => hD a) t (Nat.lt_succ_of_le ht) hc s (hs.trans k.lt_succ_self) hsc
    rw [hΓ] at h
    exact h
  by_cases hsc : c s = c k
  · have hspan := dir_mem_span c X (cholRec c (gramB (innerₗ _) X))
      (fun t => (cholRec c (gramB (innerₗ _) X) t t)⁻¹) D (fun t _ _ => hD t) s hs hsc
    have hle : Submodule.span ℝ (Set.range fun t : Fin k => if c t = c k then X t else 0)
        ≤ (ℝ ∙ residL2 hL2 S k)ᗮ := by
      refine Submodule.span_le.2 ?_
      rintro _ ⟨t, rfl⟩
      show (if c t = c k then X t else 0) ∈ _
      split_ifs with ht
      · exact inpL2_mem_orthogonal hL2 t.isLt ht
      · exact Submodule.zero_mem _
    have hz := Submodule.mem_orthogonal_singleton_iff_inner_right.1 (hle hspan)
    change ⟪X k - ∑ t ∈ S, cStar mat tr σ φ ν t • X t, D s⟫ = 0 at hz
    rw [inner_sub_left, sum_inner, hcross k le_rfl rfl hsc, sub_eq_zero] at hz
    refine hz.trans (sum_congr rfl fun t ht => ?_)
    obtain ⟨htk, htc, -⟩ := mem_retained_iff.1 ht
    rw [real_inner_smul_left, hcross t htk.le htc hsc]
  · rw [show L k s = 0 from cholRec_eq_zero_of_ne c _ hsc]
    refine (sum_eq_zero fun t ht => ?_).symm
    have hc := (mem_retained_iff.1 ht).2.1
    rw [show L t s = 0 from cholRec_eq_zero_of_ne c _ (fun h => hsc (h.trans hc)), mul_zero]

/-- **q_* = L_kk²**. -/
theorem qStar_eq_cholRec_sq : qStar mat tr σ φ ν = cholRec (cls mat tr) (popGram σ φ ν) k k ^ 2 := by
  set c := cls mat tr
  set Γ := popGram σ φ ν
  set L := cholRec c Γ
  set S := retained mat tr σ φ ν (c k)
  set C := cStar mat tr σ φ ν
  have hdot (t : ℕ) (ht : t ≤ k) (hc : c k = c t) : ∑ s : Fin (k + 1), L k s * L t s = Γ k t :=
    sum_cholRec_popGram hL2 (Nat.lt_succ_of_le ht) hc
  have hproj : ∑ t ∈ S, C t * Γ t k = ∑ s : Fin k, L k s * L k s := by
    calc
      _ = ∑ t ∈ S, C t * ∑ s : Fin k, L k s * L t s := by
        refine sum_congr rfl fun t ht => ?_
        obtain ⟨htk, hc, -⟩ := mem_retained_iff.1 ht
        have hi := hdot t htk.le hc.symm
        rw [Fin.sum_univ_castSucc] at hi
        simp only [Fin.val_castSucc, Fin.val_last] at hi
        rw [show L t k = 0 from cholRec_gt c Γ htk, mul_zero, add_zero] at hi
        have hsymm : Γ t k = Γ k t := by simp only [Γ, popGram, mul_comm]
        rw [hsymm, hi]
      _ = _ := by
        simp only [mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun s _ => ?_
        calc
          _ = L k s * ∑ t ∈ S, C t * L t s := by
            rw [mul_sum]
            exact sum_congr rfl fun _ _ => by ring
          _ = _ := congrArg (fun x => L k s * x) (cholRec_eq_sum_cStar hL2 s.isLt).symm
  calc
    _ = Γ k k - ∑ t ∈ S, C t * Γ t k := integral_resid_sq hL2 (isUnit_det_gramMat_retained hL2 subset_rfl) k
    _ = _ := by
      rw [hproj, ← hdot k le_rfl rfl, Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last]
      ring

end Pop

end TensorEngine.Programs.Measurable
