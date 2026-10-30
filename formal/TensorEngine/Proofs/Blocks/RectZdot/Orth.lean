/- Rectangular-class Ż: orthonormality of the Gram-Schmidt directions. A Cholesky-driven Gram-Schmidt recursion
   in a symmetric positive semidefinite form is orthonormal within a class when the pivots are nonzero
   (`gs_orth_class`, from `gs_bilin0`). It is applied twice: to the per-channel directions `bDir` (the L² form on
   pseudo-Lipschitz functions of the horizon row, `bDir_orth`) and to the class-normalised directions `cDir`
   (the form (1/outD k) Σ_a E[f(a) g(a)] on families indexed by the output channels, `cDir_orth`). -/
import TensorEngine.Proofs.Blocks.RectZdot.Index
import TensorEngine.Proofs.Programs.Degenerate.GS

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

/-! ### Gram-Schmidt in a class, below a bound -/

/-- `cholRec` below k depends on the class labels only below k. -/
lemma cholRec_congr_below {N : ℕ} {c c' : ℕ → Fin N} (Γ : ℕ → ℕ → ℝ) {k : ℕ} (h : ∀ i < k, c i = c' i) :
    ∀ s t, s < k → t < k → cholRec c Γ s t = cholRec c' Γ s t := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  intro t
  induction t using Nat.strong_induction_on with
  | _ t iht =>
  intro hs ht
  rcases lt_trichotomy t s with hts | rfl | hst
  · by_cases hm : c t = c s
    · have hm' : c' t = c' s := by rw [← h t ht, ← h s hs, hm]
      rw [cholRec_lt_same c Γ hts hm, cholRec_lt_same c' Γ hts hm', ihs t hts t ht ht]
      congr 2
      refine Finset.sum_congr rfl fun u _ => ?_
      have hu : (u : ℕ) < k := u.isLt.trans ht
      rw [h u hu, h s hs, ihs t hts u ht hu, iht u u.isLt hs hu]
    · have hm' : c' t ≠ c' s := by rwa [← h t ht, ← h s hs]
      rw [cholRec_lt_ne c Γ hts hm, cholRec_lt_ne c' Γ hts hm']
  · rw [cholRec_diag, cholRec_diag]
    congr 2
    refine Finset.sum_congr rfl fun u _ => ?_
    have hu : (u : ℕ) < k := u.isLt.trans ht
    rw [h u hu, h t ht, iht u u.isLt hs hu]
  · rw [cholRec_gt c Γ hst, cholRec_gt c' Γ hst]

section GS

variable {E : Type*} [AddCommGroup E] [Module ℝ E] (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) {N : ℕ} (c : ℕ → Fin N) (X : ℕ → E)

/-- **Orthonormality of the Gram-Schmidt directions within a class** (symmetric positive semidefinite B, directions
    D_s = (L_ss)⁻¹ (X_s - Σ L_st D_t) below k with L = `cholRec` c of the Gram matrix of X): B(D_t, D_s) is 1 on the
    diagonal and 0 off it, for the members with nonzero pivot. -/
theorem gs_orth_class (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {k : ℕ} {w : Fin N} (D : ℕ → E)
    (hD : ∀ s < k, c s = w → D s = (cholRec c (gramB B X) s s)⁻¹ •
      (X s - ∑ t : Fin s, if c t = c s then cholRec c (gramB B X) s t • D t else 0)) :
    ∀ t < k, c t = w → ∀ s < k, c s = w →
      B (D t) (D s) = if t = s ∧ cholRec c (gramB B X) t t ≠ 0 then 1 else 0 := by
  set c' : ℕ → Fin N := fun n => if n < k then c n else w with hc'
  have hcc : ∀ i < k, c i = c' i := fun i hi => by simp [hc', hi]
  have hck : c' k = w := by simp [hc']
  have hL : ∀ s t, s < k → t < k → cholRec c' (gramB B X) s t = cholRec c (gramB B X) s t :=
    fun s t hs ht => (cholRec_congr_below _ hcc s t hs ht).symm
  have hD' : ∀ s < k, c' s = c' k → D s = (cholRec c' (gramB B X) s s)⁻¹ •
      (X s - ∑ t : Fin s, if c' t = c' k then cholRec c' (gramB B X) s t • D t else 0) := by
    intro s hs hsc
    rw [hck, ← hcc s hs] at hsc
    rw [hD s hs hsc, hL s s hs hs]
    have hsum : (∑ t : Fin s, if c t = c s then cholRec c (gramB B X) s t • D t else 0)
        = ∑ t : Fin s, if c' t = c' k then cholRec c' (gramB B X) s t • D t else 0 := by
      refine Finset.sum_congr rfl fun t _ => ?_
      have ht : (t : ℕ) < k := t.isLt.trans hs
      rw [hck, ← hsc, ← hcc t ht, hL s t hs ht]
    rw [hsum]
  obtain ⟨-, hO, -⟩ := gs_bilin0 B c' X hB hpos (u := k) D hD'
  intro t ht htc s hs hsc
  have h := hO s hs (by rw [hck, ← hcc s hs, hsc]) t ht (by rw [hck, ← hcc t ht, htc])
  rw [h, hL t t ht ht]

end GS

/-! ### The per-channel directions -/

variable {D : ℕ} (S : Spec D)

/-- The horizon inputs of block instruction t at channel b, as pseudo-Lipschitz functions of the horizon row. -/
def bInpPL (hPL : BlockPL S) (K t : ℕ) (b : Fin D) : plSub (K * (D * D)) :=
  ⟨bInp S K t b, by
    obtain ⟨L, p, h⟩ := plx_bInp S hPL K t b
    exact LocPL.of_pl h⟩

lemma gsVec_bDir (hPL : BlockPL S) (K : ℕ) (b : Fin D) :
    ∀ s ξ, ((gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) s :
      plSub (K * (D * D))) : (Fin (K * (D * D)) → ℝ) → ℝ) ξ = bDir S K b ξ s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro ξ
  rw [gsVec_eq, bDir]
  simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, Submodule.coe_sub, Pi.sub_apply, Submodule.coe_sum,
    Finset.sum_apply]
  have hΓ : (gramB (l2Form (K * (D * D))) fun x => bInpPL S hPL K x b) = bGram S K b := rfl
  rw [hΓ]
  congr 2
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with hc
  · simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
    rw [← hc, ih t t.isLt ξ]
    rfl
  · rfl

lemma l2Form_symm {u : ℕ} (f g : plSub u) : l2Form u f g = l2Form u g f := by
  simp only [l2Form_apply]
  congr 1
  funext ξ
  ring

lemma l2Form_nonneg {u : ℕ} (f : plSub u) : 0 ≤ l2Form u f f := by
  rw [l2Form_apply]
  exact integral_nonneg fun ξ => mul_self_nonneg _

/-- The per-channel directions of the uses below k in class c are orthonormal (nonzero pivots). -/
lemma bDir_orth (hPL : BlockPL S) {K k : ℕ} (b : Fin D) (c : Fin (2 * S.M))
    (hpiv : ∀ t < k, cls S.mat S.tr t = c → bChol S K b t t ≠ 0) (t u : ℕ) (ht : t < k) (hu : u < k)
    (htc : cls S.mat S.tr t = c) (huc : cls S.mat S.tr u = c) :
    ∫ ξ, bDir S K b ξ t * bDir S K b ξ u ∂(stdPi (K * (D * D))) = if t = u then 1 else 0 := by
  let D' : ℕ → plSub (K * (D * D)) := fun s =>
    gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) s
  have hD : ∀ s < k, cls S.mat S.tr s = c →
      D' s = (cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s s)⁻¹ •
        (bInpPL S hPL K s b - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t • D' t else 0 :
            plSub (K * (D * D)))) := by
    intro s _ _
    show gsVec _ _ _ _ s = _
    rw [gsVec_eq]
    have hsum : (∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
            gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) t else 0 :
              plSub (K * (D * D))))
        = ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t • D' t else 0 :
            plSub (K * (D * D))) := by
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with h
      · simp only [D']
        rw [h]
      · rfl
    rw [hsum]
  have h := gs_orth_class (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) l2Form_symm l2Form_nonneg D'
    hD t ht htc u hu huc
  rw [l2Form_apply] at h
  have hpv : cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) t t ≠ 0 := hpiv t ht htc
  simp only [hpv, ne_eq, not_false_eq_true, and_true] at h
  rw [← h]
  congr 1
  funext ξ
  rw [gsVec_bDir S hPL K b t ξ, gsVec_bDir S hPL K b u ξ]

/-! ### The class-normalised directions -/

/-- The class-normalised form (1/n) Σ_(a<n) E[f(a) g(a)] on families of n pseudo-Lipschitz functions. -/
def cForm (u n : ℕ) : (Fin n → plSub u) →ₗ[ℝ] (Fin n → plSub u) →ₗ[ℝ] ℝ :=
  (n : ℝ)⁻¹ • ∑ a : Fin n, (l2Form u).compl₁₂ (LinearMap.proj a) (LinearMap.proj a)

lemma cForm_apply {u n : ℕ} (f g : Fin n → plSub u) :
    cForm u n f g = (n : ℝ)⁻¹ * ∑ a : Fin n, l2Form u (f a) (g a) := by
  simp [cForm, LinearMap.sum_apply]

lemma cForm_symm {u n : ℕ} (f g : Fin n → plSub u) : cForm u n f g = cForm u n g f := by
  simp only [cForm_apply, l2Form_symm (f _)]

lemma cForm_nonneg {u n : ℕ} (f : Fin n → plSub u) : 0 ≤ cForm u n f f := by
  rw [cForm_apply]
  exact mul_nonneg (inv_nonneg.2 (Nat.cast_nonneg n)) (Finset.sum_nonneg fun a _ => l2Form_nonneg _)

/-- The inputs of block instruction t at the output channels of k. -/
def cInpPL (hPL : BlockPL S) (K k t : ℕ) : Fin (S.outD k) → plSub (K * (D * D)) :=
  fun a => bInpPL S hPL K t (S.chO k a) 

lemma gram_cForm (hPL : BlockPL S) (K k : ℕ) :
    gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k) = cGram S K k := by
  funext t s
  simp only [gramB, cForm_apply, cGram, l2Form_apply, div_eq_inv_mul]
  rfl

lemma gsVec_cDir (hPL : BlockPL S) (K k : ℕ) :
    ∀ s (a : Fin (S.outD k)) ξ, ((gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k)
      (cls S.mat S.tr s) s a : plSub (K * (D * D))) : (Fin (K * (D * D)) → ℝ) → ℝ) ξ
        = cDir S K k (S.chO k a) ξ s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro a ξ
  rw [gsVec_eq, cDir, gram_cForm]
  simp only [Pi.smul_apply, Pi.sub_apply, Finset.sum_apply, Submodule.coe_smul, Submodule.coe_sub,
    Submodule.coe_sum, smul_eq_mul]
  congr 2
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with hc
  · simp only [Pi.smul_apply, Submodule.coe_smul, smul_eq_mul]
    rw [← hc, ih t t.isLt a ξ]
    rfl
  · simp

/-- The class-normalised directions of the uses below m in class c are orthonormal under (1/outD k) Σ_a E[· ·]
    (nonzero `cChol` pivots). -/
lemma cDir_orth (hPL : BlockPL S) {K m : ℕ} (k : ℕ) (c : Fin (2 * S.M))
    (hpiv : ∀ t < m, cls S.mat S.tr t = c → cChol S K k t t ≠ 0) (t u : ℕ) (ht : t < m) (hu : u < m)
    (htc : cls S.mat S.tr t = c) (huc : cls S.mat S.tr u = c) :
    (∑ a : Fin (S.outD k), ∫ ξ, cDir S K k (S.chO k a) ξ t * cDir S K k (S.chO k a) ξ u
      ∂(stdPi (K * (D * D)))) / S.outD k = if t = u then 1 else 0 := by
  let D' : ℕ → (Fin (S.outD k) → plSub (K * (D * D))) := fun s =>
    gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr s) s
  have hD : ∀ s < m, cls S.mat S.tr s = c →
      D' s = (cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s s)⁻¹ •
        (cInpPL S hPL K k s - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s t • D' t else 0 :
            Fin (S.outD k) → plSub (K * (D * D)))) := by
    intro s _ _
    show gsVec _ _ _ _ s = _
    rw [gsVec_eq]
    have hsum : (∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s t •
            gsVec (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) (cls S.mat S.tr s) t else 0 :
              Fin (S.outD k) → plSub (K * (D * D))))
        = ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (cForm (K * (D * D)) (S.outD k)) (cInpPL S hPL K k)) s t • D' t else 0 :
            Fin (S.outD k) → plSub (K * (D * D))) := by
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with h
      · simp only [D']
        rw [h]
      · rfl
    rw [hsum]
  have h := gs_orth_class (cForm (K * (D * D)) (S.outD k)) (cls S.mat S.tr) (cInpPL S hPL K k) cForm_symm
    cForm_nonneg D' hD t ht htc u hu huc
  have hpv : cholRec (cls S.mat S.tr) (cGram S K k) t t ≠ 0 := hpiv t ht htc
  rw [gram_cForm] at h
  simp only [cForm_apply, l2Form_apply, hpv, ne_eq, not_false_eq_true, and_true] at h
  rw [← h, div_eq_inv_mul]
  congr 2
  funext a
  congr 1
  funext ξ
  rw [gsVec_cDir S hPL K k t a ξ, gsVec_cDir S hPL K k u a ξ]

end TensorEngine.Blocks
