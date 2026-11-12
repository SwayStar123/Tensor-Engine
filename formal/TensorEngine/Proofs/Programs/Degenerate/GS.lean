/- Gram-Schmidt for a symmetric positive SEMIdefinite bilinear form, zero pivots allowed (round 3).

   `GenX.gs_bilin` (MPivot.lean) assumes every earlier pivot of the class is nonzero. Here the Cholesky
   coefficients L = `cholRec` c Γ of the Gram matrix Γ_ab = B(X_a, X_b) are read with 0⁻¹ = 0 and the directions
   are D_s = (L_ss)⁻¹ • (X_s − Σ_(t<s, class) L_st D_t) (so D_s = 0 for a zero pivot), exactly as the row map
   computes them. Then (`gs_bilin0`): B(D_t, D_t') = 1 if t = t' and L_tt ≠ 0, else 0; B(X_a, D_t) = L_at;
   and the residual of X_s has B-square L_ss². Consequences:
   * `pivot_zero_of_span`: if X_u is a linear combination of the earlier X_s of its class, its pivot is 0
     (used for the EMPIRICAL Gram matrix of a program whose input is exactly in the span);
   * `dir_mem_span`: every direction D_s lies in the span of the X_t of its class (used to turn the LIMIT
     identity X_u = Σ L_us D_s into a linear relation between the inputs);
   * `gs_bilin0_cross`: B(X_a, D_t) = L_at for every pair of members of a class, in either order. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Chol

open Finset

noncomputable section

namespace TensorEngine.Programs

section GS0

variable {E : Type*} [AddCommGroup E] [Module ℝ E] (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) {N : ℕ} (c : ℕ → Fin N) (X : ℕ → E)

/-- A B-null vector is B-orthogonal to everything (B symmetric, positive semidefinite). -/
lemma psd_orth (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {x : E} (hx : B x x = 0) (y : E) :
    B y x = 0 := by
  by_contra h
  set b := B y x with hb
  set r : ℝ := -(B y y + 1) / (2 * b) with hr
  have h1 := hpos (y + r • x)
  have hexp : B (y + r • x) (y + r • x) = B y y + 2 * r * b + r ^ 2 * B x x := by
    simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
    rw [hB x y]
    ring
  have hrb : 2 * r * b = -(B y y + 1) := by
    rw [hr]
    field_simp
  rw [hexp, hx, hrb] at h1
  linarith

/-- The Gram matrix of X under B. -/
def gramB : ℕ → ℕ → ℝ := fun a b => B (X a) (X b)

/-- The Gram-Schmidt directions within class w, 0⁻¹ = 0 (the vector of a zero pivot is 0). -/
def gsVec (w : Fin N) (s : ℕ) : E :=
  (cholRec c (gramB B X) s s)⁻¹ •
    (X s - ∑ t : Fin s, if c t = w then cholRec c (gramB B X) s t • gsVec w t else 0)
termination_by s
decreasing_by exact t.isLt

lemma gsVec_eq (w : Fin N) (s : ℕ) : gsVec B c X w s = (cholRec c (gramB B X) s s)⁻¹ •
    (X s - ∑ t : Fin s, if c t = w then cholRec c (gramB B X) s t • gsVec B c X w t else 0) := by
  rw [gsVec]

variable {B c X}

lemma bil_sum_ite_r {s : ℕ} (D : ℕ → E) (x : E) (w : ℕ → ℝ) (v : Fin N) :
    B x (∑ t : Fin s, if c t = v then w t • D t else 0) = ∑ t : Fin s, if c t = v then w t * B x (D t) else 0 := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs <;> simp

lemma bil_sum_ite_l {s : ℕ} (D : ℕ → E) (x : E) (w : ℕ → ℝ) (v : Fin N) :
    B (∑ t : Fin s, if c t = v then w t • D t else 0) x = ∑ t : Fin s, if c t = v then w t * B (D t) x else 0 := by
  rw [map_sum, LinearMap.sum_apply]
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs <;> simp

/-- Orthonormality with zero vectors: B(D r, Σ_(t<s, class) w_t D_t) = w_r if L_rr ≠ 0, else 0. -/
lemma bil_orth_sum0 {s r : ℕ} {v : Fin N} (D : ℕ → E) (P : ℕ → Prop) [DecidablePred P] (hrs : r < s) (hr : c r = v)
    (horth : ∀ t < s, c t = v → ∀ t2 < s, c t2 = v → B (D t) (D t2) = if t = t2 ∧ P t then 1 else 0)
    (w : ℕ → ℝ) :
    B (D r) (∑ t : Fin s, if c t = v then w t • D t else 0) = if P r then w r else 0 := by
  rw [bil_sum_ite_r, Finset.sum_eq_single ⟨r, hrs⟩]
  · simp only [hr, if_true]
    rw [horth r hrs hr r hrs hr]
    by_cases hp : P r <;> simp [hp]
  · intro t _ ht
    split_ifs with hc
    · rw [horth r hrs hr t t.isLt hc, if_neg (fun h => ht (Fin.ext h.1.symm)), mul_zero]
    · rfl
  · intro h
    exact absurd (Finset.mem_univ _) h

variable (B c X)

/-- **Gram-Schmidt for a positive semidefinite symmetric form, zero pivots allowed.** -/
theorem gs_bilin0 (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {u : ℕ} (D : ℕ → E)
    (hD : ∀ s < u, c s = c u → D s = (cholRec c (gramB B X) s s)⁻¹ •
      (X s - ∑ t : Fin s, if c t = c u then cholRec c (gramB B X) s t • D t else 0)) :
    (∀ s < u, c s = c u → ∀ a ≤ u, c a = c u → s < a → B (X a) (D s) = cholRec c (gramB B X) a s) ∧
    (∀ s < u, c s = c u → ∀ t < u, c t = c u →
      B (D t) (D s) = if t = s ∧ cholRec c (gramB B X) t t ≠ 0 then 1 else 0) ∧
    (∀ s ≤ u, c s = c u →
      B (X s - ∑ t : Fin s, if c t = c u then cholRec c (gramB B X) s t • D t else 0)
        (X s - ∑ t : Fin s, if c t = c u then cholRec c (gramB B X) s t • D t else 0)
        = cholRec c (gramB B X) s s ^ 2) ∧
    (∀ s ≤ u, c s = c u →
      B (X s - ∑ t : Fin s, if c t = c u then cholRec c (gramB B X) s t • D t else 0)
        (X s - ∑ t : Fin s, if c t = c u then cholRec c (gramB B X) s t • D t else 0)
        = gramB B X s s - ∑ t : Fin s, if c t = c u then cholRec c (gramB B X) s t ^ 2 else 0) := by
  set Γ := gramB B X with hΓ
  set L := cholRec c Γ with hL
  have hDz : ∀ s < u, c s = c u → L s s = 0 → D s = 0 := fun s hs hc h0 => by
    rw [hD s hs hc, h0, inv_zero, zero_smul]
  have hLz : ∀ s a, s < a → c s = c a → L s s = 0 → L a s = 0 := fun s a hsa hc h0 => by
    rw [hL, cholRec_lt_same c Γ hsa hc]
    simp [← hL, h0]
  -- the residual identity from the two invariants
  have hres : ∀ s ≤ u, c s = c u →
      (∀ r < s, c r = c u → B (X s) (D r) = L s r) →
      (∀ r < s, c r = c u → ∀ r2 < s, c r2 = c u → B (D r) (D r2) = if r = r2 ∧ L r r ≠ 0 then 1 else 0) →
      B (X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0)
        (X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0)
        = Γ s s - ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by
    intro s hsu hsc hA hO
    have hXS : B (X s) (∑ t : Fin s, if c t = c u then L s t • D t else 0)
        = ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by
      rw [bil_sum_ite_r]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with htc
      · rw [hA t t.isLt htc, sq]
      · rfl
    have hSS : B (∑ t : Fin s, if c t = c u then L s t • D t else 0)
        (∑ t : Fin s, if c t = c u then L s t • D t else 0)
        = ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by
      rw [bil_sum_ite_l]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with htc
      · rw [bil_orth_sum0 D (fun r => L r r ≠ 0) t.isLt htc hO (fun r => L s r)]
        by_cases h0 : L t t = 0
        · simp only [h0, ne_eq, not_true_eq_false, if_false, mul_zero]
          rw [hLz t s t.isLt (htc.trans hsc.symm) h0]
          ring
        · simp only [h0, ne_eq, not_false_eq_true, if_true]
          ring
      · rfl
    have hSX : B (∑ t : Fin s, if c t = c u then L s t • D t else 0) (X s)
        = ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by rw [hB, hXS]
    simp only [map_sub, LinearMap.sub_apply]
    rw [hXS, hSS, hSX]
    have hΓss : Γ s s = B (X s) (X s) := rfl
    rw [hΓss]
    ring
  -- the invariants, by strong induction on s
  have key : ∀ s, s < u → c s = c u →
      (∀ a ≤ u, c a = c u → s < a → B (X a) (D s) = L a s) ∧
      (∀ t ≤ s, c t = c u → B (D t) (D s) = if t = s ∧ L t t ≠ 0 then 1 else 0) := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
    intro hsu hsc
    -- the invariants for all pairs below s
    have hA : ∀ r < s, c r = c u → ∀ a ≤ u, c a = c u → r < a → B (X a) (D r) = L a r :=
      fun r hr hrc => (ih r hr (hr.trans hsu) hrc).1
    have hO : ∀ r < s, c r = c u → ∀ r2 < s, c r2 = c u →
        B (D r) (D r2) = if r = r2 ∧ L r r ≠ 0 then 1 else 0 := by
      intro r hr hrc r2 hr2 hrc2
      rcases le_total r r2 with h | h
      · exact (ih r2 hr2 (hr2.trans hsu) hrc2).2 r h hrc
      · rw [hB, (ih r hr (hr.trans hsu) hrc).2 r2 h hrc2]
        by_cases he : r2 = r
        · subst he; rfl
        · rw [if_neg (fun h' => he h'.1), if_neg (fun h' => he h'.1.symm)]
    have hRs := hres s hsu.le hsc (fun r hr hrc => hA r hr hrc s hsu.le hsc hr) hO
    refine ⟨fun a hau hac hsa => ?_, fun t hts htc => ?_⟩
    · -- B(X a, D s) = L a s
      by_cases h0 : L s s = 0
      · rw [hDz s hsu hsc h0, map_zero, hLz s a hsa (hsc.trans hac.symm) h0]
      · rw [hD s hsu hsc, map_smul, smul_eq_mul, map_sub, bil_sum_ite_r]
        have hsum : (∑ r : Fin s, if c r = c u then L s r * B (X a) (D r) else 0)
            = ∑ r : Fin s, if c r = c a then L s r * L a r else 0 := by
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [hac]
          split_ifs with hr
          · rw [hA r r.isLt hr a hau hac (r.isLt.trans hsa)]
          · rfl
        rw [hsum, hL, cholRec_lt_same c Γ hsa (hsc.trans hac.symm), div_eq_inv_mul]
        rfl
    · -- B(D t, D s)
      rcases hts.lt_or_eq with hts' | rfl
      · rw [if_neg (fun h => (Nat.ne_of_lt hts') h.1)]
        by_cases h0 : L s s = 0
        · rw [hDz s hsu hsc h0, map_zero]
        by_cases ht0 : L t t = 0
        · rw [hDz t (hts'.trans hsu) htc ht0, map_zero, LinearMap.zero_apply]
        rw [hB, hD s hsu hsc, map_smul, LinearMap.smul_apply, smul_eq_mul, map_sub, LinearMap.sub_apply,
          hA t hts' htc s hsu.le hsc hts', bil_sum_ite_l]
        have h := bil_orth_sum0 D (fun r => L r r ≠ 0) hts' htc (fun r2 hr2 hrc2 r3 hr3 hrc3 => hO r2 hr2 hrc2 r3 hr3 hrc3)
          (fun r => L s r)
        rw [bil_sum_ite_r] at h
        have : (∑ r : Fin s, if c r = c u then L s r * B (D r) (D t) else 0) = L s t := by
          rw [show (∑ r : Fin s, if c r = c u then L s r * B (D r) (D t) else 0)
              = ∑ r : Fin s, if c r = c u then L s r * B (D t) (D r) else 0 from
            Finset.sum_congr rfl fun r _ => by split_ifs <;> simp [hB (D r) (D t)], h]
          simp [ht0]
        rw [this, sub_self, mul_zero]
      · by_cases h0 : L t t = 0
        · simp [hDz t hsu hsc h0, h0]
        · rw [if_pos ⟨rfl, h0⟩, hD t hsu hsc]
          simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]
          rw [hRs]
          have hnn : 0 ≤ Γ t t - ∑ r : Fin t, if c r = c u then L t r ^ 2 else 0 := by
            rw [← hRs]
            exact hpos _
          have hsq : L t t ^ 2 = Γ t t - ∑ r : Fin t, if c r = c u then L t r ^ 2 else 0 := by
            rw [hL, cholRec_diag, ← hL, hsc, Real.sq_sqrt hnn]
          rw [← hsq]
          field_simp
  have hOall : ∀ s ≤ u, c s = c u → ∀ r < s, c r = c u → ∀ r2 < s, c r2 = c u →
      B (D r) (D r2) = if r = r2 ∧ L r r ≠ 0 then 1 else 0 := by
    intro s hsu hsc r hr hrc r2 hr2 hrc2
    rcases le_total r r2 with h | h
    · exact (key r2 (lt_of_lt_of_le hr2 hsu) hrc2).2 r h hrc
    · rw [hB, (key r (lt_of_lt_of_le hr hsu) hrc).2 r2 h hrc2]
      by_cases he : r2 = r
      · subst he; rfl
      · rw [if_neg (fun h' => he h'.1), if_neg (fun h' => he h'.1.symm)]
  refine ⟨fun s hs hc a hau hac hsa => (key s hs hc).1 a hau hac hsa, fun s hs hc t ht htc => ?_, ?_,
    fun s hsu hsc => hres s hsu hsc (fun r hr hrc => (key r (lt_of_lt_of_le hr hsu) hrc).1 s hsu hsc hr)
      (hOall s hsu hsc)⟩
  · rcases le_total t s with h | h
    · exact (key s hs hc).2 t h htc
    · rw [hB, (key t ht htc).2 s h hc]
      by_cases he : s = t
      · subst he; rfl
      · rw [if_neg (fun h' => he h'.1), if_neg (fun h' => he h'.1.symm)]
  · intro s hsu hsc
    have hA : ∀ r < s, c r = c u → B (X s) (D r) = L s r :=
      fun r hr hrc => (key r (lt_of_lt_of_le hr hsu) hrc).1 s hsu hsc hr
    have hO : ∀ r < s, c r = c u → ∀ r2 < s, c r2 = c u →
        B (D r) (D r2) = if r = r2 ∧ L r r ≠ 0 then 1 else 0 := by
      intro r hr hrc r2 hr2 hrc2
      rcases le_total r r2 with h | h
      · exact (key r2 (lt_of_lt_of_le hr2 hsu) hrc2).2 r h hrc
      · rw [hB, (key r (lt_of_lt_of_le hr hsu) hrc).2 r2 h hrc2]
        by_cases he : r2 = r
        · subst he; rfl
        · rw [if_neg (fun h' => he h'.1), if_neg (fun h' => he h'.1.symm)]
    have hRs := hres s hsu hsc hA hO
    rw [hRs]
    have hnn : 0 ≤ Γ s s - ∑ r : Fin s, if c r = c u then L s r ^ 2 else 0 := by
      rw [← hRs]
      exact hpos _
    rw [hL, cholRec_diag, ← hL, hsc, Real.sq_sqrt hnn]

/-- **A vector in the span of the earlier vectors of its class has a zero pivot** (positive semidefinite B). -/
theorem pivot_zero_of_span (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {u : ℕ} (β : ℕ → ℝ)
    (hspan : X u = ∑ t : Fin u, if c t = c u then β t • X t else 0) :
    cholRec c (gramB B X) u u = 0 := by
  set L := cholRec c (gramB B X) with hL
  set D := gsVec B c X (c u) with hDdef
  have hD : ∀ s < u, c s = c u → D s = (L s s)⁻¹ •
      (X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0) := fun s _ _ => gsVec_eq B c X (c u) s
  obtain ⟨hA, hO, hR, -⟩ := gs_bilin0 B c X hB hpos D hD
  simp only [← hL] at hA hO hR
  set res : ℕ → E := fun s => X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0 with hres
  -- the residual of u is orthogonal to every direction and to every earlier input of the class
  have hRD : ∀ r < u, c r = c u → B (res u) (D r) = 0 := by
    intro r hr hrc
    simp only [hres, map_sub, LinearMap.sub_apply]
    rw [hA r hr hrc u le_rfl rfl hr, bil_sum_ite_l]
    have h := bil_orth_sum0 D (fun r => L r r ≠ 0) hr hrc (fun t ht htc t2 ht2 htc2 => hO t2 ht2 htc2 t ht htc)
      (fun t => L u t)
    rw [bil_sum_ite_r] at h
    rw [show (∑ t : Fin u, if c t = c u then L u t * B (D t) (D r) else 0)
        = ∑ t : Fin u, if c t = c u then L u t * B (D r) (D t) else 0 from
      Finset.sum_congr rfl fun t _ => by split_ifs <;> simp [hB (D t) (D r)], h]
    by_cases h0 : L r r = 0
    · simp only [h0, ne_eq, not_true_eq_false, if_false]
      rw [hL, cholRec_lt_same c _ hr hrc, ← hL, h0, div_zero, sub_zero]
    · simp [h0]
  have hRX : ∀ t < u, c t = c u → B (res u) (X t) = 0 := by
    intro t ht htc
    have hXt : X t = res t + ∑ r : Fin t, if c r = c u then L t r • D r else 0 := by
      simp only [hres, sub_add_cancel]
    rw [hXt, map_add, bil_sum_ite_r]
    have h2 : (∑ r : Fin t, if c r = c u then L t r * B (res u) (D r) else 0) = 0 :=
      Finset.sum_eq_zero fun r _ => by
        split_ifs with hrc
        · rw [hRD r (r.isLt.trans ht) hrc, mul_zero]
        · rfl
    rw [h2, add_zero]
    by_cases h0 : L t t = 0
    · have hnull : B (res t) (res t) = 0 := by
        rw [hR t ht.le htc, h0]
        ring
      exact psd_orth B hB hpos hnull _
    · have hrt : res t = L t t • D t := by
        rw [hD t ht htc, smul_smul, mul_inv_cancel₀ h0, one_smul]
      rw [hrt, map_smul, smul_eq_mul, hRD t ht htc, mul_zero]
  have hRR : B (res u) (res u) = 0 := by
    have e : res u = X u - ∑ t : Fin u, if c t = c u then L u t • D t else 0 := rfl
    conv_rhs => rw [← mul_zero (1 : ℝ)]
    rw [show B (res u) (res u) = B (res u) (X u) - ∑ t : Fin u, if c t = c u then L u t * B (res u) (D t) else 0 by
      conv_lhs => rw [e]
      rw [map_sub, bil_sum_ite_r]]
    rw [hspan, bil_sum_ite_r]
    rw [Finset.sum_eq_zero (fun t _ => by
        split_ifs with htc
        · rw [hRX t t.isLt htc, mul_zero]
        · rfl),
      Finset.sum_eq_zero (fun t _ => by
        split_ifs with htc
        · rw [hRD t t.isLt htc, mul_zero]
        · rfl)]
    ring
  have h := hR u le_rfl rfl
  have : L u u ^ 2 = 0 := by rw [← h]; exact hRR
  exact pow_eq_zero_iff (two_ne_zero) |>.1 this

/-- **The Gram-Schmidt directions lie in the span of the inputs of their class.** -/
theorem dir_mem_span {u : ℕ} (L : ℕ → ℕ → ℝ) (lam : ℕ → ℝ) (D : ℕ → E)
    (hD : ∀ s < u, c s = c u → D s = lam s • (X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0)) :
    ∀ s < u, c s = c u →
      D s ∈ Submodule.span ℝ (Set.range fun t : Fin u => if c t = c u then X t else 0) := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hsc
  rw [hD s hs hsc]
  refine Submodule.smul_mem _ _ (Submodule.sub_mem _ ?_ (Submodule.sum_mem _ fun t _ => ?_))
  · refine Submodule.subset_span ⟨⟨s, hs⟩, ?_⟩
    simp [hsc]
  · split_ifs with htc
    · exact Submodule.smul_mem _ _ (ih t t.isLt (t.isLt.trans hs) htc)
    · exact Submodule.zero_mem _

end GS0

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

end TensorEngine.Programs
