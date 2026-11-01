/- Singular class regression by Gram-Schmidt. Compatibility at zero pivots is stated as annihilation
   of null vectors and is derived below from a proportional Gram representation. -/
import TensorEngine.Proofs.Blocks.CDCRegressionDefs

open Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {N : ℕ}
  (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (c : ℕ → Fin N) (X : ℕ → E)

def classSpan (K : ℕ) : Submodule ℝ E :=
  Submodule.span ℝ (Set.range fun t : Fin K => if c t = c K then X t else 0)

def gsRegression (K : ℕ) (ℓ : E →ₗ[ℝ] ℝ) : E :=
  ∑ t : Fin K, if c t = c K then
    ℓ (gsVec B c X (c K) t) • gsVec B c X (c K) t else 0

lemma gsDirection_mem_span {K s : ℕ} (hs : s < K) (hc : c s = c K) :
    gsVec B c X (c K) s ∈ classSpan c X K :=
  dir_mem_span c X (cholRec c (gramB B X))
    (fun t => (cholRec c (gramB B X) t t)⁻¹) (gsVec B c X (c K))
    (fun t _ _ => gsVec_eq B c X (c K) t) s hs hc

lemma gsRegression_mem_span (K : ℕ) (ℓ : E →ₗ[ℝ] ℝ) :
    gsRegression B c X K ℓ ∈ classSpan c X K := by
  apply Submodule.sum_mem
  intro t _
  split_ifs with hc
  · exact Submodule.smul_mem _ _ (gsDirection_mem_span B c X t.isLt hc)
  · exact Submodule.zero_mem _

/-- The canonical class regression represents every compatible linear functional, including singular Grams. -/
theorem gsRegression_spec (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (K : ℕ) (ℓ : E →ₗ[ℝ] ℝ)
    (hnull : ∀ x ∈ classSpan c X K, B x x = 0 → ℓ x = 0)
    (a : ℕ) (ha : a < K) (hc : c a = c K) :
    B (X a) (gsRegression B c X K ℓ) = ℓ (X a) := by
  let L := cholRec c (gramB B X)
  let D := gsVec B c X (c K)
  have hD (s : ℕ) : D s = (L s s)⁻¹ •
      (X s - ∑ t : Fin s, if c t = c K then L s t • D t else 0) :=
    gsVec_eq B c X (c K) s
  obtain ⟨hA, hO, hR, _⟩ := gs_bilin0 B c X hB hpos (u := K) D (fun s _ _ => hD s)
  have hDD (s : ℕ) (hs : s < K) (hsc : c s = c K) :
      B (D s) (gsRegression B c X K ℓ) = ℓ (D s) := by
    have ho := bil_orth_sum0 (B := B) (c := c) D (fun t => L t t ≠ 0) hs hsc
      (fun t ht htcl t' ht' htcl' => hO t' ht' htcl' t ht htcl) (fun t => ℓ (D t))
    change B (D s) (gsRegression B c X K ℓ) = (if L s s ≠ 0 then ℓ (D s) else 0) at ho
    rw [ho]
    by_cases hz : L s s = 0
    · have hd0 : D s = 0 := by rw [hD s, hz, inv_zero, zero_smul]
      simp only [hz, ne_eq, not_true_eq_false, ite_false, hd0, map_zero]
    · rw [if_pos hz]
  let R := X a - ∑ t : Fin a, if c t = c K then L a t • D t else 0
  have hRspan : R ∈ classSpan c X K := by
    apply Submodule.sub_mem
    · exact Submodule.subset_span ⟨⟨a, ha⟩, by simp only [hc, ite_true]⟩
    · apply Submodule.sum_mem
      intro t _
      split_ifs with ht
      · exact Submodule.smul_mem _ _ (gsDirection_mem_span B c X (t.isLt.trans ha) ht)
      · exact Submodule.zero_mem _
  have hRR : B R R = L a a ^ 2 := hR a ha.le hc
  have hregR : B R (gsRegression B c X K ℓ) = ℓ R := by
    by_cases hz : L a a = 0
    · have hzero : B R R = 0 := by rw [hRR, hz, zero_pow (by decide)]
      rw [hnull R hRspan hzero, hB, psd_orth B hB hpos hzero]
    · have he : R = L a a • D a := by
        rw [hD a, smul_smul, mul_inv_cancel₀ hz, one_smul]
      rw [he, map_smul, LinearMap.smul_apply, smul_eq_mul, map_smul, smul_eq_mul, hDD a ha hc]
  have he : X a = R + ∑ t : Fin a, if c t = c K then L a t • D t else 0 := by
    exact (sub_add_cancel _ _).symm
  rw [he, map_add, LinearMap.add_apply, map_add, hregR, bil_sum_ite_l, map_sum]
  congr 1
  apply sum_congr rfl
  intro t _
  split_ifs with ht
  · rw [map_smul, smul_eq_mul, hDD t (t.isLt.trans ha) ht]
  · rw [map_zero]

/-- Proportionality on the finite Gram matrix extends to the generated class span. -/
lemma gram_eq_on_classSpan (B' : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (q : ℝ) (K : ℕ)
    (hGram : ∀ a < K, c a = c K → ∀ b < K, c b = c K → B' (X a) (X b) = q * B (X a) (X b))
    {x y : E} (hx : x ∈ classSpan c X K) (hy : y ∈ classSpan c X K) :
    B' x y = q * B x y := by
  apply LinearMap.eqOn_span (f := B'.flip y) (g := q • B.flip y) _ hx
  rintro _ ⟨a, rfl⟩
  change B' _ y = q * B _ y
  apply LinearMap.eqOn_span (f := B' _) (g := q • B _) _ hy
  rintro _ ⟨b, rfl⟩
  change B' _ _ = q * B _ _
  dsimp only
  split_ifs with ha hb
  · exact hGram a a.isLt ha b b.isLt hb
  · simp
  · simp
  · simp

/-- A proportional PSD Gram representation supplies compatibility at every zero pivot. -/
lemma gram_null_compatibility (B' : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
    (hB' : ∀ x y, B' x y = B' y x) (hpos' : ∀ x, 0 ≤ B' x x) (q : ℝ) (K : ℕ)
    (hGram : ∀ a < K, c a = c K → ∀ b < K, c b = c K → B' (X a) (X b) = q * B (X a) (X b))
    (Y : E) {x : E} (hx : x ∈ classSpan c X K) (hz : B x x = 0) : B' x Y = 0 := by
  have hh : B' x x = 0 := by
    rw [gram_eq_on_classSpan B c X B' q K hGram hx hx, hz, mul_zero]
  rw [hB']
  exact psd_orth B' hB' hpos' hh Y

/-- Adjoint regression from a proportional Gram representation, without any rank or range hypothesis. -/
theorem gsRegression_of_gram (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (B' : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (hB' : ∀ x y, B' x y = B' y x) (hpos' : ∀ x, 0 ≤ B' x x)
    (q : ℝ) (K : ℕ)
    (hGram : ∀ a < K, c a = c K → ∀ b < K, c b = c K → B' (X a) (X b) = q * B (X a) (X b))
    (Y : E) (a : ℕ) (ha : a < K) (hc : c a = c K) :
    B (X a) (gsRegression B c X K (B'.flip Y)) = B' (X a) Y :=
  gsRegression_spec B c X hB hpos K (B'.flip Y)
    (fun _ hx hz => gram_null_compatibility B c X B' hB' hpos' q K hGram Y hx hz) a ha hc

/-- The normal equations determine the span representative up to a zero-square vector. -/
lemma classSpan_null_of_normal_eq (K : ℕ) {u v : E}
    (hu : u ∈ classSpan c X K) (hv : v ∈ classSpan c X K)
    (heq : ∀ a < K, c a = c K → B (X a) u = B (X a) v) :
    B (u - v) (u - v) = 0 := by
  have hx : u - v ∈ classSpan c X K := Submodule.sub_mem _ hu hv
  apply LinearMap.eqOn_span (f := B.flip (u - v)) (g := 0) _ hx
  rintro _ ⟨a, rfl⟩
  dsimp only
  split_ifs with ha
  · change B (X a) (u - v) = 0
    rw [map_sub, heq a a.isLt ha, sub_self]
  · simp

end TensorEngine.Blocks.CDC
