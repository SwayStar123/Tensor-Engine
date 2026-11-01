/- Gaussian-row calculus for the rectangular Ż: the coordinates `rd ξ e` are orthonormal (`integral_rd_mul_rd`,
   `integral_lin_mul_lin`), E[ξ_e F] = 0 when F does not depend on coordinate e, and E[⟨δ, ξ⟩ F] = 0 when F is
   invariant along δ (the reflection ξ ↦ ξ - 2 (⟨δ, ξ⟩ / ‖δ‖²) δ preserves N(0, I)). -/
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Blocks.PL
import TensorEngine.Proofs.Blocks.RectZdot.Defs
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-! ### Coordinates of the Gaussian row -/

lemma continuous_rd {N : ℕ} (e : ℕ) : Continuous fun ξ : Fin N → ℝ => rd ξ e := by
  unfold rd
  by_cases h : e < N
  · simp only [dite_eq_left h]
    exact continuous_apply _
  · simp only [dite_eq_right h]
    exact continuous_const

lemma abs_rd_le {N : ℕ} (ξ : Fin N → ℝ) (e : ℕ) : |rd ξ e| ≤ 1 + ‖ξ‖ := by
  have h := norm_rd_sub_le ξ 0 e
  have h0 : rd (0 : Fin N → ℝ) e = 0 := by
    unfold rd
    split_ifs <;> rfl
  rw [h0, sub_zero, sub_zero] at h
  linarith [norm_nonneg ξ]

lemma integrable_rd (N e : ℕ) : Integrable (fun ξ : Fin N → ℝ => rd ξ e) (stdPi N) :=
  integrable_stdPi_of_growth (continuous_rd e).aestronglyMeasurable (C := 1) (r := 1) fun ξ => by
    rw [one_mul, pow_one]
    exact abs_rd_le ξ e

lemma integrable_rd_mul (N e e' : ℕ) : Integrable (fun ξ : Fin N → ℝ => rd ξ e * rd ξ e') (stdPi N) :=
  integrable_stdPi_of_growth ((continuous_rd e).mul (continuous_rd e')).aestronglyMeasurable (C := 1) (r := 2)
    fun ξ => by
      rw [abs_mul, one_mul]
      calc |rd ξ e| * |rd ξ e'| ≤ (1 + ‖ξ‖) * (1 + ‖ξ‖) :=
            mul_le_mul (abs_rd_le ξ e) (abs_rd_le ξ e') (abs_nonneg _) (by positivity)
        _ = (1 + ‖ξ‖) ^ 2 := by ring

lemma integral_rd (N e : ℕ) : ∫ ξ : Fin N → ℝ, rd ξ e ∂(stdPi N) = 0 := by
  by_cases he : e < N
  · have h : ∀ ξ : Fin N → ℝ, rd ξ e = ξ ⟨e, he⟩ := fun ξ => by simp [rd, he]
    simp_rw [h]
    exact integral_coord N ⟨e, he⟩
  · simp [rd, he]

/-- The coordinates of the Gaussian row are orthonormal. -/
lemma integral_rd_mul_rd (N e e' : ℕ) :
    ∫ ξ : Fin N → ℝ, rd ξ e * rd ξ e' ∂(stdPi N) = if e = e' ∧ e < N then 1 else 0 := by
  by_cases he : e < N
  · by_cases he' : e' < N
    · have h : ∀ ξ : Fin N → ℝ, rd ξ e * rd ξ e' = ξ ⟨e, he⟩ * ξ ⟨e', he'⟩ := fun ξ => by simp [rd, he, he']
      simp_rw [h]
      rw [integral_coord_mul]
      simp [Fin.ext_iff, he]
    · have : ∀ ξ : Fin N → ℝ, rd ξ e' = 0 := fun ξ => by simp [rd, he']
      simp only [this, mul_zero, integral_zero]
      rw [ite_eq_right]
      rintro ⟨rfl, -⟩
      exact he' he
  · have : ∀ ξ : Fin N → ℝ, rd ξ e = 0 := fun ξ => by simp [rd, he]
    simp [this, he]

/-- The pairing of two linear combinations of distinct coordinates. -/
lemma integral_lin_mul_lin {N : ℕ} {ι : Type*} (s : Finset ι) (u w : ι → ℝ) (e : ι → ℕ)
    (hinj : Set.InjOn e s) (hlt : ∀ i ∈ s, e i < N) :
    ∫ ξ : Fin N → ℝ, (∑ i ∈ s, u i * rd ξ (e i)) * ∑ j ∈ s, w j * rd ξ (e j) ∂(stdPi N)
      = ∑ i ∈ s, u i * w i := by
  simp_rw [Finset.sum_mul]
  rw [integral_finsetSum _ fun i _ => ?_]
  · refine Finset.sum_congr rfl fun i hi => ?_
    simp_rw [Finset.mul_sum]
    rw [integral_finsetSum _ fun j _ => ?_]
    · have hij : ∀ j ∈ s, ∫ ξ : Fin N → ℝ, u i * rd ξ (e i) * (w j * rd ξ (e j)) ∂(stdPi N)
          = u i * w j * (if e i = e j then 1 else 0) := by
        intro j hj
        have h : ∀ ξ : Fin N → ℝ, u i * rd ξ (e i) * (w j * rd ξ (e j)) = (u i * w j) * (rd ξ (e i) * rd ξ (e j)) :=
          fun ξ => by ring
        simp_rw [h]
        rw [integral_const_mul, integral_rd_mul_rd]
        by_cases hh : e i = e j
        · rw [ite_eq_left hh, ite_eq_left ⟨hh, hlt i hi⟩, mul_one]
        · rw [ite_eq_right hh, ite_eq_right (fun h => hh h.1), mul_zero]
      rw [Finset.sum_congr rfl hij, Finset.sum_eq_single_of_mem i hi]
      · simp
      · intro j hj hji
        rw [ite_eq_right (fun h => hji (hinj hj hi h.symm)), mul_zero]
    · have h : ∀ ξ : Fin N → ℝ, u i * rd ξ (e i) * (w j * rd ξ (e j)) = (u i * w j) * (rd ξ (e i) * rd ξ (e j)) :=
        fun ξ => by ring
      simp_rw [h]
      exact (integrable_rd_mul N _ _).const_mul _
  · have h : ∀ ξ : Fin N → ℝ, (u i * rd ξ (e i)) * ∑ j ∈ s, w j * rd ξ (e j)
        = ∑ j ∈ s, (u i * w j) * (rd ξ (e i) * rd ξ (e j)) := fun ξ => by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp_rw [h]
    exact integrable_finsetSum _ fun j _ => (integrable_rd_mul N _ _).const_mul _

/-- The pairing of one coordinate with a linear combination of distinct coordinates. -/
lemma integral_rd_mul_lin {N : ℕ} {ι : Type*} (s : Finset ι) (w : ι → ℝ) (e : ι → ℕ) (i0 : ι) (hi0 : i0 ∈ s)
    (hinj : Set.InjOn e s) (hlt : ∀ i ∈ s, e i < N) :
    ∫ ξ : Fin N → ℝ, rd ξ (e i0) * ∑ j ∈ s, w j * rd ξ (e j) ∂(stdPi N) = w i0 := by
  classical
  have h := integral_lin_mul_lin (N := N) s (fun i => if i = i0 then 1 else 0) w e hinj hlt
  simpa [ite_mul, Finset.sum_ite_eq', hi0] using h
/-- E[ξ_e F] = 0 when F does not depend on coordinate e. -/
lemma integral_rd_mul_eq_zero_of_update {N : ℕ} (e : ℕ) {F : (Fin N → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p) (hinv : ∀ ξ (x : ℝ), F (updAt ξ e x) = F ξ) :
    ∫ ξ, rd ξ e * F ξ ∂(stdPi N) = 0 := by
  by_cases he : e < N
  · have hrd : ∀ ξ : Fin N → ℝ, rd ξ e = ξ ⟨e, he⟩ := fun ξ => by simp [rd, he]
    simp_rw [hrd]
    refine GenX.integral_coord_mul_eq_zero ⟨e, he⟩ hF fun ξ x => ?_
    rw [← hinv ξ x]
    congr 1
    funext i
    simp [updAt, Function.update_apply, Fin.ext_iff]
  · have : ∀ ξ : Fin N → ℝ, rd ξ e = 0 := fun ξ => by simp [rd, he]
    simp [this]

/-- The reflection matrix `1 - (2/‖δ‖²) δ δᵀ` is orthogonal. -/
private lemma reflect_mul_transpose {N : ℕ} (δ : Fin N → ℝ) (hc : (∑ i, δ i * δ i) ≠ 0) :
    (1 - (2 / ∑ i, δ i * δ i) • Matrix.vecMulVec δ δ) *
      (1 - (2 / ∑ i, δ i * δ i) • Matrix.vecMulVec δ δ).transpose = 1 := by
  set c := ∑ i, δ i * δ i with hcdef
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.vecMulVec_apply,
    Matrix.one_apply, smul_eq_mul, sub_mul, mul_sub, Finset.sum_sub_distrib]
  have h1 : ∀ i j : Fin N, ∑ k, (if i = k then (1 : ℝ) else 0) * (if j = k then 1 else 0) = if i = j then 1 else 0 := by
    intro i j
    by_cases h : i = j
    · subst h
      simp
    · simp [h, Finset.sum_ite_eq]
  have h2 : ∀ i j : Fin N, ∑ k, (if i = k then (1 : ℝ) else 0) * (2 / c * (δ j * δ k)) = 2 / c * (δ j * δ i) := by
    intro i j
    simp [Finset.sum_ite_eq]
  have h3 : ∀ i j : Fin N, ∑ k, (2 / c * (δ i * δ k)) * (if j = k then (1 : ℝ) else 0) = 2 / c * (δ i * δ j) := by
    intro i j
    simp [Finset.sum_ite_eq]
  have h4 : ∑ k, (2 / c * (δ i * δ k)) * (2 / c * (δ j * δ k)) = (2 / c) ^ 2 * (δ i * δ j) * c := by
    rw [hcdef, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [h1, h2, h3, h4]
  field_simp
  ring

/-- E[⟨δ, ξ⟩ F] = 0 when F is invariant along δ. -/
lemma integral_lin_mul_eq_zero_of_invariant {N : ℕ} (δ : Fin N → ℝ) {F : (Fin N → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p) (hinv : ∀ ξ (x : ℝ), F (ξ + x • δ) = F ξ) :
    ∫ ξ, (∑ i, δ i * ξ i) * F ξ ∂(stdPi N) = 0 := by
  by_cases hc : (∑ i, δ i * δ i) = 0
  · have : ∀ i, δ i = 0 := fun i => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => mul_self_nonneg (δ i))).1 hc i (Finset.mem_univ i)
      exact mul_self_eq_zero.1 this
    simp [this]
  set c := ∑ i, δ i * δ i with hcdef
  set A : Matrix (Fin N) (Fin N) ℝ := 1 - (2 / c) • Matrix.vecMulVec δ δ with hA
  have hAmv : ∀ ξ : Fin N → ℝ, A *ᵥ ξ = ξ + (-(2 / c) * ∑ i, δ i * ξ i) • δ := by
    intro ξ
    funext i
    simp [hA, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.vecMulVec_mulVec, dotProduct, Pi.add_apply]
    ring
  have hmap : (stdPi N).map (fun ξ => A *ᵥ ξ) = stdPi N := by
    have := map_rows_eq A (1 : Matrix (Fin N) (Fin N) ℝ) (by rw [hA, reflect_mul_transpose δ hc]; simp)
    simpa [stdG_fin] using this
  set g : (Fin N → ℝ) → ℝ := fun ξ => (∑ i, δ i * ξ i) * F ξ with hg
  have hgc : Continuous g := by
    have : Continuous fun ξ : Fin N → ℝ => ∑ i, δ i * ξ i := by fun_prop
    exact this.mul hF.continuous
  have hgA : ∀ ξ, g (A *ᵥ ξ) = - g ξ := by
    intro ξ
    simp only [hg, hAmv, hinv]
    have key : ∀ s : ℝ, ∑ i, δ i * (ξ + s • δ) i = (∑ i, δ i * ξ i) + s * c := fun s => by
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, Finset.sum_add_distrib, hcdef, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    have := key (-(2 / c) * ∑ i, δ i * ξ i)
    rw [this]
    field_simp
    ring
  have hI : ∫ ξ, g ξ ∂(stdPi N) = - ∫ ξ, g ξ ∂(stdPi N) := by
    calc ∫ ξ, g ξ ∂(stdPi N) = ∫ ξ, g ξ ∂((stdPi N).map (fun ξ => A *ᵥ ξ)) := by rw [hmap]
      _ = ∫ ξ, g (A *ᵥ ξ) ∂(stdPi N) :=
          integral_map (measurable_mulVec A).aemeasurable hgc.aestronglyMeasurable
      _ = - ∫ ξ, g ξ ∂(stdPi N) := by simp only [hgA]; exact integral_neg _
  linarith

end TensorEngine.Blocks
