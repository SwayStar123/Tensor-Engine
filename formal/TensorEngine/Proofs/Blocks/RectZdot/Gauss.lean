/- Gaussian-row facts for the rectangular Ż: E[ξ_e F] = 0 when F does not depend on coordinate e, and
   E[⟨δ, ξ⟩ F] = 0 when F is invariant along δ (the reflection ξ ↦ ξ - 2 (⟨δ, ξ⟩ / ‖δ‖²) δ preserves N(0, I)). -/
import TensorEngine.Proofs.Blocks.RectZdot.Defs
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Programs.General.X.MStein

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- E[ξ_e F] = 0 when F does not depend on coordinate e. -/
lemma integral_rd_mul_eq_zero_of_update {N : ℕ} (e : ℕ) {F : (Fin N → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p) (hinv : ∀ ξ (x : ℝ), F (updAt ξ e x) = F ξ) :
    ∫ ξ, rd ξ e * F ξ ∂(stdPi N) = 0 := by
  by_cases he : e < N
  · obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
    set j : Fin (m + 1) := ⟨e, he⟩ with hj
    have hrd : ∀ ξ : Fin (m + 1) → ℝ, rd ξ e = ξ j := fun ξ => by simp [rd, he, hj]
    simp_rw [hrd]
    rw [integral_stdPi_insertNth j (GenX.integrable_coord_mul_pl j hF)]
    refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun y => ?_)
    have hupd : ∀ t : ℝ, F (Fin.insertNth (α := fun _ => ℝ) j t y)
        = F (Fin.insertNth (α := fun _ => ℝ) j 0 y) := fun t => by
      rw [← hinv (Fin.insertNth (α := fun _ => ℝ) j 0 y) t]
      congr 1
      funext i
      refine Fin.succAboveCases j ?_ (fun i' => ?_) i
      · simp [updAt, hj]
      · have : (j.succAbove i' : ℕ) ≠ e := fun h => Fin.succAbove_ne j i' (Fin.ext h)
        simp [updAt, this]
    simp only [Fin.insertNth_apply_same, hupd, Pi.zero_apply]
    rw [integral_mul_const, integral_id_gaussianReal, zero_mul]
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
