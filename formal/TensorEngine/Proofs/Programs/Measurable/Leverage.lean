/- All-row leverage bound (P76 Lemma 3.2, gap G5a).

   For U ∈ ℝ^{n×s}, D_n = UᵀU/n and P_U = U(UᵀU)⁻¹Uᵀ, the diagonal is (P_U)_ii = ⟪U_i, D_n⁻¹U_i⟫/n. If ‖D_n⁻¹‖ ≤ 2H
   and the rows have average fourth moment (1/n)Σ‖U_i‖⁴ ≤ M_U, every leverage is at most J₀/√n with J₀ = 2H√M_U
   (`leverage_le`), hence at most ½ once n ≥ N_str = max {1, ⌈4J₀²⌉} (`leverage_le_half`). The inverse is
   `Ring.inverse` of the operator, so a singular D_n gives P_U = 0, as in P76's convention. -/
import Mathlib.Analysis.CStarAlgebra.Matrix

open Matrix
open scoped Ring

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- Ring isomorphisms commute with `Ring.inverse`. -/
lemma RingEquiv.map_ringInverse {R S : Type*} [Semiring R] [Semiring S] (f : R ≃+* S) (a : R) :
    f a⁻¹ʳ = (f a)⁻¹ʳ := by
  by_cases h : IsUnit a
  · obtain ⟨u, rfl⟩ := h
    have : f ↑u = ↑(Units.map (f : R →* S) u) := rfl
    rw [Ring.inverse_unit, this, Ring.inverse_unit]
    rfl
  · have h' : ¬IsUnit (f a) := fun hf => h (by simpa using hf.map f.symm)
    rw [Ring.inverse_non_unit _ h, Ring.inverse_non_unit _ h', map_zero]

/-- (c • A)⁻¹ = c⁻¹ • A⁻¹ for a nonzero scalar, invertible or not. -/
lemma inv_smul_of_ne_zero {ι : Type*} [Fintype ι] [DecidableEq ι] (A : Matrix ι ι ℝ) {c : ℝ} (hc : c ≠ 0) :
    (c • A)⁻¹ = c⁻¹ • A⁻¹ := by
  by_cases h : IsUnit A.det
  · exact inv_smul' A (Units.mk0 c hc) h
  · have h' : ¬IsUnit (c • A).det := by
      rw [det_smul]
      exact fun hu => h (isUnit_of_mul_isUnit_right hu)
    rw [nonsing_inv_apply_not_isUnit _ h, nonsing_inv_apply_not_isUnit _ h', smul_zero]

variable {n : ℕ} {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The leverage (P_U)_ii = ⟪U_i, D_n⁻¹U_i⟫/n, with D_n = UᵀU/n. -/
lemma projDiag_eq (U : Matrix (Fin n) ι ℝ) (i : Fin n) :
    (U * (Uᵀ * U)⁻¹ * Uᵀ) i i = (n : ℝ)⁻¹ * (U i ⬝ᵥ ((n : ℝ)⁻¹ • (Uᵀ * U))⁻¹ *ᵥ U i) := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos i).ne'
  rw [inv_smul_of_ne_zero _ (inv_ne_zero hn), inv_inv, smul_mulVec, dotProduct_smul, smul_eq_mul,
    ← mul_assoc, inv_mul_cancel₀ hn, one_mul]
  simp only [mul_apply, transpose_apply, dotProduct, mulVec, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- P76 Lemma 3.2 (3.14): if ‖D_n⁻¹‖ ≤ 2H and (1/n)Σ‖U_i‖⁴ ≤ M_U, then (P_U)_ii ≤ 2H√M_U/√n for every row. -/
theorem leverage_le (U : Matrix (Fin n) ι ℝ) {H M : ℝ}
    (hD : ‖(toEuclideanCLM (𝕜 := ℝ) ((n : ℝ)⁻¹ • (Uᵀ * U)))⁻¹ʳ‖ ≤ 2 * H)
    (hM : (n : ℝ)⁻¹ * ∑ i, (∑ j, U i j ^ 2) ^ 2 ≤ M) (i : Fin n) :
    (U * (Uᵀ * U)⁻¹ * Uᵀ) i i ≤ 2 * H * √M / √n := by
  have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos i)
  set G := ((n : ℝ)⁻¹ • (Uᵀ * U))⁻¹
  set u : EuclideanSpace ℝ ι := WithLp.toLp 2 (U i)
  have hG : (toEuclideanCLM (𝕜 := ℝ) ((n : ℝ)⁻¹ • (Uᵀ * U)))⁻¹ʳ = toEuclideanCLM (𝕜 := ℝ) G := by
    rw [show G = ((n : ℝ)⁻¹ • (Uᵀ * U))⁻¹ʳ from nonsing_inv_eq_ringInverse _]
    exact (RingEquiv.map_ringInverse (toEuclideanCLM (𝕜 := ℝ) (n := ι)).toRingEquiv _).symm
  have hu2 : ‖u‖ ^ 2 = ∑ j, U i j ^ 2 := by
    simp [u, EuclideanSpace.norm_sq_eq]
  -- quadratic form ≤ ‖D_n⁻¹‖ ‖U_i‖²
  have hq : U i ⬝ᵥ G *ᵥ U i ≤ 2 * H * ‖u‖ ^ 2 := by
    have := inner_toEuclideanCLM G u u
    simp only [u] at this
    rw [← this, ← hG]
    calc _ ≤ ‖u‖ * ‖_‖ := real_inner_le_norm _ _
      _ ≤ ‖u‖ * (‖(toEuclideanCLM (𝕜 := ℝ) ((n : ℝ)⁻¹ • (Uᵀ * U)))⁻¹ʳ‖ * ‖u‖) :=
          mul_le_mul_of_nonneg_left (ContinuousLinearMap.le_opNorm _ _) (norm_nonneg _)
      _ ≤ ‖u‖ * (2 * H * ‖u‖) := by gcongr
      _ = 2 * H * ‖u‖ ^ 2 := by ring
  -- ‖U_i‖⁴ ≤ Σ_j ‖U_j‖⁴ ≤ n M_U
  have h4 : (‖u‖ ^ 2) ^ 2 ≤ n * M := by
    rw [hu2]
    calc _ ≤ ∑ k, (∑ j, U k j ^ 2) ^ 2 :=
          Finset.single_le_sum (f := fun k => (∑ j, U k j ^ 2) ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
      _ ≤ n * M := by rwa [inv_mul_le_iff₀ hn] at hM
  have hs : ‖u‖ ^ 2 ≤ √n * √M := by
    rw [← Real.sqrt_mul hn.le]
    exact Real.le_sqrt_of_sq_le h4
  have hH : 0 ≤ 2 * H := (norm_nonneg _).trans hD
  rw [projDiag_eq]
  calc (n : ℝ)⁻¹ * (U i ⬝ᵥ G *ᵥ U i) ≤ (n : ℝ)⁻¹ * (2 * H * (√n * √M)) := by
        gcongr
        exact hq.trans (by gcongr)
    _ = 2 * H * √M / √n := by
      have hsn : (0 : ℝ) < √n := Real.sqrt_pos.mpr hn
      field_simp
      rw [Real.sq_sqrt hn.le]
      ring

/-- P76 (3.15): every leverage is at most ½ once n ≥ N_str = max {1, ⌈4J₀²⌉}, J₀ = 2H√M_U. -/
theorem leverage_le_half (U : Matrix (Fin n) ι ℝ) {H M : ℝ}
    (hD : ‖(toEuclideanCLM (𝕜 := ℝ) ((n : ℝ)⁻¹ • (Uᵀ * U)))⁻¹ʳ‖ ≤ 2 * H)
    (hM : (n : ℝ)⁻¹ * ∑ i, (∑ j, U i j ^ 2) ^ 2 ≤ M) (hn : max 1 ⌈4 * (2 * H * √M) ^ 2⌉₊ ≤ n) (i : Fin n) :
    (U * (Uᵀ * U)⁻¹ * Uᵀ) i i ≤ 1 / 2 := by
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos i)
  have hJ : 4 * (2 * H * √M) ^ 2 ≤ n := (Nat.ceil_le.mp (le_of_max_le_right hn))
  have hH : 0 ≤ 2 * H := (norm_nonneg _).trans hD
  have hsn : (0 : ℝ) < √n := Real.sqrt_pos.mpr hn0
  refine (leverage_le U hD hM i).trans ?_
  rw [div_le_iff₀ hsn]
  have h2 : (2 * (2 * H * √M)) ^ 2 ≤ √n ^ 2 := by
    rw [Real.sq_sqrt hn0.le]
    linarith
  linarith [le_of_pow_le_pow_left₀ two_ne_zero hsn.le h2]

end TensorEngine.Programs.Measurable
