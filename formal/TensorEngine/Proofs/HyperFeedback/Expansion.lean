/- Exact feedback-count expansions and their norm statistics. -/
import Mathlib.Analysis.InnerProductSpace.PiL2

open scoped BigOperators InnerProductSpace

namespace TensorEngine.HyperFeedback

section Expansion

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The state obtained after repeatedly applying transport, scaled feedback, and a source. -/
def feedbackState (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E) : ℕ → ℝ → E
  | 0, _ => x
  | l + 1, z => (A l + z • B l) (feedbackState A B f x l z) + f l

/-- The coefficient containing exactly `k` feedback factors after `l` blocks. -/
def feedbackCoeff (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E) : ℕ → ℕ → E
  | 0, 0 => x
  | 0, _ + 1 => 0
  | l + 1, 0 => A l (feedbackCoeff A B f x l 0) + f l
  | l + 1, k + 1 =>
      A l (feedbackCoeff A B f x l (k + 1)) + B l (feedbackCoeff A B f x l k)

/-- More feedback factors than blocks have zero coefficient. -/
theorem feedbackCoeff_vanishes (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E)
    {L k : ℕ} (h : L < k) : feedbackCoeff A B f x L k = 0 := by
  induction L generalizing k with
  | zero => cases k <;> simp_all [feedbackCoeff]
  | succ L ih =>
      cases k with
      | zero => omega
      | succ k =>
        simp only [feedbackCoeff]
        rw [ih (by omega), ih (by omega)]
        simp

/-- A depth-`L` comparison is a polynomial whose degree counts feedback occurrences. -/
theorem feedbackState_eq_sum (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E)
    (L : ℕ) (z : ℝ) :
    feedbackState A B f x L z = ∑ k ∈ Finset.range (L + 1), z ^ k • feedbackCoeff A B f x L k := by
  induction L with
  | zero => simp [feedbackState, feedbackCoeff]
  | succ L ih =>
    rw [feedbackState, ih]
    simp only [LinearMap.add_apply, LinearMap.smul_apply, map_sum,
      LinearMap.map_smul, smul_smul]
    rw [Finset.sum_range_succ]
    rw [Finset.sum_range_succ']
    simp only [feedbackCoeff, Finset.sum_add_distrib]
    rw [Finset.sum_range_succ]
    simp [feedbackCoeff_vanishes A B f x (show L < L + 1 by omega)]
    simp only [pow_succ]
    have hshift :
        (∑ k ∈ Finset.range L, z ^ k • A L (feedbackCoeff A B f x L k)) +
            z ^ L • A L (feedbackCoeff A B f x L L) =
          A L (feedbackCoeff A B f x L 0) +
            ∑ k ∈ Finset.range L, (z ^ k * z) • A L (feedbackCoeff A B f x L (k + 1)) := by
      rw [← Finset.sum_range_succ, Finset.sum_range_succ']
      simp [pow_succ]
      abel
    rw [Finset.sum_add_distrib]
    calc
      _ = ((∑ k ∈ Finset.range L, z ^ k • A L (feedbackCoeff A B f x L k)) +
              z ^ L • A L (feedbackCoeff A B f x L L)) +
            ((∑ k ∈ Finset.range L, (z * z ^ k) • B L (feedbackCoeff A B f x L k)) +
              (z * z ^ L) • B L (feedbackCoeff A B f x L L)) + f L := by module
      _ = (A L (feedbackCoeff A B f x L 0) +
              ∑ k ∈ Finset.range L, (z ^ k * z) • A L (feedbackCoeff A B f x L (k + 1))) +
            ((∑ k ∈ Finset.range L, (z * z ^ k) • B L (feedbackCoeff A B f x L k)) +
              (z * z ^ L) • B L (feedbackCoeff A B f x L L)) + f L := by rw [hshift]
      _ = _ := by
        simp only [mul_comm z]
        abel

end Expansion

section Statistics

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The Gram statistic of finitely many coefficient vectors is positive semidefinite. -/
theorem gram_nonnegative (V : ℕ → E) (a : ℕ → ℝ) (L : ℕ) :
    0 ≤ ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
      a i * a j * ⟪V i, V j⟫_ℝ := by
  have h : 0 ≤ ⟪∑ i ∈ Finset.range (L + 1), a i • V i,
      ∑ i ∈ Finset.range (L + 1), a i • V i⟫_ℝ := real_inner_self_nonneg
  rw [sum_inner, Finset.sum_congr rfl] at h
  · exact h
  · intro i hi
    rw [inner_sum]
    apply Finset.sum_congr rfl
    intro j hj
    simp [real_inner_smul_left, real_inner_smul_right]
    ring

/-- The squared norm of a feedback polynomial is determined by its Gram matrix. -/
theorem norm_sum_sq (V : ℕ → E) (L : ℕ) (z : ℝ) :
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2 =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        ⟪V i, V j⟫_ℝ * z ^ (i + j) := by
  rw [← real_inner_self_eq_norm_sq, sum_inner, Finset.sum_congr rfl]
  intro i hi
  rw [inner_sum]
  apply Finset.sum_congr rfl
  intro j hj
  simp [real_inner_smul_left, real_inner_smul_right, pow_add]
  ring

/-- The Gram polynomial packages each antidiagonal of path inner products as one coefficient. -/
noncomputable def gramPolynomial (V : ℕ → E) (L : ℕ) : Polynomial ℝ :=
  ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
    Polynomial.monomial (i + j) ⟪V i, V j⟫_ℝ

/-- Evaluating the Gram polynomial gives the squared norm curve. -/
theorem gramPolynomial_eval (V : ℕ → E) (L : ℕ) (z : ℝ) :
    (gramPolynomial V L).eval z = ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2 := by
  rw [norm_sum_sq]
  simp only [gramPolynomial, Polynomial.eval_finsetSum, Polynomial.eval_monomial]

/-- Its degree-`s` coefficient is the sum over the antidiagonal `i + j = s`. -/
theorem gramPolynomial_coeff (V : ℕ → E) (L s : ℕ) :
    (gramPolynomial V L).coeff s =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        if i + j = s then ⟪V i, V j⟫_ℝ else 0 := by
  simp [gramPolynomial, Polynomial.coeff_monomial]

/-- Equal squared norm curves on an open interval have equal antidiagonal Gram sums. -/
theorem gram_antidiagonal_eq_of_norm_sq_eq (V V' : ℕ → E) (L : ℕ) (lo hi : ℝ)
    (hlohi : lo < hi)
    (heq : ∀ z ∈ Set.Ioo lo hi,
      ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2 =
        ‖∑ k ∈ Finset.range (L + 1), z ^ k • V' k‖ ^ 2) (s : ℕ) :
    ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        (if i + j = s then ⟪V i, V j⟫_ℝ else 0) =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        if i + j = s then ⟪V' i, V' j⟫_ℝ else 0 := by
  have hpoly : gramPolynomial V L = gramPolynomial V' L := by
    apply sub_eq_zero.mp
    apply Polynomial.eq_zero_of_infinite_isRoot
    apply (Set.Ioo_infinite hlohi).mono
    intro z hz
    change (gramPolynomial V L - gramPolynomial V' L).eval z = 0
    rw [Polynomial.eval_sub, gramPolynomial_eval, gramPolynomial_eval]
    exact sub_eq_zero.mpr (heq z hz)
  rw [← gramPolynomial_coeff V L s, ← gramPolynomial_coeff V' L s, hpoly]

/-- Every admissible quadratic Gram triple with positive constant term occurs in `ℝ²`. -/
theorem quadratic_gram_realized {A B C : ℝ} (hA : 0 < A) (hC : C ^ 2 ≤ A * B) :
    ∃ U V : EuclideanSpace ℝ (Fin 2), ‖U‖ ^ 2 = A ∧ ‖V‖ ^ 2 = B ∧ ⟪U, V⟫_ℝ = C := by
  let U : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![Real.sqrt A, 0]
  let V : EuclideanSpace ℝ (Fin 2) :=
    WithLp.toLp 2 ![C / Real.sqrt A, Real.sqrt (B - C ^ 2 / A)]
  refine ⟨U, V, ?_, ?_, ?_⟩
  · simp [U, EuclideanSpace.norm_eq, Real.sq_sqrt hA.le]
  · have hs : 0 ≤ B - C ^ 2 / A := by
      apply sub_nonneg.mpr
      exact (div_le_iff₀ hA).2 (by simpa [mul_comm] using hC)
    have hsqrt : Real.sqrt A ≠ 0 := ne_of_gt (Real.sqrt_pos.2 hA)
    calc
      ‖V‖ ^ 2 = ⟪V, V⟫_ℝ := (real_inner_self_eq_norm_sq V).symm
      _ = B := by
        rw [PiLp.inner_apply]
        simp [V, Fin.sum_univ_two, Real.sq_sqrt hs]
        field_simp
        nlinarith [Real.sq_sqrt hA.le]
  · simp [U, V, PiLp.inner_apply, Fin.sum_univ_two]
    field_simp [ne_of_gt (Real.sqrt_pos.2 hA)]

end Statistics

section NormBound

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The norm of a feedback polynomial is at most the nonnegative mixture of its coefficients' norms. -/
theorem norm_sum_le_mixture (V : ℕ → E) (L : ℕ) (z : ℝ) :
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ≤ ∑ k ∈ Finset.range (L + 1), |z| ^ k * ‖V k‖ := by
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => ?_)
  rw [norm_smul, norm_pow, Real.norm_eq_abs]

/-- Coefficients on a common ray make the norm, for `z ≥ 0`, exactly the mixture with weights `‖V_k‖`. -/
theorem norm_sum_eq_mixture_of_ray (V : ℕ → E) (u : E) (hray : ∀ k, ∃ c : ℝ, 0 ≤ c ∧ V k = c • u)
    (L : ℕ) {z : ℝ} (hz : 0 ≤ z) :
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ = ∑ k ∈ Finset.range (L + 1), z ^ k * ‖V k‖ := by
  choose c hc hV using hray
  have hsum : ∑ k ∈ Finset.range (L + 1), z ^ k • V k = (∑ k ∈ Finset.range (L + 1), z ^ k * c k) • u := by
    rw [Finset.sum_smul]
    exact Finset.sum_congr rfl fun k _ => by rw [hV, smul_smul]
  have hnn : 0 ≤ ∑ k ∈ Finset.range (L + 1), z ^ k * c k :=
    Finset.sum_nonneg fun k _ => mul_nonneg (pow_nonneg hz k) (hc k)
  rw [hsum, norm_smul, Real.norm_of_nonneg hnn, Finset.sum_mul]
  exact Finset.sum_congr rfl fun k _ => by rw [hV, norm_smul, Real.norm_of_nonneg (hc k)]; ring

end NormBound

end TensorEngine.HyperFeedback
