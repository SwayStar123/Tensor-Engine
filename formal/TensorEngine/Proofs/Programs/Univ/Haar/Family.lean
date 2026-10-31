/- Orthonormal-or-zero families (task 41). The vectors of `gramSchmidtNormed` are unit or zero and pairwise
   orthogonal (`OrthZ`), so expansions in them obey Parseval (`OrthZ.sum_inner_smul`, `OrthZ.sum_inner_sq`).
   Gram-Schmidt is invariant under positive scaling (`gramSchmidtNormed_smul`) and stable: if the Gram matrix of h is
   η-close to that of an `OrthZ` family u with the same zeros, Gram-Schmidt moves h_j by at most `gsConst k * η`
   (`norm_gramSchmidtNormed_sub_le`). -/
import TensorEngine.Proofs.Programs.Univ.Haar.Defs

open InnerProductSpace Finset

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {ι : Type*}

/-- Pairwise orthogonal vectors, each a unit vector or zero. -/
def OrthZ (a : ι → F) : Prop := Pairwise (fun i j => ⟪a i, a j⟫_ℝ = 0) ∧ ∀ i, a i ≠ 0 → ‖a i‖ = 1

section OrthZ

variable {a : ι → F} (h : OrthZ a)
include h

lemma OrthZ.norm_le_one (i : ι) : ‖a i‖ ≤ 1 := by
  by_cases hi : a i = 0
  · simp [hi]
  · exact (h.2 i hi).le

/-- A term vanishing at the zero vectors of a times ‖a i‖² is itself. -/
lemma OrthZ.mul_norm_sq {c : ι → ℝ} (hc : ∀ i, a i = 0 → c i = 0) (i : ι) : c i * ‖a i‖ ^ 2 = c i := by
  by_cases hi : a i = 0
  · simp [hc i hi]
  · rw [h.2 i hi, one_pow, mul_one]

variable [Fintype ι]

lemma OrthZ.inner_sum (c d : ι → ℝ) :
    ⟪∑ i, c i • a i, ∑ i, d i • a i⟫_ℝ = ∑ i, c i * d i * ‖a i‖ ^ 2 := by
  simp_rw [sum_inner, _root_.inner_sum, real_inner_smul_left, real_inner_smul_right]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_eq_single i (fun j _ hji => by rw [h.1 hji.symm, mul_zero, mul_zero]) (by simp),
    real_inner_self_eq_norm_sq]
  ring

/-- Expansion of a vector of the span. -/
lemma OrthZ.sum_inner_smul {v : F} (hv : v ∈ Submodule.span ℝ (Set.range a)) : ∑ i, ⟪a i, v⟫_ℝ • a i = v := by
  obtain ⟨c, rfl⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hv
  refine sum_congr rfl fun i _ => ?_
  rw [_root_.inner_sum, sum_eq_single i (fun j _ hji => by rw [real_inner_smul_right, h.1 hji.symm, mul_zero])
    (by simp), real_inner_smul_right, real_inner_self_eq_norm_sq, mul_smul]
  by_cases hi : a i = 0
  · simp [hi]
  · rw [h.2 i hi, one_pow, one_smul]

/-- Parseval for a vector of the span. -/
lemma OrthZ.sum_inner_sq {v : F} (hv : v ∈ Submodule.span ℝ (Set.range a)) : ∑ i, ⟪a i, v⟫_ℝ ^ 2 = ‖v‖ ^ 2 := by
  have hc : ∀ i, a i = 0 → ⟪a i, v⟫_ℝ * ⟪a i, v⟫_ℝ = 0 := fun i hi => by simp [hi]
  conv_rhs => rw [← real_inner_self_eq_norm_sq, ← h.sum_inner_smul hv, h.inner_sum]
  exact sum_congr rfl fun i _ => by rw [h.mul_norm_sq hc i, sq]

/-- ‖Σ c_i a_i‖² ≤ Σ c_i². -/
lemma OrthZ.norm_sum_sq_le (c : ι → ℝ) : ‖∑ i, c i • a i‖ ^ 2 ≤ ∑ i, c i ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, h.inner_sum]
  refine sum_le_sum fun i _ => ?_
  rw [← sq]
  exact mul_le_of_le_one_right (sq_nonneg _) (pow_le_one₀ (norm_nonneg _) (h.norm_le_one i))

end OrthZ

section GramSchmidt

variable [LinearOrder ι] [LocallyFiniteOrderBot ι] [WellFoundedLT ι] (f : ι → F)

theorem orthZ_gramSchmidtNormed : OrthZ (gramSchmidtNormed ℝ f) := by
  refine ⟨fun i j hij => ?_, fun i hi => gramSchmidtNormed_unit_length' hi⟩
  simp only [gramSchmidtNormed, real_inner_smul_left, real_inner_smul_right, gramSchmidt_orthogonal ℝ f hij,
    mul_zero]

/-- The Gram-Schmidt residual of f j: f j minus its projections on the earlier normalized vectors. -/
lemma gramSchmidt_eq_normed (j : ι) : gramSchmidt ℝ f j =
    f j - ∑ i ∈ Iio j, ⟪gramSchmidtNormed ℝ f i, f j⟫_ℝ • gramSchmidtNormed ℝ f i := by
  rw [gramSchmidt_eq]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  simp only [gramSchmidtNormed, real_inner_smul_left, smul_smul, RCLike.ofReal_real_eq_id, id]
  congr 1
  ring

/-- Scaling by c ≠ 0 scales the residuals. -/
lemma gramSchmidt_smul {c : ℝ} (hc : c ≠ 0) (j : ι) :
    gramSchmidt ℝ (fun i => c • f i) j = c • gramSchmidt ℝ f j := by
  induction j using WellFoundedLT.induction with
  | _ j ih =>
    rw [gramSchmidt_eq, gramSchmidt_eq, smul_sub, smul_sum]
    congr 1
    refine sum_congr rfl fun i hi => ?_
    rw [ih i (mem_Iio.1 hi), real_inner_smul_left, real_inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs,
      sq_abs, smul_smul, smul_smul]
    congr 1
    by_cases h0 : ‖gramSchmidt ℝ f i‖ = 0
    · simp [h0]
    · field_simp

/-- Gram-Schmidt is invariant under positive scaling. -/
theorem gramSchmidtNormed_smul {c : ℝ} (hc : 0 < c) :
    gramSchmidtNormed ℝ (fun i => c • f i) = gramSchmidtNormed ℝ f := by
  funext j
  simp only [gramSchmidtNormed, gramSchmidt_smul f hc.ne', norm_smul, Real.norm_eq_abs, abs_of_pos hc,
    RCLike.ofReal_real_eq_id, id, smul_smul]
  by_cases h0 : ‖gramSchmidt ℝ f j‖ = 0
  · simp [h0]
  · field_simp

end GramSchmidt

/-! ### Stability -/

/-- The constant of Gram-Schmidt stability: 1, then 1 + 2 (t + 1) (1 + 2 β t). -/
def gsConst : ℕ → ℝ
  | 0 => 1
  | t + 1 => 1 + 2 * (t + 1) * (1 + 2 * gsConst t)

lemma gsConst_nonneg : ∀ t, 0 ≤ gsConst t
  | 0 => zero_le_one
  | t + 1 => by
      have := gsConst_nonneg t
      simp only [gsConst]
      positivity

lemma abs_one_sub_le_abs_one_sub_sq {x : ℝ} (hx : 0 ≤ x) : |1 - x| ≤ |1 - x ^ 2| := by
  rw [show 1 - x ^ 2 = (1 - x) * (1 + x) by ring, abs_mul, abs_of_nonneg (by linarith : 0 ≤ 1 + x)]
  exact le_mul_of_one_le_right (abs_nonneg _) (by linarith)

/-- ‖r/‖r‖ − r‖ ≤ |1 − ‖r‖|. -/
lemma norm_normalize_sub_le (r : F) : ‖(‖r‖⁻¹ • r) - r‖ ≤ |1 - ‖r‖| := by
  by_cases h0 : r = 0
  · simp [h0]
  · have hr : 0 < ‖r‖ := norm_pos_iff.2 h0
    rw [show ‖r‖⁻¹ • r - r = (‖r‖⁻¹ - 1) • r by rw [sub_smul, one_smul], norm_smul, Real.norm_eq_abs,
      ← abs_of_pos hr, ← abs_mul, abs_of_pos hr, sub_mul,
      inv_mul_cancel₀ hr.ne', one_mul]

variable {N : ℕ} {h u : Fin N → F}

/-- One step: if the earlier vectors move by at most b, h j moves by at most η + 2 j (η + 2 b). -/
lemma norm_gramSchmidtNormed_sub_step (hu : OrthZ u) (h0 : ∀ i, u i = 0 → h i = 0) {η b : ℝ} (hη : η ≤ 1)
    (hb : 0 ≤ b) (j : Fin N) (hG : ∀ i ≤ j, |⟪h i, h j⟫_ℝ - ⟪u i, u j⟫_ℝ| ≤ η)
    (hprev : ∀ i < j, ‖gramSchmidtNormed ℝ h i - h i‖ ≤ b) :
    ‖gramSchmidtNormed ℝ h j - h j‖ ≤ η + 2 * j * (η + 2 * b) := by
  have hη0 : 0 ≤ η := (abs_nonneg _).trans (hG j le_rfl)
  obtain ⟨r, hrdef⟩ : ∃ r, r = gramSchmidt ℝ h j := ⟨_, rfl⟩
  have hr : r = h j - ∑ i ∈ Iio j, ⟪gramSchmidtNormed ℝ h i, h j⟫_ℝ • gramSchmidtNormed ℝ h i :=
    hrdef.trans (gramSchmidt_eq_normed h j)
  have hg : gramSchmidtNormed ℝ h j = ‖r‖⁻¹ • r := by simp [gramSchmidtNormed, hrdef]
  have hhj : ‖h j‖ ≤ 2 := by
    have h1 := hG j le_rfl
    rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h1
    have h2 := (abs_le.1 h1).2
    have := hu.norm_le_one j
    nlinarith [norm_nonneg (h j), norm_nonneg (u j)]
  have hterm : ∀ i ∈ Iio j, ‖⟪gramSchmidtNormed ℝ h i, h j⟫_ℝ • gramSchmidtNormed ℝ h i‖ ≤ η + 2 * b := by
    intro i hi
    have hij := mem_Iio.1 hi
    rw [norm_smul, Real.norm_eq_abs]
    refine (mul_le_of_le_one_right (abs_nonneg _) ((orthZ_gramSchmidtNormed h).norm_le_one i)).trans ?_
    have h1 : |⟪h i, h j⟫_ℝ| ≤ η := by simpa [hu.1 hij.ne] using hG i hij.le
    have h2 : |⟪gramSchmidtNormed ℝ h i - h i, h j⟫_ℝ| ≤ b * 2 :=
      (abs_real_inner_le_norm _ _).trans (mul_le_mul (hprev i hij) hhj (norm_nonneg _) hb)
    rw [inner_sub_left] at h2
    have := abs_sub_abs_le_abs_sub ⟪gramSchmidtNormed ℝ h i, h j⟫_ℝ ⟪h i, h j⟫_ℝ
    linarith
  have hrh : ‖r - h j‖ ≤ j * (η + 2 * b) := by
    rw [hr, sub_sub_cancel_left, norm_neg]
    refine (norm_sum_le _ _).trans ((sum_le_card_nsmul _ _ _ hterm).trans ?_)
    rw [Fin.card_Iio, nsmul_eq_mul]
  by_cases hj : u j = 0
  · have hrz : r = 0 := by simp [hr, h0 j hj]
    rw [hg, hrz, h0 j hj, smul_zero, sub_zero, norm_zero]
    positivity
  · have h1 := hG j le_rfl
    rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hu.2 j hj, one_pow, abs_sub_comm] at h1
    have h2 := (abs_one_sub_le_abs_one_sub_sq (norm_nonneg (h j))).trans h1
    have h3 : |1 - ‖r‖| ≤ |1 - ‖h j‖| + ‖r - h j‖ := by
      have := abs_norm_sub_norm_le r (h j)
      have := abs_sub_le 1 ‖h j‖ ‖r‖
      rw [abs_sub_comm ‖h j‖ ‖r‖] at this
      linarith
    have h4 : ‖gramSchmidtNormed ℝ h j - r‖ ≤ |1 - ‖r‖| := hg ▸ norm_normalize_sub_le r
    calc ‖gramSchmidtNormed ℝ h j - h j‖ ≤ ‖gramSchmidtNormed ℝ h j - r‖ + ‖r - h j‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ η + 2 * (j * (η + 2 * b)) := by linarith
      _ = _ := by ring

/-- **Gram-Schmidt stability.** If the Gram matrix of h is η-close (η ≤ 1) to that of an orthonormal-or-zero family u
    on the first k indices, and h vanishes where u does, Gram-Schmidt moves each of the first k vectors of h by at most
    `gsConst k * η`. -/
theorem norm_gramSchmidtNormed_sub_le (hu : OrthZ u) (h0 : ∀ i, u i = 0 → h i = 0) {η : ℝ} (hη : η ≤ 1) {k : ℕ}
    (hG : ∀ i j : Fin N, (i : ℕ) < k → (j : ℕ) < k → |⟪h i, h j⟫_ℝ - ⟪u i, u j⟫_ℝ| ≤ η) (j : Fin N)
    (hj : (j : ℕ) < k) : ‖gramSchmidtNormed ℝ h j - h j‖ ≤ gsConst k * η := by
  have hη0 : 0 ≤ η := (abs_nonneg _).trans (hG j j hj hj)
  have hG' : ∀ j : Fin N, (j : ℕ) < k → ∀ i ≤ j, |⟪h i, h j⟫_ℝ - ⟪u i, u j⟫_ℝ| ≤ η :=
    fun j hj i hij => hG i j ((Fin.le_def.1 hij).trans_lt hj) hj
  have key : ∀ t, ∀ j : Fin N, (j : ℕ) ≤ t → (j : ℕ) < k → ‖gramSchmidtNormed ℝ h j - h j‖ ≤ gsConst t * η := by
    intro t
    induction t with
    | zero =>
        intro j hj0 hjk
        have := norm_gramSchmidtNormed_sub_step hu h0 hη le_rfl j (hG' j hjk)
          (fun i hij => absurd (Fin.lt_def.1 hij) (by omega))
        simpa [Nat.le_zero.1 hj0, gsConst] using this
    | succ t ih =>
        intro j hjt hjk
        have hb := mul_nonneg (gsConst_nonneg t) hη0
        refine (norm_gramSchmidtNormed_sub_step hu h0 hη hb j (hG' j hjk) fun i hij =>
          ih i (by have := Fin.lt_def.1 hij; omega) ((Fin.lt_def.1 hij).trans hjk)).trans ?_
        have hjt' : (j : ℝ) ≤ t + 1 := by exact_mod_cast hjt
        simp only [gsConst]
        nlinarith [gsConst_nonneg t]
  exact key k j hj.le hj

end TensorEngine.Programs.Univ.Haar
