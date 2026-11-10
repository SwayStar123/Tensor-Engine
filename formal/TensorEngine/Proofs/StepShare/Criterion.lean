/- `entry_attainment_criterion`: for G_ij = u_i ⬝ v_j, tr(A B_X) = Σ x_j² G_ij², so a positive x²-weighted share of
   nonzero entries is exactly tr(A B_X) > 0; mᵀ A m = ‖G x‖² ≤ M tr(A B_X) and tr(A B_X) > 0 ⇒ tr(A B) > 0, with
   witnesses that neither converse holds. -/
import TensorEngine.Generated.StepShare

open Finset

namespace TensorEngine
namespace StepShare

variable {N M P : ℕ}

lemma trace_rank_one (u v : Fin P → ℝ) (c : ℝ) :
    Matrix.trace (Matrix.vecMulVec u u * (c • Matrix.vecMulVec v v)) = c * (u ⬝ᵥ v) ^ 2 := by
  have h : c * (u ⬝ᵥ v) ^ 2 = ∑ p, ∑ q, u p * u q * (c * (v q * v p)) := by
    rw [sq, dotProduct, sum_mul_sum, mul_sum]
    refine sum_congr rfl fun p _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun q _ => by ring
  rw [h]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]

/-- tr((Σ_i u_i u_iᵀ)(Σ_j c_j v_j v_jᵀ)) = Σ_ij c_j (u_i ⬝ v_j)². -/
lemma trace_gram (U : Fin N → Fin P → ℝ) (V : Fin M → Fin P → ℝ) (c : Fin M → ℝ) :
    Matrix.trace ((∑ i, Matrix.vecMulVec (U i) (U i)) * ∑ j, c j • Matrix.vecMulVec (V j) (V j))
      = ∑ i, ∑ j, c j * (U i ⬝ᵥ V j) ^ 2 := by
  simp only [sum_mul, mul_sum, Matrix.trace_sum, trace_rank_one]
  exact sum_comm

/-- wᵀ (Σ_i u_i u_iᵀ) w = Σ_i (u_i ⬝ w)². -/
lemma quad_gram (U : Fin N → Fin P → ℝ) (w : Fin P → ℝ) :
    w ⬝ᵥ Matrix.mulVec (∑ i, Matrix.vecMulVec (U i) (U i)) w = ∑ i, (U i ⬝ᵥ w) ^ 2 := by
  have h : ∑ i, (U i ⬝ᵥ w) ^ 2 = ∑ p, ∑ q, ∑ i, w p * (U i p * U i q * w q) := by
    simp only [sq, dotProduct, sum_mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun p _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun q _ => sum_congr rfl fun i _ => by ring
  rw [h]
  simp only [dotProduct, Matrix.mulVec, Matrix.sum_apply, Matrix.vecMulVec_apply, mul_sum, sum_mul]

lemma trace_gram_one (U : Fin N → Fin P → ℝ) (V : Fin M → Fin P → ℝ) :
    Matrix.trace ((∑ i, Matrix.vecMulVec (U i) (U i)) * ∑ j, Matrix.vecMulVec (V j) (V j))
      = ∑ i, ∑ j, (U i ⬝ᵥ V j) ^ 2 := by
  simpa using trace_gram U V (fun _ => 1)

lemma pos_sum_iff {ι : Type*} [Fintype ι] {f : ι → ℝ} (h : ∀ i, 0 ≤ f i) : 0 < ∑ i, f i ↔ ∃ i, 0 < f i := by
  constructor
  · intro hs
    by_contra hne
    simp only [not_exists, not_lt] at hne
    linarith [sum_nonpos fun i (_ : i ∈ univ) => hne i]
  · rintro ⟨i, hi⟩
    exact hi.trans_le (single_le_sum (fun j _ => h j) (mem_univ i))

theorem share_pos_iff (U : Fin N → Fin P → ℝ) (V : Fin M → Fin P → ℝ) (X : Fin M → ℝ) :
    0 < ∑ i, ∑ j, (if U i ⬝ᵥ V j = 0 then 0 else X j ^ 2) ↔ 0 < ∑ i, ∑ j, X j ^ 2 * (U i ⬝ᵥ V j) ^ 2 := by
  have h1 : ∀ i j, 0 ≤ (if U i ⬝ᵥ V j = 0 then 0 else X j ^ 2) := fun i j => by split_ifs <;> positivity
  have h2 : ∀ i j, 0 ≤ X j ^ 2 * (U i ⬝ᵥ V j) ^ 2 := fun i j => by positivity
  have key : ∀ i j, 0 < (if U i ⬝ᵥ V j = 0 then 0 else X j ^ 2) ↔ 0 < X j ^ 2 * (U i ⬝ᵥ V j) ^ 2 := by
    intro i j
    by_cases hG : U i ⬝ᵥ V j = 0
    · simp [hG]
    · simp only [hG, ↓reduceIte]
      exact (mul_pos_iff_of_pos_right (lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hG)))).symm
  rw [pos_sum_iff fun i => sum_nonneg fun j _ => h1 i j, pos_sum_iff fun i => sum_nonneg fun j _ => h2 i j]
  exact exists_congr fun i => by rw [pos_sum_iff (h1 i), pos_sum_iff (h2 i)]; exact exists_congr (key i)

theorem entry_attainment_criterion : entry_attainment_criterion_identity := by
  refine ⟨fun {N M P} U V X => ?_, ?_, ?_⟩
  · have hT := trace_gram U V (fun j => X j ^ 2)
    have hm : (∑ j, X j • V j) ⬝ᵥ Matrix.mulVec (∑ i, Matrix.vecMulVec (U i) (U i)) (∑ j, X j • V j)
        = ∑ i, (∑ j, (U i ⬝ᵥ V j) * X j) ^ 2 := by
      rw [quad_gram]
      simp only [dotProduct_sum, dotProduct_smul, smul_eq_mul, mul_comm]
    refine ⟨hT, hT ▸ share_pos_iff U V X, hm, ?_, fun h => ?_⟩
    · rw [hm, hT, mul_sum]
      refine sum_le_sum fun i _ => ?_
      have hcs := sum_mul_sq_le_sq_mul_sq univ (fun _ => (1 : ℝ)) fun j => (U i ⬝ᵥ V j) * X j
      simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at hcs
      refine hcs.trans_eq ?_
      congr 1
      exact sum_congr rfl fun j _ => by ring
    · rw [hT, pos_sum_iff fun i => sum_nonneg fun j _ => by positivity] at h
      obtain ⟨i, hi⟩ := h
      rw [pos_sum_iff fun j => by positivity] at hi
      obtain ⟨j, hj⟩ := hi
      rw [trace_gram_one]
      refine lt_of_lt_of_le ?_ (single_le_sum (fun i _ => sum_nonneg fun j _ => sq_nonneg _) (mem_univ i))
      exact (pos_of_mul_pos_right hj (sq_nonneg _)).trans_le
        (single_le_sum (fun j _ => sq_nonneg (U i ⬝ᵥ V j)) (mem_univ j))
  · intro U V X
    rw [trace_gram_one, trace_gram U V (fun j => X j ^ 2)]
    refine ⟨fun j => by fin_cases j <;> simp [V, X], by simp [U, V, dotProduct, Fin.sum_univ_two], ?_,
      fun i j hx => ?_, ?_⟩
    · simp [U, V, dotProduct, Fin.sum_univ_two]
    · fin_cases i
      fin_cases j <;> simp_all [U, V, X, dotProduct, Fin.sum_univ_two]
    · simp [U, V, X, dotProduct, Fin.sum_univ_two]
  · intro U V X
    rw [trace_gram U V (fun j => X j ^ 2), quad_gram]
    constructor
    · simp [U, V, X, dotProduct]
      norm_num
    · simp [U, V, X, dotProduct, Fin.sum_univ_two]

end StepShare
end TensorEngine
