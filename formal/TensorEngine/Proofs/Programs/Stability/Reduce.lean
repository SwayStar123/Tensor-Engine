/- Stability of programs (round 3): the operator norm of a matrix from its bilinear form on an ε-net.

   `opNormLe_of_net`: if N ⊆ unit ball is an ε-net of the unit ball (2ε < 1) and uᵀ A v ≤ t for all u, v ∈ N,
   then ‖A‖ ≤ t / (1 − 2ε) (on the unit sphere, ‖A v‖ = ⟨u, A v⟩ for u = A v / ‖A v‖, and moving u, v to the
   net costs at most 2ε ‖A‖). Deterministic. -/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Stability.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {n : ℕ}

/-- The matrix A as a continuous linear map of ℝ^n: (A v)_i = Σ_j A_ij v_j. -/
def matCLM (A : Fin n → Fin n → ℝ) : EuclideanSpace ℝ (Fin n) →L[ℝ] EuclideanSpace ℝ (Fin n) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v => WithLp.toLp 2 (fun i => ∑ j, A i j * v j)
      map_add' := fun v w => by
        ext i
        simp [mul_add, sum_add_distrib]
      map_smul' := fun c v => by
        ext i
        simp [mul_sum, mul_left_comm] }

lemma matCLM_apply (A : Fin n → Fin n → ℝ) (v : EuclideanSpace ℝ (Fin n)) (i : Fin n) :
    matCLM A v i = ∑ j, A i j * v j := rfl

lemma inner_matCLM (A : Fin n → Fin n → ℝ) (u v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ u (matCLM A v) = ∑ i, ∑ j, u i * A i j * v j := by
  rw [PiLp.inner_apply]
  refine sum_congr rfl fun i _ => ?_
  rw [matCLM_apply, real_inner_eq_re_inner, RCLike.inner_apply, conj_trivial, RCLike.re_to_real, sum_mul]
  refine sum_congr rfl fun j _ => ?_
  ring

/-- Operator norm from an ε-net: ‖A‖ ≤ t / (1 − 2ε). -/
lemma opNormLe_of_net (A : Fin n → Fin n → ℝ) {ε t : ℝ} (hε0 : 0 ≤ ε) (hε : 2 * ε < 1) (ht : 0 ≤ t)
    (N : Finset (EuclideanSpace ℝ (Fin n))) (hN1 : ∀ x ∈ N, ‖x‖ ≤ 1)
    (hcov : ∀ x : EuclideanSpace ℝ (Fin n), ‖x‖ ≤ 1 → ∃ y ∈ N, ‖x - y‖ ≤ ε)
    (hA : ∀ u ∈ N, ∀ v ∈ N, ∑ i, ∑ j, u i * A i j * v j ≤ t) :
    OpNormLe A (t / (1 - 2 * ε)) := by
  set T := matCLM A
  have hunit : ∀ v : EuclideanSpace ℝ (Fin n), ‖v‖ = 1 → ‖T v‖ ≤ t + 2 * ε * ‖T‖ := by
    intro v hv
    by_cases hw : T v = 0
    · rw [hw, norm_zero]
      have := norm_nonneg T
      positivity
    set u : EuclideanSpace ℝ (Fin n) := ‖T v‖⁻¹ • T v with hu_def
    have hTv : 0 < ‖T v‖ := norm_pos_iff.2 hw
    have hu : ‖u‖ = 1 := by
      rw [hu_def, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hTv.ne']
    have huT : inner ℝ u (T v) = ‖T v‖ := by
      rw [hu_def, real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp
    obtain ⟨u0, hu0, hu0d⟩ := hcov u hu.le
    obtain ⟨v0, hv0, hv0d⟩ := hcov v hv.le
    have hsplit : inner ℝ u (T v)
        = inner ℝ u0 (T v0) + inner ℝ (u - u0) (T v) + inner ℝ u0 (T (v - v0)) := by
      rw [map_sub, inner_sub_left, inner_sub_right]
      ring
    have h1 : inner ℝ u0 (T v0) ≤ t := by
      rw [inner_matCLM]
      exact hA u0 hu0 v0 hv0
    have h2 : inner ℝ (u - u0) (T v) ≤ ε * ‖T‖ := by
      refine (real_inner_le_norm _ _).trans ?_
      calc ‖u - u0‖ * ‖T v‖ ≤ ε * (‖T‖ * ‖v‖) :=
            mul_le_mul hu0d (T.le_opNorm v) (norm_nonneg _) hε0
        _ = ε * ‖T‖ := by rw [hv, mul_one]
    have h3 : inner ℝ u0 (T (v - v0)) ≤ ε * ‖T‖ := by
      refine (real_inner_le_norm _ _).trans ?_
      calc ‖u0‖ * ‖T (v - v0)‖ ≤ 1 * (‖T‖ * ε) :=
            mul_le_mul (hN1 u0 hu0) ((T.le_opNorm _).trans (mul_le_mul_of_nonneg_left hv0d (norm_nonneg _)))
              (norm_nonneg _) zero_le_one
        _ = ε * ‖T‖ := by ring
    linarith
  have hT : ‖T‖ ≤ t + 2 * ε * ‖T‖ :=
    T.opNorm_le_of_unit_norm (by have := norm_nonneg T; positivity) hunit
  have hTC : ‖T‖ ≤ t / (1 - 2 * ε) := by
    rw [le_div_iff₀ (by linarith)]
    linarith
  intro v
  set x : EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 v
  have h := T.le_opNorm x
  have hTx : ‖T x‖ ^ 2 = ∑ i, (∑ j, A i j * v j) ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    rfl
  have hx : ‖x‖ ^ 2 = ∑ j, v j ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
  rw [← hTx, ← hx, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (h.trans (mul_le_mul_of_nonneg_right hTC (norm_nonneg _))) 2

end TensorEngine.Programs.Stab
