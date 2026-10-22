import TensorEngine.Generated.AttnBall
import TensorEngine.Proofs.Positivity.Attention

namespace TensorEngine

open Ops

theorem attention_value_backward_energy_identity_holds : attention_value_backward_energy_identity := by
  intro T d q z u
  let K : ℝ := ((q : ℕ) : ℝ) + 1
  have hsum : ∑ j, causalSoftmaxRow q z j = 1 := causalSoftmaxRow_sum q z
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun j : Fin T => if j ≤ q then (1 : ℝ) else 0) (causalSoftmaxRow q z)
  have hKreal : (0 : ℝ) < K := by positivity
  have hones : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) ^ 2 = K := by
    unfold K
    rw [← sum_ite_le_one q]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs <;> norm_num
  have hweighted : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) * causalSoftmaxRow q z j = 1 := by
    refine (Finset.sum_congr rfl fun j _ => ?_).trans hsum
    split_ifs with hj
    · ring
    · rw [causalSoftmaxRow_masked q z j hj]
      ring
  rw [hones, hweighted, one_pow] at hcs
  simp_rw [attendBackV, sumFin_eq_sum, Fin.sum_univ_one]
  rw [Finset.sum_comm]
  have hfactor : (∑ c, ∑ j, (u c * causalSoftmaxRow q z j) ^ 2)
      = (∑ j, causalSoftmaxRow q z j ^ 2) * ∑ c, u c ^ 2 := by
    simp_rw [mul_pow]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_mul]
    ring_nf
  rw [hfactor]
  have hp : 1 / K ≤ ∑ j, causalSoftmaxRow q z j ^ 2 := by
    rw [div_le_iff₀ hKreal]
    nlinarith
  have hu : 0 ≤ ∑ c, u c ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  simpa [K, div_eq_mul_inv, mul_comm] using mul_le_mul_of_nonneg_right hp hu

theorem attention_single_key_zero_identity_holds : attention_single_key_zero_identity := by
  intro z a j
  have hp : causalSoftmaxRow (Fin.last 0) z 0 = 1 := by
    have h := causalSoftmaxRow_sum (Fin.last 0) z
    simpa using h
  have hj : j = 0 := Subsingleton.elim _ _
  subst j
  rw [causalSoftmaxBackRow, hp]
  rw [sumFin_eq_sum, Fin.sum_univ_one, hp]
  ring

theorem attention_one_dim_norm_vjp_zero_identity_holds : attention_one_dim_norm_vjp_zero_identity := by
  intro g dy x hx
  rw [rmsnormGainVjp, rmsnormVjp_apply, meanSquare_eq]
  simp only [Fin.sum_univ_one, Nat.cast_one, div_one, add_zero]
  have hs : Real.sqrt (x 0 ^ 2) = |x 0| := Real.sqrt_sq_eq_abs _
  rw [hs]
  have ha : |x 0| ≠ 0 := abs_ne_zero.mpr hx
  field_simp
  ring_nf
  rw [sq_abs]
  ring

end TensorEngine
