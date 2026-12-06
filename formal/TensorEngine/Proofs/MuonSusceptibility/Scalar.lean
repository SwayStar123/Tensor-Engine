import TensorEngine.Generated.MuonSusceptibility

open Finset Polynomial
open TensorEngine.MuonSusceptibility

namespace TensorEngine.MuonSusceptibility

theorem gramQ_eval {A : Type*} [Ring A] [Algebra ℝ A] (x : A) :
    aeval x gramQ = (Ops.nsA : ℝ) • (1 : A) + (Ops.nsB : ℝ) • x + (Ops.nsC : ℝ) • x ^ 2 := by
  simp [gramQ, Algebra.smul_def]

theorem gramQ_bound (u : ℝ) : 3 / 5 ≤ aeval u gramQ := by
  rw [gramQ_eval]
  norm_num [Ops.nsA, Ops.nsB, Ops.nsC, smul_eq_mul]
  nlinarith only [sq_nonneg (u - 23875 / 20315)]

theorem quotient_bound (t : ℝ) : 3 / 5 ≤ quotient t := by
  convert gramQ_bound (t ^ 2) using 1
  rw [gramQ_eval]
  simp only [quotient, smul_eq_mul, mul_one]
  ring

theorem quintic_iterate (k : ℕ) (t : ℝ) :
    quintic^[k] t = t * ∏ j ∈ range k, quotient (quintic^[j] t) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', quintic, prod_range_succ, ← mul_assoc, ← ih]

theorem gramFactor_pos (k : ℕ) (u : ℝ) : 0 < aeval u (gramFactor k) := by
  induction k with
  | zero => simp [gramFactor]
  | succ k ih =>
    rw [gramFactor, map_mul, aeval_comp]
    exact mul_pos ih (lt_of_lt_of_le (by norm_num) (gramQ_bound _))

end TensorEngine.MuonSusceptibility

namespace TensorEngine

theorem ns_quintic_positive_identity_holds : ns_quintic_positive_identity :=
  ⟨quotient_bound, quintic_iterate, fun k t ht => by
    rw [quintic_iterate, mul_comm t, mul_div_cancel_right₀ _ ht]
    exact prod_pos fun j _ => lt_of_lt_of_le (by norm_num) (quotient_bound _)⟩

end TensorEngine
