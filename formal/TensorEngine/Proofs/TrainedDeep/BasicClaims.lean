/- The part of `Proofs/TrainedDeep/Basic.lean` with the results that use proven claims. -/
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Ops
import TensorEngine.OpsReal
import TensorEngine.Proofs.NormLip
import TensorEngine.Proofs.TrainedDeep.Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules.TrainedDeep

open Finset

/-! ### the executed ops -/

/-- Squared change of one real RMSNorm group is at most `1 / eps` times the squared input RMS change.
    Positive epsilon keeps every divisor positive at init and in training, including at zero input.
    Equal-RMS opposite nonzero inputs approaching zero make the cap sharp. -/
theorem ms_rmsnorm_change (n : ℕ) (eps : ℝ) (heps : 0 < eps) (x d : Fin n → ℝ) :
    ms n (fun i => Ops.rmsnorm eps (fun j => x j + d j) i - Ops.rmsnorm eps x i) ≤ 1 / eps * ms n d := by
  let u : Fin n → ℝ := fun i => x i + d i
  have hu : eps ≤ Ops.meanSquare n u + eps := le_add_of_nonneg_left (Ops.meanSquare_nonneg n u)
  have hx : eps ≤ Ops.meanSquare n x + eps := le_add_of_nonneg_left (Ops.meanSquare_nonneg n x)
  have h := rmsnorm_change_le_endpoint_product n eps heps.le u x (heps.trans_le hu) (heps.trans_le hx)
  have e : (fun i => u i - x i) = d := by funext i; dsimp [u]; ring
  rw [e] at h
  have hf : eps ≤ Real.sqrt (Ops.meanSquare n u + eps) * Real.sqrt (Ops.meanSquare n x + eps) := by
    calc eps = Real.sqrt eps * Real.sqrt eps := (Real.mul_self_sqrt heps.le).symm
      _ ≤ _ := mul_le_mul (Real.sqrt_le_sqrt hu) (Real.sqrt_le_sqrt hx) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  calc
    _ ≤ _ := h
    _ ≤ Ops.meanSquare n d / eps := div_le_div_of_nonneg_left (Ops.meanSquare_nonneg n d) heps hf
    _ = _ := by simp only [ms]; ring

/-- The sharp squared RMS change bound weakened to the trained proofs' `4 / eps` envelope.
    Positive epsilon gives a positive real divisor at init and in training, even for zero groups.
    A nonzero constant change from zero in a nonempty group gives a nonzero output change. -/
theorem ms_rmsnorm_change_four (n : ℕ) (eps : ℝ) (heps : 0 < eps) (x d : Fin n → ℝ) :
    ms n (fun i => Ops.rmsnorm eps (fun j => x j + d j) i - Ops.rmsnorm eps x i) ≤ 4 / eps * ms n d :=
  (ms_rmsnorm_change n eps heps x d).trans
    (mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right (show (1 : ℝ) ≤ 4 by norm_num) heps.le) (ms_nonneg n d))

end TensorEngine.Rules.TrainedDeep
