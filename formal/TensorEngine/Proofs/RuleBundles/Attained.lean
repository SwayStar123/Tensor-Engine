/- Sharpness of the coherent bounds (round 4): the Cauchy–Schwarz bound of `attend_ms_le` is attained by uniform weights
   on identical values, and the coherent depth sum `ms_sum_le` by identical blocks. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.Residual
import TensorEngine.Proofs.RuleBundles.Attend

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

namespace TensorEngine.Rules.Bundles

open Exp Claims

theorem attend_uniform_attained {T d : ℕ} (hT : 0 < T) (v : Fin d → ℝ) :
    Ops.meanSquare d (fun j => Ops.attend (fun _ : Fin T => 1 / (T : ℝ)) fun _ => v j)
      = (T : ℝ) ^ 2 * Ops.meanSquare T (fun _ : Fin T => 1 / (T : ℝ)) * avgMs (fun _ : Fin T => v) := by
  have hT' : (0 : ℝ) < T := by exact_mod_cast hT
  have e : ∀ j, Ops.attend (fun _ : Fin T => 1 / (T : ℝ)) (fun _ => v j) = v j := fun j => by
    simp [Ops.attend, Ops.sumFin_eq_sum]
    field_simp
  simp only [e, avgMs, Ops.meanSquare_eq]
  simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  field_simp

theorem ms_sum_attained {n M : ℕ} (x : Fin n → ℝ) :
    Ops.meanSquare n (fun i => ∑ _m : Fin M, x i) = (M : ℝ) * ∑ _m : Fin M, Ops.meanSquare n x := by
  simp only [Ops.meanSquare_eq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : ∀ i, ((M : ℝ) * x i) ^ 2 = (M : ℝ) ^ 2 * x i ^ 2 := fun i => by ring
  simp only [this, ← Finset.mul_sum]
  ring

end TensorEngine.Rules.Bundles
