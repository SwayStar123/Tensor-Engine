/- Proofs of the generated claim statements of area Sums (`TensorEngine/Generated/Sums.lean`, generated
   from `tensor_engine/claims/sums.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Sums.lean` checks they use no
   `sorry`. -/
import TensorEngine.Generated.Sums
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem sum_of_mean_plus_noise_scaling_holds : sum_of_mean_plus_noise_scaling := by
  intro N k μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem sum_of_mean_plus_noise_identity_holds : sum_of_mean_plus_noise_identity := by
  intro Ω _ _ K m s ξ hL2 hind hmean hvar
  have h := mean_plus_noise_weighted K (fun _ => 1) m s ξ hL2 hind hmean hvar
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one] at h
  simpa only [sumFin_eq_sum] using h

end TensorEngine
