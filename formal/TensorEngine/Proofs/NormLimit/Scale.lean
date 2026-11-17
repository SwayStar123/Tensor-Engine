/- The norm's scale function `sN` (`ScaleFn.lean`) at the program's moments (the moments μ_t = ms(act(h1_t)) are
   nonnegative, so s(μ_t) = 1/sqrt(μ_t + ε)). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Exec
import TensorEngine.Proofs.NormLimit.ScaleFn

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Scale

variable (act dact dl : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

lemma MoN_mu_nonneg {t : ℕ} (htT : t ≤ T) :
    0 ≤ MoN act dact dl (sN ε) η γ T Ws (muI T t) := by
  rw [MoN_mu act dact dl (sN ε) η γ T Ws htT]
  exact div_nonneg (Finset.sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)

/-- The scale hypothesis of the executed identity holds for s = sN ε, at every width and weight. -/
lemma scaleOK_sN : ScaleOK act dact dl (sN ε) ε η γ T Ws := fun t htT =>
  sN_of_nonneg ε (MoN_mu_nonneg act dact dl ε η γ T Ws htT)

end Scale

end TensorEngine.Programs.NormNet
