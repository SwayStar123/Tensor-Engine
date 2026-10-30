/- The infinite-width limit of T executed μP Adam steps of the relu MLP WITH momentum (0 ≤ β₁ < 1): the no-atom
   hypothesis of `relu_adam_limit` on the limit first-layer pre-activations h1*_r is a theorem for every
   0 ≤ β₁ < 1 (`relu_null_h1_mom`, from `null_h1_mom` and the nonzero pivots of the transposed uses), so the limit
   holds with no hypothesis beyond the hyperparameter ranges (`relu_adam_limit_momentum`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.Final
import TensorEngine.Proofs.AdamRelu.NullMom

open MeasureTheory ProbabilityTheory

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp

section Momentum

variable {dl : ℝ → ℝ} {η β₁ β₂ ε : ℝ}
variable (hdl : GenX.Lip dl) (hne : ∀ f, dl f ≠ 0) (hη : η ≠ 0) (hβ0 : 0 ≤ β₁) (hβ1 : β₁ < 1)
  (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (T : ℕ)

include hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε

/-- **No atom at 0 for the limit pre-activation h1*_r with momentum** (0 ≤ β₁ < 1). -/
theorem relu_null_h1_mom {s : ℕ} (hs : s ≤ T) :
    stdPi (K T) {ξ | h1 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) s = 0} = 0 := by
  have H0 := relu_H0 (η := η) (β₁ := β₁) hdl hβ₂ hβ₂' hε T
  exact null_h1_mom H0 hβ0 hβ1 hη (fun t ht => (relu_piv_all H0 hη hβ0 hβ1 hne t ht).2) s hs

/-- **The infinite-width limit of T executed μP Adam steps of the relu MLP, any 0 ≤ β₁ < 1**: no hypothesis on
    the limit. -/
theorem relu_adam_limit_momentum : ReluConcl dl η β₁ β₂ ε T :=
  relu_adam_limit hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T fun _ hr =>
    relu_null_h1_mom hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T hr.le

end Momentum

end TensorEngine.Programs.AdamRelu
