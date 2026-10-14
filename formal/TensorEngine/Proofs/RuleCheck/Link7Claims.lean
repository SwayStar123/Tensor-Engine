/- The part of `Proofs/RuleCheck/Link7.lean` with the results that use proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.RuleCheck.Link7

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The init part's propagation action, from claims.LINEAR_INIT_FORWARD: when the change v is independent of each row
    of W0 (independent propagation; rows with orthogonal entries of second moment sd², in L²), E ms(k W0 v) =
    k² sd² n E ms v, i.e. the action bound with P = n (fan_in) and Ka = 1. -/
theorem propAction_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (m nn : ℝ → ℕ) (kf sd : ℝ → ℝ)
    (W0 : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (V : ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (hm : (0 : ℝ) < m N)
    (hn : (0 : ℝ) < nn N) (hW2 : ∀ i j, MemLp (W0 N i j) 2) (hV2 : ∀ j, MemLp (fun ω => V N ω j) 2)
    (horth : ∀ i j j', j ≠ j' → ∫ ω, W0 N i j ω * W0 N i j' ω = 0) (hsd : ∀ i j, ∫ ω, (W0 N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => W0 N i j ω) (fun ω j => V N ω j)) :
    EQ Ω m (linRV m nn kf (fun N ω i j => W0 N i j ω) V) N
      ≤ 1 * (kf N ^ 2 * sd N ^ 2 * (nn N : ℝ) * EQ Ω nn V N) := by
  have := EQ_linear_init m nn kf sd W0 V N hm hn hW2 hV2 horth hsd hind
  unfold linRV
  rw [this]; ring_nf; exact le_rfl

end TensorEngine.Rules
