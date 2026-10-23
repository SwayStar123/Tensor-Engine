/- The attention weights as a causal softmax (round 4): a probability row for ANY scores, and, under spread attention
   (scores within 2M on the attended keys, T ≤ c (q + 1)), the product bound `p2` of `AttendReal` discharged
   deterministically: ms(P) ≤ e^(4M) |c| / T² for every draw (claims.SOFTMAX_UNIFORM_INIT) while E ms(P) ≥ 1 / T²
   (Cauchy–Schwarz, `ms_prob_ge`), so E[ms(P) Y] ≤ e^(4M) |c| E ms(P) E Y for every nonnegative integrable Y with no
   independence between the weights and Y. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.Attend
import TensorEngine.Proofs.RuleCheck.Link4Claims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

/-- The causal softmax row, for any scores, is a probability row. -/
theorem causalSoftmaxRow_prob {T : ℕ} (q : Fin T) (s : Fin T → ℝ) :
    (∀ k, 0 ≤ Ops.causalSoftmaxRow q s k) ∧ ∑ k, Ops.causalSoftmaxRow q s k = 1 :=
  ⟨fun k => (softmax_uniform_init_identity_holds.2.1 T q s k).1, Ops.causalSoftmaxRow_sum q s⟩

section Spread

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- **The weights' product bound from spread attention**: for any nonnegative integrable Y,
    E[ms(P) Y] ≤ e^(4M) |c| · E ms(P) · E Y, no independence needed. -/
theorem prodBound_softmax_of_spread {T : ℕ} (hT : 0 < T) (q : Fin T) (s : Ω → Fin T → ℝ) (M c : ℝ)
    (hM : ∀ ω j k, j ≤ q → k ≤ q → s ω j - s ω k ≤ 2 * M) (hc : (T : ℝ) ≤ c * (((q : ℕ) : ℝ) + 1))
    (hmeas : AEStronglyMeasurable (fun ω => Ops.meanSquare T (Ops.causalSoftmaxRow q (s ω))) volume)
    {Y : Ω → ℝ} (hY : Integrable Y) (hY0 : ∀ ω, 0 ≤ Y ω) :
    ProdBound (fun ω => Ops.meanSquare T (Ops.causalSoftmaxRow q (s ω))) Y (Real.exp (4 * M) * |c|) := by
  have hT' : (0 : ℝ) < T := by exact_mod_cast hT
  have hb : 0 < 1 / (T : ℝ) ^ 2 := by positivity
  have hB := prodBound_of_le_const hmeas (fun ω => Ops.meanSquare_nonneg _ _) hY hY0
    (Real.exp (4 * M) * |c| / (T : ℝ) ^ 2) (1 / (T : ℝ) ^ 2) hb
    (fun ω => by
      rw [le_div_iff₀ (by positivity)]
      have := softmax_row_ms_le q (s ω) M c (hM ω) hc
      linarith)
    (by
      have := integral_mono (integrable_const (μ := (volume : Measure Ω)) (1 / (T : ℝ) ^ 2)) (f := fun _ => 1 / (T : ℝ) ^ 2)
        (g := fun ω => Ops.meanSquare T (Ops.causalSoftmaxRow q (s ω)))
        (Integrable.mono' (integrable_const (μ := (volume : Measure Ω)) (1 : ℝ)) hmeas (ae_of_all _ fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (Ops.meanSquare_nonneg _ _)]
          have hP0 := (causalSoftmaxRow_prob q (s ω)).1
          have hP1 := (causalSoftmaxRow_prob q (s ω)).2
          rw [Ops.meanSquare_eq, div_le_one hT']
          have h2 : ∑ k, Ops.causalSoftmaxRow q (s ω) k ^ 2 ≤ ∑ k, Ops.causalSoftmaxRow q (s ω) k :=
            Finset.sum_le_sum fun k _ => by
              have := prob_le_one _ hP0 hP1 k
              nlinarith [hP0 k]
          have h3 : (1 : ℝ) ≤ T := by exact_mod_cast hT
          linarith))
        fun ω => ms_prob_ge hT _ (Ops.causalSoftmaxRow_sum q (s ω))
      simpa using this)
  have hK : Real.exp (4 * M) * |c| / (T : ℝ) ^ 2 / (1 / (T : ℝ) ^ 2) = Real.exp (4 * M) * |c| := by
    field_simp
  rwa [hK] at hB

end Spread

end TensorEngine.Rules.Bundles
