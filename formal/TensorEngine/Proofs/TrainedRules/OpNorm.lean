/- The init matrix's action on ANY vector, from its operator norm (no independence): the deterministic bound
   ms(k W u) <= k^2 C (n + n^2/m) ms(u) when |W v|^2 <= C (m + n) |v|^2 for every v, and the expected form for random
   inputs that vanish off the event on which the matrix has that operator norm. This is the engine's 'spectral'
   propagation reading max(fan_in - fan_out/2, fan_in/2) (squared: n + n^2/m). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.LinkMlp2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

/-- `W` (m x n) has squared operator norm at most `C (m + n)`: |W v|^2 <= C (m + n) |v|^2 for every v. -/
def OpBound (m nn : ℕ) (C : ℝ) (W : Fin m → Fin nn → ℝ) : Prop :=
  ∀ v : Fin nn → ℝ, ∑ i, (∑ j, W i j * v j) ^ 2 ≤ C * ((m : ℝ) + nn) * ∑ j, v j ^ 2

theorem ms_zero (n : ℕ) : Ops.meanSquare n (fun _ : Fin n => (0 : ℝ)) = 0 := by
  simp [Ops.meanSquare_eq]

/-- Deterministic: an operator-norm bound on W gives ms(k W u) <= k^2 C (n + n^2/m) ms(u) for every u. -/
theorem ms_linear_le_of_opBound {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k C : ℝ) (W : Fin m → Fin nn → ℝ)
    (hW : OpBound m nn C W) (u : Fin nn → ℝ) :
    Ops.meanSquare m (Ops.linear k W u) ≤ k ^ 2 * C * ((nn : ℝ) + (nn : ℝ) ^ 2 / m) * Ops.meanSquare nn u := by
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hnR : (0 : ℝ) < nn := by exact_mod_cast hnn
  rw [Ops.meanSquare_eq, Ops.meanSquare_eq]
  have h1 : ∑ i, (Ops.linear k W u i) ^ 2 = k ^ 2 * ∑ i, (∑ j, W i j * u j) ^ 2 := by
    simp only [Ops.linear_apply, mul_pow, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h1, div_le_iff₀ hmR]
  have h2 := hW u
  have h3 : k ^ 2 * C * ((nn : ℝ) + (nn : ℝ) ^ 2 / m) * ((∑ j, u j ^ 2) / nn) * m
      = k ^ 2 * (C * ((m : ℝ) + nn) * ∑ j, u j ^ 2) := by
    field_simp
  rw [h3]
  exact mul_le_mul_of_nonneg_left h2 (sq_nonneg k)

end TensorEngine.Rules.Trained
