/- The discrete Grönwall inequality with per-step coefficients, shared by the rule model (`streamClaims_of_blocks`) and
   the DepthRay stability bounds (`gronwall_var`). -/
import Mathlib.Analysis.SpecialFunctions.Exp

namespace TensorEngine.Rules

/-- **Discrete Grönwall.** -/
theorem gronwall_discrete (a c b : ℕ → ℝ) (n : ℕ) (hc : ∀ l, 0 ≤ c l) (hb : ∀ l, 0 ≤ b l) (ha : 0 ≤ a 0)
    (h : ∀ l < n, a (l + 1) ≤ (1 + c l) * a l + b l) :
    ∀ m ≤ n, a m ≤ Real.exp (∑ l ∈ Finset.range m, c l) * (a 0 + ∑ l ∈ Finset.range m, b l) := by
  intro m
  induction m with
  | zero => intro _; simp
  | succ m ih =>
    intro hm
    have ih' := ih (by omega)
    have hB : 0 ≤ a 0 + ∑ l ∈ Finset.range m, b l := add_nonneg ha (Finset.sum_nonneg fun l _ => hb l)
    have hE : 0 ≤ Real.exp (∑ l ∈ Finset.range m, c l) := (Real.exp_pos _).le
    have hS1 : 1 ≤ Real.exp (∑ l ∈ Finset.range (m + 1), c l) :=
      Real.one_le_exp (Finset.sum_nonneg fun l _ => hc l)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Real.exp_add]
    rw [Finset.sum_range_succ, Real.exp_add] at hS1
    have h1 : (1 + c m) * a m ≤ Real.exp (c m) * (Real.exp (∑ l ∈ Finset.range m, c l) *
        (a 0 + ∑ l ∈ Finset.range m, b l)) := by
      calc (1 + c m) * a m ≤ (1 + c m) * (Real.exp (∑ l ∈ Finset.range m, c l) *
            (a 0 + ∑ l ∈ Finset.range m, b l)) := mul_le_mul_of_nonneg_left ih' (by linarith [hc m])
        _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith [Real.add_one_le_exp (c m)]) (mul_nonneg hE hB)
    have h2 : b m ≤ Real.exp (∑ l ∈ Finset.range m, c l) * Real.exp (c m) * b m :=
      le_mul_of_one_le_left (hb m) hS1
    calc a (m + 1) ≤ (1 + c m) * a m + b m := h m (by omega)
      _ ≤ _ := by nlinarith [h1, h2]

end TensorEngine.Rules
