/- Sizes as Θ-bounds. A size is an `ℝ → ℕ`, so it cannot equal c N^v on every real N ≥ 1 unless v = 0; the hypotheses
   here read a size n(N) with exponent e as c1 N^(val e) <= n(N) <= c2 N^(val e) for N >= 1 (`ThetaSize`). A witness for
   any v >= 0 is n(N) = ⌈N^v⌉ (`thetaSize_ceil`). -/
import TensorEngine.Proofs.RuleCheck.LinkMlp2
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

/-- The size n has exponent e: n(N) = Θ(N^(val e)) for N ≥ 1. This IS `Rules.SizeTheta` (Proofs/RuleCheck/Sizes.lean);
    the name is kept for the projections below. -/
abbrev ThetaSize (A : Finset String) (r : String → ℝ) (n : ℝ → ℕ) (e : Exp) : Prop := SizeTheta A r n e

theorem ThetaSize.pos {n : ℝ → ℕ} {e : Exp} (h : ThetaSize A r n e) {N : ℝ} (hN : 1 ≤ N) : (0 : ℝ) < n N := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  exact lt_of_lt_of_le (mul_pos hc1 (Real.rpow_pos_of_pos (by linarith) _)) (h N hN).1

theorem ThetaSize.pos_nat {n : ℝ → ℕ} {e : Exp} (h : ThetaSize A r n e) {N : ℝ} (hN : 1 ≤ N) : 0 < n N := by
  exact_mod_cast h.pos hN

theorem ThetaSize.upper {n : ℝ → ℕ} {e : Exp} (h : ThetaSize A r n e) :
    ∃ c2 : ℝ, 0 < c2 ∧ ∀ N : ℝ, 1 ≤ N → (n N : ℝ) ≤ c2 * N ^ val A r e := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  exact ⟨c2, hc2, fun N hN => (h N hN).2⟩

theorem ThetaSize.lower {n : ℝ → ℕ} {e : Exp} (h : ThetaSize A r n e) :
    ∃ c1 : ℝ, 0 < c1 ∧ ∀ N : ℝ, 1 ≤ N → c1 * N ^ val A r e ≤ (n N : ℝ) := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  exact ⟨c1, hc1, fun N hN => (h N hN).1⟩

/-- A witness: n(N) = ⌈N^v⌉ is Θ(N^v) for every exponent v >= 0 (the exponent of a size along a ray is >= 0). -/
theorem thetaSize_ceil {e : Exp} (hv : 0 ≤ val A r e) : ThetaSize A r (fun N => ⌈N ^ val A r e⌉₊) e := by
  refine ⟨1, 2, one_pos, two_pos, fun N hN => ⟨?_, ?_⟩⟩
  · rw [one_mul]; exact Nat.le_ceil _
  · have h1 : (1 : ℝ) ≤ N ^ val A r e := Real.one_le_rpow hN hv
    have := Nat.ceil_lt_add_one (Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) (val A r e))
    linarith

end TensorEngine.Rules.Trained
