/- The part of `Proofs/RuleCheck/Delta4.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Proofs.RuleCheck.Delta2Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 1000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem upper_mul {q1 q2 : ℝ → ℝ} {e1 e2 : Exp} (h1 : Upper A r q1 e1) (h2 : Upper A r q2 e2) (n1 : Nonneg q1)
    (n2 : Nonneg q2) : Upper A r (fun N => q1 N * q2 N) (e1.add e2) :=
  upper_of_le_mul h1 h2 n1 n2 1 (fun N _ => by simp)

theorem upper_const_mul {q : ℝ → ℝ} {e : Exp} (h : Upper A r q e) (c : ℝ) (n : Nonneg q) :
    Upper A r (fun N => max c 0 * q N) e := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const h
  exact ⟨max c 0 * C, fun N hN => by
    have := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right c 0); simpa [mul_assoc] using this⟩

theorem nonneg_mul {q1 q2 : ℝ → ℝ} (n1 : Nonneg q1) (n2 : Nonneg q2) : Nonneg (fun N => q1 N * q2 N) :=
  fun N hN => mul_nonneg (n1 N hN) (n2 N hN)

theorem nonneg_const_mul {q : ℝ → ℝ} (c : ℝ) (n : Nonneg q) : Nonneg (fun N => max c 0 * q N) :=
  fun N hN => mul_nonneg (le_max_right c 0) (n N hN)

/-- Terms with the same real exponents bound alike. -/
theorem upperSum_congr {q : ℝ → ℝ} {ts ts' : List Exp} (h : UpperSum A r q ts)
    (hv : ts.map (val A r) = ts'.map (val A r)) : UpperSum A r q ts' := by
  obtain ⟨C, hC⟩ := h
  refine ⟨C, fun N hN => ?_⟩
  have : (ts'.map fun t => N ^ (2 * val A r t)) = (ts.map fun t => N ^ (2 * val A r t)) := by
    have h1 : (ts.map fun t => N ^ (2 * val A r t)) = (ts.map (val A r)).map (fun v => N ^ (2 * v)) := by
      simp [List.map_map, Function.comp_def]
    have h2 : (ts'.map fun t => N ^ (2 * val A r t)) = (ts'.map (val A r)).map (fun v => N ^ (2 * v)) := by
      simp [List.map_map, Function.comp_def]
    rw [h1, h2, hv]
  rw [this]; exact hC N hN

/-- The branch terms of the residual's delta: factor + depth gain + branch change, one per depth-sum term. -/
def branchTerms (k : Exp) (ods : List Exp) : Option Exp → List Exp
  | some b => ods.map fun g => (k.add g).add b
  | none => []

end TensorEngine.Rules
