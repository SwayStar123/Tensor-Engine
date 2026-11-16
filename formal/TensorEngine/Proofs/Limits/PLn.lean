/- Pseudo-Lipschitz functions on a seminormed group: |f x − f y| ≤ L (1 + ‖x‖ + ‖y‖)^p ‖x − y‖, their growth and
   continuity. At E = ℝ^k (sup norm) this is `Limits.PseudoLipschitz` by definition, whose lemmas derive from these. -/
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Positivity

noncomputable section

namespace TensorEngine.Limits

variable {E : Type*} [SeminormedAddCommGroup E]

/-- f is pseudo-Lipschitz of degree p: |f x − f y| ≤ L (1 + ‖x‖ + ‖y‖)^p ‖x − y‖. -/
def PLn (f : E → ℝ) (L : ℝ) (p : ℕ) : Prop := ∀ x y, |f x - f y| ≤ L * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖

variable {f : E → ℝ} {L : ℝ} {p : ℕ}

lemma PLn.abs (hf : PLn f L p) : PLn f |L| p := fun x y =>
  (hf x y).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity))
    (norm_nonneg _))

/-- Growth: |f x| ≤ (|f 0| + |L|) (1 + ‖x‖)^(p+1). -/
lemma PLn.growth (hf : PLn f L p) (x : E) : |f x| ≤ (|f 0| + |L|) * (1 + ‖x‖) ^ (p + 1) := by
  have h := hf.abs x 0
  simp only [norm_zero, add_zero, sub_zero] at h
  have h1 : (1 : ℝ) ≤ (1 + ‖x‖) ^ (p + 1) := one_le_pow₀ (by linarith [norm_nonneg x])
  have h2 : (1 + ‖x‖) ^ p * ‖x‖ ≤ (1 + ‖x‖) ^ (p + 1) := by
    rw [pow_succ]
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h3 : |f x - f 0| ≤ |L| * ((1 + ‖x‖) ^ p * ‖x‖) := by
    rw [← mul_assoc]
    exact h
  calc |f x| ≤ |f 0| + |f x - f 0| := by simpa using abs_add_le (f 0) (f x - f 0)
    _ ≤ |f 0| * (1 + ‖x‖) ^ (p + 1) + |L| * (1 + ‖x‖) ^ (p + 1) := by
        gcongr
        · exact le_mul_of_one_le_right (abs_nonneg _) h1
        · exact h3.trans (mul_le_mul_of_nonneg_left h2 (abs_nonneg L))
    _ = (|f 0| + |L|) * (1 + ‖x‖) ^ (p + 1) := by ring

lemma PLn.continuous (hf : PLn f L p) : Continuous f := by
  rw [Metric.continuous_iff]
  intro x ε hε
  set K : ℝ := |L| * (2 + 2 * ‖x‖) ^ p + 1
  have hK : 0 < K := by positivity
  refine ⟨min 1 (ε / K), lt_min one_pos (div_pos hε hK), fun y hy => ?_⟩
  rw [Real.dist_eq, dist_eq_norm] at *
  have h1 : ‖y - x‖ < 1 := hy.trans_le (min_le_left _ _)
  have h2 : ‖y - x‖ < ε / K := hy.trans_le (min_le_right _ _)
  have hn : ‖y‖ ≤ ‖x‖ + 1 := by
    have := norm_le_insert' y x
    linarith [norm_sub_rev y x]
  have hb : (1 + ‖y‖ + ‖x‖) ^ p ≤ (2 + 2 * ‖x‖) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
  have hK' : |L| * (2 + 2 * ‖x‖) ^ p ≤ K := by linarith
  calc |f y - f x| ≤ |L| * (1 + ‖y‖ + ‖x‖) ^ p * ‖y - x‖ := hf.abs y x
    _ ≤ |L| * (2 + 2 * ‖x‖) ^ p * ‖y - x‖ := by gcongr
    _ ≤ K * ‖y - x‖ := by gcongr
    _ < K * (ε / K) := by gcongr
    _ = ε := by field_simp

/-- Composition with a norm-nonincreasing additive map keeps pseudo-Lipschitz regularity. -/
lemma PLn.comp_hom {F : Type*} [SeminormedAddCommGroup F] (hf : PLn f L p) (A : F →+ E) (hA : ∀ x, ‖A x‖ ≤ ‖x‖) :
    PLn (fun x => f (A x)) |L| p := fun x y => by
  refine (hf.abs (A x) (A y)).trans ?_
  rw [← map_sub]
  gcongr
  · exact hA x
  · exact hA y
  · exact hA (x - y)

end TensorEngine.Limits
