/- The Cholesky / Gram-Schmidt coefficient map `cholRec`: unfolding equations and measurability in the Gram
   matrix. Its continuity in probability (`cholRec_cvp`, `cholRec_cvp_deg`) is in `Rate/Param.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M)

lemma cholRec_lt_same (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (h : s < k) (hm : mat s = mat k) :
    cholRec mat Γ k s = (Γ k s - ∑ t : Fin s, if mat t = mat k then cholRec mat Γ s t * cholRec mat Γ k t
      else 0) / cholRec mat Γ s s := by
  rw [cholRec, dif_pos h, if_pos hm]

lemma cholRec_lt_ne (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (h : s < k) (hm : mat s ≠ mat k) :
    cholRec mat Γ k s = 0 := by
  rw [cholRec, dif_pos h, if_neg hm]

lemma cholRec_diag (Γ : ℕ → ℕ → ℝ) (k : ℕ) :
    cholRec mat Γ k k = Real.sqrt (Γ k k - ∑ t : Fin k, if mat t = mat k then cholRec mat Γ k t ^ 2 else 0) := by
  rw [cholRec, dif_neg (lt_irrefl k), dif_pos rfl]

lemma cholRec_gt (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (h : k < s) : cholRec mat Γ k s = 0 := by
  rw [cholRec, dif_neg (by omega), dif_neg (by omega)]

lemma cholRec_eq_zero_of_ne (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (hm : mat s ≠ mat k) : cholRec mat Γ k s = 0 := by
  rcases lt_trichotomy s k with h | rfl | h
  · exact cholRec_lt_ne mat Γ h hm
  · exact absurd rfl hm
  · exact cholRec_gt mat Γ h

/-- `cholRec` depends on the class map only through which instructions share a class. -/
lemma cholRec_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t)
    (Γ : ℕ → ℕ → ℝ) : ∀ k s, cholRec c Γ k s = cholRec c' Γ k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · by_cases hm : c s = c k
    · rw [cholRec_lt_same c Γ h hm, cholRec_lt_same c' Γ h ((hc s k).1 hm), ihk s h s]
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      by_cases ht : c t = c k
      · rw [if_pos ht, if_pos ((hc t k).1 ht), ihk s h t, ihs t t.isLt]
      · rw [if_neg ht, if_neg (fun h' => ht ((hc t k).2 h'))]
    · rw [cholRec_lt_ne c Γ h hm, cholRec_lt_ne c' Γ h (fun h' => hm ((hc s k).2 h'))]
  · rw [cholRec_diag, cholRec_diag]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : c t = c s
    · rw [if_pos ht, if_pos ((hc t s).1 ht), ihs t t.isLt]
    · rw [if_neg ht, if_neg (fun h' => ht ((hc t s).2 h'))]
  · rw [cholRec_gt c Γ h, cholRec_gt c' Γ h]

variable {N : ℕ} {c : ℕ → Fin N} {Γ : ℕ → ℕ → ℝ} in
/-- A zero pivot zeroes its column. -/
lemma cholRec_of_pivot_zero {s : ℕ} (h0 : cholRec c Γ s s = 0) (a : ℕ) : cholRec c Γ a s = 0 := by
  rcases lt_trichotomy s a with h | rfl | h
  · by_cases hm : c s = c a
    · rw [cholRec_lt_same c Γ h hm, h0, div_zero]
    · exact cholRec_lt_ne c Γ h hm
  · exact h0
  · exact cholRec_gt c Γ h

/-- A row of the Gram matrix that vanishes leaves a zero pivot. -/
theorem cholRec_row_zero {N : ℕ} (c : ℕ → Fin N) (Γ : ℕ → ℕ → ℝ) (k : ℕ) (h : ∀ t, Γ k t = 0) :
    cholRec c Γ k k = 0 := by
  have hl : ∀ s < k, cholRec c Γ k s = 0 := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
    intro hsk
    by_cases hm : c s = c k
    · rw [cholRec_lt_same c Γ hsk hm, h s, Finset.sum_eq_zero fun t _ => by
        simp [ih t t.isLt (t.isLt.trans hsk)]]
      simp
    · exact cholRec_lt_ne c Γ hsk hm
  rw [cholRec_diag, h k, Finset.sum_eq_zero fun t _ => by simp [hl t t.isLt]]
  simp

theorem measurable_cholRec {Ω : Type*} [MeasurableSpace Ω] {Γ : Ω → ℕ → ℕ → ℝ}
    (hΓ : ∀ a b, Measurable fun ω => Γ ω a b) : ∀ k s, Measurable fun ω => cholRec mat (Γ ω) k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · by_cases hm : mat s = mat k
    · simp_rw [cholRec_lt_same mat _ h hm]
      refine ((hΓ k s).sub (Finset.measurable_sum _ fun t _ => ?_)).div (ihk s h s)
      by_cases ht : mat (t : ℕ) = mat k
      · simp only [ht, ite_true]
        exact (ihk s h t).mul (ihs t (t.isLt))
      · simp only [ht, ite_false]
        exact measurable_const
    · simp_rw [cholRec_lt_ne mat _ h hm]
      exact measurable_const
  · simp_rw [cholRec_diag]
    refine ((hΓ s s).sub (Finset.measurable_sum _ fun t _ => ?_)).sqrt
    by_cases ht : mat (t : ℕ) = mat s
    · simp only [ht, ite_true]
      exact (ihs t t.isLt).pow_const 2
    · simp only [ht, ite_false]
      exact measurable_const
  · simp_rw [cholRec_gt mat _ h]
    exact measurable_const

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma limStage_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t) :
    ∀ k, limStage c σ φ k = limStage c' σ φ k
  | 0 => funext fun a => a.elim0
  | k + 1 => by
      funext a t
      simp only [limStage, limStage_classmap c c' hc k, cholRec_classmap c c' hc]

end TensorEngine.Programs
