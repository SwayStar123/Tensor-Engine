/- The Cholesky / Gram-Schmidt coefficient map `cholRec`: unfolding equations, measurability in the Gram
   matrix, and continuity in probability at a Gram matrix whose relevant pivots are nonzero (the only place
   where the nondegeneracy hypothesis enters). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Plumbing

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

lemma cholRec_diag_nonneg (Γ : ℕ → ℕ → ℝ) (k : ℕ) : 0 ≤ cholRec mat Γ k k := by
  rw [cholRec_diag]
  exact Real.sqrt_nonneg _

/-- `cholRec` is measurable in the Gram matrix. -/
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

/-- Continuity of `cholRec` in probability: if every Gram entry converges in probability, and every pivot
    of the same matrix before instruction k is nonzero in the limit, then row k of the Cholesky coefficients
    converges in probability to the row of the limit. -/
theorem cholRec_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) := by
  have key : ∀ a, a ≤ k → mat a = mat k →
      ∀ b, CvP μ (fun n ω => cholRec mat (Γ n ω) a b) (cholRec mat Γs a b) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro ha hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    rcases lt_trichotomy b a with hba | rfl | hab
    · by_cases hm : mat b = mat a
      · have hmb : mat b = mat k := hm.trans hma
        refine CvP.congr (fun n ω => (cholRec_lt_same mat (Γ n ω) hba hm).symm) ?_
        rw [cholRec_lt_same mat Γs hba hm]
        refine CvP.div (CvP.sub (hΓ a b) ?_) (iha b hba (by omega) hmb b) (hpiv b (by omega) hmb)
        refine CvP.finset_sum (X := fun (t : Fin b) n ω => if mat (t : ℕ) = mat a then
            cholRec mat (Γ n ω) b t * cholRec mat (Γ n ω) a t else 0)
          (a := fun (t : Fin b) => if mat (t : ℕ) = mat a then cholRec mat Γs b t * cholRec mat Γs a t else 0)
          Finset.univ fun t _ => ?_
        by_cases ht : mat (t : ℕ) = mat a
        · simp only [ht, ite_true]
          exact (iha b hba (by omega) hmb t).mul (ihb t t.isLt)
        · simp only [ht, ite_false]
          exact CvP.const 0
      · refine CvP.congr (fun n ω => (cholRec_lt_ne mat (Γ n ω) hba hm).symm) ?_
        rw [cholRec_lt_ne mat Γs hba hm]
        exact CvP.const 0
    · refine CvP.congr (fun n ω => (cholRec_diag mat (Γ n ω) b).symm) ?_
      rw [cholRec_diag mat Γs b]
      refine CvP.sqrt (CvP.sub (hΓ b b) ?_)
      refine CvP.finset_sum (X := fun (t : Fin b) n ω => if mat (t : ℕ) = mat b then
          cholRec mat (Γ n ω) b t ^ 2 else 0)
        (a := fun (t : Fin b) => if mat (t : ℕ) = mat b then cholRec mat Γs b t ^ 2 else 0)
        Finset.univ fun t _ => ?_
      by_cases ht : mat (t : ℕ) = mat b
      · simp only [ht, ite_true]
        exact (ihb t t.isLt).comp (fun x => x ^ 2) (continuous_pow 2).continuousAt
      · simp only [ht, ite_false]
        exact CvP.const 0
    · refine CvP.congr (fun n ω => (cholRec_gt mat (Γ n ω) hab).symm) ?_
      rw [cholRec_gt mat Γs hab]
      exact CvP.const 0
  exact key k le_rfl rfl

end TensorEngine.Programs
