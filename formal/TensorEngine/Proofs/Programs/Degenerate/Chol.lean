/- Degenerate programs (round 3): continuity in probability of the Cholesky / Gram-Schmidt coefficients `cholRec`
   when some limit pivots are ZERO. `cholRec_cvp` (Programs/Chol.lean) needs every pivot that a later row divides by
   to be nonzero in the limit. Here a pivot may be zero in the limit provided the empirical pivot is zero with
   probability → 1 (rank stability, in probability): then both the empirical and the limit quotients are x / 0 = 0
   on the good event (Lean's division by zero), so the coefficients still converge. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Chol

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs

section CvPZero

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A quotient whose denominator vanishes with probability → 1 converges in probability to a / 0 = 0. -/
lemma CvP.div_of_den_zero {X Y : ∀ n, Ω n → ℝ} (hY : Tendsto (fun n => μ n {ω | Y n ω ≠ 0}) atTop (𝓝 0))
    (a : ℝ) : CvP μ (fun n ω => X n ω / Y n ω) (a / 0) := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hY
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => measure_mono fun ω hω => ?_)
  simp only [Set.mem_setOf_eq, div_zero, sub_zero] at hω ⊢
  intro h0
  rw [h0, div_zero, abs_zero] at hω
  exact absurd hω (not_le.mpr hε)

/-- An inverse of a quantity that vanishes with probability → 1 converges in probability to 0⁻¹ = 0. -/
lemma CvP.inv_of_zero {Y : ∀ n, Ω n → ℝ} (hY : Tendsto (fun n => μ n {ω | Y n ω ≠ 0}) atTop (𝓝 0)) :
    CvP μ (fun n ω => (Y n ω)⁻¹) (0 : ℝ)⁻¹ := by
  have h := CvP.div_of_den_zero (μ := μ) (X := fun _ _ => (1 : ℝ)) hY 1
  simp only [one_div] at h
  exact h

/-- A variable that converges in probability to c and vanishes with probability → 1 has c = 0 (probability
    measures). -/
lemma CvP.lim_eq_zero_of_zero [∀ n, IsProbabilityMeasure (μ n)] {Y : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ Y c)
    (hY : Tendsto (fun n => μ n {ω | Y n ω ≠ 0}) atTop (𝓝 0)) : c = 0 := by
  by_contra hc
  have hε : 0 < |c| := abs_pos.2 hc
  have hsum := (h |c| hε).add hY
  rw [add_zero] at hsum
  have hle : ∀ n, (1 : ENNReal) ≤ μ n {ω | |c| ≤ |Y n ω - c|} + μ n {ω | Y n ω ≠ 0} := by
    intro n
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ μ n ({ω | |c| ≤ |Y n ω - c|} ∪ {ω | Y n ω ≠ 0}) := by
          refine measure_mono fun ω _ => ?_
          by_cases h0 : Y n ω = 0
          · left
            simp [h0]
          · right
            exact h0
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto hsum (Eventually.of_forall hle)
  exact absurd this (by norm_num)

end CvPZero

variable {M : ℕ} (mat : ℕ → Fin M)

/-- **Continuity of `cholRec` in probability, zero pivots allowed.** If every Gram entry converges in probability,
    and every pivot of the same matrix before instruction k is either nonzero in the limit or zero with probability
    → 1 at finite n, then row k of the Cholesky coefficients converges in probability to the row of the limit. -/
theorem cholRec_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)]
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0 ∨
      Tendsto (fun n => μ n {ω | cholRec mat (Γ n ω) u u ≠ 0}) atTop (𝓝 0)) :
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
        by_cases h0 : cholRec mat Γs b b = 0
        · rcases hpiv b (by omega) hmb with hne | hz
          · exact absurd h0 hne
          · rw [h0]
            exact CvP.div_of_den_zero hz _
        refine CvP.div (CvP.sub (hΓ a b) ?_) (iha b hba (by omega) hmb b) h0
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

/-- The inverse pivot (the λ of a use whose matrix is used again) converges in probability when the pivot is
    nonzero in the limit or zero with probability → 1 (then both sides are 0⁻¹ = 0). -/
theorem inv_pivot_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {P : ∀ n, Ω n → ℝ} {p : ℝ} (hP : CvP μ P p)
    (h : p ≠ 0 ∨ Tendsto (fun n => μ n {ω | P n ω ≠ 0}) atTop (𝓝 0)) :
    CvP μ (fun n ω => (P n ω)⁻¹) p⁻¹ := by
  by_cases h0 : p = 0
  · rcases h with hne | hz
    · exact absurd h0 hne
    · rw [h0]
      exact CvP.inv_of_zero hz
  · exact hP.comp (fun x => x⁻¹) (continuousAt_inv₀ h0)

end TensorEngine.Programs
