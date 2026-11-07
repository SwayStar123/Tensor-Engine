import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.HyperFeedback.Expansion

open scoped Interval

namespace TensorEngine.HyperFeedback

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]

/-- Integrating a continuous family of linear maps produces the secant operator for that summand. -/
noncomputable def secantOperator (P : ℝ → E →L[ℝ] E) : E →L[ℝ] E :=
  ∫ t in (0 : ℝ)..1, P t

/-- Splitting the derivative along a segment gives the exact transport-plus-feedback recurrence. -/
theorem exact_secant_recurrence (F : E → E) (x Δ : E) (P Q : ℝ → E →L[ℝ] E)
    (hP : Continuous P) (hQ : Continuous Q)
    (hderiv : ∀ t : ℝ, HasDerivAt (fun u : ℝ => F (x + u • Δ)) ((P t + Q t) Δ) t) :
    F (x + Δ) - F x = secantOperator P Δ + secantOperator Q Δ := by
  have hPQ : Continuous (fun t => (P t + Q t) Δ) :=
    (ContinuousLinearMap.apply ℝ E Δ).continuous.comp (hP.add hQ)
  have hftc := intervalIntegral.integral_deriv_eq_sub'
    (a := (0 : ℝ)) (b := 1)
    (fun u : ℝ => F (x + u • Δ))
    (f' := fun t => (P t + Q t) Δ)
    (funext fun t => (hderiv t).deriv)
    (fun t ht => (hderiv t).differentiableAt)
    hPQ.continuousOn
  rw [show x + (1 : ℝ) • Δ = x + Δ by simp, show x + (0 : ℝ) • Δ = x by simp] at hftc
  rw [← hftc]
  have hPi : IntervalIntegrable P MeasureTheory.volume 0 1 := hP.intervalIntegrable 0 1
  have hQi : IntervalIntegrable Q MeasureTheory.volume 0 1 := hQ.intervalIntegrable 0 1
  simp only [secantOperator]
  rw [ContinuousLinearMap.intervalIntegral_apply hPi]
  rw [ContinuousLinearMap.intervalIntegral_apply hQi]
  simp only [add_apply]
  have hpapp : Continuous (fun t => P t Δ) :=
    (ContinuousLinearMap.apply ℝ E Δ).continuous.comp hP
  have hqapp : Continuous (fun t => Q t Δ) :=
    (ContinuousLinearMap.apply ℝ E Δ).continuous.comp hQ
  exact intervalIntegral.integral_add (hpapp.intervalIntegrable 0 1)
    (hqapp.intervalIntegrable 0 1)

omit [CompleteSpace E] in
/-- The secant operator's norm is at most a bound on the family's norms over `[0, 1]`. -/
theorem norm_secantOperator_le (P : ℝ → E →L[ℝ] E) {C : ℝ} (hC : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖P t‖ ≤ C) :
    ‖secantOperator P‖ ≤ C := by
  have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := 1) (f := P) fun t ht =>
    hC t (Set.Ioc_subset_Icc_self (by simpa [Set.uIoc_of_le zero_le_one] using ht))
  simpa [secantOperator] using h

/-- The supremum of the family's norms over `[0, 1]`. -/
noncomputable def segmentSup (P : ℝ → E →L[ℝ] E) : ℝ :=
  ⨆ t : Set.Icc (0 : ℝ) 1, ‖P t‖

omit [CompleteSpace E] in
/-- A continuous family's norms on `[0, 1]` are at most their supremum. -/
theorem norm_le_segmentSup (P : ℝ → E →L[ℝ] E) (hP : Continuous P) {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    ‖P t‖ ≤ segmentSup P := by
  have hb : BddAbove (Set.range fun s : Set.Icc (0 : ℝ) 1 => ‖P s‖) :=
    (isCompact_range (hP.comp continuous_subtype_val).norm).bddAbove
  exact le_ciSup hb ⟨t, ht⟩

omit [CompleteSpace E] in
/-- A continuous family's secant operator has norm at most the family's supremum over `[0, 1]`. -/
theorem norm_secantOperator_le_segmentSup (P : ℝ → E →L[ℝ] E) (hP : Continuous P) :
    ‖secantOperator P‖ ≤ segmentSup P :=
  norm_secantOperator_le P fun _ ht => norm_le_segmentSup P hP ht

omit [CompleteSpace E] in
/-- Per-block secant identities imply the feedback recurrence at `z = 1`. -/
theorem stack_difference_recurrence (Xplus Xminus : ℕ → E)
    (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E)
    (hstep : ∀ l, Xplus (l + 1) - Xminus (l + 1) =
      (A l + B l) (Xplus l - Xminus l) + f l) :
    ∀ L, Xplus L - Xminus L =
      feedbackState A B f (Xplus 0 - Xminus 0) L 1 := by
  intro L
  induction L with
  | zero => rfl
  | succ L ih =>
    rw [hstep, feedbackState, ← ih]
    simp

omit [CompleteSpace E] in
/-- A stack satisfying the executed secants is the sum of its feedback-count coefficients. -/
theorem stack_difference_eq_coeff_sum (Xplus Xminus : ℕ → E)
    (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E)
    (hstep : ∀ l, Xplus (l + 1) - Xminus (l + 1) =
      (A l + B l) (Xplus l - Xminus l) + f l) (L : ℕ) :
    Xplus L - Xminus L =
      ∑ k ∈ Finset.range (L + 1), feedbackCoeff A B f (Xplus 0 - Xminus 0) L k := by
  rw [stack_difference_recurrence Xplus Xminus A B f hstep L]
  simpa using feedbackState_eq_sum A B f (Xplus 0 - Xminus 0) L 1

end TensorEngine.HyperFeedback
