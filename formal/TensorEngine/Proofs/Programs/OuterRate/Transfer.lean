import TensorEngine.Proofs.Programs.OuterRate.Sampling

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {d j k r : ℕ}

/-- P74 §8 and referee R2, the root-rate trace error supplies the executed coordinate envelope. -/
theorem coupled_coordinate_envelope {E : ∀ n, Ω n → Rows n j} (hm : ∀ n, Measurable (E n))
    (hlaw : ∀ n, (μ n).map (E n) = Limits.weightLaw n j)
    {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) {R : ∀ n, Ω n → Rows n k}
    (hR : TraceRate μ R (fun n ω i => Φ (E n ω i))) :
    CompleteOrder μ 0 (fun n ω => ‖R n ω‖) := by
  sorry

/-- P74 (9), diagonal-inclusive empirical evaluation with two different scalar and row inputs. -/
theorem empirical_outer_perturbation {q : (Fin d → ℝ) × ((Fin k → ℝ) × Rows r k) → ℝ}
    {L : ℝ} {p : ℕ} (hq : Limits.PLn q L p) {t : ∀ n, Ω n → Fin d → ℝ}
    (ht : RootRate μ fun n ω => ‖t n ω‖) {A B : ∀ n, Ω n → Rows n k}
    (hA : CompleteOrder μ 0 fun n ω => ‖A n ω‖) (hB : CompleteOrder μ 0 fun n ω => ‖B n ω‖)
    (hAB : TraceRate μ A B) :
    RootRate μ fun n ω => Real.sqrt (Stab.ms fun i =>
      Outer.vstat (fun w => q (t n ω, A n ω i, w)) (A n ω) -
      Outer.vstat (fun w => q (0, B n ω i, w)) (B n ω)) := by
  sorry

/-- P74 §5 (11), comparison with the integrated ket against the same iid anchor. -/
theorem coupled_outer_register_rate {E : ∀ n, Ω n → Rows n j} (hm : ∀ n, Measurable (E n))
    (hlaw : ∀ n, (μ n).map (E n) = Limits.weightLaw n j)
    {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) {R : ∀ n, Ω n → Rows n k}
    (hR : TraceRate μ R (fun n ω i => Φ (E n ω i))) {t : ∀ n, Ω n → Fin d → ℝ}
    (ht : RootRate μ fun n ω => ‖t n ω‖)
    {q : (Fin d → ℝ) × ((Fin k → ℝ) × Rows r k) → ℝ} {L : ℝ} {p : ℕ} (hq : Limits.PLn q L p) :
    RootRate μ fun n ω => Real.sqrt (Stab.ms fun i =>
      Outer.vstat (fun w => q (t n ω, R n ω i, w)) (R n ω) -
      Outer.vlim Φ r (fun w => q (0, Φ (E n ω i), w))) := by
  sorry

end TensorEngine.Programs.OuterRate
