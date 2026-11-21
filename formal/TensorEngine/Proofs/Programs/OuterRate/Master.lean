import TensorEngine.Proofs.Programs.OuterRate.Coupling

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {M d : ℕ} (P : ScalarProgram M d) {μ : ∀ n, Measure (Input M d n)}
    [∀ n, IsProbabilityMeasure (μ n)] {K : ℕ}

/-- The joint law of all vector kets, including the registers, for a single row. -/
def ScalarProgram.ketLaw (K : ℕ) : Measure (Fin (K + K) → ℝ) :=
  (stdPi K).map (P.ketRow K K)

/-- TP4b Avg after a coordinatewise nonlinearity on the current scalar inputs and vector trace. -/
def ScalarProgram.scalarReadout (K : ℕ) (f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ)
    (n : ℕ) (x : Input M d n) : ℝ :=
  (∑ i, f (x.2, P.executedRows K n x i)) / n

/-- Mapping the common driver to its ket rows gives the product of the one-row joint laws. -/
theorem ket_coupling_of_driver {γ : ∀ n, Measure (CoupledInput M d K n)}
    (hc : DriverCoupling μ γ) (hx : ExecutedApprox P γ (k := K) le_rfl) :
    ∃ π : ∀ n, Measure (Rows n (K + K) × Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (P.executedRows K n)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => P.ketLaw K) ∧
      RootRate π (fun _ v => traceDistance v.1 v.2) := by
  sorry

/-- P74 Thm 1.2 (V), complete dequivalence in TP4b Rem 2.6.11 [TP4b:1241-1246] and Lem 4.8.2 (`lem:otimes_tp_comparison`). -/
theorem nexort_vector_rate (hμ : GaussianInputs μ) (hi : RootRate μ fun _ x => ‖x.2‖) (K : ℕ) :
    ∃ π : ∀ n, Measure (Rows n (K + K) × Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (P.executedRows K n)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => P.ketLaw K) ∧
      RootRate π (fun _ v => traceDistance v.1 v.2) := by
  obtain ⟨γ, hc, hx⟩ := executed_driver_rate P hμ hi K
  exact ket_coupling_of_driver P hc hx

/-- P74 §5 (12), Avg contributes a centered iid fluctuation in addition to the row error. -/
theorem readout_rate_of_driver {γ : ∀ n, Measure (CoupledInput M d K n)}
    (hc : DriverCoupling μ γ) (hx : ExecutedApprox P γ (k := K) le_rfl)
    (hi : RootRate μ fun _ x => ‖x.2‖) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    RootRate μ fun n x => P.scalarReadout K f n x - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K) := by
  sorry

/-- P74 Thm 1.2 (S), the complete-rate form of TP4b Thm 2.6.10 [TP4b:1219-1239] for Gaussian initialization. -/
theorem nexort_scalar_rate (hμ : GaussianInputs μ) (hi : RootRate μ fun _ x => ‖x.2‖)
    (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    RootRate μ fun n x => P.scalarReadout K f n x - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K) := by
  obtain ⟨γ, hc, hx⟩ := executed_driver_rate P hμ hi K
  exact readout_rate_of_driver P hc hx hi hf

end TensorEngine.Programs.OuterRate
