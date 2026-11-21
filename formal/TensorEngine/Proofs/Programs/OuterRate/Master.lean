import TensorEngine.Proofs.Programs.OuterRate.Coupling
import TensorEngine.Proofs.Programs.OuterRate.Pathwise

open MeasureTheory Filter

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

section Pathwise

variable {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Input M d n) (hm : ∀ n, Measurable (X n))
    (hμ : GaussianInputs (fun n => ρ.map (X n))) (hi : ASRootRate ρ fun n ω => ‖(X n ω).2‖)

include hm hμ hi

/-- TP4b Thm 2.6.10 [TP4b:1219-1239], the scalar rate on the given Gaussian input space. -/
theorem nexort_scalar_rate_as (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    ASRootRate ρ fun n ω => P.scalarReadout K f n (X n ω) - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K) := by
  obtain ⟨Y, hY, hG, hI, he⟩ := complete_input_modification X hm hμ hi
  have h := asRootRate_of_complete (ρ := ρ) (nexort_scalar_rate P hG hI K hf) Y hY (fun _ => rfl)
  -- Eventually equal inputs give equal readouts with the same deterministic centering.
  apply h.congr_eventually
  exact he.mono fun ω hω => hω.mono fun n hn =>
    congrArg (fun x => P.scalarReadout K f n x - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K)) hn

/-- TP4b Rem 2.6.11 and P74 §8, with the entire original sample retained on the extension. -/
theorem nexort_vector_rate_as (K : ℕ) :
    ∃ Q : Measure (Ω × (∀ n, Rows n (K + K))), Q.map Prod.fst = ρ ∧
      (∀ n, Q.map (fun z => z.2 n) = Measure.pi fun _ : Fin n => P.ketLaw K) ∧
      ASRootRate Q (fun n z => traceDistance (P.executedRows K n (X n z.1)) (z.2 n)) := by
  obtain ⟨Y, hY, hG, hI, he⟩ := complete_input_modification X hm hμ hi
  obtain ⟨π, hfst, hsnd, hd⟩ := nexort_vector_rate P hG hI K
  let R := fun n ω => P.executedRows K n (Y n ω)
  have hR (n : ℕ) : Measurable (R n) := (P.measurable_executedRows K n).comp (hY n)
  obtain ⟨Q, hQ, hpair⟩ := extend_width_couplings ρ R hR π (fun n =>
    (hfst n).trans (Measure.map_map (P.measurable_executedRows K n) (hY n)))
  let pair := fun n (z : Ω × (∀ n, Rows n (K + K))) => (R n z.1, z.2 n)
  have hmPair (n : ℕ) : Measurable (pair n) :=
    ((hR n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
  refine ⟨Q, hQ, fun n => ?_, ?_⟩
  · -- Project the joint law at width n onto its ket rows.
    calc
      _ = (Q.map (pair n)).map Prod.snd := (Measure.map_map measurable_snd (hmPair n)).symm
      _ = (π n).map Prod.snd := congrArg (Measure.map Prod.snd) (hpair n)
      _ = _ := hsnd n
  · have h := asRootRate_of_complete hd pair hmPair hpair
    have heQ : ∀ᵐ z ∂Q, ∀ᶠ n in atTop, Y n z.1 = X n z.1 :=
      ae_of_ae_map (p := fun ω => ∀ᶠ n in atTop, Y n ω = X n ω)
        measurable_fst.aemeasurable (hQ.symm ▸ he)
    exact h.congr_eventually (heQ.mono fun z hz => hz.mono fun n hn => by
      change traceDistance (P.executedRows K n (Y n z.1)) (z.2 n) = _
      rw [hn])

end Pathwise

end TensorEngine.Programs.OuterRate
