import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.ResidualLimit.OneStep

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

private theorem rootRate_rms_triangle {A B C : ∀ n, Ω n → Fin n → ℝ}
    (hAB : RootRate μ fun n ω => ResNet.nrm (A n ω - B n ω))
    (hBC : RootRate μ fun n ω => ResNet.nrm (B n ω - C n ω)) :
    RootRate μ fun n ω => ResNet.nrm (A n ω - C n ω) := by
  intro ε hε δ hδ
  -- If the total RMS reaches the threshold, one of the two errors reaches half of it.
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.add (hAB ε hε (δ / 2) (half_pos hδ))
      (hBC ε hε (δ / 2) (half_pos hδ)))
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro ω hω
  let a := A (m + 1) ω
  let b := B (m + 1) ω
  let c := C (m + 1) ω
  let s := ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε)
  change δ * s ≤ |ResNet.nrm (a - c)| at hω
  change δ / 2 * s ≤ |ResNet.nrm (a - b)| ∨ δ / 2 * s ≤ |ResNet.nrm (b - c)|
  rw [abs_of_nonneg (ResNet.nrm_nonneg _)] at hω
  rw [abs_of_nonneg (ResNet.nrm_nonneg (a - b)), abs_of_nonneg (ResNet.nrm_nonneg (b - c))]
  have htri : ResNet.nrm (a - c) ≤ ResNet.nrm (a - b) + ResNet.nrm (b - c) := by
    simpa only [Pi.add_apply, Pi.sub_apply, sub_add_sub_cancel] using
      ResNet.nrm_add_le (a - b) (b - c)
  by_cases hab : δ / 2 * s ≤ ResNet.nrm (a - b)
  · exact Or.inl hab
  · right
    linarith only [hω, htri, lt_of_not_ge hab]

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
  let U (n : ℕ) (ω : Ω n) : Rows n k := fun i => Φ (E n ω i)
  let empirical {n : ℕ} (s : Fin d → ℝ) (A : Rows n k) (i : Fin n) :=
    Outer.vstat (fun w => q (s, A i, w)) A
  let integrated {n : ℕ} (A : Rows n k) (i : Fin n) :=
    Outer.vlim Φ r (fun w => q (0, A i, w))
  -- Insert the zero-scalar empirical register on the same iid rows and anchors.
  refine rootRate_rms_triangle (A := fun n ω => empirical (t n ω) (R n ω))
    (B := fun n ω => empirical 0 (U n ω)) (C := fun n ω => integrated (U n ω)) ?_ ?_
  · -- The reference trace has zero error against itself, so R2 supplies both envelopes.
    have hself : TraceRate μ U U := by
      simpa [TraceRate, traceDistance, Stab.ms] using rootRate_zero μ
    exact empirical_outer_perturbation hq ht (coupled_coordinate_envelope hm hlaw hΦ hR)
      (coupled_coordinate_envelope hm hlaw hΦ hself) hR
  · -- Inserting a zero scalar is an isometry for the product norm.
    have hzero : Limits.PLn (fun x : (Fin k → ℝ) × Rows r k => q (0, x)) |L| p := by
      refine hq.comp_hom (AddMonoidHom.inr (Fin d → ℝ) ((Fin k → ℝ) × Rows r k)) ?_
      intro x
      change max ‖(0 : Fin d → ℝ)‖ ‖x‖ ≤ ‖x‖
      rw [norm_zero]
      exact max_le (norm_nonneg x) le_rfl
    let residual (n : ℕ) (x : Rows n j) :=
      let u := fun i => Φ (x i)
      ResNet.nrm (empirical 0 u - integrated u)
    have hiid : RootRate (fun n => Limits.weightLaw n j) residual :=
      iid_anchored_vstat_rate hΦ hzero
    -- Pull the iid tail bound back through the driver at each positive width.
    intro ε hε δ hδ
    refine Rate.rateIdeal_summableRate.mono (fun m => ?_) (hiid ε hε δ hδ)
    let S : Set (Rows (m + 1) j) :=
      {x | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |residual (m + 1) x|}
    change μ (m + 1) (E (m + 1) ⁻¹' S) ≤ Limits.weightLaw (m + 1) j S
    rw [← hlaw (m + 1)]
    exact Measure.le_map_apply (hm (m + 1)).aemeasurable S

end TensorEngine.Programs.OuterRate
