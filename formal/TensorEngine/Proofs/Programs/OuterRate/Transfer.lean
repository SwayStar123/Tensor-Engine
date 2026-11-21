import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.Programs.Univ.Markov
import TensorEngine.Proofs.ProgramsAS.StableLip
import TensorEngine.Proofs.ResidualLimit.OneStep

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {d j k r : ℕ}

private lemma reference_coordinate_envelope {E : ∀ n, Ω n → Rows n j} (hm : ∀ n, Measurable (E n))
    (hlaw : ∀ n, (μ n).map (E n) = Limits.weightLaw n j)
    {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) :
    CompleteOrder μ 0 (fun n ω => ‖fun i => Φ (E n ω i)‖) := by
  classical
  intro ε hε δ hδ
  simp only [zero_add, abs_norm]
  -- A cubic tail per row pays for the union over n rows and leaves a summable square tail.
  obtain ⟨q, hq⟩ := exists_nat_gt (3 / ε)
  have hdegree : 3 ≤ ε * (q : ℝ) := ((div_lt_iff₀ hε).mp hq).le.trans_eq (mul_comm _ _)
  let M := ∫ ξ, (1 + ‖Φ ξ‖) ^ q ∂(stdPi j)
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.inv_sq (ENNReal.ofReal (M / δ ^ q)) ENNReal.ofReal_ne_top)
  let n := m + 1
  have hn : 0 < n := Nat.succ_pos m
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast Nat.succ_le_of_lt hn
  have hn₀ : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  let S := {ξ : Fin j → ℝ | δ * (n : ℝ) ^ ε ≤ ‖Φ ξ‖}
  have hS : MeasurableSet S := measurableSet_le measurable_const hΦ.continuous.norm.measurable
  have ht : 0 < δ * (n : ℝ) ^ ε := by positivity
  -- Apply Markov under the one-row Gaussian law before pulling the event back to the coupling.
  have htail : stdPi j S ≤ ENNReal.ofReal (M / (δ ^ q * (n : ℝ) ^ 3)) := by
    refine (measure_mono ?_).trans (Univ.meas_ge_le_ofReal_integral (hΦ.integrable_pow q)
      (fun ξ => by positivity) (t := δ ^ q * (n : ℝ) ^ 3) (by positivity))
    intro ξ (hξ : δ * (n : ℝ) ^ ε ≤ ‖Φ ξ‖)
    have hpow : (n : ℝ) ^ 3 ≤ ((n : ℝ) ^ ε) ^ q := by
      rw [← Real.rpow_mul_natCast hn₀.le, ← Real.rpow_natCast (n : ℝ) 3]
      exact Real.rpow_le_rpow_of_exponent_le hn₁ hdegree
    calc δ ^ q * (n : ℝ) ^ 3 ≤ δ ^ q * ((n : ℝ) ^ ε) ^ q :=
          mul_le_mul_of_nonneg_left hpow (pow_nonneg hδ.le q)
      _ = (δ * (n : ℝ) ^ ε) ^ q := (mul_pow _ _ _).symm
      _ ≤ (1 + ‖Φ ξ‖) ^ q := pow_le_pow_left₀ ht.le (by linarith only [hξ]) q
  have hrow (i : Fin n) : MeasurePreserving (fun ω => E n ω i) (μ n) (stdPi j) :=
    (measurePreserving_eval (fun _ : Fin n => stdPi j) i).comp
      (⟨hm n, hlaw n⟩ : MeasurePreserving (E n) (μ n) (Limits.weightLaw n j))
  calc μ n {ω | δ * (n : ℝ) ^ ε ≤ ‖fun i => Φ (E n ω i)‖}
      ≤ μ n (⋃ i : Fin n, (fun ω => E n ω i) ⁻¹' S) := by
        apply measure_mono
        intro ω (hω : δ * (n : ℝ) ^ ε ≤ ‖fun i => Φ (E n ω i)‖)
        by_contra hout
        apply not_lt_of_ge hω
        refine (pi_norm_lt_iff ht).2 fun i => lt_of_not_ge fun hi => ?_
        exact hout (Set.mem_iUnion.mpr ⟨i, hi⟩)
    _ ≤ ∑ i : Fin n, μ n ((fun ω => E n ω i) ⁻¹' S) := measure_iUnion_fintype_le _ _
    _ ≤ ∑ _i : Fin n, ENNReal.ofReal (M / (δ ^ q * (n : ℝ) ^ 3)) :=
      Finset.sum_le_sum fun i _ => ((hrow i).measure_preimage hS.nullMeasurableSet).le.trans htail
    _ = ENNReal.ofReal ((M / δ ^ q) / (n : ℝ) ^ 2) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg n)]
      congr 1
      field_simp [hn₀.ne', hδ.ne'] <;> ring
    _ = _ := by
      simpa only [n, Nat.cast_add, Nat.cast_one] using Rate.ofReal_div_sq (M / δ ^ q) hn.ne'

private lemma norm_sub_le_sqrt_mul_traceDistance {n : ℕ} (hn : 0 < n) (A B : Rows n k) :
    ‖A - B‖ ≤ Real.sqrt n * traceDistance A B := by
  rw [traceDistance, ← Real.sqrt_mul (Nat.cast_nonneg n)]
  refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i => ?_
  -- One squared row norm is bounded by the sum, which the trace distance controls.
  have hsum := (div_le_iff₀ (Nat.cast_pos.mpr hn : (0 : ℝ) < n)).mp
    (ProgramsAS.avgNormSq_le_sum_ms A B)
  apply Real.le_sqrt_of_sq_le
  exact (Finset.single_le_sum (f := fun a => ‖A a - B a‖ ^ 2) (fun _ _ => sq_nonneg _)
    (Finset.mem_univ i)).trans (hsum.trans_eq (mul_comm _ _))

/-- P74 §8 and referee R2, the root-rate trace error supplies the executed coordinate envelope. -/
theorem coupled_coordinate_envelope {E : ∀ n, Ω n → Rows n j} (hm : ∀ n, Measurable (E n))
    (hlaw : ∀ n, (μ n).map (E n) = Limits.weightLaw n j)
    {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) {R : ∀ n, Ω n → Rows n k}
    (hR : TraceRate μ R (fun n ω i => Φ (E n ω i))) :
    CompleteOrder μ 0 (fun n ω => ‖R n ω‖) := by
  let B : ∀ n, Ω n → Rows n k := fun n ω i => Φ (E n ω i)
  intro ε hε δ hδ
  have hhalf : 0 < δ / 2 := by linarith
  have href := reference_coordinate_envelope hm hlaw hΦ ε hε (δ / 2) hhalf
  have herr := hR ε hε (δ / 2) hhalf
  simp only [zero_add, abs_norm] at href ⊢
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_) (Rate.rateIdeal_summableRate.add href herr)
  let n := m + 1
  have hn : 0 < n := Nat.succ_pos m
  -- Multiplication by the square root of the width cancels the root-rate exponent.
  have hscale : Real.sqrt n * (δ / 2 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) =
      δ / 2 * (n : ℝ) ^ ε := by
    rw [mul_left_comm, Real.sqrt_eq_rpow, ← Real.rpow_add (Nat.cast_pos.mpr hn)]
    rw [show (1 / 2 : ℝ) + (-(1 / 2) + ε) = ε by ring]
  -- Outside both half-threshold events, the triangle inequality gives the full bound.
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro ω (hω : δ * (n : ℝ) ^ ε ≤ ‖R n ω‖)
  by_cases hb : δ / 2 * (n : ℝ) ^ ε ≤ ‖B n ω‖
  · exact Or.inl hb
  right
  change δ / 2 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |traceDistance (R n ω) (B n ω)|
  by_contra he
  have hd := norm_sub_le_sqrt_mul_traceDistance hn (R n ω) (B n ω)
  have hsmall := mul_le_mul_of_nonneg_left
    ((le_abs_self _).trans (lt_of_not_ge he).le) (Real.sqrt_nonneg (n : ℝ))
  rw [hscale] at hsmall
  apply not_lt_of_ge hω
  calc ‖R n ω‖ ≤ ‖B n ω‖ + ‖R n ω - B n ω‖ := norm_le_norm_add_norm_sub' _ _
    _ < δ / 2 * (n : ℝ) ^ ε + δ / 2 * (n : ℝ) ^ ε :=
      add_lt_add_of_lt_of_le (lt_of_not_ge hb) (hd.trans hsmall)
    _ = δ * (n : ℝ) ^ ε := by ring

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
