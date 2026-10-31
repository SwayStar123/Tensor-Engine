/- Tightness of the row moments of a block (task 41). A convergent sequence in probability is bounded in probability
   (`cvp_tight`). If Σ_j ‖X_j(ω)‖² is bounded in probability, then so is the row average (1/n) Σ_i (1 + ‖rowS X (a_i)‖)^r
   over the product of the block law and the sample law (conditional Markov inequality with the sub-Gaussian moment
   bound `moment_wsum`). -/
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Moment

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

variable {B : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}

lemma cvp_tight {Y : ∀ n, Ω n → ℝ} {τ : ℝ} (h : CvP P Y τ) : Tight P Y := by
  intro δ hδ
  refine ⟨τ + 1, ?_⟩
  filter_upwards [(tendsto_order.1 (h 1 one_pos)).2 δ hδ] with n hn
  refine le_trans (measure_mono fun ω (hω : τ + 1 < Y n ω) => ?_) hn.le
  show 1 ≤ |Y n ω - τ|
  rw [abs_of_nonneg (by linarith)]
  linarith

section Rows

variable [∀ n, IsProbabilityMeasure (P n)] {μ : Measure ℝ}

/-- Conditional Markov step: for fixed X the row average is at least T with probability at most M (1 + V)^r / T. -/
lemma blockLaw_tail_le (hμ : Std μ) {c : NNReal} (hc : HasSubgaussianMGF id c μ) {n : ℕ}
    (X : Fin n → Fin B → ℝ) (r : ℕ) {T : ℝ} (hT : 0 < T) :
    blockLaw μ n {a | T < (∑ i, (1 + ‖rowS X (a i)‖) ^ r) / n}
      ≤ ENNReal.ofReal (momentConst B r c * (1 + ∑ j, ‖X j‖ ^ 2) ^ r / T) := by
  have := hμ.prob
  have hν : ∀ _ : Fin n, HasSubgaussianMGF id c μ := fun _ => hc
  obtain ⟨hi, hm⟩ := moment_wsum (ν := fun _ : Fin n => μ) hν r X
  have hg : Measurable fun w : Fin n → ℝ => (1 + ‖rowS X w‖) ^ r :=
    (measurable_const.add (measurable_norm.comp (measurable_rowS X))).pow_const r
  have hint : ∀ i : Fin n, Integrable (fun a : Fin n → Fin n → ℝ => (1 + ‖rowS X (a i)‖) ^ r) (blockLaw μ n) :=
    fun i => (integrable_row μ i hg).2 hi
  set Z : (Fin n → Fin n → ℝ) → ℝ := fun a => (∑ i, (1 + ‖rowS X (a i)‖) ^ r) / n with hZ
  have hZint : Integrable Z (blockLaw μ n) := (integrable_finsetSum _ fun i _ => hint i).div_const _
  have hZ0 : 0 ≤ᵐ[blockLaw μ n] Z := ae_of_all _ fun a => by positivity
  have hEZ : ∫ a, Z a ∂blockLaw μ n ≤ momentConst B r c * (1 + ∑ j, ‖X j‖ ^ 2) ^ r := by
    have hMn : 0 ≤ momentConst B r c * (1 + ∑ j, ‖X j‖ ^ 2) ^ r := by
      have := momentConst_nonneg B r c
      positivity
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simpa [hZ] using hMn
    simp only [hZ]
    rw [integral_div, integral_finsetSum _ fun i _ => hint i]
    simp_rw [integral_row μ _ hg]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, div_le_iff₀ (Nat.cast_pos.2 hn)]
    have hm' : ∫ w, (1 + ‖rowS X w‖) ^ r ∂rowLaw μ n ≤ momentConst B r c * (1 + ∑ j, ‖X j‖ ^ 2) ^ r := hm
    nlinarith [mul_le_mul_of_nonneg_left hm' (Nat.cast_nonneg (α := ℝ) n)]
  have hmark := mul_meas_ge_le_integral_of_nonneg hZ0 hZint T
  have hreal : (blockLaw μ n).real {a | T ≤ Z a} ≤ momentConst B r c * (1 + ∑ j, ‖X j‖ ^ 2) ^ r / T := by
    rw [le_div_iff₀ hT, mul_comm]
    exact hmark.trans hEZ
  calc blockLaw μ n {a | T < Z a} ≤ blockLaw μ n {a | T ≤ Z a} := measure_mono fun a (ha : T < Z a) => (le_of_lt ha : T ≤ Z a)
    _ = ENNReal.ofReal ((blockLaw μ n).real {a | T ≤ Z a}) := (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hreal

/-- **Tight rows.** If Σ_j ‖X_j‖² is bounded in probability, so is the row average of (1 + ‖S_i‖)^r. -/
theorem tight_rows (hμ : Std μ) (hsub : SubG μ) {X : ∀ n, Ω n → Fin n → Fin B → ℝ}
    (hX : ∀ n, Measurable (X n)) (hV : Tight P (fun n ω => ∑ j, ‖X n ω j‖ ^ 2)) (r : ℕ) :
    Tight (fun n => (blockLaw μ n).prod (P n))
      (fun n q => (∑ i, (1 + ‖rowS (X n q.2) (q.1 i)‖) ^ r) / n) := by
  have := hμ.prob
  obtain ⟨c, hc⟩ := hsub
  refine tight_of_tail fun ε hε => ?_
  obtain ⟨V0, hV0⟩ := hV (ENNReal.ofReal (ε / 2)) (by simpa using half_pos hε)
  set V1 := max V0 0 with hV1
  have hMc := momentConst_nonneg B r c
  set T := 2 * (momentConst B r c * (1 + V1) ^ r) / ε + 1 with hTdef
  have hV10 : 0 ≤ V1 := le_max_right _ _
  have hT : 0 < T := by positivity
  refine ⟨T, hV0.mono fun n hn => ?_⟩
  have hVm : Measurable fun ω : Ω n => ∑ j, ‖X n ω j‖ ^ 2 :=
    Finset.measurable_sum _ fun j _ => ((measurable_norm.comp ((measurable_pi_apply j).comp (hX n))).pow_const 2)
  have hZm : Measurable fun q : (Fin n → Fin n → ℝ) × Ω n => (∑ i, (1 + ‖rowS (X n q.2) (q.1 i)‖) ^ r) / n := by
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact (measurable_const.add (measurable_norm.comp ((measurable_rowS_joint (hX n)).comp
      (measurable_snd.prodMk ((measurable_pi_apply i).comp measurable_fst))))).pow_const r
  have hset : MeasurableSet {q : (Fin n → Fin n → ℝ) × Ω n | T < (∑ i, (1 + ‖rowS (X n q.2) (q.1 i)‖) ^ r) / n} :=
    measurableSet_lt measurable_const hZm
  rw [Measure.prod_apply_symm hset]
  have hpt : ∀ ω : Ω n, blockLaw μ n ((fun a => (a, ω)) ⁻¹' {q : (Fin n → Fin n → ℝ) × Ω n |
        T < (∑ i, (1 + ‖rowS (X n q.2) (q.1 i)‖) ^ r) / n})
      ≤ Set.indicator {ω | V1 < ∑ j, ‖X n ω j‖ ^ 2} 1 ω + ENNReal.ofReal (ε / 2) := by
    intro ω
    by_cases hω : V1 < ∑ j, ‖X n ω j‖ ^ 2
    · rw [Set.indicator_of_mem (by exact hω)]
      exact le_add_right (prob_le_one)
    · rw [Set.indicator_of_notMem (by exact hω), zero_add]
      push Not at hω
      refine (blockLaw_tail_le hμ hc (X n ω) r hT).trans (ENNReal.ofReal_le_ofReal ?_)
      rw [div_le_iff₀ hT]
      have h1 : momentConst B r c * (1 + ∑ j, ‖X n ω j‖ ^ 2) ^ r ≤ momentConst B r c * (1 + V1) ^ r := by
        gcongr
      have h2 : ε / 2 * T ≥ momentConst B r c * (1 + V1) ^ r := by
        rw [hTdef]
        have : ε / 2 * (2 * (momentConst B r c * (1 + V1) ^ r) / ε) = momentConst B r c * (1 + V1) ^ r := by
          field_simp
        nlinarith [this, mul_pos (half_pos hε) one_pos]
      linarith
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_add_right _ measurable_const, lintegral_indicator_one (measurableSet_lt measurable_const hVm),
    lintegral_const, measure_univ, mul_one]
  have h1 : P n {ω | V1 < ∑ j, ‖X n ω j‖ ^ 2} ≤ ENNReal.ofReal (ε / 2) :=
    le_trans (measure_mono fun ω (hω : V1 < ∑ j, ‖X n ω j‖ ^ 2) =>
      (lt_of_le_of_lt (le_max_left _ _) hω : V0 < _)) hn
  calc _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) := add_le_add h1 le_rfl
    _ = ENNReal.ofReal ε := by
        rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
        congr 1
        ring

end Rows

end TensorEngine.Programs.Univ
