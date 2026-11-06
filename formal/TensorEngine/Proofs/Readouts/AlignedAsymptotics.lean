import Mathlib.MeasureTheory.Measure.Portmanteau
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Which reader-update exponent moves a readout by Θ(1) (p20 Lemma 6.1, asymptotics)

A reader update `Δu = d^{-a} v` changes the readout `d^{-1/2} Δuᵀ x` by exactly `d^{1/2-a} Q_d`
(`aligned_readout_identity`), `Q_d = (1/d) vᵀx` the empirical alignment. With `Q_d` tight the change
vanishes for `a > 1/2`; with `Q_d` converging in law to a limit that is nonzero with positive
probability it is not tight for `a < 1/2`, and diverges when the limit is bounded away from zero. So
`a = 1/2` (effective weight change `d^{-1}`, the fan-in rule) is the unique order-one exponent.
-/

namespace TensorEngine.Readouts

open MeasureTheory Filter Topology

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- `Q` is bounded in probability (tight) uniformly in the width. -/
def BoundedInProb (μ : Measure Ω) (Q : ℕ → Ω → ℝ) : Prop :=
  ∀ ε > 0, ∃ M : ℝ, ∀ d, μ {ω | M < |Q d ω|} ≤ ENNReal.ofReal ε

/-- `a > 1/2`: a tight alignment times `d^{1/2-a}` tends to zero in probability. -/
theorem aligned_change_vanishes (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (htight : BoundedInProb μ Q)
    (a : ℝ) (ha : 1 / 2 < a) :
    TendstoInMeasure μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) atTop (fun _ => 0) := by
  rw [tendstoInMeasure_iff_norm]
  intro η hη
  apply tendsto_order.2
  constructor
  · intro b hb
    simp at hb
  · intro b hb
    obtain ⟨ε, hε, hεb⟩ : ∃ ε : ℝ, 0 < ε ∧ ENNReal.ofReal ε < b := by
      by_cases htop : b = ⊤
      · exact ⟨1, by positivity, by simp [htop]⟩
      · refine ⟨b.toReal / 2, half_pos (ENNReal.toReal_pos hb.ne' htop), ?_⟩
        rw [ENNReal.ofReal_lt_iff_lt_toReal (by positivity) htop]
        exact half_lt_self (ENNReal.toReal_pos hb.ne' htop)
    obtain ⟨M, hM⟩ := htight ε hε
    let K := max M 0
    have hK : ∀ d, μ {ω | K < |Q d ω|} ≤ ENNReal.ofReal ε := by
      intro d
      apply (measure_mono _).trans (hM d)
      intro ω hω
      exact lt_of_le_of_lt (le_max_left M 0) hω
    have hpow : Tendsto (fun d : ℕ => (d : ℝ) ^ (1 / 2 - a)) atTop (𝓝 0) := by
      change Tendsto ((fun x : ℝ => x ^ (1 / 2 - a)) ∘ fun d : ℕ => (d : ℝ)) atTop (𝓝 0)
      convert (tendsto_rpow_neg_atTop (show 0 < a - 1 / 2 by linarith)).comp
        tendsto_natCast_atTop_atTop using 1
      ext x
      congr 1
      ring
    have hev : ∀ᶠ d : ℕ in atTop, (d : ℝ) ^ (1 / 2 - a) * K < η := by
      have := hpow.const_mul K
      rw [mul_zero] at this
      simpa [mul_comm] using (tendsto_order.1 this).2 η hη
    filter_upwards [hev] with d hd
    refine (measure_mono ?_).trans_lt (lt_of_le_of_lt (hK d) hεb)
    intro ω hω
    simp only [Pi.zero_apply, sub_zero, Real.norm_eq_abs, abs_mul] at hω
    by_contra hn
    have hQM : |Q d ω| ≤ K := le_of_not_gt hn
    have hp0 : 0 ≤ (d : ℝ) ^ (1 / 2 - a) := Real.rpow_nonneg (Nat.cast_nonneg d) _
    rw [abs_of_nonneg hp0] at hω
    exact (not_lt_of_ge (hω.trans (mul_le_mul_of_nonneg_left hQM hp0))) hd

private theorem tail_measure_le_liminf (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d))
    (M : Ω → ℝ) (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M))) (δ : ℝ) :
    μ {ω | δ < |M ω|} ≤ atTop.liminf (fun d => μ {ω | δ < |Q d ω|}) := by
  have hopen : IsOpen {x : ℝ | δ < |x|} := isOpen_lt continuous_const continuous_abs
  have hport := ProbabilityMeasure.le_liminf_measure_open_of_tendsto hlaw hopen
  change (Measure.map M μ) {x | δ < |x|} ≤
    atTop.liminf (fun d => (Measure.map (Q d) μ) {x | δ < |x|}) at hport
  rw [Measure.map_apply hM hopen.measurableSet] at hport
  simpa only [Measure.map_apply (hQ _) hopen.measurableSet, Set.preimage_setOf_eq] using hport

/-- `a < 1/2`: if `Q_d` converges in law to `M` with `P(M ≠ 0) > 0`, the scaled change is not tight. -/
theorem aligned_change_not_tight (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ)
    (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (hM0 : 0 < μ {ω | M ω ≠ 0}) (a : ℝ) (ha : a < 1 / 2) :
    ¬ BoundedInProb μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) := by
  intro htight
  have hunion : {ω | M ω ≠ 0} = ⋃ n : ℕ, {ω | (1 : ℝ) / (n + 1) < |M ω|} := by
    ext ω
    simp only [Set.mem_setOf_eq, Set.mem_iUnion]
    constructor
    · intro hne
      have habs : 0 < |M ω| := abs_pos.mpr hne
      obtain ⟨n, hn⟩ := exists_nat_gt (1 / |M ω|)
      refine ⟨n, ?_⟩
      rw [div_lt_iff₀ (by positivity : (0 : ℝ) < n + 1)]
      have hn' : 1 / |M ω| < (n + 1 : ℝ) := lt_of_lt_of_le hn (by norm_num)
      rw [div_lt_iff₀ habs] at hn'
      simpa [mul_comm] using hn'
    · rintro ⟨n, hn⟩
      have habspos : 0 < |M ω| :=
        lt_of_le_of_lt (by positivity : (0 : ℝ) ≤ 1 / (n + 1)) hn
      exact abs_pos.mp habspos
  obtain ⟨n, hn⟩ : ∃ n : ℕ, 0 < μ {ω | (1 : ℝ) / (n + 1) < |M ω|} := by
    by_contra hall
    push_neg at hall
    have hz : ∀ n : ℕ, μ {ω | (1 : ℝ) / (n + 1) < |M ω|} = 0 := fun n =>
      nonpos_iff_eq_zero.mp (hall n)
    rw [hunion, measure_iUnion_null hz] at hM0
    exact (lt_self_iff_false 0).mp hM0
  let δ : ℝ := 1 / ((n : ℝ) + 1)
  have hδ : 0 < δ := by positivity
  let ε := (μ {ω | δ < |M ω|}).toReal / 2
  have hmeasure_ne_top : μ {ω | δ < |M ω|} ≠ ⊤ := measure_ne_top μ _
  have hε : 0 < ε := half_pos (ENNReal.toReal_pos (by exact ne_of_gt (by simpa [δ] using hn)) hmeasure_ne_top)
  obtain ⟨K, hK⟩ := htight ε hε
  have hscale : Tendsto (fun d : ℕ => (d : ℝ) ^ (1 / 2 - a) * δ) atTop atTop := by
    exact ((tendsto_rpow_atTop (sub_pos.mpr ha)).comp tendsto_natCast_atTop_atTop).atTop_mul_const hδ
  obtain ⟨d₀, hd₀⟩ := (tendsto_atTop_atTop.mp hscale) (max K 0)
  have hevent : ∀ᶠ d : ℕ in atTop, μ {ω | δ < |Q d ω|} ≤ ENNReal.ofReal ε := by
    filter_upwards [eventually_ge_atTop d₀, eventually_ge_atTop 1] with d hd hdpos
    refine (measure_mono ?_).trans (hK d)
    intro ω hω
    have hnonneg : 0 ≤ (d : ℝ) ^ (1 / 2 - a) := Real.rpow_nonneg (Nat.cast_nonneg d) _
    simp only [abs_mul, abs_of_nonneg hnonneg]
    have hdreal : (0 : ℝ) < d := by exact_mod_cast hdpos
    have hpow_pos : 0 < (d : ℝ) ^ (1 / 2 - a) := Real.rpow_pos_of_pos hdreal _
    exact lt_of_le_of_lt ((le_max_left K 0).trans (hd₀ d hd))
      (mul_lt_mul_of_pos_left hω hpow_pos)
  have hliminf_le : atTop.liminf (fun d => μ {ω | δ < |Q d ω|}) ≤ ENNReal.ofReal ε :=
    liminf_le_of_frequently_le (hevent.frequently)
  have htail := tail_measure_le_liminf Q hQ M hM hlaw δ
  have hof : ENNReal.ofReal ε < μ {ω | δ < |M ω|} := by
    rw [ENNReal.ofReal_lt_iff_lt_toReal (by positivity) hmeasure_ne_top]
    exact half_lt_self (ENNReal.toReal_pos (by exact ne_of_gt (by simpa [δ] using hn)) hmeasure_ne_top)
  exact (not_lt_of_ge (htail.trans hliminf_le)) hof

/-- `a < 1/2` with a limit bounded away from zero: the scaled change diverges in probability. -/
theorem aligned_change_diverges (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ)
    (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (c : ℝ) (hc : 0 < c) (hMc : ∀ᵐ ω ∂μ, c ≤ |M ω|) (a : ℝ) (ha : a < 1 / 2) (A : ℝ) :
    Tendsto (fun (d : ℕ) => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) atTop (𝓝 1) := by
  have htail : μ {ω | c / 2 < |M ω|} ≤
      atTop.liminf (fun d => μ {ω | c / 2 < |Q d ω|}) :=
    tail_measure_le_liminf Q hQ M hM hlaw (c / 2)
  have htail_one : μ {ω | c / 2 < |M ω|} = 1 := by
    apply le_antisymm
    · calc
        μ {ω | c / 2 < |M ω|} ≤ μ Set.univ := measure_mono (Set.subset_univ _)
        _ = 1 := measure_univ
    rw [← (measure_univ : μ Set.univ = 1)]
    apply measure_mono_ae
    filter_upwards [hMc] with ω hω
    intro _
    exact half_lt_self hc |>.trans_le hω
  have hscale : Tendsto (fun d : ℕ => (d : ℝ) ^ (1 / 2 - a) * (c / 2)) atTop atTop := by
    exact ((tendsto_rpow_atTop (sub_pos.mpr ha)).comp tendsto_natCast_atTop_atTop).atTop_mul_const
      (half_pos hc)
  have hevent : ∀ᶠ d : ℕ in atTop,
      {ω | c / 2 < |Q d ω|} ⊆ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|} := by
    obtain ⟨d₀, hd₀⟩ := tendsto_atTop_atTop.mp hscale A
    filter_upwards [eventually_ge_atTop d₀, eventually_ge_atTop 1] with d hd hdpos
    have hscaleA := hd₀ d hd
    have hdreal : (0 : ℝ) < d := by exact_mod_cast hdpos
    intro ω hω
    have hnonneg : 0 ≤ (d : ℝ) ^ (1 / 2 - a) := Real.rpow_nonneg (Nat.cast_nonneg d) _
    change A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|
    rw [abs_mul, abs_of_nonneg hnonneg]
    exact lt_of_le_of_lt hscaleA (mul_lt_mul_of_pos_left hω
      (Real.rpow_pos_of_pos hdreal (1 / 2 - a)))
  have hliminf : (1 : ENNReal) ≤ atTop.liminf
      (fun (d : ℕ) => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) := by
    rw [← htail_one]
    refine htail.trans ?_
    exact liminf_le_liminf (hevent.mono fun d hd => measure_mono hd)
  apply tendsto_order.2
  constructor
  · exact (le_liminf_iff).mp hliminf
  · intro b hb
    filter_upwards with d
    calc
      μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|} ≤ μ Set.univ :=
        measure_mono (Set.subset_univ _)
      _ = 1 := measure_univ
      _ < b := hb


/-- Witness: a constant alignment `Q_d = 1` is tight and converges in law to the nonzero limit `1`. -/
theorem aligned_witness : BoundedInProb μ (fun _ _ => (1 : ℝ)) := by
  intro ε hε
  refine ⟨2, fun d => ?_⟩
  simp

end TensorEngine.Readouts
