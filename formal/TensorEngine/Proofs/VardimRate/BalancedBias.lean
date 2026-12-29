import Mathlib.Topology.Sequences
import TensorEngine.Proofs.Blocks.RectZdot.RayTransfer
import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.VardimPL.FeedbackContinuity
import TensorEngine.Proofs.VardimRate.BalancedProfile

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- Fill unused width indices so the real-ratio theorem can be applied with its own index as denominator. -/
theorem extend_profiles_at_minima {n : ℕ → C → ℕ} {ρ : C → ℝ}
    (hN : StrictMono fun j => minDim (n j)) (hρ : ∀ c, 0 < ρ c)
    (hr : Tendsto (fun j => minimumRatios (n j)) atTop (𝓝 ρ)) :
    ∃ a : ℕ → C → ℕ, (∀ j, a (minDim (n j)) = n j) ∧
      ∀ c, Tendsto (fun m => (a m c : ℝ) / m) atTop (𝓝 (ρ c)) := by
  classical
  let w (j : ℕ) := minDim (n j)
  -- Use the prescribed profile at each attained minimum and round the target ratios elsewhere.
  let a (m : ℕ) : C → ℕ :=
    if hm : ∃ j, w j = m then n hm.choose else fun c => ⌊ρ c * m⌋₊
  refine ⟨a, ?_, ?_⟩
  · intro j
    have hm : ∃ i, w i = w j := ⟨j, rfl⟩
    have hi : hm.choose = j := hN.injective hm.choose_spec
    change a (w j) = n j
    simp only [a, dif_pos hm, hi]
  · intro c
    have hfill : Tendsto (fun m : ℕ => (⌊ρ c * m⌋₊ : ℝ) / m) atTop (𝓝 (ρ c)) :=
      (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop
    have hgiven : Tendsto (fun j => (n j c : ℝ) / w j) atTop (𝓝 (ρ c)) :=
      tendsto_pi_nhds.1 hr c
    -- At an attained minimum, the selected profile's denominator is the extension index.
    have hext := Blocks.tendsto_extend (W := w) hN hfill hgiven
    refine hext.congr fun m => ?_
    by_cases hm : ∃ j, w j = m
    · simp only [a, dif_pos hm, hm.choose_spec]
    · simp only [a, dif_neg hm]

/-- Compactness tests uniformity on subsequences with increasing minima and a positive ratio limit. -/
theorem uniform_of_balanced_subsequences {R : ℝ} (hR : 1 ≤ R) (g : (C → ℕ) → ℝ)
    (h : ∀ (n : ℕ → C → ℕ) (ρ : C → ℝ), (∀ j, Balanced (n j) R (minDim (n j))) →
      StrictMono (fun j => minDim (n j)) → (∀ c, 0 < ρ c) →
      Tendsto (fun j => minimumRatios (n j)) atTop (𝓝 ρ) →
      Tendsto (fun j => g (n j)) atTop (𝓝 0)) {ε : ℝ} (hε : 0 < ε) :
    ∃ N₀ : ℕ, ∀ n : C → ℕ, Balanced n R (minDim n) → N₀ ≤ minDim n → |g n| < ε := by
  classical
  -- A failure at every threshold supplies violating profiles with minima tending to infinity.
  by_contra! hbad
  choose n hbal hmin hfail using hbad
  have htop : Tendsto (fun j => minDim (n j)) atTop atTop :=
    tendsto_atTop_mono hmin tendsto_id
  obtain ⟨s, _, hs⟩ := Blocks.exists_strictMono_comp htop
  -- Balance puts the ratios in a compact interval for the pointwise order on profiles.
  let box := Set.Icc (fun _ : C => (1 : ℝ)) (fun _ : C => R)
  have hcompact : IsCompact box := isCompact_Icc
  have hmem : ∀ j, minimumRatios (n (s j)) ∈ box := by
    intro j
    have hb := hbal (s j)
    have hpos : 0 < (minDim (n (s j)) : ℝ) := lt_of_lt_of_le zero_lt_one hb.one_le
    exact ⟨fun c => (one_le_div₀ hpos).2 (hb.lower c),
      fun c => (div_le_iff₀ hpos).2 (hb.upper c)⟩
  obtain ⟨ρ, hρ, t, ht, hr⟩ := hcompact.tendsto_subseq hmem
  have hpos : ∀ c, 0 < ρ c := fun c => lt_of_lt_of_le zero_lt_one (hρ.1 c)
  -- The extracted profiles retain increasing minima, so their errors must enter the ε-ball.
  have hg := h (fun j => n (s (t j))) ρ (fun j => hbal (s (t j))) (hs.comp ht) hpos hr
  obtain ⟨j, hj⟩ := (Metric.tendsto_nhds.1 hg ε hε).exists
  exact (not_lt_of_ge (hfail (s (t j)))) (by simpa only [Real.dist_eq, sub_zero] using hj)

variable [DecidableEq C] (S : Spec C) {T p pf : ℕ} {L Lf R : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}

open ProgramsModes

/-- The L¹ clause of the class-average power means (`classAverage_powerMeans`) controls the signed finite-width means
    of a class average along the extracted profiles. -/
theorem feedback_mean_tendsto_at_minima (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) {n : ℕ → C → ℕ} {ρ : C → ℝ} (hN : StrictMono fun j => minDim (n j))
    (hρ : ∀ c, 0 < ρ c) (hr : Tendsto (fun j => minimumRatios (n j)) atTop (𝓝 ρ)) :
    Tendsto (fun j => ∫ W, classAverage S T c (n j) f W ∂law S (n j)) atTop (𝓝 (S.classRowLimit T ρ c f)) := by
  -- Fill the unused indices so the real-ratio theorem uses the minimum as denominator at each insertion.
  obtain ⟨a, ha, har⟩ := extend_profiles_at_minima hN hρ hr
  let A (m : ℕ) := classAverage S T c (a m) f
  let ℓ := S.classRowLimit T ρ c f
  obtain ⟨hint, hL1⟩ := classAverage_powerMeans c P hρ har f ⟨Lf, pf, hf⟩ 1 le_rfl
  simp only [pow_one, classRowModel_expectation] at hint hL1
  have hmean : Tendsto (fun m => ∫ W, A m W ∂law S (a m)) atTop (𝓝 ℓ) := by
    refine Metric.tendsto_nhds.2 fun ε hε => ?_
    filter_upwards [hint, (tendsto_order.1 hL1).2 ε hε] with m hm hsmall
    -- The integrable absolute deviation from the constant gives integrability of the average.
    have hc : Continuous (A m) := continuous_classAverage c (fun _ h => P.continuous_input h)
      (fun _ h => P.continuous_moment h) (a m) hf.continuous
    have hA : Integrable (A m) (law S (a m)) := by
      refine integrable_of_norm_sub_le hc.aestronglyMeasurable (integrable_const ℓ) hm ?_
      exact Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs, abs_sub_comm]
        exact le_rfl
    -- Center inside the probability integral to bound the mean error by the L¹ error.
    have hsub : (∫ W, A m W - ℓ ∂law S (a m)) = (∫ W, A m W ∂law S (a m)) - ℓ := by
      rw [integral_sub hA (integrable_const ℓ), integral_const, probReal_univ, one_smul]
    rw [Real.dist_eq, ← hsub]
    exact abs_integral_le_integral_abs.trans_lt hsmall
  -- Restrict the extended sequence of means to the prescribed minima.
  exact (hmean.comp hN.tendsto_atTop).congr fun j =>
    congrArg (fun b : C → ℕ => ∫ W, classAverage S T c b f W ∂law S b) (ha j)

/-- Moving-limit tracking for feedback programs: a qualitative onset for the bias, uniform even at ratios where a
    regression rank changes. -/
theorem feedback_balanced_mean_bias (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) :
    ∃ N₀ : ℕ, ∀ n : C → ℕ, Balanced n R (minDim n) → N₀ ≤ minDim n →
      |(∫ W, classAverage S T c n f W ∂law S n) - S.classRowLimit T (minimumRatios n) c f| < ε := by
  refine uniform_of_balanced_subsequences hR
    (fun n => (∫ W, classAverage S T c n f W ∂law S n) - S.classRowLimit T (minimumRatios n) c f) ?_ hε
  intro n ρ _ hN hρ hr
  have hmean := feedback_mean_tendsto_at_minima S P hf c hN hρ hr
  have hlim := (P.classRowLimit_continuousAt hf c hρ).tendsto.comp hr
  simpa only [Function.comp_apply, sub_self] using hmean.sub hlim

end TensorEngine.VardimRate
