/- Doob's L² maximal inequality and its two-parameter form over intervals: init-suffix item 2 ("Doob over intervals")
   of `docs/research/hdepth_one_step.md`, the step that makes the supremum of the stream Jacobian over all intervals
   in `NORMALIZED_STREAM_TRANSPORT` depend on depth only through the endpoint product. Mathlib has Doob's weak maximal
   inequality (`MeasureTheory.maximal_ineq`); the L² form is derived here from it with the layer-cake formula. -/
import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.MeasureTheory.Integral.Layercake
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

open MeasureTheory Finset Set
open scoped ENNReal NNReal

namespace TensorEngine.StreamTransport

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- The running maximum `max_(k <= n) f k ω`. -/
noncomputable def runMax (f : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  (range (n + 1)).sup' nonempty_range_add_one fun k => f k ω

lemma le_runMax (f : ℕ → Ω → ℝ) {k n : ℕ} (hk : k ≤ n) (ω : Ω) : f k ω ≤ runMax f n ω :=
  le_sup' (fun k => f k ω) (mem_range.2 (Nat.lt_succ_of_le hk))

lemma runMax_le_sum {f : ℕ → Ω → ℝ} {n : ℕ} {ω : Ω} (h0 : ∀ k, 0 ≤ f k ω) :
    runMax f n ω ≤ ∑ k ∈ range (n + 1), f k ω := by
  obtain ⟨k, hk, hMk⟩ := exists_mem_eq_sup' nonempty_range_add_one fun k => f k ω
  rw [runMax, hMk]
  exact single_le_sum (fun k _ => h0 k) hk

/-- The running maximum of nonnegative `Lᵖ` functions is in `Lᵖ`. -/
lemma memLp_runMax {f : ℕ → Ω → ℝ} {n : ℕ} {p : ℝ≥0∞} (hm : ∀ k ≤ n, Measurable (f k))
    (h0 : ∀ k ω, 0 ≤ f k ω) (hL : ∀ k ≤ n, MemLp (f k) p μ) : MemLp (runMax f n) p μ := by
  refine (memLp_finsetSum _ fun k hk => hL k (Nat.lt_succ_iff.1 (mem_range.1 hk))).of_le
    (measurable_range_sup'' hm).aestronglyMeasurable (ae_of_all _ fun ω => ?_)
  rw [Real.norm_of_nonneg ((h0 0 ω).trans (le_runMax f (Nat.zero_le n) ω)),
    Real.norm_of_nonneg (sum_nonneg fun k _ => h0 k ω)]
  exact runMax_le_sum fun k => h0 k ω

/-- **Doob's L² maximal inequality**: for a nonnegative submartingale with `f_n` square integrable,
`E (max_(k <= n) f_k)² <= 4 E f_n²`. -/
theorem lintegral_runMax_sq_le [IsFiniteMeasure μ] {𝓕 : Filtration ℕ m0} {f : ℕ → Ω → ℝ}
    (hsub : Submartingale f 𝓕 μ) (hnn : 0 ≤ f) (n : ℕ) (hL2 : MemLp (f n) 2 μ) :
    ∫⁻ ω, ENNReal.ofReal (runMax f n ω ^ 2) ∂μ ≤ 4 * ∫⁻ ω, ENNReal.ofReal (f n ω ^ 2) ∂μ := by
  have hmeas : ∀ k, Measurable (f k) := fun k => (hsub.stronglyMeasurable k).measurable.le (𝓕.le k)
  have hM : Measurable (runMax f n) := measurable_range_sup'' fun k _ => hmeas k
  have hM0 : ∀ ω, 0 ≤ runMax f n ω := fun ω => (hnn 0 ω).trans (le_runMax f (Nat.zero_le n) ω)
  set X := ∫⁻ ω, ENNReal.ofReal (runMax f n ω ^ 2) ∂μ
  -- layer cake: `E M² = ∫_(t>0) 2t P(t <= M) dt`
  have layer : X = ∫⁻ t in Ioi 0, μ {ω | t ≤ runMax f n ω} * ENNReal.ofReal (2 * t) := by
    rw [← lintegral_comp_eq_lintegral_meas_le_mul (g := fun t => 2 * t) μ (ae_of_all _ hM0) hM.aemeasurable
      (fun t _ => Continuous.intervalIntegrable (by fun_prop) _ _)
      ((ae_restrict_mem measurableSet_Ioi).mono fun t ht => mul_nonneg zero_le_two (le_of_lt ht))]
    refine lintegral_congr fun ω => ?_
    rw [intervalIntegral.integral_const_mul, integral_id]
    ring_nf
  -- Doob's weak inequality `t P(t <= M) <= E[f_n ; t <= M]`, the right side as the measure `f_n dμ`
  set ν := μ.withDensity fun ω => ENNReal.ofReal (f n ω)
  have weak : ∀ t ∈ Ioi (0 : ℝ), μ {ω | t ≤ runMax f n ω} * ENNReal.ofReal (2 * t) ≤
      2 * ν {ω | t ≤ runMax f n ω} := by
    intro t (ht : 0 < t)
    have h := maximal_ineq hsub hnn (ε := t.toNNReal) n
    rw [Real.coe_toNNReal _ ht.le] at h
    rw [withDensity_apply _ (measurableSet_le measurable_const hM),
      ← ofReal_integral_eq_lintegral_ofReal (hsub.integrable n).integrableOn (ae_of_all _ fun ω => hnn n ω),
      ENNReal.ofReal_mul zero_le_two, ENNReal.ofReal_ofNat, mul_comm, mul_assoc]
    exact mul_le_mul_right h 2
  have hX : X ≤ 2 * ∫⁻ ω, ENNReal.ofReal (f n ω) * ENNReal.ofReal (runMax f n ω) ∂μ := by
    have hν : ∫⁻ ω, ENNReal.ofReal (runMax f n ω) ∂ν =
        ∫⁻ ω, ENNReal.ofReal (f n ω) * ENNReal.ofReal (runMax f n ω) ∂μ :=
      lintegral_withDensity_eq_lintegral_mul μ (hmeas n).ennreal_ofReal hM.ennreal_ofReal
    rw [layer, ← hν, lintegral_eq_lintegral_meas_le ν (ae_of_all _ hM0) hM.aemeasurable,
      ← lintegral_const_mul' 2 _ (by simp)]
    exact setLIntegral_mono' measurableSet_Ioi weak
  -- `2 f M <= 2 f² + M²/2` pointwise, then absorb `X/2` (finite)
  have amgm : ∀ ω, 2 * (ENNReal.ofReal (f n ω) * ENNReal.ofReal (runMax f n ω)) ≤
      2 * ENNReal.ofReal (f n ω ^ 2) + 2⁻¹ * ENNReal.ofReal (runMax f n ω ^ 2) := by
    intro ω
    rw [← ENNReal.ofReal_mul (hnn n ω), ← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_inv_of_pos two_pos,
      ← ENNReal.ofReal_mul zero_le_two, ← ENNReal.ofReal_mul zero_le_two, ← ENNReal.ofReal_mul (by norm_num),
      ← ENNReal.ofReal_add (by positivity) (by positivity)]
    exact ENNReal.ofReal_le_ofReal (by nlinarith [sq_nonneg (2 * f n ω - runMax f n ω)])
  -- `0 <= f_k <= E[f_n | 𝓕 k]` puts every earlier term in L²
  have hL2k : ∀ k ≤ n, MemLp (f k) 2 μ := fun k hk =>
    (hL2.condExp (m := 𝓕 k) (by norm_num)).of_le (hsub.stronglyMeasurable k |>.mono (𝓕.le k)).aestronglyMeasurable
      ((hsub.ae_le_condExp hk).mono fun ω h => by
        rw [Real.norm_of_nonneg (hnn k ω), Real.norm_of_nonneg ((hnn k ω).trans h)]
        exact h)
  have hfin : X ≠ ⊤ :=
    ((memLp_runMax (fun k _ => hmeas k) hnn hL2k).integrable_sq.lintegral_lt_top).ne
  have hX2 : X ≤ 2 * ∫⁻ ω, ENNReal.ofReal (f n ω ^ 2) ∂μ + X / 2 := by
    refine hX.trans ?_
    rw [← lintegral_const_mul' 2 _ (by simp), ← lintegral_const_mul' 2 _ (by simp), ENNReal.div_eq_inv_mul,
      ← lintegral_const_mul' 2⁻¹ _ (by simp), ← lintegral_add_left (((hmeas n).pow_const 2).ennreal_ofReal.const_mul 2)]
    exact lintegral_mono amgm
  have half : X / 2 ≤ 2 * ∫⁻ ω, ENNReal.ofReal (f n ω ^ 2) ∂μ := by
    exact (ENNReal.add_le_add_iff_right (ENNReal.div_ne_top hfin two_ne_zero)).1
      (by rw [ENNReal.add_halves]; exact hX2)
  calc X = 2 * (X / 2) := (ENNReal.mul_div_cancel two_ne_zero ENNReal.ofNat_ne_top).symm
    _ ≤ 2 * (2 * ∫⁻ ω, ENNReal.ofReal (f n ω ^ 2) ∂μ) := mul_le_mul_right half 2
    _ = _ := by rw [← mul_assoc]; norm_num

/-- A conditional expectation's positive part is a nonnegative submartingale, square integrable with the variable. -/
lemma condExp_posPart_submartingale [IsFiniteMeasure μ] (𝓕 : Filtration ℕ m0) {Y : Ω → ℝ} (hY : MemLp Y 2 μ) :
    Submartingale (fun k ω => max (μ[Y | 𝓕 k] ω) 0) 𝓕 μ ∧ (∀ k ω, 0 ≤ max (μ[Y | 𝓕 k] ω) 0) ∧
      ∀ k, MemLp (fun ω => max (μ[Y | 𝓕 k] ω) 0) 2 μ :=
  ⟨(martingale_condExp Y 𝓕 μ).submartingale.pos, fun _ _ => le_max_right _ _,
    fun _ => (hY.condExp (by norm_num)).pos_part⟩

/-- At the last index of a filtration under which `Y` is measurable, the positive part of `E[Y | 𝓕 n]` is `Y⁺`. -/
lemma condExp_posPart_last [IsFiniteMeasure μ] (𝓕 : Filtration ℕ m0) {n : ℕ} {Y : Ω → ℝ}
    (hYm : StronglyMeasurable[𝓕 n] Y) (hY : Integrable Y μ) (ω : Ω) :
    ENNReal.ofReal (max (μ[Y | 𝓕 n] ω) 0 ^ 2) ≤ ENNReal.ofReal (Y ω ^ 2) := by
  rw [condExp_of_stronglyMeasurable (𝓕.le n) hYm hY]
  refine ENNReal.ofReal_le_ofReal ?_
  rcases le_total (Y ω) 0 with h | h
  · rw [max_eq_right h]; nlinarith [sq_nonneg (Y ω)]
  · rw [max_eq_left h]

/-- **Doob over intervals.** Let `g l m >= 0` (`l <= m <= L`) be dominated by two conditional expectations:
forward, `g l m <= E[Y | 𝓕 m]` with `Y = max_(l <= L) g l L` measurable for `𝓕 L`; backward, along a second filtration
`𝓖`, `g l L <= E[Z | 𝓖 (L - l)]` with `Z` square integrable and measurable for `𝓖 L`. Then
`E sup_(l <= m <= L) g(l,m)² <= 16 E Z²`: depth enters only through the endpoint.
Init-suffix item 2 of `docs/research/hdepth_one_step.md` (`NORMALIZED_STREAM_TRANSPORT`), at `p = 2` (its
`(p/(p-1))^(2p) = 16`): `g l m = |λ|^-(m-l) ||Ã_(m-1)...Ã_l||`, `𝓕 m = σ(Ã_(<m))`, `𝓖 k = σ(Ã_(>=L-k))`,
`Z = g 0 L`. The two domination hypotheses are the doc's Jensen steps (`E Ã_j = λ I`, independence), derived in
`IndepProduct` (`lintegral_sup_interval_sq_le_of_iIndep`). -/
theorem lintegral_sup_interval_sq_le [IsFiniteMeasure μ] {𝓕 𝓖 : Filtration ℕ m0} {L : ℕ}
    {g : ℕ → ℕ → Ω → ℝ} {Z : Ω → ℝ} (hg0 : ∀ l m ω, 0 ≤ g l m ω)
    (hgL : ∀ l ≤ L, StronglyMeasurable[𝓕 L] (g l L)) (hZm : StronglyMeasurable[𝓖 L] Z) (hZ : MemLp Z 2 μ)
    (hfwd : ∀ l m, l ≤ m → m ≤ L → g l m ≤ᵐ[μ] μ[runMax (fun l => g l L) L | 𝓕 m])
    (hbwd : ∀ l ≤ L, g l L ≤ᵐ[μ] μ[Z | 𝓖 (L - l)]) :
    ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (g l m ω ^ 2) ∂μ ≤
      16 * ∫⁻ ω, ENNReal.ofReal (Z ω ^ 2) ∂μ := by
  set Y := runMax (fun l => g l L) L
  obtain ⟨hNsub, hN0, hN2⟩ := condExp_posPart_submartingale 𝓖 hZ
  set N := fun k ω => max (μ[Z | 𝓖 k] ω) 0
  -- backward: `Y <= max_k N_k`
  have hYN : ∀ᵐ ω ∂μ, Y ω ≤ runMax N L ω := by
    have h : ∀ᵐ ω ∂μ, ∀ l, l ≤ L → g l L ω ≤ μ[Z | 𝓖 (L - l)] ω := by
      refine ae_all_iff.2 fun l => ?_
      by_cases hl : l ≤ L
      · exact (hbwd l hl).mono fun ω h _ => h
      · exact ae_of_all _ fun ω h => absurd h hl
    filter_upwards [h] with ω h
    exact sup'_le _ _ fun l hl => (h l (Nat.lt_succ_iff.1 (mem_range.1 hl))).trans
      ((le_max_left _ _).trans (le_runMax N (Nat.sub_le L l) ω))
  have hY0 : ∀ ω, 0 ≤ Y ω := fun ω => (hg0 0 L ω).trans (le_runMax (fun l => g l L) (Nat.zero_le L) ω)
  have hYm' : Measurable[𝓕 L] Y :=
    @Finset.measurable_range_sup'' ℝ _ Ω (𝓕 L) _ _ _ _ fun l hl => (hgL l hl).measurable
  have hYm : StronglyMeasurable[𝓕 L] Y := hYm'.stronglyMeasurable
  have hNmax : MemLp (runMax N L) 2 μ :=
    memLp_runMax (fun k _ => (hNsub.stronglyMeasurable k).measurable.le (𝓖.le k)) hN0 fun k _ => hN2 k
  have hY2 : MemLp Y 2 μ := by
    refine hNmax.of_le (hYm.mono (𝓕.le L)).aestronglyMeasurable ?_
    filter_upwards [hYN] with ω h
    rw [Real.norm_of_nonneg (hY0 ω), Real.norm_of_nonneg ((hN0 0 ω).trans (le_runMax N (Nat.zero_le L) ω))]
    exact h
  have hEY : ∫⁻ ω, ENNReal.ofReal (Y ω ^ 2) ∂μ ≤ 4 * ∫⁻ ω, ENNReal.ofReal (Z ω ^ 2) ∂μ := by
    calc ∫⁻ ω, ENNReal.ofReal (Y ω ^ 2) ∂μ ≤ ∫⁻ ω, ENNReal.ofReal (runMax N L ω ^ 2) ∂μ :=
          lintegral_mono_ae (hYN.mono fun ω h => ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ (hY0 ω) h 2))
      _ ≤ 4 * ∫⁻ ω, ENNReal.ofReal (N L ω ^ 2) ∂μ := lintegral_runMax_sq_le hNsub hN0 L (hN2 L)
      _ ≤ _ := mul_le_mul_right
          (lintegral_mono fun ω => condExp_posPart_last 𝓖 hZm (hZ.integrable (by norm_num)) ω) 4
  -- forward: every `g l m` is below `max_m M_m`, `M_m = E[Y | 𝓕 m]⁺`
  obtain ⟨hMsub, hM0, hM2⟩ := condExp_posPart_submartingale 𝓕 hY2
  set M := fun k ω => max (μ[Y | 𝓕 k] ω) 0
  have hgM : ∀ᵐ ω ∂μ, ∀ l m, l ≤ m ∧ m ≤ L → g l m ω ≤ runMax M L ω := by
    refine ae_all_iff.2 fun l => ae_all_iff.2 fun m => ?_
    by_cases hlm : l ≤ m ∧ m ≤ L
    · exact (hfwd l m hlm.1 hlm.2).mono fun ω h _ => h.trans ((le_max_left _ _).trans (le_runMax M hlm.2 ω))
    · exact ae_of_all _ fun ω h => absurd h hlm
  calc ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (g l m ω ^ 2) ∂μ
      ≤ ∫⁻ ω, ENNReal.ofReal (runMax M L ω ^ 2) ∂μ := by
        refine lintegral_mono_ae (hgM.mono fun ω h => iSup_le fun l => iSup_le fun m => iSup_le fun hlm => ?_)
        exact ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ (hg0 l m ω) (h l m hlm) 2)
    _ ≤ 4 * ∫⁻ ω, ENNReal.ofReal (M L ω ^ 2) ∂μ := lintegral_runMax_sq_le hMsub hM0 L (hM2 L)
    _ ≤ 4 * ∫⁻ ω, ENNReal.ofReal (Y ω ^ 2) ∂μ := mul_le_mul_right
        (lintegral_mono fun ω => condExp_posPart_last 𝓕 hYm (hY2.integrable (by norm_num)) ω) 4
    _ ≤ 4 * (4 * ∫⁻ ω, ENNReal.ofReal (Z ω ^ 2) ∂μ) := mul_le_mul_right hEY 4
    _ = _ := by rw [← mul_assoc]; norm_num

end TensorEngine.StreamTransport
