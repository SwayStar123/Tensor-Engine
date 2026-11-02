/- Doob's Lᵖ maximal inequality (`p > 1`) and its two-parameter form over intervals: init-transport item 2 ("Doob over
   intervals") of `docs/research/normalized_stream.md`, the step that makes the supremum of the stream Jacobian over all
   intervals in `NORMALIZED_STREAM_TRANSPORT` depend on depth only through the endpoint product. Mathlib has Doob's
   weak maximal inequality (`MeasureTheory.maximal_ineq`); the Lᵖ form is derived here from it with the layer-cake
   formula and Hölder. -/
import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.MeasureTheory.Integral.Layercake
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Integral
import Mathlib.MeasureTheory.Integral.MeanInequalities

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

/-- A real function with finite `E |Z|^p` (`p > 0`) is in `Lᵖ`. -/
lemma memLp_of_lintegral_abs_rpow_ne_top {Z : Ω → ℝ} (hZ : AEMeasurable Z μ) {p : ℝ} (hp : 0 < p)
    (hfin : ∫⁻ ω, ENNReal.ofReal (|Z ω| ^ p) ∂μ ≠ ⊤) : MemLp Z (ENNReal.ofReal p) μ := by
  rw [← integrable_norm_rpow_iff hZ.aestronglyMeasurable (ENNReal.ofReal_pos.2 hp).ne' ENNReal.ofReal_ne_top,
    ENNReal.toReal_ofReal hp.le]
  refine ⟨(hZ.norm.pow_const p).aestronglyMeasurable, ?_⟩
  simp_rw [Real.norm_eq_abs]
  exact (hasFiniteIntegral_iff_ofReal (ae_of_all _ fun ω => by positivity)).2 (lt_top_iff_ne_top.2 hfin)

/-- **Doob's Lᵖ maximal inequality** (`p > 1`): for a nonnegative submartingale,
`E (max_(k <= n) f_k)^p <= (p/(p-1))^p E f_n^p` (trivial when the right side is infinite). -/
theorem lintegral_runMax_rpow_le [IsFiniteMeasure μ] {𝓕 : Filtration ℕ m0} {f : ℕ → Ω → ℝ}
    (hsub : Submartingale f 𝓕 μ) (hnn : 0 ≤ f) (n : ℕ) {p : ℝ} (hp : 1 < p) :
    ∫⁻ ω, ENNReal.ofReal (runMax f n ω ^ p) ∂μ ≤
      ENNReal.ofReal ((p / (p - 1)) ^ p) * ∫⁻ ω, ENNReal.ofReal (f n ω ^ p) ∂μ := by
  have hmeas : ∀ k, Measurable (f k) := fun k => (hsub.stronglyMeasurable k).measurable.le (𝓕.le k)
  have hM : Measurable (runMax f n) := measurable_range_sup'' fun k _ => hmeas k
  have hM0 : ∀ ω, 0 ≤ runMax f n ω := fun ω => (hnn 0 ω).trans (le_runMax f (Nat.zero_le n) ω)
  set q := p / (p - 1)
  have hpq : p.HolderConjugate q := Real.HolderConjugate.conjExponent hp
  have hp0 : 0 < p := hpq.pos
  have hq0 : 0 < q := hpq.symm.pos
  set X := ∫⁻ ω, ENNReal.ofReal (runMax f n ω ^ p) ∂μ
  set F := ∫⁻ ω, ENNReal.ofReal (f n ω ^ p) ∂μ
  by_cases hF : F = ⊤
  · rw [hF, ENNReal.mul_top (ENNReal.ofReal_pos.2 (Real.rpow_pos_of_pos hq0 p)).ne']
    exact le_top
  have hLp : MemLp (f n) (ENNReal.ofReal p) μ :=
    memLp_of_lintegral_abs_rpow_ne_top (hmeas n).aemeasurable hp0 (by simp_rw [abs_of_nonneg (hnn n _)]; exact hF)
  -- Doob's weak inequality `t P(t <= M) <= E[f_n ; t <= M]` times `t^(p-2)`, the right side as the measure `f_n dμ`
  set ν := μ.withDensity fun ω => ENNReal.ofReal (f n ω)
  have weak : ∀ t ∈ Ioi (0 : ℝ), μ {ω | t ≤ runMax f n ω} * ENNReal.ofReal (t ^ (p - 1)) ≤
      ν {ω | t ≤ runMax f n ω} * ENNReal.ofReal (t ^ (p - 1 - 1)) := by
    intro t (ht : 0 < t)
    have h := maximal_ineq hsub hnn (ε := t.toNNReal) n
    rw [Real.coe_toNNReal _ ht.le] at h
    have ht1 : t ^ (p - 1) = t * t ^ (p - 1 - 1) := by
      rw [Real.rpow_sub_one ht.ne' (p - 1)]
      field_simp
    rw [withDensity_apply _ (measurableSet_le measurable_const hM),
      ← ofReal_integral_eq_lintegral_ofReal (hsub.integrable n).integrableOn (ae_of_all _ fun ω => hnn n ω), ht1,
      ENNReal.ofReal_mul ht.le, ← mul_assoc, mul_comm (μ _)]
    exact mul_le_mul_left h _
  -- layer cake for `μ` (exponent `p`) and for `ν` (exponent `p - 1`): `E M^p <= q E[f_n M^(p-1)]`
  have hX : X ≤ ENNReal.ofReal q *
      ∫⁻ ω, ENNReal.ofReal (f n ω) * ENNReal.ofReal (runMax f n ω ^ (p - 1)) ∂μ := by
    have hν : ∫⁻ ω, ENNReal.ofReal (runMax f n ω ^ (p - 1)) ∂ν =
        ∫⁻ ω, ENNReal.ofReal (f n ω) * ENNReal.ofReal (runMax f n ω ^ (p - 1)) ∂μ :=
      lintegral_withDensity_eq_lintegral_mul μ (hmeas n).ennreal_ofReal (hM.pow_const _).ennreal_ofReal
    rw [← hν, lintegral_rpow_eq_lintegral_meas_le_mul ν (ae_of_all _ hM0) hM.aemeasurable hpq.sub_one_pos,
      ← mul_assoc, ← ENNReal.ofReal_mul hq0.le, mul_comm q, hpq.sub_one_mul_conj,
      show X = _ from lintegral_rpow_eq_lintegral_meas_le_mul μ (ae_of_all _ hM0) hM.aemeasurable hp0]
    exact mul_le_mul_right (setLIntegral_mono' measurableSet_Ioi weak) _
  -- Hölder: `E[f_n M^(p-1)] <= (E f_n^p)^(1/p) (E M^p)^(1/q)`
  have holder : ∫⁻ ω, ENNReal.ofReal (f n ω) * ENNReal.ofReal (runMax f n ω ^ (p - 1)) ∂μ ≤
      F ^ (1 / p) * X ^ (1 / q) := by
    refine (ENNReal.lintegral_mul_le_Lp_mul_Lq μ hpq (hmeas n).ennreal_ofReal.aemeasurable
      (hM.pow_const _).ennreal_ofReal.aemeasurable).trans_eq ?_
    congr 2 <;> refine lintegral_congr fun ω => ?_
    · exact ENNReal.ofReal_rpow_of_nonneg (hnn n ω) hp0.le
    · rw [ENNReal.ofReal_rpow_of_nonneg (Real.rpow_nonneg (hM0 ω) _) hq0.le, ← Real.rpow_mul (hM0 ω),
        hpq.sub_one_mul_conj]
  -- `0 <= f_k <= E[f_n | 𝓕 k]` puts every earlier term in Lᵖ, so `X` is finite
  have hLpk : ∀ k ≤ n, MemLp (f k) (ENNReal.ofReal p) μ := fun k hk =>
    (hLp.condExp (m := 𝓕 k) (ENNReal.one_le_ofReal.2 hp.le)).of_le
      (hsub.stronglyMeasurable k |>.mono (𝓕.le k)).aestronglyMeasurable
      ((hsub.ae_le_condExp hk).mono fun ω h => by
        rw [Real.norm_of_nonneg (hnn k ω), Real.norm_of_nonneg ((hnn k ω).trans h)]
        exact h)
  have hfin : X ≠ ⊤ := by
    have h := ((memLp_runMax (fun k _ => hmeas k) hnn hLpk).integrable_norm_rpow
      (ENNReal.ofReal_pos.2 hp0).ne' ENNReal.ofReal_ne_top).lintegral_lt_top
    simp_rw [ENNReal.toReal_ofReal hp0.le, Real.norm_of_nonneg (hM0 _)] at h
    exact h.ne
  -- absorb `X^(1/q)` (finite, nonzero) and raise to the power `p`
  by_cases hX0 : X = 0
  · rw [hX0]
    exact bot_le
  have hXq0 : X ^ (1 / q) ≠ 0 := (ENNReal.rpow_pos (pos_iff_ne_zero.2 hX0) hfin).ne'
  have hXqt : X ^ (1 / q) ≠ ⊤ := ENNReal.rpow_ne_top_of_nonneg hpq.symm.one_div_nonneg hfin
  have key : X ^ (1 / p) ≤ ENNReal.ofReal q * F ^ (1 / p) := by
    refine (ENNReal.mul_le_mul_iff_left hXq0 hXqt).1 ?_
    rw [← ENNReal.rpow_add _ _ hX0 hfin, hpq.one_div_add_one_div, one_div_one, ENNReal.rpow_one, mul_assoc]
    exact hX.trans (mul_le_mul_right holder _)
  calc X = (X ^ (1 / p)) ^ p := by rw [← ENNReal.rpow_mul, one_div_mul_cancel hp0.ne', ENNReal.rpow_one]
    _ ≤ (ENNReal.ofReal q * F ^ (1 / p)) ^ p := ENNReal.rpow_le_rpow key hp0.le
    _ = _ := by
      rw [ENNReal.mul_rpow_of_nonneg _ _ hp0.le, ← ENNReal.rpow_mul, one_div_mul_cancel hp0.ne', ENNReal.rpow_one,
        ENNReal.ofReal_rpow_of_nonneg hq0.le hp0.le]

/-- A conditional expectation's positive part is a nonnegative submartingale, in `Lᵖ` (`p >= 1`) with the variable. -/
lemma condExp_posPart_submartingale [IsFiniteMeasure μ] (𝓕 : Filtration ℕ m0) {Y : Ω → ℝ} {p : ℝ≥0∞} (hp : 1 ≤ p)
    (hY : MemLp Y p μ) :
    Submartingale (fun k ω => max (μ[Y | 𝓕 k] ω) 0) 𝓕 μ ∧ (∀ k ω, 0 ≤ max (μ[Y | 𝓕 k] ω) 0) ∧
      ∀ k, MemLp (fun ω => max (μ[Y | 𝓕 k] ω) 0) p μ :=
  ⟨(martingale_condExp Y 𝓕 μ).submartingale.pos, fun _ _ => le_max_right _ _,
    fun _ => (hY.condExp hp).pos_part⟩

/-- At the last index of a filtration under which `Y` is measurable, `E[Y | 𝓕 n]⁺ = Y⁺`, so its `p`-th power is at most
`|Y|^p`. -/
lemma condExp_posPart_last [IsFiniteMeasure μ] (𝓕 : Filtration ℕ m0) {n : ℕ} {Y : Ω → ℝ}
    (hYm : StronglyMeasurable[𝓕 n] Y) (hY : Integrable Y μ) {p : ℝ} (hp : 0 ≤ p) (ω : Ω) :
    ENNReal.ofReal (max (μ[Y | 𝓕 n] ω) 0 ^ p) ≤ ENNReal.ofReal (|Y ω| ^ p) := by
  rw [condExp_of_stronglyMeasurable (𝓕.le n) hYm hY]
  exact ENNReal.ofReal_le_ofReal
    (Real.rpow_le_rpow (le_max_right _ _) (max_le (le_abs_self _) (abs_nonneg _)) hp)

/-- **Doob over intervals.** Let `g l m >= 0` (`l <= m <= L`) be dominated by two conditional expectations:
forward, `g l m <= E[Y | 𝓕 m]` with `Y = max_(l <= L) g l L` measurable for `𝓕 L`; backward, along a second filtration
`𝓖`, `g l L <= E[Z | 𝓖 (L - l)]` with `Z` measurable for `𝓖 L`. Then, for every `p > 1`,
`E sup_(l <= m <= L) g(l,m)^p <= (p/(p-1))^(2p) E |Z|^p` (trivial when the right side is infinite): depth enters only
through the endpoint.
Init-transport item 2 of `docs/research/normalized_stream.md` (`NORMALIZED_STREAM_TRANSPORT`):
`g l m = |λ|^-(m-l) ||Ã_(m-1)...Ã_l||`, `𝓕 m = σ(Ã_(<m))`, `𝓖 k = σ(Ã_(>=L-k))`, `Z = g 0 L`. The two domination
hypotheses are the doc's Jensen steps (`E Ã_j = λ I`, independence), derived in `IndepProduct`
(`lintegral_sup_interval_rpow_le_of_iIndep`). -/
theorem lintegral_sup_interval_rpow_le [IsFiniteMeasure μ] {𝓕 𝓖 : Filtration ℕ m0} {L : ℕ}
    {g : ℕ → ℕ → Ω → ℝ} {Z : Ω → ℝ} {p : ℝ} (hp : 1 < p) (hg0 : ∀ l m ω, 0 ≤ g l m ω)
    (hgL : ∀ l ≤ L, StronglyMeasurable[𝓕 L] (g l L)) (hZm : StronglyMeasurable[𝓖 L] Z)
    (hfwd : ∀ l m, l ≤ m → m ≤ L → g l m ≤ᵐ[μ] μ[runMax (fun l => g l L) L | 𝓕 m])
    (hbwd : ∀ l ≤ L, g l L ≤ᵐ[μ] μ[Z | 𝓖 (L - l)]) :
    ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (g l m ω ^ p) ∂μ ≤
      ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (|Z ω| ^ p) ∂μ := by
  have hp0 : 0 < p := one_pos.trans hp
  have hp1 : 1 ≤ ENNReal.ofReal p := ENNReal.one_le_ofReal.2 hp.le
  have hq0 : 0 < p / (p - 1) := div_pos hp0 (sub_pos.2 hp)
  by_cases hfin : ∫⁻ ω, ENNReal.ofReal (|Z ω| ^ p) ∂μ = ⊤
  · rw [hfin, ENNReal.mul_top (ENNReal.ofReal_pos.2 (Real.rpow_pos_of_pos hq0 _)).ne']
    exact le_top
  have hZ := memLp_of_lintegral_abs_rpow_ne_top ((hZm.mono (𝓖.le L)).measurable.aemeasurable (μ := μ)) hp0 hfin
  set c := ENNReal.ofReal ((p / (p - 1)) ^ p)
  set Y := runMax (fun l => g l L) L
  obtain ⟨hNsub, hN0, hNp⟩ := condExp_posPart_submartingale 𝓖 hp1 hZ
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
  have hNmax : MemLp (runMax N L) (ENNReal.ofReal p) μ :=
    memLp_runMax (fun k _ => (hNsub.stronglyMeasurable k).measurable.le (𝓖.le k)) hN0 fun k _ => hNp k
  have hYp : MemLp Y (ENNReal.ofReal p) μ := by
    refine hNmax.of_le (hYm.mono (𝓕.le L)).aestronglyMeasurable ?_
    filter_upwards [hYN] with ω h
    rw [Real.norm_of_nonneg (hY0 ω), Real.norm_of_nonneg ((hN0 0 ω).trans (le_runMax N (Nat.zero_le L) ω))]
    exact h
  have hEY : ∫⁻ ω, ENNReal.ofReal (|Y ω| ^ p) ∂μ ≤ c * ∫⁻ ω, ENNReal.ofReal (|Z ω| ^ p) ∂μ := by
    calc ∫⁻ ω, ENNReal.ofReal (|Y ω| ^ p) ∂μ ≤ ∫⁻ ω, ENNReal.ofReal (runMax N L ω ^ p) ∂μ :=
          lintegral_mono_ae (hYN.mono fun ω h => ENNReal.ofReal_le_ofReal
            (Real.rpow_le_rpow (abs_nonneg _) ((abs_of_nonneg (hY0 ω)).trans_le h) hp0.le))
      _ ≤ c * ∫⁻ ω, ENNReal.ofReal (N L ω ^ p) ∂μ := lintegral_runMax_rpow_le hNsub hN0 L hp
      _ ≤ _ := mul_le_mul_right
          (lintegral_mono fun ω => condExp_posPart_last 𝓖 hZm (hZ.integrable hp1) hp0.le ω) c
  -- forward: every `g l m` is below `max_m M_m`, `M_m = E[Y | 𝓕 m]⁺`
  obtain ⟨hMsub, hM0, -⟩ := condExp_posPart_submartingale 𝓕 hp1 hYp
  set M := fun k ω => max (μ[Y | 𝓕 k] ω) 0
  have hgM : ∀ᵐ ω ∂μ, ∀ l m, l ≤ m ∧ m ≤ L → g l m ω ≤ runMax M L ω := by
    refine ae_all_iff.2 fun l => ae_all_iff.2 fun m => ?_
    by_cases hlm : l ≤ m ∧ m ≤ L
    · exact (hfwd l m hlm.1 hlm.2).mono fun ω h _ => h.trans ((le_max_left _ _).trans (le_runMax M hlm.2 ω))
    · exact ae_of_all _ fun ω h => absurd h hlm
  calc ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (g l m ω ^ p) ∂μ
      ≤ ∫⁻ ω, ENNReal.ofReal (runMax M L ω ^ p) ∂μ := by
        refine lintegral_mono_ae (hgM.mono fun ω h => iSup_le fun l => iSup_le fun m => iSup_le fun hlm => ?_)
        exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow (hg0 l m ω) (h l m hlm) hp0.le)
    _ ≤ c * ∫⁻ ω, ENNReal.ofReal (M L ω ^ p) ∂μ := lintegral_runMax_rpow_le hMsub hM0 L hp
    _ ≤ c * ∫⁻ ω, ENNReal.ofReal (|Y ω| ^ p) ∂μ := mul_le_mul_right
        (lintegral_mono fun ω => condExp_posPart_last 𝓕 hYm (hYp.integrable hp1) hp0.le ω) c
    _ ≤ c * (c * ∫⁻ ω, ENNReal.ofReal (|Z ω| ^ p) ∂μ) := mul_le_mul_right hEY c
    _ = _ := by
      rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity), ← Real.rpow_add hq0, two_mul]

end TensorEngine.StreamTransport
