import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
<<<<<<< ours
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
=======
import Mathlib.MeasureTheory.Function.UniformIntegrable
>>>>>>> theirs
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.Readouts.UniformLimits

/-!
# The Gaussian-projection certificate's probabilistic steps (p20 Lemmas 4.1, 4.2)

Lemma 4.1: pointwise limits in probability plus a `q`-th moment bound on the Lipschitz constants give
uniform limits in probability (on any compact metric parameter space, the box `[0,1]^m` included).
Lemma 4.2's two probabilistic steps: a conditionally Gaussian vector whose conditional covariance
converges in probability has Gaussian limiting characteristic function; and the maximum of finitely
many nonnegative variables has mean at most `N^{1/q}` times their largest `L^q` norm (the dyadic
chaining increment bound (4.8)).
-/

namespace TensorEngine.Readouts

open MeasureTheory Filter Topology

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Lemma 4.1: the limit is `L`-Lipschitz and the convergence is uniform in probability. -/
theorem uniform_limit_in_probability {X : Type*} [MetricSpace X] [CompactSpace X]
    (B : ℕ → Ω → X → ℝ) (b : X → ℝ) (K : ℕ → Ω → ℝ) (L q : ℝ) (hq : 1 ≤ q) (hL : 0 ≤ L)
    (hBm : ∀ d x, Measurable fun ω => B d ω x) (hKm : ∀ d, Measurable (K d))
    (hK0 : ∀ d ω, 0 ≤ K d ω) (hKi : ∀ d, Integrable (fun ω => K d ω ^ q) μ)
    (hKq : ∀ d, ∫ ω, K d ω ^ q ∂μ ≤ L ^ q)
    (hlip : ∀ d ω x y, |B d ω x - B d ω y| ≤ K d ω * dist x y)
    (hpt : ∀ x, TendstoInMeasure μ (fun d ω => B d ω x) atTop (fun _ => b x)) :
    (∀ x y, |b x - b y| ≤ L * dist x y) ∧
      ∀ η > 0, Tendsto (fun d => μ {ω | ∃ x, η < |B d ω x - b x|}) atTop (𝓝 0) := by
  sorry

-- The pointwise PSD hypothesis records that each `Kd` is a covariance and bounds the integrands.
/-- Lemma 4.2, finite-dimensional laws: if `Y_d` is conditionally centred Gaussian given `𝓑_d` with
covariance `K_d` (its conditional characteristic function is `exp(-½ tᵀ K_d t)`) and `K_d → K` in
probability entrywise, the characteristic functions converge to `exp(-½ tᵀ K t)`. -/
theorem charFun_tendsto_of_conditional_gaussian {k : ℕ} (𝓑 : ℕ → MeasurableSpace Ω)
    (h𝓑 : ∀ d, 𝓑 d ≤ ‹MeasurableSpace Ω›) (Y : ℕ → Ω → Fin k → ℝ)
    (Kd : ℕ → Ω → Fin k → Fin k → ℝ) (K : Fin k → Fin k → ℝ)
    (hY : ∀ d, Measurable (Y d)) (hKd : ∀ d i j, Measurable fun ω => Kd d ω i j)
    (hcond : ∀ d (t : Fin k → ℝ),
      μ[fun ω => Complex.exp (Complex.I * ∑ i, t i * Y d ω i) | 𝓑 d] =ᵐ[μ]
        fun ω => Complex.exp (-(∑ i, ∑ j, t i * Kd d ω i j * t j : ℝ) / 2))
    (hK : ∀ i j, TendstoInMeasure μ (fun d ω => Kd d ω i j) atTop (fun _ => K i j))
    (hKd_psd : ∀ d ω (u : Fin k → ℝ), 0 ≤ ∑ i, ∑ j, u i * Kd d ω i j * u j) (t : Fin k → ℝ) :
    Tendsto (fun d => ∫ ω, Complex.exp (Complex.I * ∑ i, t i * Y d ω i) ∂μ) atTop
      (𝓝 (Complex.exp (-(∑ i, ∑ j, t i * K i j * t j : ℝ) / 2))) := by
  let Qd : ℕ → Ω → ℝ := fun d ω => ∑ i, ∑ j, t i * Kd d ω i j * t j
  let Q : ℝ := ∑ i, ∑ j, t i * K i j * t j
  have add_tendsto {f g : ℕ → Ω → ℝ} {F G : Ω → ℝ}
      (hf : TendstoInMeasure μ f atTop F) (hg : TendstoInMeasure μ g atTop G) :
      TendstoInMeasure μ (fun n ω => f n ω + g n ω) atTop (fun ω => F ω + G ω) := by
    rw [tendstoInMeasure_iff_norm]
    intro ε hε
    have hf' := (tendstoInMeasure_iff_norm.mp hf) (ε / 2) (half_pos hε)
    have hg' := (tendstoInMeasure_iff_norm.mp hg) (ε / 2) (half_pos hε)
    convert tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hf'.add hg')
      (fun _ => by simp) (fun n => ?_) using 1 <;> simp
    calc
      μ {ω | ε ≤ ‖(f n ω + g n ω) - (F ω + G ω)‖} ≤
          μ ({ω | ε / 2 ≤ ‖f n ω - F ω‖} ∪ {ω | ε / 2 ≤ ‖g n ω - G ω‖}) := by
            apply measure_mono
            intro ω hω
            by_contra hnot
            simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hnot
            have htri : ‖(f n ω + g n ω) - (F ω + G ω)‖ ≤
                ‖f n ω - F ω‖ + ‖g n ω - G ω‖ := by
              convert norm_add_le (f n ω - F ω) (g n ω - G ω) using 1
              ring_nf
            simp only [Set.mem_setOf_eq] at hω
            linarith
      _ ≤ μ {ω | ε / 2 ≤ ‖f n ω - F ω‖} + μ {ω | ε / 2 ≤ ‖g n ω - G ω‖} :=
        measure_union_le _ _
  have smul_tendsto (c : ℝ) {f : ℕ → Ω → ℝ} {F : Ω → ℝ}
      (hf : TendstoInMeasure μ f atTop F) :
      TendstoInMeasure μ (fun n ω => c * f n ω) atTop (fun ω => c * F ω) := by
    by_cases hc : c = 0
    · rw [tendstoInMeasure_iff_norm]
      intro ε hε
      simp [hc, not_le_of_gt hε]
    rw [tendstoInMeasure_iff_norm]
    intro ε hε
    convert (tendstoInMeasure_iff_norm.mp hf) (ε / |c|) (div_pos hε (abs_pos.mpr hc)) using 1
    ext n
    congr 1
    ext ω
    simp only [Set.mem_setOf_eq]
    rw [← mul_sub, norm_mul, Real.norm_eq_abs]
    constructor <;> intro h
    · apply (div_le_iff₀' (abs_pos.mpr hc)).mpr
      simpa [mul_comm] using h
    · simpa [mul_comm] using (div_le_iff₀' (abs_pos.mpr hc)).mp h
  have hQ : TendstoInMeasure μ Qd atTop (fun _ => Q) := by
    dsimp [Qd, Q]
    classical
    have inner (i : Fin k) : TendstoInMeasure μ
        (fun d ω => ∑ j, t i * t j * Kd d ω i j) atTop
        (fun _ => ∑ j, t i * t j * K i j) := by
      have H : ∀ s : Finset (Fin k), TendstoInMeasure μ
          (fun d ω => ∑ j ∈ s, t i * t j * Kd d ω i j) atTop
          (fun _ => ∑ j ∈ s, t i * t j * K i j) := by
        intro s
        induction s using Finset.induction_on with
        | empty =>
          rw [tendstoInMeasure_iff_norm]
          intro ε hε
          simp [not_le_of_gt hε]
        | insert j s hjs hs =>
          simp only [Finset.sum_insert hjs]
          exact add_tendsto (smul_tendsto (t i * t j) (hK i j)) hs
      simpa using H Finset.univ
    have H : ∀ s : Finset (Fin k), TendstoInMeasure μ
        (fun d ω => ∑ i ∈ s, ∑ j, t i * t j * Kd d ω i j) atTop
        (fun _ => ∑ i ∈ s, ∑ j, t i * t j * K i j) := by
      intro s
      induction s using Finset.induction_on with
      | empty =>
        rw [tendstoInMeasure_iff_norm]
        intro ε hε
        simp [not_le_of_gt hε]
      | insert i s his hs =>
        simp only [Finset.sum_insert his]
        exact add_tendsto (inner i) hs
    simpa [mul_assoc, mul_left_comm, mul_comm] using H Finset.univ
  let E : ℝ → ℂ := fun x => Complex.exp (-(x : ℂ) / 2)
  have hE : TendstoInMeasure μ (fun d ω => E (Qd d ω)) atTop (fun _ => E Q) := by
    rw [tendstoInMeasure_iff_norm]
    intro ε hε
    have hcont : ContinuousAt E Q := by fun_prop
    obtain ⟨δ, hδ, hmap⟩ := Metric.continuousAt_iff.mp hcont ε hε
    have hq := (tendstoInMeasure_iff_dist.mp hQ) δ hδ
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hq
    · exact fun _ => bot_le
    intro d
    apply measure_mono
    intro ω hω
    contrapose! hω
    have := hmap (by simpa only [Set.mem_setOf_eq, not_le] using hω)
    simpa [dist_eq_norm] using this
  have hmeasE : ∀ d, AEStronglyMeasurable (fun ω => E (Qd d ω)) μ := by
    intro d
    apply Measurable.aestronglyMeasurable
    apply Complex.continuous_exp.measurable.comp
    fun_prop
  have hbound : ∀ d, (fun ω => ‖E (Qd d ω)‖) ≤ᵐ[μ] fun _ => (1 : ℝ) := by
    intro d
    filter_upwards [] with ω
    simp only [E, Complex.norm_exp]
    norm_num
    exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (hKd_psd d ω t)) (by norm_num)
  have hui : UnifIntegrable (fun d ω => E (Qd d ω)) 1 μ := by
    have hcui : UnifIntegrable (fun _ : ℕ => fun _ : Ω => (1 : ℂ)) 1 μ :=
      unifIntegrable_const le_rfl ENNReal.one_ne_top
        (memLp_const (μ := μ) (c := (1 : ℂ)))
    apply hcui.ae_mono hmeasE
    intro d
    filter_upwards [hbound d] with ω hω
    simpa [enorm_eq_nnnorm] using (show ‖E (Qd d ω)‖₊ ≤ 1 by exact_mod_cast hω)
  have hlimit_mem : MemLp (fun _ : Ω => E Q) 1 μ :=
    memLp_const (μ := μ) (c := E Q)
  have hlp := tendsto_Lp_finite_of_tendstoInMeasure le_rfl ENNReal.one_ne_top hmeasE
    hlimit_mem hui hE
  have hint : Tendsto (fun d => ∫ ω, E (Qd d ω) ∂μ) atTop (𝓝 (E Q)) := by
    have hlpr : Tendsto (fun d => (eLpNorm (fun ω => E (Qd d ω) - E Q) 1 μ).toReal)
        atTop (𝓝 0) := (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp hlp
    have hnorm : Tendsto (fun d => ‖∫ ω, E (Qd d ω) ∂μ - E Q‖) atTop (𝓝 0) := by
      refine squeeze_zero' (Eventually.of_forall fun d => norm_nonneg _) ?_ hlpr
      filter_upwards [] with d
      have hEd : Integrable (fun ω => E (Qd d ω)) μ :=
        Integrable.mono' (integrable_const (c := (1 : ℝ))) (hmeasE d) (hbound d)
      have hEc : Integrable (fun _ : Ω => E Q) μ := hlimit_mem.integrable le_rfl
      have hc : ∫ _ : Ω, E Q ∂μ = E Q := by simp
      calc
        ‖∫ ω, E (Qd d ω) ∂μ - E Q‖ = ‖∫ ω, E (Qd d ω) - E Q ∂μ‖ := by
          rw [integral_sub hEd hEc, hc]
        _ ≤ ∫ ω, ‖E (Qd d ω) - E Q‖ ∂μ := norm_integral_le_integral_norm _
        _ = (eLpNorm (fun ω => E (Qd d ω) - E Q) 1 μ).toReal := by
          have hm : AEStronglyMeasurable (fun ω => E (Qd d ω) - E Q) μ :=
            (hmeasE d).sub hlimit_mem.aestronglyMeasurable
          rw [integral_norm_eq_lintegral_enorm hm, ← eLpNorm_one_eq_lintegral_enorm hm]
    exact tendsto_iff_norm_sub_tendsto_zero.mpr hnorm
  rw [← show E Q = Complex.exp (-(Q : ℂ) / 2) by rfl]
  apply hint.congr'
  filter_upwards [] with d
  calc
    ∫ ω, E (Qd d ω) ∂μ =
        ∫ ω, μ[fun ω => Complex.exp (Complex.I * ∑ i, t i * Y d ω i) | 𝓑 d] ω ∂μ := by
      simpa [E, Qd] using integral_congr_ae (hcond d t).symm
    _ = ∫ ω, Complex.exp (Complex.I * ∑ i, t i * Y d ω i) ∂μ :=
      integral_condExp (h𝓑 d)



/-- (4.8)'s engine: the mean of the largest of `N` nonnegative variables is at most `N^{1/q}` times
their largest `L^q` norm (`E max ≤ (E max^q)^{1/q} ≤ (Σ_i E Z_i^q)^{1/q}`). -/
theorem integral_sup_le_card_rpow {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (Z : ι → Ω → ℝ)
    (q A : ℝ) (hq : 1 ≤ q) (hZm : ∀ i, Measurable (Z i)) (hZ0 : ∀ i ω, 0 ≤ Z i ω)
    (hZi : ∀ i, Integrable (fun ω => Z i ω ^ q) μ) (hA : ∀ i ∈ S, ∫ ω, Z i ω ^ q ∂μ ≤ A ^ q)
    (hA0 : 0 ≤ A) :
    ∫ ω, S.sup' hS (fun i => Z i ω) ∂μ ≤ (S.card : ℝ) ^ (1 / q) * A := by
  let M : Ω → ℝ := fun ω => S.sup' hS (fun i => Z i ω)
  have hM_meas : Measurable M := by
    simpa only [M, ← Finset.sup'_apply] using
      (S.measurable_sup' hS fun i _ => hZm i)
  have hM0 : ∀ ω, 0 ≤ M ω := by
    intro ω
    obtain ⟨i, hi⟩ := hS
    exact (hZ0 i ω).trans (Finset.le_sup' (fun j => Z j ω) hi)
  have hMq_sum : ∀ ω, M ω ^ q ≤ ∑ i ∈ S, Z i ω ^ q := by
    intro ω
    obtain ⟨i, hi, hMi⟩ := Finset.exists_mem_eq_sup' hS (fun j => Z j ω)
    rw [show M ω = Z i ω by simpa [M] using hMi]
    exact Finset.single_le_sum (fun j _ => Real.rpow_nonneg (hZ0 j ω) q) hi
  have hsum_int : Integrable (fun ω => ∑ i ∈ S, Z i ω ^ q) μ :=
    integrable_finsetSum S fun i _ => hZi i
  have hMq_int : Integrable (fun ω => M ω ^ q) μ := by
    apply hsum_int.mono' ((Real.continuous_rpow_const (le_trans (by norm_num) hq)).measurable.comp
      hM_meas).aestronglyMeasurable
    filter_upwards [] with ω
    change |M ω ^ q| ≤ _
    rw [abs_of_nonneg (Real.rpow_nonneg (hM0 ω) q)]
    exact hMq_sum ω
  let p : ENNReal := ENNReal.ofReal q
  have hp0 : p ≠ 0 := by
    simp [p, lt_of_lt_of_le zero_lt_one hq]
  have hp_top : p ≠ ⊤ := ENNReal.ofReal_ne_top
  have hp_real : p.toReal = q := ENNReal.toReal_ofReal (le_trans (by norm_num) hq)
  have hM_mem : MemLp M p μ := by
    apply (integrable_norm_rpow_iff hM_meas.aestronglyMeasurable hp0 hp_top).mp
    simpa only [hp_real, Real.norm_eq_abs, abs_of_nonneg (hM0 _)] using hMq_int
  have hLp : lpNorm M 1 μ ≤ lpNorm M p μ := by
    apply ENNReal.toReal_mono hM_mem.eLpNorm_ne_top
    apply eLpNorm_le_eLpNorm_of_exponent_le
    simpa [p] using hq
  rw [lpNorm_one_eq_integral_norm hM_meas.aestronglyMeasurable] at hLp
  rw [lpNorm_eq_integral_norm_rpow_toReal hp0 hp_top hM_meas.aestronglyMeasurable,
    hp_real] at hLp
  simp_rw [Real.norm_of_nonneg (hM0 _)] at hLp
  calc
    ∫ ω, M ω ∂μ ≤ (∫ ω, M ω ^ q ∂μ) ^ q⁻¹ := hLp
    _ ≤ ((S.card : ℝ) * A ^ q) ^ q⁻¹ := by
      apply Real.rpow_le_rpow (integral_nonneg fun ω => Real.rpow_nonneg (hM0 ω) q)
      · calc
          ∫ ω, M ω ^ q ∂μ ≤ ∫ ω, ∑ i ∈ S, Z i ω ^ q ∂μ :=
            integral_mono hMq_int hsum_int hMq_sum
          _ = ∑ i ∈ S, ∫ ω, Z i ω ^ q ∂μ := integral_finsetSum S fun i _ => hZi i
          _ ≤ ∑ _i ∈ S, A ^ q := Finset.sum_le_sum fun i hi => hA i hi
          _ = (S.card : ℝ) * A ^ q := by simp
      · positivity
    _ = (S.card : ℝ) ^ (1 / q) * A := by
      rw [Real.mul_rpow (Nat.cast_nonneg _) (Real.rpow_nonneg hA0 q)]
      rw [← Real.rpow_mul hA0 q q⁻¹]
      have hq0 : q ≠ 0 := ne_of_gt (lt_of_lt_of_le zero_lt_one hq)
      rw [mul_inv_cancel₀ hq0, Real.rpow_one, one_div]

end TensorEngine.Readouts
