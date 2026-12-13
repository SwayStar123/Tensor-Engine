/- Vector-valued statistics on width-dependent spaces: convergence in probability, the delta method for a
   differentiable map, and replacing a random parameter of centred fresh noise by its limit. -/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TensorEngine.Proofs.Blocks.RandStream.Limit
import TensorEngine.Proofs.CLT.Iid
import TensorEngine.Proofs.CLT.VaryingLimit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- X n → c in probability under μ n, in a metric space. -/
def CvPDist (μ : ∀ n, Measure (Ω n)) {P : Type*} [PseudoMetricSpace P] (X : ∀ n, Ω n → P) (c : P) :
    Prop :=
  ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ dist (X n ω) c}) atTop (𝓝 0)

omit [∀ n, MeasurableSpace (Ω n)] in
/-- On ℝ, `CvPDist` is `CvP`. -/
lemma cvp_iff_cvpDist {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → ℝ} {c : ℝ} : CvP μ X c ↔ CvPDist μ X c := by
  simp only [CvP, CvPDist, Real.dist_eq]

variable {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
variable {Ξ : Type*} [MeasurableSpace Ξ] {ν : Measure Ξ} [IsProbabilityMeasure ν]
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

omit [NormedSpace ℝ E] [FiniteDimensional ℝ E] in
/-- A distributional limit at a constant is convergence in probability. -/
lemma cvpDist_of_tendstoInDistribution_const {X : ∀ n, Ω n → E} {c : E}
    (hX : TendstoInDistribution X atTop (fun _ : Ξ => c) μ ν) : CvPDist μ X c := by
  intro ε hε
  let S : Set E := {x | ε ≤ dist x c}
  have hS : IsClosed S := isClosed_le continuous_const (continuous_id.dist continuous_const)
  have hc : c ∉ S := by simpa [S] using hε
  have h0 : (ν.map (fun _ : Ξ => c)) S = 0 := by
    rw [Measure.map_apply measurable_const hS.measurableSet]
    simp [Set.preimage, hc]
  have hboundary : (ν.map (fun _ : Ξ => c)) (frontier S) = 0 :=
    measure_mono_null hS.frontier_subset h0
  have ht := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' hX.tendsto hboundary
  simp only [ProbabilityMeasure.coe_mk, h0] at ht
  simpa only [Measure.map_apply_of_aemeasurable (hX.forall_aemeasurable _)
    hS.measurableSet, Set.preimage_ofPred_eq, S] using ht

/-- A √n-scaled distributional limit forces convergence in probability of the unscaled vector. -/
theorem cvpDist_of_sqrt_tendstoInDistribution {u : ∀ n, Ω n → E} {q : E} {Z : Ξ → E}
    (hum : ∀ n, Measurable (u n))
    (hu : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n • (u n ω - q)) atTop Z μ ν) :
    CvPDist μ u q := by
  let r : ℕ → ℝ := fun n => (Real.sqrt n)⁻¹
  have hr : Tendsto r atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have hrp : CvP μ (fun n _ => r n) 0 := by
    intro ε hε
    apply tendsto_const_nhds.congr'
    obtain ⟨N, hN⟩ := Metric.tendsto_atTop.mp hr ε hε
    filter_upwards [eventually_ge_atTop N] with n hn
    have he : ¬ ε ≤ |r n| := by
      simpa only [Real.dist_eq, sub_zero] using (not_le_of_gt (hN n hn))
    simp [he]
  have hs := varying_continuous_comp_prodMk_const hu (fun _ => measurable_const) hrp
    (g := fun z : E × ℝ => z.2 • z.1 + q) (by fun_prop)
  have hlimit : TendstoInDistribution u atTop (fun _ : Ξ => q) μ ν := by
    refine ⟨fun n => (hum n).aemeasurable, measurable_const.aemeasurable, ?_⟩
    have ht := hs.tendsto
    simp only [zero_smul, zero_add] at ht
    refine ht.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    apply Subtype.ext
    change (μ n).map (fun ω => r n • (Real.sqrt n • (u n ω - q)) + q) = (μ n).map (u n)
    congr 1
    funext ω
    have hn' : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
    simp [r, smul_smul, hn']
  exact cvpDist_of_tendstoInDistribution_const hlimit

/-- Convergence in probability in a metric space, transported to the infinite product space. -/
lemma infinitePi_lift_cvpDist {R : Type*} [PseudoMetricSpace R] [MeasurableSpace R] [BorelSpace R]
    {X : ∀ n, Ω n → R} {c : R} (hXm : ∀ n, Measurable (X n)) (hX : CvPDist μ X c) :
    TendstoInMeasure (Measure.infinitePi μ) (fun n (ω : ∀ k, Ω k) => X n (ω n)) atTop
      (fun _ => c) := by
  rw [tendstoInMeasure_iff_dist]
  intro ε hε
  have heq (n : ℕ) :
      (Measure.infinitePi μ) {ω : ∀ k, Ω k | ε ≤ dist (X n (ω n)) c} =
        μ n {x | ε ≤ dist (X n x) c} := by
    have hs : MeasurableSet {x : Ω n | ε ≤ dist (X n x) c} :=
      hXm n (isClosed_le continuous_const (continuous_id.dist continuous_const)).measurableSet
    rw [← Measure.infinitePi_map_eval μ n, Measure.map_apply (measurable_pi_apply n) hs]
    rfl
  exact (hX ε hε).congr' (Eventually.of_forall fun n => (heq n).symm)

/-- Slutsky's theorem on width-dependent spaces for a metric-space valued limit constant. -/
lemma varying_continuous_comp_prodMk_cvpDist {X₁ X₂ Y : Type*}
    [SeminormedAddCommGroup X₁] [SecondCountableTopology X₁] [MeasurableSpace X₁] [BorelSpace X₁]
    [SeminormedAddCommGroup X₂] [SecondCountableTopology X₂] [MeasurableSpace X₂] [BorelSpace X₂]
    [TopologicalSpace Y] [MeasurableSpace Y] [BorelSpace Y]
    {X : ∀ n, Ω n → X₁} {R : ∀ n, Ω n → X₂} {Z : Ξ → X₁} {c : X₂}
    (hX : TendstoInDistribution X atTop Z μ ν) (hRm : ∀ n, Measurable (R n))
    (hR : CvPDist μ R c) {g : X₁ × X₂ → Y} (hg : Continuous g) :
    TendstoInDistribution (fun n ω => g (X n ω, R n ω)) atTop (fun ξ => g (Z ξ, c)) μ ν := by
  have hL := infinitePi_lift_tendstoInDistribution μ hX
  have hRc := infinitePi_lift_cvpDist hRm hR
  have hRm' : ∀ n, AEMeasurable (fun ω : ∀ k, Ω k => R n (ω n)) (Measure.infinitePi μ) :=
    fun n => ((hRm n).comp (measurable_pi_apply n)).aemeasurable
  have h := hL.continuous_comp_prodMk_of_tendstoInMeasure_const hg hRc hRm'
  have hm : ∀ n, AEMeasurable (fun ω => g (X n ω, R n ω)) (μ n) :=
    fun n => hg.measurable.comp_aemeasurable ((hX.forall_aemeasurable n).prodMk (hRm n).aemeasurable)
  exact tendstoInDistribution_of_map_eq h hm
    (fun n => (infinitePi_lift_identDistrib μ n (hm n)).map_eq.symm)

omit [∀ n, IsProbabilityMeasure (μ n)] in
/-- A function continuous at the limit within a set holding every value keeps convergence in probability. -/
lemma cvpDist_comp_of_continuousWithinAt {P R : Type*} [PseudoMetricSpace P] [PseudoMetricSpace R]
    {X : ∀ n, Ω n → P} {q : P} (hX : CvPDist μ X q) {s : Set P} (hXs : ∀ n ω, X n ω ∈ s)
    {g : P → R} (hg : ContinuousWithinAt g s q) :
    CvPDist μ (fun n ω => g (X n ω)) (g q) := by
  intro ε hε
  obtain ⟨δ, hδ, hclose⟩ := Metric.continuousWithinAt_iff.1 hg ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hX δ hδ)
    (fun _ => zero_le) fun n => measure_mono fun ω hω => ?_
  by_contra hnot
  exact (not_lt_of_ge hω) (hclose (hXs n ω) (lt_of_not_ge hnot))

/-- The first-order remainder of `G` at `q`, rescaled by the distance. -/
def fderivRemainder {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F]
    [NormedSpace ℝ F] (G : E → F) (q : E) (D : E →L[ℝ] F) (x : E) : F :=
  ‖x - q‖⁻¹ • (G x - G q - D (x - q))

lemma fderivRemainder_tendsto_within {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {G : E → F} {q : E} {D : E →L[ℝ] F} {s : Set E}
    (hG : HasFDerivWithinAt G D s q) : ContinuousWithinAt (fderivRemainder G q D) s q := by
  have h := hasFDerivWithinAt_iff_tendsto.1 hG
  rw [ContinuousWithinAt, fderivRemainder, sub_self, norm_zero, inv_zero, zero_smul]
  rw [tendsto_zero_iff_norm_tendsto_zero]
  simpa only [fderivRemainder, norm_smul, norm_inv, norm_norm, Real.norm_eq_abs, abs_norm] using h

lemma norm_smul_fderivRemainder {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] (G : E → F) (q : E) (D : E →L[ℝ] F) (a : ℝ)
    (ha : 0 ≤ a) (x : E) :
    a • (G x - G q) = D (a • (x - q)) + ‖a • (x - q)‖ • fderivRemainder G q D x := by
  by_cases hx : x = q
  · subst hx
    simp
  have hn : ‖x - q‖ ≠ 0 := norm_ne_zero_iff.2 (sub_ne_zero.2 hx)
  rw [map_smul, norm_smul, Real.norm_of_nonneg ha, fderivRemainder, smul_smul,
    mul_assoc, mul_inv_cancel₀ hn, mul_one, ← smul_add]
  congr 1
  abel

/-- The delta method for a vector map differentiable within a set holding every value of the input,
    on width-dependent spaces, jointly with any other statistic that converges together with the input. -/
theorem varying_fderiv_delta_method_within
    {F N : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F]
    [MeasurableSpace F] [BorelSpace F]
    [NormedAddCommGroup N] [NormedSpace ℝ N] [FiniteDimensional ℝ N] [MeasurableSpace N] [BorelSpace N]
    {u : ∀ n, Ω n → E} (hum : ∀ n, Measurable (u n)) {q : E}
    {s : Set E} (hus : ∀ n ω, u n ω ∈ s)
    {G : E → F} (hGm : Measurable G) {D : E →L[ℝ] F} (hG : HasFDerivWithinAt G D s q)
    {noise : ∀ n, Ω n → N} {Z : Ξ → N × E}
    (hX : TendstoInDistribution (fun (n : ℕ) ω => (noise n ω, Real.sqrt n • (u n ω - q))) atTop Z μ ν) :
    TendstoInDistribution
      (fun (n : ℕ) ω => (Real.sqrt n • (u n ω - q), noise n ω, Real.sqrt n • (G (u n ω) - G q)))
      atTop (fun ξ => ((Z ξ).2, (Z ξ).1, D (Z ξ).2)) μ ν := by
  have hu := cvpDist_of_sqrt_tendstoInDistribution hum
    (hX.continuous_comp (g := Prod.snd) continuous_snd)
  have hr := cvpDist_comp_of_continuousWithinAt hu hus (fderivRemainder_tendsto_within hG)
  have hrm : ∀ n, Measurable (fun ω => fderivRemainder G q D (u n ω)) := by
    intro n
    unfold fderivRemainder
    exact (hum n |>.sub_const q |>.norm.inv).smul
      (((hGm.comp (hum n)).sub_const _).sub (D.continuous.measurable.comp ((hum n).sub_const q)))
  have hq : fderivRemainder G q D q = 0 := by
    simp [fderivRemainder]
  rw [hq] at hr
  have h := varying_continuous_comp_prodMk_cvpDist hX hrm hr
    (g := fun z : (N × E) × F => (z.1.2, z.1.1, D z.1.2 + ‖z.1.2‖ • z.2)) (by fun_prop)
  convert h using 1
  · funext n ω
    simp only [← norm_smul_fderivRemainder G q D _ (Real.sqrt_nonneg n)]
  · funext ξ
    simp

/-- The delta method for a differentiable vector map on width-dependent spaces, jointly with any
    other statistic that converges together with the input. -/
theorem varying_fderiv_delta_method
    {F N : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F]
    [MeasurableSpace F] [BorelSpace F]
    [NormedAddCommGroup N] [NormedSpace ℝ N] [FiniteDimensional ℝ N] [MeasurableSpace N] [BorelSpace N]
    {u : ∀ n, Ω n → E} (hum : ∀ n, Measurable (u n)) {q : E}
    {G : E → F} (hGm : Measurable G) {D : E →L[ℝ] F} (hG : HasFDerivAt G D q)
    {noise : ∀ n, Ω n → N} {Z : Ξ → N × E}
    (hX : TendstoInDistribution (fun (n : ℕ) ω => (noise n ω, Real.sqrt n • (u n ω - q))) atTop Z μ ν) :
    TendstoInDistribution
      (fun (n : ℕ) ω => (Real.sqrt n • (u n ω - q), noise n ω, Real.sqrt n • (G (u n ω) - G q)))
      atTop (fun ξ => ((Z ξ).2, (Z ξ).1, D (Z ξ).2)) μ ν :=
  varying_fderiv_delta_method_within hum (s := Set.univ) (fun _ _ => Set.mem_univ _) hGm
    hG.hasFDerivWithinAt hX

/-- Chebyshev for a centred empirical fluctuation of iid samples in any measurable space. -/
private lemma fluctuation_tail_pi {A : Type*} [MeasurableSpace A] (ν : Measure A)
    [IsProbabilityMeasure ν] {f : A → ℝ} (hf : MemLp f 2 ν) (n : ℕ) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi (fun _ : Fin n => ν)) {z | ε ≤ |fluctuation ν f n z|} ≤
      ENNReal.ofReal (Var[f; ν] / ε ^ 2) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [fluctuation, Nat.cast_zero, Real.sqrt_zero, inv_zero, zero_mul]
    simp [not_le.mpr hε]
  let P := Measure.pi (fun _ : Fin n => ν)
  obtain ⟨hA, hm, hv⟩ := Limits.pi_avg ν hf hn
  have hfl : fluctuation ν f n =
      fun z => Real.sqrt n * ((∑ i, f (z i)) / n - ∫ x, f x ∂ν) := by
    funext z
    exact fluctuation_eq_sqrt_mean ν f n z
  have hmem : MemLp (fluctuation ν f n) 2 P := by
    rw [hfl]
    exact (hA.sub (memLp_const _)).const_mul _
  have hmean : ∫ z, fluctuation ν f n z ∂P = 0 := by
    rw [hfl, integral_const_mul, integral_sub (hA.integrable one_le_two) (integrable_const _), hm]
    simp
  have hvar : Var[fluctuation ν f n; P] = Var[f; ν] := by
    rw [hfl, variance_const_mul, variance_sub_const hA.aestronglyMeasurable,
      Real.sq_sqrt (Nat.cast_nonneg n), hv]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp
  have ht := meas_ge_le_variance_div_sq hmem hε
  simpa only [hmean, hvar, sub_zero] using ht

/-- Fresh-sample noise centred at a random parameter can be evaluated at the parameter's limit, when
    the test is L²-continuous there along a set holding every parameter value. -/
theorem centered_noise_replacement_within {A P : Type*} [MeasurableSpace A]
    (ν : Measure A) [IsProbabilityMeasure ν]
    [PseudoMetricSpace P] [MeasurableSpace P] [BorelSpace P]
    (X : ∀ n, Ω n → P) (hX : ∀ n, Measurable (X n)) (q : P) (hXq : CvPDist μ X q)
    (s : Set P) (hXs : ∀ n ω, X n ω ∈ s)
    (F : P → A → ℝ) (hF : Measurable (fun p : P × A => F p.1 p.2))
    (h2 : ∀ v, MemLp (F v) 2 ν)
    (hL2 : ContinuousWithinAt (fun v => ∫ z, (F v z - F q z) ^ 2 ∂ν) s q) :
    CvP (fun n => (μ n).prod (Measure.pi (fun _ : Fin n => ν)))
      (fun n p => fluctuation ν (fun z => F (X n p.1) z - F q z) n p.2) 0 := by
  let V : P → ℝ := fun v => ∫ z, (F v z - F q z) ^ 2 ∂ν
  have hV0 : ∀ v, 0 ≤ V v := fun v => integral_nonneg fun z => sq_nonneg _
  have hVq : V q = 0 := by simp [V]
  have hD : Measurable (fun p : P × A => F p.1 p.2 - F q p.2) :=
    hF.sub ((hF.comp (measurable_const.prodMk measurable_id)).comp measurable_snd)
  have hmeas : ∀ n, Measurable (fun p : Ω n × (Fin n → A) =>
      fluctuation ν (fun z => F (X n p.1) z - F q z) n p.2) := by
    intro n
    unfold fluctuation
    refine Measurable.const_mul (Measurable.sub ?_ ?_) _
    · refine Finset.measurable_sum _ fun i _ => ?_
      exact hD.comp (((hX n).comp measurable_fst).prodMk
        ((measurable_pi_apply i).comp measurable_snd))
    · exact (hD.stronglyMeasurable.integral_prod_right'.measurable.comp
        ((hX n).comp measurable_fst)).const_mul _
  intro ε hε
  let b : P → ℝ := fun v => min 1 (V v / ε ^ 2)
  have hb0 : ∀ v, 0 ≤ b v := fun v => le_min zero_le_one (div_nonneg (hV0 v) (sq_nonneg _))
  have hb1 : ∀ v, b v ≤ 1 := fun v => min_le_left _ _
  have hVm : Measurable V :=
    (hD.pow_const 2).stronglyMeasurable.integral_prod_right'.measurable
  have hbm : Measurable b := measurable_const.min (hVm.div_const _)
  have hbq : b q = 0 := by simp [b, hVq]
  have hc := cvp_iff_cvpDist.2 <| cvpDist_comp_of_continuousWithinAt hXq hXs
    (g := b) (continuousWithinAt_const.min (hL2.div_const _))
  rw [hbq] at hc
  have hi : Tendsto (fun n => ∫ ω, b (X n ω) ∂μ n) atTop (𝓝 0) :=
    Blocks.integral_tendsto_of_cvp μ _ (fun n => hbm.comp (hX n)) zero_le_one
      (fun n ω => by
        change |b (X n ω)| ≤ 1
        rw [abs_of_nonneg (hb0 _)]
        exact hb1 _) hc
  have hi' : Tendsto (fun n => ∫⁻ ω, ENNReal.ofReal (b (X n ω)) ∂μ n) atTop (𝓝 0) := by
    have ht := ENNReal.tendsto_ofReal hi
    simp only [ENNReal.ofReal_zero] at ht
    refine ht.congr' (Eventually.of_forall fun n => ?_)
    exact ofReal_integral_eq_lintegral_ofReal
      (Integrable.of_bound (hbm.comp (hX n)).aestronglyMeasurable 1
        (Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (hb0 _)]
          exact hb1 _))
      (Eventually.of_forall fun ω => hb0 _)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hi'
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  simp only [sub_zero]
  rw [Measure.prod_apply (measurableSet_le measurable_const (hmeas n).abs)]
  refine lintegral_mono fun ω => ?_
  have htail := fluctuation_tail_pi ν ((h2 (X n ω)).sub (h2 q)) n hε
  have hvar : Var[fun z => F (X n ω) z - F q z; ν] ≤ V (X n ω) :=
    variance_le_expectation_sq ((h2 (X n ω)).sub (h2 q)).aestronglyMeasurable
  have ht := htail.trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hvar (sq_nonneg _)))
  have hp : (Measure.pi (fun _ : Fin n => ν))
      {z | ε ≤ |fluctuation ν (fun z => F (X n ω) z - F q z) n z|} ≤ 1 := prob_le_one
  change (Measure.pi (fun _ : Fin n => ν))
    {z | ε ≤ |fluctuation ν (fun z => F (X n ω) z - F q z) n z|} ≤ ENNReal.ofReal (b (X n ω))
  simpa only [b, ENNReal.ofReal_min, ENNReal.ofReal_one] using le_min hp ht

#print axioms cvpDist_of_sqrt_tendstoInDistribution
#print axioms varying_fderiv_delta_method_within
#print axioms varying_fderiv_delta_method
#print axioms centered_noise_replacement_within

end TensorEngine.CLT
