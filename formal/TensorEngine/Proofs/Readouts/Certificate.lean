import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import Mathlib.MeasureTheory.Function.UniformIntegrable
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
  have tail_bound (C : ℝ) (hC : 0 < C) (d : ℕ) :
      μ.real {ω | C ≤ K d ω} ≤ L ^ q / C ^ q := by
    have hm := mul_meas_ge_le_integral_of_nonneg
      (μ := μ) (f := fun ω => K d ω ^ q)
      (ae_of_all _ fun ω => Real.rpow_nonneg (hK0 d ω) q) (hKi d) (C ^ q)
    have hCp : 0 < C ^ q := Real.rpow_pos_of_pos hC q
    have hs : {ω | C ^ q ≤ K d ω ^ q} = {ω | C ≤ K d ω} := by
      ext ω
      exact Real.rpow_le_rpow_iff hC.le (hK0 d ω)
        (lt_of_lt_of_le zero_lt_one hq)
    rw [hs] at hm
    exact (le_div_iff₀ hCp).2 (by simpa [mul_comm] using hm.trans (hKq d))
  have hb : ∀ x y, |b x - b y| ≤ L * dist x y := by
    intro x y
    by_contra h
    push_neg at h
    let g := |b x - b y| - L * dist x y
    have hg : 0 < g := sub_pos.mpr h
    let e := g / 4
    let C := L + g / (4 * (dist x y + 1))
    have he : 0 < e := by dsimp [e]; positivity
    have hC : 0 < C := by
      dsimp [C]
      have : 0 < g / (4 * (dist x y + 1)) := by positivity
      linarith
    have hLC : L < C := by
      dsimp [C]
      exact lt_add_of_pos_right _ (by positivity)
    have hr : L ^ q / C ^ q < 1 := by
      rw [← Real.div_rpow hL hC.le]
      exact Real.rpow_lt_one (div_nonneg hL hC.le) ((div_lt_one hC).2 hLC)
        (lt_of_lt_of_le zero_lt_one hq)
    have ht := ((tendstoInMeasure_iff_dist.mp (hpt x)) e he).add
      ((tendstoInMeasure_iff_dist.mp (hpt y)) e he)
    let f : ℕ → ENNReal := fun d => μ {ω | e ≤ dist (B d ω x) (b x)} +
      μ {ω | e ≤ dist (B d ω y) (b y)}
    have hft : Tendsto f atTop (𝓝 0) := by simpa [f] using ht
    have hev : ∀ᶠ d in atTop, μ.real {ω | e ≤ dist (B d ω x) (b x)} +
        μ.real {ω | e ≤ dist (B d ω y) (b y)} < 1 - L ^ q / C ^ q := by
      have hp : 0 < 1 - L ^ q / C ^ q := sub_pos.mpr hr
      have htr := (ENNReal.tendsto_toReal_zero_iff (f := f) (fun d => by
        exact ENNReal.add_ne_top.mpr ⟨measure_ne_top μ _, measure_ne_top μ _⟩)).2 hft
      simpa [f, measureReal_def, ENNReal.toReal_add (measure_ne_top μ _) (measure_ne_top μ _)] using
        (tendsto_order.1 htr).2 _ hp
    obtain ⟨d, hd⟩ := hev.exists
    let s : Set Ω := {ω | C ≤ K d ω} ∪ {ω | e ≤ dist (B d ω x) (b x)} ∪
      {ω | e ≤ dist (B d ω y) (b y)}
    have hslt : μ.real s < 1 := by
      calc
        μ.real s ≤ μ.real {ω | C ≤ K d ω} +
            (μ.real {ω | e ≤ dist (B d ω x) (b x)} +
              μ.real {ω | e ≤ dist (B d ω y) (b y)}) := by
          calc
            μ.real s ≤ μ.real ({ω | C ≤ K d ω} ∪
                {ω | e ≤ dist (B d ω x) (b x)}) +
                μ.real {ω | e ≤ dist (B d ω y) (b y)} := measureReal_union_le _ _
            _ ≤ _ := by
              have hu := measureReal_union_le (μ := μ)
                {ω | C ≤ K d ω} {ω | e ≤ dist (B d ω x) (b x)}
              linarith
        _ < 1 := by
          have hbnd := tail_bound C hC d
          linarith
    have hsne : s ≠ Set.univ := by
      intro hs
      rw [hs, measureReal_def, measure_univ, ENNReal.toReal_one] at hslt
      exact (lt_irrefl 1 hslt)
    have : ∃ ω, ω ∉ s := by
      by_contra hall
      apply hsne
      ext ω
      simp only [Set.mem_univ, iff_true]
      by_contra hn
      exact hall ⟨ω, hn⟩
    obtain ⟨ω, hω⟩ := this
    simp only [s, Set.mem_union, Set.mem_setOf_eq, not_or] at hω
    have hmain : |b x - b y| ≤ e + C * dist x y + e := by
      calc
        |b x - b y| = dist (b x) (b y) := by rw [Real.dist_eq]
        _ ≤ dist (b x) (B d ω x) + dist (B d ω x) (B d ω y) +
            dist (B d ω y) (b y) := dist_triangle4 _ _ _ _
        _ ≤ e + C * dist x y + e := by
          gcongr
          · rw [dist_comm]
            exact le_of_not_ge hω.1.2
          · exact (hlip d ω x y).trans (mul_le_mul_of_nonneg_right
              (le_of_not_ge hω.1.1) dist_nonneg)
          · exact le_of_not_ge hω.2
    dsimp [e, C, g] at hmain
    have hf : g * dist x y / (4 * (dist x y + 1)) < g / 4 := by
      rw [div_lt_div_iff₀ (by positivity : 0 < 4 * (dist x y + 1)) (by norm_num : (0:ℝ) < 4)]
      nlinarith [dist_nonneg (x := x) (y := y)]
    dsimp [g] at hf
    ring_nf at hmain hf
    linarith
  refine ⟨hb, ?_⟩
  intro η hη
  rw [ENNReal.tendsto_atTop_zero]
  intro ε hε
  by_cases hεtop : ε = ⊤
  · subst ε
    exact ⟨0, fun _ _ => le_top⟩
  let r := ε.toReal / 2
  have hr : 0 < r := by
    dsimp [r]
    exact half_pos (ENNReal.toReal_pos hε.ne' hεtop)
  let C := max 1 (2 * L ^ q / r)
  have hC1 : 1 ≤ C := le_max_left _ _
  have hC : 0 < C := zero_lt_one.trans_le hC1
  have htail : L ^ q / C ^ q < r := by
    have hLq : 0 ≤ L ^ q := Real.rpow_nonneg hL q
    have hCp : C ≤ C ^ q := by
      simpa using Real.rpow_le_rpow_of_exponent_le hC1 hq
    have hCr : 2 * L ^ q / r ≤ C := le_max_right _ _
    have hdiv : L ^ q / C ≤ r / 2 := by
      apply (div_le_iff₀ hC).2
      calc
        L ^ q ≤ r / 2 * (2 * L ^ q / r) := by field_simp; nlinarith
        _ ≤ r / 2 * C := mul_le_mul_of_nonneg_left hCr (by positivity)
    exact lt_of_le_of_lt (div_le_div_of_nonneg_left hLq hC hCp) (by linarith)
  let δ := η / (4 * (C + L + 1))
  have hδ : 0 < δ := by dsimp [δ]; positivity
  obtain ⟨t, _, htfin, htcover⟩ := (isCompact_univ : IsCompact (Set.univ : Set X)).finite_cover_balls hδ
  let grid : Finset X := htfin.toFinset
  have hnear_exists : ∀ x : X, ∃ z ∈ grid, dist x z ≤ δ := by
    intro x
    have hx := htcover (Set.mem_univ x)
    simp only [Set.mem_iUnion, Metric.mem_ball] at hx
    obtain ⟨z, hzt, hxz⟩ := hx
    exact ⟨z, by simpa [grid] using hzt, hxz.le⟩
  choose near hnear_mem hnear_dist using hnear_exists
  have hmesh : δ * (C + L) ≤ η / 2 := by
    dsimp [δ]
    have hp : 0 < C + L + 1 := by positivity
    rw [div_mul_eq_mul_div]
    apply (div_le_iff₀ (by positivity : 0 < 4 * (C + L + 1))).2
    nlinarith
  have hnet : Tendsto (fun d => ∑ z ∈ grid,
      μ {ω | η / 2 ≤ dist (B d ω z) (b z)}) atTop (𝓝 0) := by
    simpa only [Finset.sum_const_zero] using tendsto_finset_sum grid (fun z _ =>
      (tendstoInMeasure_iff_dist.mp (hpt z)) (η / 2) (half_pos hη))
  have hev : ∀ᶠ d in atTop, (∑ z ∈ grid,
      μ {ω | η / 2 ≤ dist (B d ω z) (b z)}).toReal < r := by
    have htr := (ENNReal.tendsto_toReal_zero_iff (fun d => by
      exact ENNReal.sum_ne_top.2 fun _ _ => measure_ne_top μ _)).2 hnet
    exact (tendsto_order.1 htr).2 r hr
  obtain ⟨N, hN⟩ := (eventually_atTop.1 hev)
  refine ⟨N, fun d hdN => ?_⟩
  have hd := hN d hdN
  have hsubset : {ω | ∃ x, η < |B d ω x - b x|} ⊆
      {ω | C ≤ K d ω} ∪ ⋃ z ∈ grid, {ω | η / 2 ≤ dist (B d ω z) (b z)} := by
    intro ω hω
    by_cases hk : C ≤ K d ω
    · exact Set.mem_union_left _ hk
    · right
      obtain ⟨z, hz, hbad⟩ := finiteNet_bad_event (Ω := Unit) (ω := ()) grid id near
        (fun _ => B d ω) b (fun _ => K d ω)
        C L η δ (fun x => ⟨hnear_mem x, hnear_dist x⟩)
        (fun _ x y => by simpa [Real.dist_eq] using hlip d ω x y) hb
        (fun _ => le_of_not_ge hk) hC.le hL hmesh (by simpa [Real.dist_eq] using hω)
      simp only [Set.mem_iUnion]
      exact ⟨z, ⟨hz, hbad.le⟩⟩
  apply le_of_lt
  apply (measure_mono hsubset).trans_lt
  have hu := measure_union_le (μ := μ) {ω | C ≤ K d ω}
    (⋃ z ∈ grid, {ω | η / 2 ≤ dist (B d ω z) (b z)})
  have hfin := measure_biUnion_finset_le (μ := μ) grid
    (fun z => {ω | η / 2 ≤ dist (B d ω z) (b z)})
  have hreal : (μ {ω | C ≤ K d ω} +
      ∑ z ∈ grid, μ {ω | η / 2 ≤ dist (B d ω z) (b z)}).toReal < ε.toReal := by
    rw [ENNReal.toReal_add (measure_ne_top μ _) (ENNReal.sum_ne_top.2 fun _ _ =>
      measure_ne_top μ _)]
    change μ.real {ω | C ≤ K d ω} +
      (∑ z ∈ grid, μ {ω | η / 2 ≤ dist (B d ω z) (b z)}).toReal < ε.toReal
    dsimp [r] at hd htail
    linarith [tail_bound C hC d]
  have hsumlt : μ {ω | C ≤ K d ω} +
      ∑ z ∈ grid, μ {ω | η / 2 ≤ dist (B d ω z) (b z)} < ε :=
    (ENNReal.toReal_lt_toReal (show μ {ω | C ≤ K d ω} +
      ∑ z ∈ grid, μ {ω | η / 2 ≤ dist (B d ω z) (b z)} ≠ ⊤ by
        exact ENNReal.add_ne_top.mpr ⟨measure_ne_top μ _,
          ENNReal.sum_ne_top.2 fun _ _ => measure_ne_top μ _⟩) hεtop).mp hreal
  have hadd : μ {ω | C ≤ K d ω} +
      μ (⋃ z ∈ grid, {ω | η / 2 ≤ dist (B d ω z) (b z)}) ≤
      μ {ω | C ≤ K d ω} + ∑ z ∈ grid,
        μ {ω | η / 2 ≤ dist (B d ω z) (b z)} := add_le_add_right hfin _
  exact hu.trans_lt (hadd.trans_lt hsumlt)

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
