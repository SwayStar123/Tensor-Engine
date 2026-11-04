/- The infinite-width (Gaussian-process) limit of an MLP at init: one layer step (conditioning on the
   previous layers through the product structure of the weight law) and the induction over depth. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order
import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Limits

/-- (σ/√d)² Σ_j a_j² = σ² · meanSquare d a (also for d = 0, where both sides are 0). -/
lemma factor_sq_sum (σ : ℝ) {d : ℕ} (a : Fin d → ℝ) :
    (σ / Real.sqrt d) ^ 2 * ∑ j, a j ^ 2 = σ ^ 2 * Ops.meanSquare d a := by
  rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _), Ops.meanSquare_eq]
  ring

/-- E Z² = v for Z ~ N(0, v). -/
lemma gaussAvg_sq (v : NNReal) : gaussAvg (fun z => z ^ 2) v = v := by
  have h := variance_eq_sub (memLp_id_gaussianReal' (μ := 0) (v := v) 2 (by simp))
  simp only [variance_id_gaussianReal, id, integral_id_gaussianReal] at h
  rw [gaussAvg]
  have : (∫ z, (id ^ 2 : ℝ → ℝ) z ∂gaussianReal 0 v) = ∫ z, z ^ 2 ∂gaussianReal 0 v := rfl
  linarith [this]

/-- **One layer of the width limit.** For each width n, let the previous layers (any probability
    space Ω n) produce a measurable input a : Ω n → ℝ^(d n) whose mean square converges in probability
    to Q. Draw the layer's weights independently (the product measure with `weightLaw`, iid N(0, 1)) and
    compute the pre-activation as executed, h = `Ops.linear (σ/√(d n)) W a`. Then for every continuous
    ψ with polynomial growth, the empirical average (1/n) Σ_i ψ(h_i) converges in probability to
    E ψ(Z), Z ~ N(0, σ² Q).

    Proof: given a, the h_i are iid N(0, σ² meanSquare(a)) (`map_linear_gaussian`); Chebyshev for the
    iid average (`lln_pi`, rate Var/(n ε²)) plus continuity of the Gaussian averages in the variance
    (`continuous_gaussAvg`) on the event that meanSquare(a) is near Q; Fubini over the product
    (`Measure.prod_apply`) bounds the probability by P(meanSquare(a) far from Q) + O(1/n). -/
theorem layer_step {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    [∀ n, IsProbabilityMeasure (μ n)] (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin (d n) → ℝ)
    (ha : ∀ n, Measurable (a n)) (σ Q : ℝ)
    (hQ : ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|}) atTop (𝓝 0))
    {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ} (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p))
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => ((μ n).prod (weightLaw n (d n)))
      {z | ε ≤ |(∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) z.2 (a n z.1) i)) / n
              - gaussAvg ψ (σ ^ 2 * Q).toNNReal|}) atTop (𝓝 0) := by
  -- the Gaussian averages as functions of the input's mean square r (variance σ² r)
  set V : ℝ → NNReal := fun r => (σ ^ 2 * r).toNNReal with hVdef
  have hV : Continuous V := continuous_real_toNNReal.comp (continuous_const.mul continuous_id)
  set G : ℝ → ℝ := fun r => gaussAvg ψ (V r) with hGdef
  set H : ℝ → ℝ := fun r => gaussAvg (fun z => ψ z ^ 2) (V r) with hHdef
  have hG : Continuous G := (continuous_gaussAvg hψc hψ).comp hV
  have hH : Continuous H := (continuous_gaussAvg (hψc.pow 2) (growth_sq hψ)).comp hV
  obtain ⟨δ1, hδ1, hG1⟩ := Metric.continuousAt_iff.mp hG.continuousAt (ε / 2) (by linarith)
  obtain ⟨δ2, hδ2, hH1⟩ := Metric.continuousAt_iff.mp hH.continuousAt 1 one_pos
  set δ := min δ1 δ2 with hδdef
  have hδ : 0 < δ := lt_min hδ1 hδ2
  set M : ℝ := H Q + 1 with hM
  set c : ℝ := gaussAvg ψ (σ ^ 2 * Q).toNNReal with hc
  -- measurability
  have hlin : ∀ n i, Measurable fun z : Ω n × (Fin n → Fin (d n) → ℝ) =>
      Ops.linear (σ / Real.sqrt (d n)) z.2 (a n z.1) i := by
    intro n i
    simp only [Ops.linear_apply]
    refine Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _
    exact ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
      ((measurable_pi_apply j).comp ((ha n).comp measurable_fst))
  have hS : ∀ n, MeasurableSet {z : Ω n × (Fin n → Fin (d n) → ℝ) |
      ε ≤ |(∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) z.2 (a n z.1) i)) / n - c|} := by
    intro n
    refine measurableSet_le measurable_const ?_
    refine ((Measurable.div_const (Finset.measurable_sum _ fun i _ =>
      hψc.measurable.comp (hlin n i)) _).sub_const _).abs
  have hbad : ∀ n, MeasurableSet {ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|} := by
    intro n
    refine measurableSet_le measurable_const ?_
    have : Measurable fun ω => Ops.meanSquare (d n) (a n ω) := by
      simp only [Ops.meanSquare_eq]
      exact (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (ha n)).pow_const 2).div_const _
    exact (this.sub_const _).abs
  -- the bound for each ω (conditionally on the previous layers)
  have hslice : ∀ n, 0 < n → ∀ ω : Ω n,
      weightLaw n (d n) {W | ε ≤ |(∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) W (a n ω) i)) / n - c|}
        ≤ {ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|}.indicator 1 ω
          + ENNReal.ofReal (M / (n * (ε / 2) ^ 2)) := by
    intro n hn ω
    by_cases hω : δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|
    · rw [Set.indicator_of_mem (by exact hω)]
      exact (prob_le_one).trans (le_add_of_nonneg_right zero_le)
    rw [Set.indicator_of_notMem (by exact hω), zero_add]
    replace hω := not_le.mp hω
    set r := Ops.meanSquare (d n) (a n ω)
    have hr1 : dist r Q < δ1 := by rw [Real.dist_eq]; exact hω.trans_le (min_le_left _ _)
    have hr2 : dist r Q < δ2 := by rw [Real.dist_eq]; exact hω.trans_le (min_le_right _ _)
    have hGr : |G r - c| < ε / 2 := by
      have := hG1 hr1
      rwa [Real.dist_eq] at this
    have hHr : H r ≤ M := by
      have := hH1 hr2
      rw [Real.dist_eq] at this
      linarith [le_abs_self (H r - H Q)]
    -- the law of the layer's output given ω
    have hlaw := map_linear_gaussian (m := n) (σ / Real.sqrt (d n)) (a n ω)
    rw [factor_sq_sum] at hlaw
    have hf : Measurable fun W : Fin n → Fin (d n) → ℝ => Ops.linear (σ / Real.sqrt (d n)) W (a n ω) := by
      rw [measurable_pi_iff]
      intro i
      simp only [Ops.linear_apply]
      exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
    have hB : MeasurableSet {y : Fin n → ℝ | ε ≤ |(∑ i, ψ (y i)) / n - c|} :=
      measurableSet_le measurable_const (((Finset.measurable_sum _ fun i _ =>
        hψc.measurable.comp (measurable_pi_apply i)).div_const _).sub_const _).abs
    have hpre : {W : Fin n → Fin (d n) → ℝ | ε ≤ |(∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) W (a n ω) i)) / n - c|}
        = (fun W => Ops.linear (σ / Real.sqrt (d n)) W (a n ω)) ⁻¹' {y | ε ≤ |(∑ i, ψ (y i)) / n - c|} := rfl
    rw [hpre, ← Measure.map_apply hf hB, hlaw]
    -- the event forces a deviation ≥ ε/2 from the conditional mean G r
    have hsub : {y : Fin n → ℝ | ε ≤ |(∑ i, ψ (y i)) / n - c|}
        ⊆ {y | ε / 2 ≤ |(∑ i, ψ (y i)) / n - ∫ x, ψ x ∂(gaussianReal 0 (V r))|} := by
      intro y hy
      simp only [Set.mem_ofPred_eq] at hy ⊢
      have hGr' : G r = ∫ x, ψ x ∂(gaussianReal 0 (V r)) := rfl
      rw [← hGr']
      have := abs_sub_le ((∑ i, ψ (y i)) / n) (G r) c
      linarith
    refine (measure_mono hsub).trans ?_
    refine (lln_pi _ (memLp_two_of_growth hψc.measurable hψ _) hn (by linarith : (0 : ℝ) < ε / 2)).trans ?_
    refine ENNReal.ofReal_le_ofReal ?_
    have hvar : Var[ψ; gaussianReal 0 (V r)] ≤ H r := by
      refine (variance_le_expectation_sq hψc.measurable.aestronglyMeasurable).trans_eq ?_
      rfl
    have hden : 0 < (n : ℝ) * (ε / 2) ^ 2 := by positivity
    exact div_le_div_of_nonneg_right (hvar.trans hHr) hden.le
  -- integrate the bound over the previous layers (Fubini)
  have hbound : ∀ n, 0 < n → ((μ n).prod (weightLaw n (d n)))
      {z | ε ≤ |(∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) z.2 (a n z.1) i)) / n - c|}
        ≤ μ n {ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|} + ENNReal.ofReal (M / (n * (ε / 2) ^ 2)) := by
    intro n hn
    rw [Measure.prod_apply (hS n)]
    calc ∫⁻ ω, weightLaw n (d n) (Prod.mk ω ⁻¹' {z | ε ≤ |(∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) z.2
            (a n z.1) i)) / n - c|}) ∂μ n
        ≤ ∫⁻ ω, ({ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|}.indicator 1 ω
            + ENNReal.ofReal (M / (n * (ε / 2) ^ 2))) ∂μ n := lintegral_mono fun ω => hslice n hn ω
      _ = μ n {ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|} + ENNReal.ofReal (M / (n * (ε / 2) ^ 2)) := by
        rw [lintegral_add_right _ measurable_const, lintegral_indicator_one (hbad n), lintegral_const,
          measure_univ, mul_one]
  -- squeeze
  have hlim : Tendsto (fun n : ℕ => μ n {ω | δ ≤ |Ops.meanSquare (d n) (a n ω) - Q|}
      + ENNReal.ofReal (M / (n * (ε / 2) ^ 2))) atTop (𝓝 0) := by
    have h2 : Tendsto (fun n : ℕ => ENNReal.ofReal (M / (n * (ε / 2) ^ 2))) atTop (𝓝 0) := by
      rw [← ENNReal.ofReal_zero]
      refine ENNReal.tendsto_ofReal ?_
      have : Tendsto (fun n : ℕ => M / (ε / 2) ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
        tendsto_const_div_atTop_nhds_zero_nat _
      refine this.congr fun n => ?_
      rw [div_div, mul_comm]
    simpa using (hQ δ hδ).add h2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  exact hbound n hn

/-- **One layer at finite width, exact.** For a fixed input a ∈ ℝ^d and an m × d matrix of iid N(0, 1)
    weights, the executed pre-activation h = `Ops.linear (σ/√d) W a` has mean square with mean σ² ms(a)
    and variance exactly 2 (σ² ms(a))² / m (its coordinates are iid N(0, σ² ms(a)), `map_linear_gaussian`;
    E Z⁴ = 3 v²). So ms(h) → σ² ms(a) in L² at rate 1/m. -/
theorem layer_concentration {m d : ℕ} (hm : 0 < m) (σ : ℝ) (a : Fin d → ℝ) :
    ∫ W, Ops.meanSquare m (Ops.linear (σ / Real.sqrt d) W a) ∂(weightLaw m d)
        = σ ^ 2 * Ops.meanSquare d a ∧
      ∫ W, (Ops.meanSquare m (Ops.linear (σ / Real.sqrt d) W a) - σ ^ 2 * Ops.meanSquare d a) ^ 2
        ∂(weightLaw m d) = 2 * (σ ^ 2 * Ops.meanSquare d a) ^ 2 / m := by
  set v : NNReal := (σ ^ 2 * Ops.meanSquare d a).toNNReal
  have hv : (v : ℝ) = σ ^ 2 * Ops.meanSquare d a :=
    Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _))
  have hlaw := map_linear_gaussian (m := m) (σ / Real.sqrt d) a
  rw [factor_sq_sum] at hlaw
  have hf : Measurable fun W : Fin m → Fin d → ℝ => Ops.linear (σ / Real.sqrt d) W a := by
    rw [measurable_pi_iff]
    intro i
    simp only [Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  set F : (Fin m → ℝ) → ℝ := fun y => (∑ i, y i ^ 2) / m with hFdef
  have hF : Ops.meanSquare m = F := funext (Ops.meanSquare_eq m)
  have hFm : Measurable F := (Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).pow_const 2).div_const _
  have hψ : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 v) :=
    memLp_two_of_growth (f := fun x : ℝ => x ^ 2) (by fun_prop) (C := 1) (p := 2)
      (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) v
  obtain ⟨hL2, hmean, hvar⟩ := pi_avg (gaussianReal 0 v) hψ hm
  have h2 : ∫ x, x ^ 2 ∂(gaussianReal 0 v) = v := gaussAvg_sq v
  rw [h2] at hmean
  rw [variance_sq_gaussianReal] at hvar
  rw [hF, ← hv]
  constructor
  · have h := integral_map (μ := weightLaw m d) hf.aemeasurable (f := F) hFm.aestronglyMeasurable
    rw [hlaw] at h
    rw [← h]
    exact hmean
  · have h := integral_map (μ := weightLaw m d) hf.aemeasurable (f := fun y => (F y - v) ^ 2)
      ((hFm.sub_const _).pow_const 2).aestronglyMeasurable
    rw [hlaw] at h
    rw [← h]
    have hvi := variance_eq_integral hL2.aestronglyMeasurable.aemeasurable
    rw [hvar, hmean] at hvi
    exact hvi.symm

/-! ### Depth: the MLP of `Defs.lean` -/

theorem law_isProbabilityMeasure (d0 n : ℕ) : ∀ l, IsProbabilityMeasure (law d0 n l)
  | 0 => @Measure.dirac.isProbabilityMeasure (Space d0 n 0) _ ()
  | l + 1 => by
      have := law_isProbabilityMeasure d0 n l
      constructor
      show (law d0 n l).prod (weightLaw n (fanIn d0 n l)) Set.univ = 1
      rw [← Set.univ_prod_univ, Measure.prod_prod, measure_univ, measure_univ, mul_one]

instance (d0 n l : ℕ) : IsProbabilityMeasure (law d0 n l) := law_isProbabilityMeasure d0 n l

theorem measurable_post (d0 n : ℕ) (σ : ℝ) {φ : ℝ → ℝ} (hφ : Measurable φ) (x : Fin d0 → ℝ) :
    ∀ l, Measurable (post d0 n σ φ x l)
  | 0 => measurable_const
  | l + 1 => by
      have ih := measurable_post d0 n σ hφ x l
      rw [measurable_pi_iff]
      show ∀ i : Fin n, Measurable fun p : Space d0 n l × (Fin n → Fin (fanIn d0 n l) → ℝ) =>
        φ (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) p.2 (post d0 n σ φ x l p.1) i)
      intro i
      simp only [Ops.linear_apply]
      exact hφ.comp (Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
          ((measurable_pi_apply j).comp (ih.comp measurable_fst))) _)

/-- The limit of the mean square of layer l + 1's input: ‖x‖²/d0 for the first layer, then
    E φ(√(q l) Z)². -/
def postKernel (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => q0
  | l + 1 => gaussAvg (fun z => φ z ^ 2) (kernel σ φ q0 l).toNNReal

theorem kernel_eq_postKernel (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) :
    ∀ l, kernel σ φ q0 l = σ ^ 2 * postKernel σ φ q0 l
  | 0 => rfl
  | _ + 1 => rfl

theorem postKernel_succ (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (l : ℕ) :
    postKernel σ φ q0 (l + 1) = gaussAvg (fun z => φ z ^ 2) (σ ^ 2 * postKernel σ φ q0 l).toNNReal := by
  show gaussAvg _ (kernel σ φ q0 l).toNNReal = _
  rw [kernel_eq_postKernel]

theorem kernel_nonneg (σ : ℝ) (φ : ℝ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0) : ∀ l, 0 ≤ kernel σ φ q0 l
  | 0 => mul_nonneg (sq_nonneg _) hq0
  | _ + 1 => mul_nonneg (sq_nonneg _) (integral_nonneg fun _ => sq_nonneg _)

/-- E φ(Z)² > 0 under N(0, v), v ≠ 0, for continuous φ not identically zero: the support of φ² is open and
    nonempty, so it has positive Gaussian measure. -/
lemma gaussAvg_sq_pos {φ : ℝ → ℝ} (hφc : Continuous φ) {C : ℝ} {p : ℕ} (hφ : ∀ y, |φ y| ≤ C * (1 + |y| ^ p))
    (hy : ∃ y, φ y ≠ 0) {v : NNReal} (hv : v ≠ 0) : 0 < gaussAvg (fun z => φ z ^ 2) v := by
  obtain ⟨y, hy⟩ := hy
  have hopen : IsOpen (Function.support fun z => φ z ^ 2) :=
    isOpen_ne_fun (hφc.pow 2) continuous_const
  have hne : (Function.support fun z => φ z ^ 2).Nonempty := ⟨y, by simpa using hy⟩
  have hvol : 0 < volume (Function.support fun z => φ z ^ 2) := hopen.measure_pos volume hne
  have hpos : 0 < gaussianReal 0 v (Function.support fun z => φ z ^ 2) :=
    pos_iff_ne_zero.2 fun h => hvol.ne' (gaussianReal_absolutelyContinuous' 0 hv h)
  exact (integral_pos_iff_support_of_nonneg (fun _ => sq_nonneg _)
    (integrable_of_growth (hφc.measurable.pow_const 2) (growth_sq hφ) v)).2 hpos

/-- The kernel stays positive at every depth when σ ≠ 0, the input is nonzero and φ is not identically zero. -/
theorem kernel_pos {σ : ℝ} {φ : ℝ → ℝ} (hφc : Continuous φ) {C : ℝ} {p : ℕ}
    (hφ : ∀ y, |φ y| ≤ C * (1 + |y| ^ p)) (hy : ∃ y, φ y ≠ 0) {q0 : ℝ} (hσ : σ ≠ 0) (hq0 : 0 < q0) :
    ∀ l, 0 < kernel σ φ q0 l
  | 0 => mul_pos (by positivity) hq0
  | l + 1 => mul_pos (by positivity)
      (gaussAvg_sq_pos hφc hφ hy (Real.toNNReal_pos.2 (kernel_pos hφc hφ hy hσ hq0 l)).ne')

/-- Induction hypothesis: the mean square of each layer's input converges in probability. -/
theorem post_meanSquare_tendsto (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {C : ℝ} {p : ℕ} (hφ : ∀ y, |φ y| ≤ C * (1 + |y| ^ p)) :
    ∀ l, ∀ δ > 0, Tendsto (fun n => law d0 n l {ω | δ ≤ |Ops.meanSquare (fanIn d0 n l)
      (post d0 n σ φ x l ω) - postKernel σ φ (Ops.meanSquare d0 x) l|}) atTop (𝓝 0)
  | 0 => by
      intro δ hδ
      have h0 : ∀ n, law d0 n 0 {ω | δ ≤ |Ops.meanSquare (fanIn d0 n 0) (post d0 n σ φ x 0 ω)
          - postKernel σ φ (Ops.meanSquare d0 x) 0|} = 0 := by
        intro n
        have hempty : {ω : Space d0 n 0 | δ ≤ |Ops.meanSquare (fanIn d0 n 0) (post d0 n σ φ x 0 ω)
            - postKernel σ φ (Ops.meanSquare d0 x) 0|} = ∅ := by
          ext ω
          simp only [post, postKernel, fanIn, sub_self, abs_zero, Set.mem_ofPred_eq,
            Set.mem_empty_iff_false, iff_false, not_le]
          exact hδ
        rw [hempty, measure_empty]
      simp only [h0]
      exact tendsto_const_nhds
  | l + 1 => by
      intro δ hδ
      have h := layer_step (fun n => law d0 n l) (fun n => fanIn d0 n l) (fun n => post d0 n σ φ x l)
        (fun n => measurable_post d0 n σ hφc.measurable x l) σ (postKernel σ φ (Ops.meanSquare d0 x) l)
        (post_meanSquare_tendsto d0 x σ hφc hφ l) (ψ := fun z => φ z ^ 2) (hφc.pow 2) (growth_sq hφ) hδ
      refine h.congr fun n => ?_
      show ((law d0 n l).prod (weightLaw n (fanIn d0 n l))) _
        = ((law d0 n l).prod (weightLaw n (fanIn d0 n l))) _
      congr 1
      ext z
      simp only [postKernel_succ, Ops.meanSquare_eq, post, fanIn]
      exact Iff.rfl

/-- **Gaussian-process limit of the MLP at init (all test functions).** Layer l + 1's pre-activations
    h = `pre d0 n σ φ x l` (width n, iid N(0, 1) weights with the executed factor σ/√fan_in, fixed input x
    of fixed dimension d0, continuous polynomially bounded φ): for every continuous polynomially bounded ψ,
    (1/n) Σ_i ψ(h_i) → E ψ(√(q l) Z) in probability as n → ∞, q = `kernel σ φ (‖x‖²/d0)`. -/
theorem mlp_limit (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ y, |φ y| ≤ Cφ * (1 + |y| ^ pφ)) (l : ℕ)
    {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ} (hψ : ∀ y, |ψ y| ≤ C * (1 + |y| ^ p))
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => law d0 n (l + 1) {z | ε ≤ |(∑ i, ψ (pre d0 n σ φ x l z i)) / n
      - gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal|}) atTop (𝓝 0) := by
  rw [kernel_eq_postKernel]
  exact layer_step (fun n => law d0 n l) (fun n => fanIn d0 n l) (fun n => post d0 n σ φ x l)
    (fun n => measurable_post d0 n σ hφc.measurable x l) σ (postKernel σ φ (Ops.meanSquare d0 x) l)
    (post_meanSquare_tendsto d0 x σ hφc hφ l) hψc hψ hε

/-- **Second moment.** The mean square of layer l + 1's pre-activations converges in probability to
    the kernel q l: q 0 = σ² ‖x‖²/d0, q (l + 1) = σ² E φ(√(q l) Z)². -/
theorem mlp_second_moment (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ y, |φ y| ≤ Cφ * (1 + |y| ^ pφ)) (l : ℕ) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => law d0 n (l + 1) {z | ε ≤ |Ops.meanSquare n (pre d0 n σ φ x l z)
      - kernel σ φ (Ops.meanSquare d0 x) l|}) atTop (𝓝 0) := by
  have h := mlp_limit d0 x σ hφc hφ l (ψ := fun y => y ^ 2) (continuous_pow 2) (C := 1) (p := 2)
    (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) hε
  rw [gaussAvg_sq, Real.coe_toNNReal _ (kernel_nonneg σ φ (Ops.meanSquare_nonneg d0 x) l)] at h
  refine h.congr fun n => ?_
  congr 1
  ext z
  simp only [Set.mem_ofPred_eq, Ops.meanSquare_eq]

end TensorEngine.Limits
