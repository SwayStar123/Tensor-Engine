/- The L² estimate from the Gaussian product inequality: take the quadratic term of its log. -/
import TensorEngine.Proofs.Blocks.CDCFactorMoments
import TensorEngine.Proofs.Programs.Measurable.Concentration

open MeasureTheory ProbabilityTheory Filter Real Finset
open scoped Topology NNReal

noncomputable section

namespace TensorEngine.DyckTracking

open Programs.Measurable Limits

variable {n : ℕ} {μ : Measure (EuclideanSpace ℝ (Fin n))} [IsProbabilityMeasure μ]

/-- At the origin, the quadratic term of a centred log MGF is half the second moment. -/
private lemma quadratic {Ω : Type} [MeasurableSpace Ω] {ν : Measure Ω} [IsProbabilityMeasure ν]
    {X : Ω → ℝ} (h : integrableExpSet X ν = Set.univ) (hc : ∫ x, X x ∂ν = 0) :
    Tendsto (fun t => 2 * cgf X ν t / t^2) (𝓝[>] 0) (𝓝 (∫ x, X x ^ 2 ∂ν)) := by
  have hd : ContDiff ℝ 2 (cgf X ν) :=
    contDiff_iff_contDiffAt.mpr fun _ => (analyticAt_cgf (by simp [h])).contDiffAt
  have hs : ∀ t : ℝ, ∃ u, 0 < t → u ∈ Set.Ioo 0 t ∧
      cgf X ν t = iteratedDeriv 2 (cgf X ν) u * t^2 / 2 := by
    intro t
    by_cases ht : 0 < t
    · obtain ⟨u, hu⟩ := exists_cgf_eq_iteratedDeriv_two_cgf_mul ht hc (by simp [h])
      exact ⟨u, fun _ => hu⟩
    · exact ⟨0, fun h' => absurd h' ht⟩
  choose u hu using hs
  have ht : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t := self_mem_nhdsWithin
  have hl : Tendsto u (𝓝[>] 0) (𝓝 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds nhdsWithin_le_nhds
      (ht.mono fun t h' => (hu t h').1.1.le) (ht.mono fun t h' => (hu t h').1.2.le)
  have hz : (0 : ℝ) ∈ interior (integrableExpSet X ν) := by simp [h]
  have h0 : iteratedDeriv 2 (cgf X ν) 0 = ∫ x, X x ^ 2 ∂ν := by
    simp [iteratedDeriv_two_cgf hz, deriv_cgf_zero hz, hc]
  rw [← h0]
  refine ((hd.continuous_iteratedDeriv 2 (by norm_num)).continuousAt.tendsto.comp hl).congr' ?_
  filter_upwards [ht] with t hp
  rw [(hu t hp).2, Function.comp_apply]
  field_simp

local notation "γ" => gaussianReal 0 1

/-- Centred sum on a vector with standard normal marginals. -/
def fluct (f : Fin n → ℝ → ℝ) (T : EuclideanSpace ℝ (Fin n)) : ℝ :=
  ∑ i, (f i (T i) - ∫ x, f i x ∂γ)

lemma fluct_measurable {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i)) :
    Measurable (fluct f) :=
  Finset.measurable_sum _ fun i _ => ((hf i).comp (measurable_coord i)).sub_const _

private lemma bounded_variance (hp : ProdIneq μ) (hm : ∀ i, μ.map (fun T => T i) = γ)
    {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i)) {B : ℝ} (hb : ∀ i x, |f i x| ≤ B) :
    ∫ T, fluct f T ^ 2 ∂μ ≤ 2 * ∑ i, ∫ x, f i x ^ 2 ∂γ := by
  let g := fun i x => f i x - ∫ y, f i y ∂γ
  have hg (i) := hasSubgaussianMGF_of_mem_Icc (μ := γ) (hf i).aemeasurable
    (Eventually.of_forall fun x => abs_le.mp (hb i x))
  have hgm (i) : Measurable (g i) := (hf i).sub_const _
  have hgb (i x) : |g i x| ≤ 2 * B := by
    have H : |∫ y, f i y ∂γ| ≤ B := by
      simpa using norm_integral_le_of_norm_le_const (μ := γ) (C := B)
        (Eventually.of_forall fun y => (norm_eq_abs _).trans_le (hb i y))
    exact (abs_sub _ _).trans (by linarith [hb i x])
  have hgc (i) : ∫ x, g i x ∂γ = 0 := by
    have hi := Integrable.of_bound (μ := γ) (hf i).aestronglyMeasurable B
      (Eventually.of_forall fun y => (norm_eq_abs _).trans_le (hb i y))
    simp [g, integral_sub hi (integrable_const _)]
  have hs : integrableExpSet (fluct f) μ = Set.univ := by
    refine Set.eq_univ_of_forall fun t => Integrable.of_bound
      ((fluct_measurable hf).const_mul t).exp.aestronglyMeasurable (exp (|t| * (n * (2 * B)))) ?_
    refine Eventually.of_forall fun T => ?_
    rw [norm_eq_abs, abs_of_pos (exp_pos _), exp_le_exp]
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
    exact (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun i _ => hgb i (T i)).trans_eq (by simp))
  have hc : ∫ T, fluct f T ∂μ = 0 := by
    have hi (i) : Integrable (fun T : EuclideanSpace ℝ (Fin n) => g i (T i)) μ :=
      ((integrable_map_measure (hgm i).aestronglyMeasurable (measurable_coord i).aemeasurable).mp (by
        rw [hm]
        exact (hg i).integrable))
    change ∫ T, ∑ i, g i (T i) ∂μ = 0
    rw [integral_finsetSum _ (fun i _ => hi i)]
    apply sum_eq_zero
    intro i _
    rw [← integral_map (measurable_coord i).aemeasurable (hgm i).aestronglyMeasurable, hm, hgc]
  have ht : Tendsto (fun t : ℝ => 2 * t) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · simpa using (tendsto_id.mono_left nhdsWithin_le_nhds :
        Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0)).const_mul 2
    · filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
      exact mul_pos two_pos ht
  have hr := tendsto_finsetSum univ fun i _ =>
    (quadratic (hg i).integrableExpSet_eq_univ (hgc i)).comp ht
  refine le_trans (le_of_tendsto_of_tendsto (quadratic hs hc) (hr.const_mul 2) ?_) ?_
  · filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    have H := hp (fun i x => exp (t * g i x)) (fun i => ((hgm i).const_mul _).exp)
      (exp (-(t * (2 * B)))) (exp (t * (2 * B))) (exp_pos _) fun i x => by
        have h := hgb i x
        rw [abs_le] at h
        constructor
        · rw [exp_le_exp, ← mul_neg]
          exact mul_le_mul_of_nonneg_left h.1 ht.le
        · exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left h.2 ht.le)
    have he (y : ℝ) : exp (t * y) ^ 2 = exp (2 * t * y) := by
      rw [← exp_nat_mul]
      ring_nf
    simp_rw [← exp_sum, ← Finset.mul_sum, he] at H
    change mgf (fluct f) μ t ≤ ∏ i, √(mgf (g i) γ (2 * t)) at H
    have hpos (i) : 0 < mgf (g i) γ (2 * t) := mgf_pos ((hg i).integrable_exp_mul _)
    have hl := log_le_log (mgf_pos (show t ∈ integrableExpSet (fluct f) μ by simp [hs])) H
    rw [log_prod (fun i _ => (sqrt_pos.mpr (hpos i)).ne')] at hl
    refine (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hl two_pos.le) (sq_nonneg t)).trans_eq ?_
    rw [Finset.mul_sum, Finset.sum_div, Finset.mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [log_sqrt (hpos i).le]
    simp only [Function.comp_apply, cgf, g]
    field_simp
  · apply mul_le_mul_of_nonneg_left _ two_pos.le
    refine sum_le_sum fun i _ => ?_
    have h := variance_le_expectation_sq (μ := γ) (hf i).aestronglyMeasurable
    rw [variance_eq_integral (hf i).aemeasurable] at h
    exact h

/-- Product domination controls the variance of arbitrary square-integrable Borel row tests. -/
theorem variance_of_prodIneq (hp : ProdIneq μ) (hm : ∀ i, μ.map (fun T => T i) = γ)
    {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i)) (hi : ∀ i, MemLp (f i) 2 γ) :
    ∫ T, fluct f T ^ 2 ∂μ ≤ 2 * ∑ i, ∫ x, f i x ^ 2 ∂γ := by
  let g := fun (k : ℕ) i x => clip (k + 1 : ℝ) (f i x)
  have hg (k i) : Measurable (g k i) := measurable_const.max (measurable_const.min (hf i))
  have hb (k i x) : |g k i x| ≤ |f i x| := abs_clip_le_abs (by positivity) _
  have hlim (i x) : Tendsto (fun k => g k i x) atTop (𝓝 (f i x)) :=
    Blocks.CDC.tendsto_output_clip _
  have hv (i) : Tendsto (fun k => ∫ x, g k i x ∂γ) atTop (𝓝 (∫ x, f i x ∂γ)) :=
    tendsto_integral_of_dominated_convergence (fun x => |f i x|) (fun k => (hg k i).aestronglyMeasurable)
      ((hi i).integrable (by norm_num)).abs
      (fun k => Eventually.of_forall fun x => (norm_eq_abs _).trans_le (hb k i x)) (Eventually.of_forall (hlim i))
  let D := fun (T : EuclideanSpace ℝ (Fin n)) => ∑ i, (|f i (T i)| + ∫ x, |f i x| ∂γ)
  have hD : MemLp D 2 μ := memLp_finsetSum univ fun i _ =>
    ((hi i).comp_measurePreserving ⟨measurable_coord i, hm i⟩).abs.add (memLp_const _)
  have hmaj (k T) : |fluct (g k) T| ≤ D T := by
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => (abs_sub _ _).trans ?_)
    refine add_le_add (hb k i _) (abs_integral_le_integral_abs.trans ?_)
    have hgi := Integrable.of_bound (μ := γ) (hg k i).aestronglyMeasurable (k + 1 : ℝ)
      (Eventually.of_forall fun x => (norm_eq_abs _).trans_le (abs_clip_le (by positivity) _))
    exact integral_mono hgi.abs ((hi i).integrable (by norm_num)).abs (hb k i)
  have hl : Tendsto (fun k => ∫ T, fluct (g k) T ^ 2 ∂μ) atTop (𝓝 (∫ T, fluct f T ^ 2 ∂μ)) := by
    refine tendsto_integral_of_dominated_convergence (fun T => D T ^ 2)
      (fun k => ((fluct_measurable (hg k)).pow_const 2).aestronglyMeasurable) hD.integrable_sq
      (fun k => Eventually.of_forall fun T => ?_) (Eventually.of_forall fun T => ?_)
    · rw [norm_eq_abs, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (hmaj k T) _
    · exact (tendsto_finsetSum univ fun i _ => (hlim i (T i)).sub (hv i)).pow 2
  refine le_of_tendsto hl (Eventually.of_forall fun k =>
    (bounded_variance hp hm (hg k) (B := k + 1) (fun _ _ => abs_clip_le (by positivity) _)).trans ?_)
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) two_pos.le
  have hi' : MemLp (g k i) 2 γ := (hi i).mono (hg k i).aestronglyMeasurable
    (Eventually.of_forall fun x => by simpa using hb k i x)
  exact integral_mono hi'.integrable_sq (hi i).integrable_sq fun x => sq_le_sq.mpr (hb k i x)

end TensorEngine.DyckTracking
