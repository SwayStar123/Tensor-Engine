/- p7c (3.15)/(2.10) on the seed law: a statistic Lipschitz in the raw entries on the operator event has restricted
   centred even moments bounded by Gaussian Poincaré, transported from `stdGaussian` along `toLp`. -/
import TensorEngine.Proofs.Poincare.StdGaussian
import TensorEngine.Proofs.VardimReal.ComplementPart
import TensorEngine.Proofs.VardimReal.SwapMean
import TensorEngine.Proofs.VardimReal.UniformNet

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C) {N : C → ℕ}

/-- The seed law is `stdGaussian` in Euclidean coordinates. -/
theorem map_law_toLp :
    (law S N).map (MeasurableEquiv.toLp 2 (WIdx S N → ℝ)) = stdGaussian (EuclideanSpace ℝ (WIdx S N)) :=
  map_pi_eq_stdGaussian

/-- A statistic `D`-Lipschitz in the raw entries on `A` is `D`-Lipschitz on `A` in Euclidean coordinates. -/
theorem lipschitzOnWith_ofLp {A : Set (WIdx S N → ℝ)} {f : (WIdx S N → ℝ) → ℝ} {D : ℝ} (hD : 0 ≤ D)
    (hf : ∀ W ∈ A, ∀ W' ∈ A, |f W - f W'| ≤ D * Real.sqrt (∑ x, (W x - W' x) ^ 2)) :
    LipschitzOnWith ⟨D, hD⟩ (f ∘ (MeasurableEquiv.toLp 2 (WIdx S N → ℝ)).symm)
      ((MeasurableEquiv.toLp 2 (WIdx S N → ℝ)).symm ⁻¹' A) :=
  LipschitzOnWith.of_dist_le_mul fun x hx y hy => by
    have hd : dist x y = Real.sqrt (∑ i, (x i - y i) ^ 2) := by
      simp [EuclideanSpace.dist_eq, Real.dist_eq]
    rw [hd, Real.dist_eq]
    exact hf _ hx _ hy

/-- A statistic `D`-Lipschitz in the raw entries, read in Euclidean coordinates: `D`-Lipschitz there, with the same
integrals and event probabilities under `stdGaussian` as under the seed law. -/
theorem seed_transport {F : (WIdx S N → ℝ) → ℝ} {D : ℝ} (hD : 0 ≤ D)
    (hF : ∀ W W', |F W - F W'| ≤ D * Real.sqrt (∑ i, (W i - W' i) ^ 2)) :
    LipschitzWith ⟨D, hD⟩ (F ∘ (MeasurableEquiv.toLp 2 (WIdx S N → ℝ)).symm) ∧
      (∀ g : ℝ → ℝ, ∫ x, g ((F ∘ (MeasurableEquiv.toLp 2 (WIdx S N → ℝ)).symm) x)
        ∂stdGaussian (EuclideanSpace ℝ (WIdx S N)) = ∫ W, g (F W) ∂law S N) ∧
      ∀ p : ℝ → Prop, stdGaussian (EuclideanSpace ℝ (WIdx S N))
        {x | p ((F ∘ (MeasurableEquiv.toLp 2 (WIdx S N → ℝ)).symm) x)} = law S N {W | p (F W)} := by
  refine ⟨lipschitzOnWith_univ.mp (lipschitzOnWith_ofLp S (A := Set.univ) hD fun W _ W' _ => hF W W'),
    fun g => ?_, fun p => ?_⟩
  · rw [← map_law_toLp, integral_map_equiv]
    simp only [Function.comp_apply, MeasurableEquiv.symm_apply_apply]
  · rw [← map_law_toLp, MeasurableEquiv.map_apply]
    simp only [Set.preimage_ofPred_eq, Function.comp_apply, MeasurableEquiv.symm_apply_apply]

/-- p7c (3.15) on the seed law: a statistic Lipschitz in the raw entries on the operator event has restricted
centred even moments bounded by Poincaré. -/
private theorem event_centered_moment_le {f : (WIdx S N → ℝ) → ℝ} {K D : ℝ} (hD : 0 ≤ D)
    (hf : ∀ W ∈ operatorEvent S N K, ∀ W' ∈ operatorEvent S N K,
      |f W - f W'| ≤ D * Real.sqrt (∑ x, (W x - W' x) ^ 2)) (r : ℕ) (hr : 1 ≤ r) :
    ∫ W, ((operatorEvent S N K).indicator (fun W => f W - eventMean S N K f) W) ^ (2 * r) ∂law S N ≤
      ((r + 1 / Real.sqrt ((law S N).real (operatorEvent S N K))) * D) ^ (2 * r) := by
  set A := operatorEvent S N K
  set e := MeasurableEquiv.toLp 2 (WIdx S N → ℝ)
  have hA : MeasurableSet (e.symm ⁻¹' A) := e.symm.measurable (measurableSet_operatorEvent S N K)
  have hpre : e ⁻¹' (e.symm ⁻¹' A) = A := by
    ext W
    simp
  have h := Poincare.integral_indicator_centered_pow_le_of_lipschitzOnWith hA (lipschitzOnWith_ofLp S hD hf) r hr
  have hm : ∫ y, (f ∘ e.symm) y ∂(stdGaussian (EuclideanSpace ℝ (WIdx S N)))[|e.symm ⁻¹' A] =
      eventMean S N K f := by
    rw [← map_law_toLp, ProbabilityTheory.cond, integral_smul_measure, e.restrict_map,
      integral_map_equiv, e.map_apply, hpre, eventMean, div_eq_inv_mul, ENNReal.toReal_inv]
    simp [e, A]
  rw [hm, ← map_law_toLp, integral_map_equiv, measureReal_def, e.map_apply, hpre] at h
  exact h

/-- p7c (2.3): the operator event at `K_*` has probability at least `1/2`. -/
theorem half_le_operatorEvent_Kstar {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) :
    1 / 2 ≤ (law S N).real (operatorEvent S N (Kstar R J)) := by
  have hc := probReal_compl_eq_one_sub (μ := law S N) (measurableSet_operatorEvent S N (Kstar R J))
  have h := ENNReal.toReal_le_of_le_ofReal (by positivity) (operatorEvent_compl_Kstar S N hB hJ hJ1)
  have hexp : Real.exp (-(2 * ν)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith [hB.one_le])
  rw [← measureReal_def, hc] at h
  linarith

/-- p7c (2.10) on the seed law: `‖1_S (f - E[f | S])‖_{2r} ≤ (r + √2) D` on the operator event at `K_*`. -/
theorem eLpNorm_event_centered_le {R ν J D : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J)
    {f : (WIdx S N → ℝ) → ℝ} (hD : 0 ≤ D)
    (hf : ∀ W ∈ operatorEvent S N (Kstar R J), ∀ W' ∈ operatorEvent S N (Kstar R J),
      |f W - f W'| ≤ D * Real.sqrt (∑ x, (W x - W' x) ^ 2)) (r : ℕ) (hr : 1 ≤ r) :
    eLpNorm ((operatorEvent S N (Kstar R J)).indicator (fun W => f W - eventMean S N (Kstar R J) f))
      (2 * r : ℕ) (law S N) ≤ ENNReal.ofReal ((r + Real.sqrt 2) * D) := by
  set A := operatorEvent S N (Kstar R J)
  set m := eventMean S N (Kstar R J) f
  set e := MeasurableEquiv.toLp 2 (WIdx S N → ℝ)
  have hAm : MeasurableSet A := measurableSet_operatorEvent S N (Kstar R J)
  have hr0 : 2 * r ≠ 0 := by omega
  obtain ⟨F, hF, hfF⟩ := (lipschitzOnWith_ofLp S hD hf).extend_real
  have hg : A.indicator (fun W => f W - m) = A.indicator (fun W => F (e W) - m) :=
    Set.indicator_congr fun W hW => by
      rw [← hfF (show e W ∈ e.symm ⁻¹' A by simpa [e] using hW)]
      rfl
  have hF0 : MemLp (fun x => F x - F 0) (2 * r : ℕ) (stdGaussian (EuclideanSpace ℝ (WIdx S N))) :=
    (hF.sub (LipschitzWith.const (F 0))).comp_memLp (by simp) (IsGaussian.memLp_id _ _ (ENNReal.natCast_ne_top _))
  rw [← map_law_toLp, memLp_map_measure_iff hF0.aestronglyMeasurable e.measurable.aemeasurable] at hF0
  have hfe : (fun W => F (e W) - m) = (fun x => F x - F 0) ∘ e + fun _ => F 0 - m := by
    ext W
    simp only [Function.comp_apply, Pi.add_apply]
    ring
  have hmem := (hF0.add (memLp_const (F 0 - m))).indicator hAm
  rw [← hfe] at hmem
  have hint : Integrable (fun W => (A.indicator (fun W => F (e W) - m) W) ^ (2 * r)) (law S N) := by
    simpa [(even_two_mul r).pow_abs] using hmem.integrable_norm_pow hr0
  have hP : 1 / Real.sqrt ((law S N).real A) ≤ Real.sqrt 2 := by
    rw [div_le_iff₀ (Real.sqrt_pos.2 (by linarith [half_le_operatorEvent_Kstar S hB hJ hJ1])),
      ← Real.sqrt_mul zero_le_two]
    exact Real.one_le_sqrt.2 (by linarith [half_le_operatorEvent_Kstar S hB hJ hJ1])
  have hbound := (event_centered_moment_le S hD hf r hr).trans
    (pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_right (add_le_add le_rfl hP) hD) _)
  rw [hg] at hbound ⊢
  refine eLpNorm_le_of_lintegral_le (((hF.continuous.measurable.comp e.measurable).sub_const m).indicator hAm)
    hr0 ?_
  calc ∫⁻ W, ‖A.indicator (fun W => F (e W) - m) W‖ₑ ^ (2 * r) ∂law S N
      = ∫⁻ W, ENNReal.ofReal (A.indicator (fun W => F (e W) - m) W ^ (2 * r)) ∂law S N :=
        lintegral_congr fun W => by
          rw [← ofReal_norm, ← ENNReal.ofReal_pow (norm_nonneg _), Real.norm_eq_abs,
            (even_two_mul r).pow_abs]
    _ = ENNReal.ofReal (∫ W, A.indicator (fun W => F (e W) - m) W ^ (2 * r) ∂law S N) :=
        (ofReal_integral_eq_lintegral_ofReal hint
          (Filter.Eventually.of_forall fun W => (even_two_mul r).pow_nonneg _)).symm
    _ ≤ ENNReal.ofReal (((r + Real.sqrt 2) * D) ^ (2 * r)) := ENNReal.ofReal_le_ofReal hbound
    _ = ENNReal.ofReal ((r + Real.sqrt 2) * D) ^ (2 * r) := ENNReal.ofReal_pow (by positivity) _

#print axioms half_le_operatorEvent_Kstar
#print axioms eLpNorm_event_centered_le

end TensorEngine.VardimReal
