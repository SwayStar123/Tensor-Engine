/- Two-stage empirical statistics: fresh sampling noise and propagated random-kernel fluctuation. -/
import TensorEngine.Proofs.CLT.NoiseReplacement
import TensorEngine.Proofs.CLT.Delta
import TensorEngine.Proofs.CLT.TwoLayerCovariance

open MeasureTheory ProbabilityTheory Filter Topology Matrix
noncomputable section
namespace TensorEngine.CLT
open Programs Limits

/-- The empirical mean on a finite sample. -/
def empiricalMean (f : ℝ → ℝ) (n : ℕ) (y : Fin n → ℝ) : ℝ := (∑ i, f (y i)) / n

lemma measurable_empiricalMean {f : ℝ → ℝ} (hf : Measurable f) (n : ℕ) :
    Measurable (empiricalMean f n) :=
  (Finset.measurable_sum _ fun i _ => hf.comp (measurable_pi_apply i)).div_const _

/-- Joint kernel and statistic fluctuations on independent finite samples. -/
def twoStageStatistic (f : ℝ → ℝ) (F : ℝ → ℝ → ℝ) (q m : ℝ) (n : ℕ)
    (p : (Fin n → ℝ) × (Fin n → ℝ)) : ℝ × ℝ :=
  (Real.sqrt n * (empiricalMean f n p.1 - q),
    Real.sqrt n * ((∑ i, F (empiricalMean f n p.1) (p.2 i)) / n - m))

lemma measurable_twoStageStatistic {f : ℝ → ℝ} {F : ℝ → ℝ → ℝ}
    (hf : Measurable f) (hF : Measurable (fun p : ℝ × ℝ => F p.1 p.2)) (q m : ℝ) (n : ℕ) :
    Measurable (twoStageStatistic f F q m n) := by
  have hu : Measurable (fun p : (Fin n → ℝ) × (Fin n → ℝ) => empiricalMean f n p.1) :=
    (measurable_empiricalMean hf n).comp measurable_fst
  exact ((hu.sub_const _).const_mul _).prodMk
    (((Finset.measurable_sum _ fun i _ => hF.comp (hu.prodMk
      ((measurable_pi_apply i).comp measurable_snd))).div_const _).sub_const _ |>.const_mul _)

lemma cvp_tendstoInMeasure {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    {X : ℕ → Ω → ℝ} {q : ℝ} (h : CvP (fun _ => P) X q) :
    TendstoInMeasure P X atTop (fun _ => q) := by
  simpa only [tendstoInMeasure_iff_norm, Real.norm_eq_abs, CvP] using h

/-- Fluctuations of a random empirical kernel and the next layer's statistic converge jointly.
    Both sources of randomness are retained; covariance is identified in the Gaussian-law lemmas. -/
theorem two_stage_joint_clt (ν ρ : Measure ℝ) [IsProbabilityMeasure ν] [IsProbabilityMeasure ρ]
    (f : ℝ → ℝ) (hf : Measurable f) (h2f : MemLp f 2 ν) (q : ℝ) (hq : ∫ z, f z ∂ν = q)
    (F : ℝ → ℝ → ℝ) (hF : Continuous (fun p : ℝ × ℝ => F p.1 p.2))
    (h2F : ∀ v, MemLp (F v) 2 ρ) (hmean : Continuous (fun v => ∫ z, F v z ∂ρ))
    (hL2 : Continuous (fun v => ∫ z, (F v z - F q z) ^ 2 ∂ρ))
    (d : ℝ) (hderiv : HasDerivAt (fun v => ∫ z, F v z ∂ρ) d q) :
    TendstoInDistribution (twoStageStatistic f F q (∫ z, F q z ∂ρ)) atTop
      (fun z : EuclideanSpace ℝ (Fin 2) => (z 0, z 1 + d * z 0))
      (fun n => (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)))
      (multivariateGaussian 0 (testCov (ν.prod ρ) (twoStageTest f (F q)))) := by
  let P : Measure (ℕ → ℝ × ℝ) := Measure.infinitePi (fun _ : ℕ => ν.prod ρ)
  let cut : (n : ℕ) → (ℕ → ℝ × ℝ) → (Fin n → ℝ × ℝ) := fun n y i => y i
  let split : (n : ℕ) → (Fin n → ℝ × ℝ) → ((Fin n → ℝ) × (Fin n → ℝ)) :=
    fun n y => (fun i => (y i).1, fun i => (y i).2)
  let sample : (n : ℕ) → (ℕ → ℝ × ℝ) → ((Fin n → ℝ) × (Fin n → ℝ)) :=
    fun n y => split n (cut n y)
  have hmcut (n : ℕ) : Measurable (cut n) := measurable_pi_iff.2 fun i => measurable_pi_apply (i : ℕ)
  have hmsplit (n : ℕ) : Measurable (split n) := by fun_prop
  have hmsample (n : ℕ) : Measurable (sample n) := (hmsplit n).comp (hmcut n)
  have hcut (n : ℕ) : P.map (cut n) = Measure.pi (fun _ : Fin n => ν.prod ρ) := iid_prefix_law _ n
  have hsplit (n : ℕ) : (Measure.pi (fun _ : Fin n => ν.prod ρ)).map (split n) =
      (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)) :=
    (measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin n) (fun _ => ν) (fun _ => ρ)).map_eq
  have hsample (n : ℕ) : P.map (sample n) =
      (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)) := by
    rw [show sample n = split n ∘ cut n by rfl, ← Measure.map_map (hmsplit n) (hmcut n), hcut, hsplit]
  let u : ℕ → (ℕ → ℝ × ℝ) → ℝ := fun n y => empiricalMean f n (sample n y).1
  let noise : ℕ → (ℕ → ℝ × ℝ) → ℝ := fun n y => fluctuation ρ (F q) n (sample n y).2
  let G : ℝ → ℝ := fun v => ∫ z, F v z ∂ρ
  have hum (n : ℕ) : Measurable (u n) :=
    (measurable_empiricalMean hf n).comp (measurable_fst.comp (hmsample n))
  have hqcvp : CvP (fun n => Measure.pi (fun _ : Fin n => ν)) (empiricalMean f) q := by
    intro ε hε
    simpa only [empiricalMean, hq] using (CvP.pi_mean ν h2f) ε hε
  have hu : CvP (fun _ => P) u q := by
    have hprod : CvP
        (fun n => (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)))
        (fun n p => empiricalMean f n p.1) q :=
      CvP.transport (μ' := fun n =>
        (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)))
        (f := fun n (p : (Fin n → ℝ) × (Fin n → ℝ)) => p.1)
        (fun _ => measurable_fst) (fun _ => by simp) hqcvp
    exact CvP.transport
      (μ := fun n => (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)))
      (μ' := fun _ => P) (f := sample)
      (X := fun n p => empiricalMean f n p.1) hmsample hsample hprod
  have hfq : Measurable (F q) := hF.measurable.comp (measurable_const.prodMk measurable_id)
  have hh := iid_joint_clt (ν.prod ρ)
    (twoStageTest_measurable hf hfq)
    (twoStageTest_memLp ν ρ h2f (h2F q))
  have hjm (n : ℕ) : Measurable (jointFluctuation (ν.prod ρ) (twoStageTest f (F q)) n) := by
    apply (show Measurable (WithLp.toLp 2 : (Fin 2 → ℝ) → EuclideanSpace ℝ (Fin 2)) by fun_prop).comp
    refine measurable_pi_iff.2 fun i => ?_
    exact (Finset.measurable_sum _ (fun j _ => (twoStageTest_measurable hf hfq i).comp
      (measurable_pi_apply j))).sub_const _ |>.const_mul _
  have hjoint : TendstoInDistribution
      (fun n y => jointFluctuation (ν.prod ρ) (twoStageTest f (F q)) n (cut n y)) atTop id
      (fun _ => P) (multivariateGaussian 0 (testCov (ν.prod ρ) (twoStageTest f (F q)))) := by
    refine tendstoInDistribution_of_map_eq hh (fun n => ?_) (fun n => ?_)
    · exact ((hjm n).comp (hmcut n)).aemeasurable
    · change P.map (jointFluctuation (ν.prod ρ) (twoStageTest f (F q)) n ∘ cut n) = _
      rw [← Measure.map_map (hjm n) (hmcut n), hcut]
  have hbase := hjoint.continuous_comp (g := fun z : EuclideanSpace ℝ (Fin 2) => (z 1, z 0)) (by fun_prop)
  have hmean0 : ∫ z, twoStageTest f (F q) 0 z ∂(ν.prod ρ) = q := by
    simpa only [hq, Matrix.cons_val_zero] using twoStageTest_mean ν ρ hf hfq 0
  have hmean1 : ∫ z, twoStageTest f (F q) 1 z ∂(ν.prod ρ) = G q := by
    simpa only [G, Matrix.cons_val_one, Matrix.cons_val_zero] using twoStageTest_mean ν ρ hf hfq 1
  have hbase' : TendstoInDistribution (fun n y => (noise n y, Real.sqrt n * (u n y - q))) atTop
      (fun z : EuclideanSpace ℝ (Fin 2) => (z 1, z 0)) (fun _ => P)
      (multivariateGaussian 0 (testCov (ν.prod ρ) (twoStageTest f (F q)))) := by
    convert hbase using 1
    · funext n y
      change (fluctuation ρ (F q) n (sample n y).2,
        Real.sqrt n * (empiricalMean f n (sample n y).1 - q)) =
        (fluctuation (ν.prod ρ) (twoStageTest f (F q) 1) n (cut n y),
          fluctuation (ν.prod ρ) (twoStageTest f (F q) 0) n (cut n y))
      simp only [fluctuation_eq_sqrt_mean, hmean0, hmean1]
      rfl
    · rfl
  have hd := joint_delta_method P _ (fun n : ℕ => Real.sqrt n) hum
    (cvp_tendstoInMeasure P hu) hmean.measurable hderiv hbase'
  have hres := centered_noise_replacement (fun n => Measure.pi (fun _ : Fin n => ν)) ρ
    (empiricalMean f) (measurable_empiricalMean hf) q hqcvp F hF h2F hmean hL2
  have hres' := cvp_tendstoInMeasure P (CvP.transport
    (μ := fun n => (Measure.pi (fun _ : Fin n => ν)).prod (Measure.pi (fun _ : Fin n => ρ)))
    (μ' := fun _ => P) (f := sample)
    (X := fun n p => fluctuation ρ (fun z => F (empiricalMean f n p.1) z - F q z) n p.2)
    hmsample hsample hres)
  have hresm (n : ℕ) : Measurable (fun y : ℕ → ℝ × ℝ =>
      fluctuation ρ (fun z => F (u n y) z - F q z) n (sample n y).2) := by
    simp only [fluctuation]
    have hmu : Measurable (fun y => ∫ z, F (u n y) z - F q z ∂ρ) := by
      have he : (fun y => ∫ z, F (u n y) z - F q z ∂ρ) = fun y => G (u n y) - G q := by
        funext y
        exact integral_sub ((h2F _).integrable one_le_two) ((h2F _).integrable one_le_two)
      rw [he]
      exact (hmean.measurable.comp (hum n)).sub_const _
    refine Measurable.const_mul ((Finset.measurable_sum _ fun i _ => ?_).sub (hmu.const_mul _)) _
    exact (hF.measurable.comp ((hum n).prodMk
      ((measurable_pi_apply i).comp (measurable_snd.comp (hmsample n))))).sub
        (hF.measurable.comp (measurable_const.prodMk
          ((measurable_pi_apply i).comp (measurable_snd.comp (hmsample n)))))
  have had := hd.continuous_comp_prodMk_of_tendstoInMeasure_const
    (g := fun p : (ℝ × ℝ) × ℝ => (p.1.1, p.1.2 + p.2)) (by fun_prop) hres'
    (fun n => (hresm n).aemeasurable)
  have hactual : TendstoInDistribution (fun n y => twoStageStatistic f F q (G q) n (sample n y)) atTop
      (fun z : EuclideanSpace ℝ (Fin 2) => (z 0, z 1 + d * z 0)) (fun _ => P)
      (multivariateGaussian 0 (testCov (ν.prod ρ) (twoStageTest f (F q)))) := by
    convert had using 1
    · funext n y
      dsimp only [Function.comp_def]
      apply Prod.ext
      · rfl
      · change Real.sqrt n * ((∑ i, F (u n y) ((sample n y).2 i)) / n - G q) =
          fluctuation ρ (F q) n (sample n y).2 + Real.sqrt n * (G (u n y) - G q) +
          fluctuation ρ (fun z => F (u n y) z - F q z) n (sample n y).2
        rw [fluctuation_eq_sqrt_mean, fluctuation_eq_sqrt_mean,
          integral_sub ((h2F _).integrable one_le_two) ((h2F _).integrable one_le_two)]
        simp only [G, Finset.sum_sub_distrib]
        ring
    · funext z
      simp
  refine tendstoInDistribution_of_map_eq hactual
    (fun n => (measurable_twoStageStatistic hf hF.measurable q (G q) n).aemeasurable) (fun n => ?_)
  rw [← hsample n, Measure.map_map (measurable_twoStageStatistic hf hF.measurable q (G q) n) (hmsample n)]
  rfl

#print axioms two_stage_joint_clt
end TensorEngine.CLT
