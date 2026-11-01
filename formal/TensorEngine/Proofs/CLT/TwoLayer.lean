/- A genuine centered CLT for general continuous polynomially bounded statistics at the second
   executed Gaussian layer, jointly retaining the fluctuation of its first-layer empirical kernel. -/
import TensorEngine.Proofs.CLT.TwoStage
import TensorEngine.Proofs.CLT.TwoLayerLaw
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- The first-layer feature energy computed from its Gaussian initialization law. -/
def twoLayerEnergy {d0 : ℕ} (φ : ℝ → ℝ) (σ : ℝ) (x : Fin d0 → ℝ) : ℝ :=
  ∫ z, φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2 ∂gaussianReal 0 1

/-- The jointly centered empirical kernel and second-layer statistic of the executed network. -/
def twoLayerJointStatistic {d0 : ℕ} (σ : ℝ) (φ ψ : ℝ → ℝ) (x : Fin d0 → ℝ)
    (q m : ℝ) (n : ℕ) (ω : Space d0 n 2) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 ![Real.sqrt n * (Ops.meanSquare n (post d0 n σ φ x 1 ω.1) - q),
    Real.sqrt n * ((∑ i, ψ (pre d0 n σ φ x 1 ω i)) / n - m)]

set_option backward.isDefEq.respectTransparency false in
/-- General second-layer statistic CLT. Its two Gaussian noises are fresh sampling noise and the
    first-layer kernel fluctuation propagated through the explicitly differentiated Gaussian mean. -/
theorem two_layer_joint_statistic_clt {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : Continuous ψ) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (q : ℝ)
    (hqmean : twoLayerEnergy φ σ x = q) (hq : 0 < q) :
    TendstoInDistribution
      (twoLayerJointStatistic σ φ ψ x q (∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1))
      atTop id (fun n => law d0 n 2)
      (multivariateGaussian 0 (twoStageCovariance
        Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]
        Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1]
        (scaledGaussianSlope ψ σ q))) := by
  let f : ℝ → ℝ := fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2
  let F : ℝ → ℝ → ℝ := fun v z => ψ (σ * Real.sqrt v * z)
  let m := ∫ z, F q z ∂gaussianReal 0 1
  let d := scaledGaussianSlope ψ σ q
  have hf : Measurable f := (hφc.measurable.comp (measurable_const_mul _)).pow_const 2
  have h2f : MemLp f 2 (gaussianReal 0 1) :=
    scaledGaussian_memLp (hφc.measurable.pow_const 2) (growth_sq hφ) σ (Ops.meanSquare d0 x)
  have hF : Continuous (fun p : ℝ × ℝ => F p.1 p.2) := by
    unfold F
    fun_prop
  have h2F : ∀ v, MemLp (F v) 2 (gaussianReal 0 1) := scaledGaussian_memLp hψc.measurable hψ σ
  have hraw := two_stage_joint_clt (gaussianReal 0 1) (gaussianReal 0 1) f hf h2f q hqmean F hF h2F
    (continuous_scaledGaussian_mean hψc hψ σ) (continuous_scaledGaussian_L2 hψc hψ σ q) d
    (scaledGaussian_hasDerivAt hψc.measurable hψ σ hq)
  have hrawE := hraw.continuous_comp
    (g := fun p : ℝ × ℝ => (WithLp.toLp 2 ![p.1, p.2] : EuclideanSpace ℝ (Fin 2))) (by fun_prop)
  let J : (n : ℕ) → Space d0 n 2 → ℝ × (Fin n → ℝ) := fun n ω =>
    (Ops.meanSquare n (post d0 n σ φ x 1 ω.1), pre d0 n σ φ x 1 ω)
  let T : (n : ℕ) → ℝ × (Fin n → ℝ) → EuclideanSpace ℝ (Fin 2) := fun n p =>
    WithLp.toLp 2 ![Real.sqrt n * (p.1 - q), Real.sqrt n * (empiricalMean ψ n p.2 - m)]
  have hJ (n : ℕ) : Measurable (J n) := by
    refine Measurable.prodMk ?_ ?_
    · exact measurable_meanSquare_comp ((measurable_post d0 n σ hφc.measurable x 1).comp measurable_fst)
    · refine measurable_pi_iff.2 fun i => ?_
      simp only [pre, Ops.linear_apply]
      exact (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
          ((measurable_pi_apply j).comp ((measurable_post d0 n σ hφc.measurable x 1).comp measurable_fst))).mul_const _
  have hT (n : ℕ) : Measurable (T n) := by
    have hm := measurable_empiricalMean hψc.measurable n
    unfold T
    fun_prop
  have hactual : TendstoInDistribution (twoLayerJointStatistic σ φ ψ x q m) atTop (twoStageTransform d)
      (fun n => law d0 n 2)
      (multivariateGaussian 0 (testCov ((gaussianReal 0 1).prod (gaussianReal 0 1)) (twoStageTest f (F q)))) := by
    refine tendstoInDistribution_of_map_eq hrawE (fun n => ((hT n).comp (hJ n)).aemeasurable) ?_
    intro n
    change (law d0 n 2).map (T n ∘ J n) = _
    rw [← Measure.map_map (hT n) (hJ n), two_layer_joint_law hφc.measurable d0 n σ x,
      Measure.map_map (hT n) (measurable_twoLayerSurrogate hφc.measurable σ _ n)]
    congr 1
    funext p
    simp only [Function.comp_def, T, twoLayerSurrogate, firstFeatureEnergy_eq,
      twoStageStatistic, empiricalMean, f, F, m]
  have hlimit :
      (multivariateGaussian 0 (testCov ((gaussianReal 0 1).prod (gaussianReal 0 1)) (twoStageTest f (F q)))).map
        (twoStageTransform d) =
      multivariateGaussian 0 (twoStageCovariance Var[f; gaussianReal 0 1] Var[F q; gaussianReal 0 1] d) :=
    two_stage_gaussian_law (gaussianReal 0 1) (gaussianReal 0 1) hf
      (hψc.measurable.comp (measurable_const_mul _)) h2f (h2F q) d
  refine ⟨hactual.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := hactual.tendsto
  simpa only [hlimit, Measure.map_id] using ht

/-- The second-layer statistic has variance equal to fresh noise plus propagated kernel noise. -/
theorem two_layer_statistic_clt {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : Continuous ψ) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (q : ℝ)
    (hqmean : twoLayerEnergy φ σ x = q) (hq : 0 < q) :
    TendstoInDistribution
      (fun n (ω : Space d0 n 2) => Real.sqrt n *
        ((∑ i, ψ (pre d0 n σ φ x 1 ω i)) / n - ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1))
      atTop id (fun n => law d0 n 2)
      (gaussianReal 0
        (Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] + scaledGaussianSlope ψ σ q ^ 2 *
          Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]).toNNReal) := by
  have h := (two_layer_joint_statistic_clt hφc hφ hψc hψ d0 σ x q hqmean hq).continuous_comp
    (g := fun z : EuclideanSpace ℝ (Fin 2) => z 1) (by fun_prop)
  have hK := twoStageCovariance_posSemidef
    (variance_nonneg (fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2) (gaussianReal 0 1))
    (variance_nonneg (fun z => ψ (σ * Real.sqrt q * z)) (gaussianReal 0 1)) (scaledGaussianSlope ψ σ q)
  have hlimit := (measurePreserving_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ (Fin 2))) hK (i := (1 : Fin 2))).map_eq
  refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := h.tendsto
  simp only [Function.comp_def, id_eq, hlimit] at ht
  simpa only [twoLayerJointStatistic, WithLp.ofLp_toLp, Matrix.cons_val_one, Measure.map_id,
    twoStageCovariance, Matrix.cons_val_zero, WithLp.ofLp_zero, Pi.zero_apply] using ht

/-- The kernel is computed directly from the input law, with only its positivity required. -/
theorem two_layer_joint_statistic_clt_computed {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : Continuous ψ) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (hq : 0 < twoLayerEnergy φ σ x) :
    TendstoInDistribution
      (twoLayerJointStatistic σ φ ψ x (twoLayerEnergy φ σ x)
        (∫ z, ψ (σ * Real.sqrt (twoLayerEnergy φ σ x) * z) ∂gaussianReal 0 1))
      atTop id (fun n => law d0 n 2)
      (multivariateGaussian 0 (twoStageCovariance
        Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]
        Var[fun z => ψ (σ * Real.sqrt (twoLayerEnergy φ σ x) * z); gaussianReal 0 1]
        (scaledGaussianSlope ψ σ (twoLayerEnergy φ σ x)))) :=
  two_layer_joint_statistic_clt hφc hφ hψc hψ d0 σ x (twoLayerEnergy φ σ x) rfl hq

#print axioms two_layer_joint_statistic_clt
#print axioms two_layer_statistic_clt
#print axioms two_layer_joint_statistic_clt_computed

end TensorEngine.CLT
