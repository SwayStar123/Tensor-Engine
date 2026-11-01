/- One Gaussian layer propagates its input-kernel fluctuation and adds independent row noise. -/
import TensorEngine.Proofs.CLT.GaussianPair
import TensorEngine.Proofs.CLT.IndependentLimit
import TensorEngine.Proofs.CLT.LimitLLN
import TensorEngine.Proofs.CLT.NoiseReplacement
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

section Step

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
variable (Q : ∀ n, Ω n → ℝ) (hQm : ∀ n, Measurable (Q n))
variable (q : ℝ) (hq : 0 < q) (κ : ℝ)
variable (hQclt : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * (Q n ω - q))
  atTop id μ (gaussianReal 0 κ.toNNReal))
variable (ψ : ℝ → ℝ) (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
variable (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) (σ : ℝ)

include hQm hq hQclt hψc hψ

/-- Fresh row noise is independent of the input-kernel Gaussian; the slope propagates that kernel. -/
theorem gaussian_step_joint_product_clt :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → ℝ)) =>
        (Real.sqrt n * (Q n ω.1 - q),
          Real.sqrt n * ((∑ i, ψ (σ * Real.sqrt (Q n ω.1) * ω.2 i)) / n -
            ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1)))
      atTop (fun z : ℝ × ℝ => (z.1, z.2 + scaledGaussianSlope ψ σ q * z.1))
      (fun n => (μ n).prod (stdPi n))
      ((gaussianReal 0 κ.toNNReal).prod
        (gaussianReal 0 (Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1]).toNNReal)) := by
  have hQq : CvP μ Q q := cvp_of_sqrt_tendstoInDistribution hQm hQclt
  let F : ℝ → ℝ → ℝ := fun v z => ψ (σ * Real.sqrt v * z)
  let G : ℝ → ℝ := fun v => ∫ z, F v z ∂gaussianReal 0 1
  let P : ∀ n, Measure (Ω n × (Fin n → ℝ)) := fun n => (μ n).prod (stdPi n)
  let ν : Measure (ℝ × ℝ) := (gaussianReal 0 κ.toNNReal).prod
    (gaussianReal 0 (Var[F q; gaussianReal 0 1]).toNNReal)
  have hF : Continuous (fun t : ℝ × ℝ => F t.1 t.2) := by
    dsimp [F]
    fun_prop
  have h2F (v : ℝ) : MemLp (F v) 2 (gaussianReal 0 1) := scaledGaussian_memLp hψc.measurable hψ σ v
  have hmean : Continuous G := continuous_scaledGaussian_mean hψc hψ σ
  have hL2 := continuous_scaledGaussian_L2 hψc hψ σ q
  have hderiv : HasDerivAt G (scaledGaussianSlope ψ σ q) q :=
    scaledGaussian_hasDerivAt hψc.measurable hψ σ hq
  have hnoise := iid_clt (gaussianReal 0 1)
    (hψc.measurable.comp (measurable_const_mul _)) (h2F q)
  have hpair := independent_product_limit hQclt hnoise
  have hpair' := hpair.continuous_comp (g := Prod.swap) continuous_swap
  have hQprod : CvP P (fun n ω => Q n ω.1) q :=
    CvP.transport (μ' := P) (f := fun n (ω : Ω n × (Fin n → ℝ)) => ω.1)
      (fun _ => measurable_fst) (fun _ => by simp [P]) hQq
  have hd := varying_joint_delta_method P ν (fun n => Real.sqrt n)
    (fun n => (hQm n).comp measurable_fst) hQprod hmean.measurable hderiv hpair'
  have hres := centered_noise_replacement μ (gaussianReal 0 1) Q hQm q hQq
    F hF h2F hmean hL2
  have hresm (n : ℕ) : Measurable (fun ω : Ω n × (Fin n → ℝ) =>
      fluctuation (gaussianReal 0 1) (fun z => F (Q n ω.1) z - F q z) n ω.2) := by
    have hmu : Measurable (fun ω : Ω n × (Fin n → ℝ) =>
        ∫ z, F (Q n ω.1) z - F q z ∂gaussianReal 0 1) := by
      have he : (fun ω : Ω n × (Fin n → ℝ) =>
          ∫ z, F (Q n ω.1) z - F q z ∂gaussianReal 0 1) = fun ω => G (Q n ω.1) - G q := by
        funext ω
        exact integral_sub ((h2F _).integrable one_le_two) ((h2F _).integrable one_le_two)
      rw [he]
      exact (hmean.measurable.comp ((hQm n).comp measurable_fst)).sub_const _
    unfold fluctuation
    refine Measurable.const_mul ((Finset.measurable_sum _ fun i _ => ?_).sub (hmu.const_mul _)) _
    exact (hF.measurable.comp (((hQm n).comp measurable_fst).prodMk
      ((measurable_pi_apply i).comp measurable_snd))).sub
        (hF.measurable.comp (measurable_const.prodMk ((measurable_pi_apply i).comp measurable_snd)))
  have had := varying_pair_add_error hd hresm hres
  convert had using 1
  · funext n ω
    apply Prod.ext
    · rfl
    · change Real.sqrt n * ((∑ i, F (Q n ω.1) (ω.2 i)) / n - G q) =
        fluctuation (gaussianReal 0 1) (F q) n ω.2 + Real.sqrt n * (G (Q n ω.1) - G q) +
        fluctuation (gaussianReal 0 1) (fun z => F (Q n ω.1) z - F q z) n ω.2
      rw [fluctuation_eq_sqrt_mean, fluctuation_eq_sqrt_mean,
        integral_sub ((h2F _).integrable one_le_two) ((h2F _).integrable one_le_two)]
      simp only [G, Finset.sum_sub_distrib]
      ring
  · rfl

/-- Joint covariance retains the cross term from the input-kernel fluctuation. -/
theorem gaussian_step_joint_clt (hκ : 0 ≤ κ) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → ℝ)) => WithLp.toLp 2
        ![Real.sqrt n * (Q n ω.1 - q),
          Real.sqrt n * ((∑ i, ψ (σ * Real.sqrt (Q n ω.1) * ω.2 i)) / n -
            ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1)])
      atTop id (fun n => (μ n).prod (stdPi n))
      (multivariateGaussian 0 (twoStageCovariance κ
        Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] (scaledGaussianSlope ψ σ q))) := by
  have h := (gaussian_step_joint_product_clt μ Q hQm q hq κ hQclt ψ hψc hψ σ).continuous_comp
    (g := fun z : ℝ × ℝ => WithLp.toLp 2 ![z.1, z.2]) (by fun_prop)
  have hlimit := gaussian_pair_two_stage_map hκ
    (variance_nonneg (fun z => ψ (σ * Real.sqrt q * z)) (gaussianReal 0 1))
    (scaledGaussianSlope ψ σ q)
  refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := h.tendsto
  simpa only [Function.comp_def, hlimit, Measure.map_id] using ht

/-- The next statistic's variance is its fresh sampling variance plus propagated kernel variance. -/
theorem gaussian_step_statistic_clt (hκ : 0 ≤ κ) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → ℝ)) =>
        Real.sqrt n * ((∑ i, ψ (σ * Real.sqrt (Q n ω.1) * ω.2 i)) / n -
          ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1))
      atTop id (fun n => (μ n).prod (stdPi n))
      (gaussianReal 0 (Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] +
        scaledGaussianSlope ψ σ q ^ 2 * κ).toNNReal) := by
  have h := (gaussian_step_joint_product_clt μ Q hQm q hq κ hQclt ψ hψc hψ σ).continuous_comp
    (g := Prod.snd) continuous_snd
  have hlimit := gaussian_pair_scalar_map hκ
    (variance_nonneg (fun z => ψ (σ * Real.sqrt q * z)) (gaussianReal 0 1))
    (scaledGaussianSlope ψ σ q)
  refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := h.tendsto
  simpa only [Function.comp_def, hlimit, Measure.map_id] using ht

end Step

#print axioms gaussian_step_joint_product_clt
#print axioms gaussian_step_joint_clt
#print axioms gaussian_step_statistic_clt

end TensorEngine.CLT
