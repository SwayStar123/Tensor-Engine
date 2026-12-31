/- Joint fresh readouts converge to the Gaussian with the limiting empirical Gram covariance. -/
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Analysis.Matrix.MeasurableSpace
import TensorEngine.Proofs.Blocks.CondGauss
import TensorEngine.Proofs.CLT.GramPositive

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Programs

lemma measurable_random_mulVec {Ω α β : Type*} [MeasurableSpace Ω] [Fintype α] [Fintype β]
    {A : Ω → Matrix β α ℝ} (hA : Measurable A) :
    Measurable (fun p : Ω × (α → ℝ) => A p.1 *ᵥ p.2) := by
  refine measurable_pi_iff.2 fun b => ?_
  exact Finset.measurable_sum _ fun a _ =>
    (((measurable_pi_apply a).comp (measurable_pi_apply b)).comp
      (hA.comp measurable_fst)).mul ((measurable_pi_apply a).comp measurable_snd)

/-- Joint convergence for every finite collection of fresh Gaussian linear readouts. Dependence
    among the features is unrestricted; the limiting covariance may be singular. -/
theorem gaussian_matrix_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    {α : ℕ → Type*} [∀ n, Fintype (α n)] [∀ n, DecidableEq (α n)]
    {β : Type*} [Fintype β] [DecidableEq β]
    (A : ∀ n, Ω n → Matrix β (α n) ℝ) (hA : ∀ n, Measurable (A n))
    (K : Matrix β β ℝ)
    (hgram : ∀ a b, CvP μ (fun n ω => (A n ω * (A n ω).transpose) a b) (K a b)) :
    TendstoInDistribution (fun n (p : Ω n × (α n → ℝ)) => A n p.1 *ᵥ p.2)
      atTop WithLp.ofLp (fun n => (μ n).prod (stdG (α n))) (multivariateGaussian 0 K) := by
  have hK := gram_limit_posSemidef A hgram
  apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (measurable_random_mulVec (hA n)).aemeasurable) (by fun_prop)).2
  intro H
  have hB : ∀ y, |H y| ≤ ‖H‖ := fun y => by
    simpa only [Real.norm_eq_abs] using H.norm_coe_le_norm y
  let F : (β × β → ℝ) → ℝ := fun v =>
    ∫ y, H (WithLp.ofLp y) ∂(multivariateGaussian 0 (Matrix.of fun a b => v (a, b)))
  have hF : ContinuousWithinAt F {v | (Matrix.of fun a b => v (a, b)).PosSemidef}
      (fun ab => K ab.1 ab.2) := by
    refine Blocks.continuousWithinAt_of_seq fun x hx hlim => ?_
    exact Blocks.gaussInt_tendsto H H.continuous hB hx hK
      (fun a b => tendsto_pi_nhds.1 hlim (a, b))
  have hc := Rate.CvI.comp_pi_within Rate.rateClosed_probRate (κ := β × β)
    (X := fun ab n ω => (A n ω * (A n ω).transpose) ab.1 ab.2)
    (a := fun ab => K ab.1 ab.2) (fun ab => hgram ab.1 ab.2)
    (s := {v | (Matrix.of fun a b => v (a, b)).PosSemidef})
    (fun n ω => Blocks.posSemidef_mul_transpose (A n ω)) F hF
  have heq : ∀ n ω, F (fun ab => (A n ω * (A n ω).transpose) ab.1 ab.2) =
      ∫ Z, H (A n ω *ᵥ Z) ∂(stdG (α n)) := fun n ω =>
    (Blocks.integral_mulVec_stdG (A n ω) H H.continuous.measurable).symm
  have hmeas : ∀ n, Measurable (fun ω => F (fun ab => (A n ω * (A n ω).transpose) ab.1 ab.2)) := by
    intro n
    simp_rw [heq]
    exact ((H.continuous.measurable.comp (measurable_random_mulVec (hA n))).stronglyMeasurable.integral_prod_right').measurable
  have hb : ∀ n ω, |F (fun ab => (A n ω * (A n ω).transpose) ab.1 ab.2)| ≤ ‖H‖ := by
    intro n ω
    have hh := norm_integral_le_of_norm_le_const
      (μ := multivariateGaussian 0 (A n ω * (A n ω).transpose))
      (f := fun y => H (WithLp.ofLp y))
      (Eventually.of_forall fun y => H.norm_coe_le_norm _)
    change |∫ y, H (WithLp.ofLp y) ∂(multivariateGaussian 0 (A n ω * (A n ω).transpose))| ≤ ‖H‖
    simpa only [Real.norm_eq_abs, probReal_univ, mul_one] using hh
  have ht := Blocks.integral_tendsto_of_cvp μ _ hmeas (norm_nonneg H) hb hc
  refine ht.congr' (Eventually.of_forall fun n => ?_)
  have hi : Integrable (fun p : Ω n × (α n → ℝ) => H (A n p.1 *ᵥ p.2))
      ((μ n).prod (stdG (α n))) :=
    Integrable.of_bound (H.continuous.measurable.comp (measurable_random_mulVec (hA n))).aestronglyMeasurable ‖H‖
      (Eventually.of_forall fun p => H.norm_coe_le_norm _)
  change (∫ ω, F (fun ab => (A n ω * (A n ω).transpose) ab.1 ab.2) ∂μ n) =
    ∫ p, H (A n p.1 *ᵥ p.2) ∂((μ n).prod (stdG (α n)))
  rw [integral_prod _ hi]
  exact integral_congr_ae (Eventually.of_forall fun ω => heq n ω)

#print axioms gaussian_matrix_clt

end TensorEngine.CLT
