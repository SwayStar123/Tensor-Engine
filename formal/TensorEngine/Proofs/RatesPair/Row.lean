/- The law of K rows (w ⬝ u_a)_a of an iid N(0, 1) vector w ∈ ℝ^d: it is N(0, G), G = (u_a ⬝ u_b)_ab the Gram
   matrix, i.e. the law of √G Z (`map_rows`). Proof: both are centred Gaussian measures on ℝ^K with the same
   covariance (`IsGaussian.ext_covarianceBilinDual`); no dimension condition (d < K is allowed: the law is then
   degenerate). Consequence: the exact mean-square error of an average over the n iid rows of an n × d Gaussian
   matrix (`row_avg_exact`), the K-input version of `Rates.pair_inner`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RatesPair.Defs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Rates.PairLayer

open MeasureTheory ProbabilityTheory Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

open Programs (stdG coefOf)

variable {K : ℕ}

lemma stdK_eq (K : ℕ) : stdK K = stdG (Fin K) := rfl

instance (K : ℕ) : IsProbabilityMeasure (stdK K) := by
  unfold stdK
  infer_instance

/-! ### The square root -/

lemma psd_of_quad {S : Mat K} (hs : ∀ a b, S a b = S b a) (hq : ∀ v, 0 ≤ quad S v) : S.PosSemidef := by
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ ?_
  · unfold Matrix.IsHermitian
    ext a b
    simp [Matrix.conjTranspose_apply, hs]
  · intro x
    have h : star x ⬝ᵥ (S *ᵥ x) = quad S x := by
      simp [quad, dotProduct, Matrix.mulVec]
    rw [h]
    exact hq x

lemma rt_psd (S : Mat K) : (CFC.sqrt S).PosSemidef := Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg S)

lemma rt_mul_self {S : Mat K} (hS : S.PosSemidef) : CFC.sqrt S * CFC.sqrt S = S :=
  CFC.sqrt_mul_sqrt_self S (Matrix.nonneg_iff_posSemidef.mpr hS)

lemma rt_symm (S : Mat K) (a b : Fin K) : CFC.sqrt S a b = CFC.sqrt S b a := by
  have h := (rt_psd S).isHermitian.apply a b
  simpa using h.symm

/-- Σ_c √S_ac √S_bc = S_ab for a positive semi-definite S. -/
lemma rt_gram {S : Mat K} (hS : S.PosSemidef) (a b : Fin K) :
    ∑ c, CFC.sqrt S a c * CFC.sqrt S b c = S a b := by
  have h := congrFun (congrFun (rt_mul_self hS) a) b
  rw [Matrix.mul_apply] at h
  rw [← h]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [rt_symm S b c]

/-! ### Two Gaussian linear images with the same Gram matrix have the same law -/

lemma gram_form {A ι : Type*} [Fintype A] [Fintype ι] [DecidableEq A] [DecidableEq ι]
    (T : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (c d : ι → ℝ) :
    ∑ a, (∑ i, c i * coefOf T i a) * (∑ j, d j * coefOf T j a)
      = ∑ i, ∑ j, c i * d j * ∑ a, coefOf T i a * coefOf T j a := by
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  refine Finset.sum_congr rfl fun a _ => ?_
  ring

lemma integral_coord_std {A : Type*} [Fintype A] (a : A) : ∫ w : A → ℝ, w a ∂(stdG A) = 0 := by
  have := integral_map (μ := stdG A) (φ := fun x : A → ℝ => x a) (f := id)
    (measurable_pi_apply a).aemeasurable aestronglyMeasurable_id
  rw [Programs.map_coord] at this
  simpa using this.symm

lemma integral_lin_std {A ι : Type*} [Fintype A] [Fintype ι] [DecidableEq A] [DecidableEq ι]
    (T : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (i : ι) : ∫ w, T w i ∂(stdG A) = 0 := by
  have : (fun w => T w i) = fun w => ∑ a, coefOf T i a * w a := funext fun w => Programs.linear_eq_sum T w i
  rw [this, integral_finsetSum _ fun a _ => ((Programs.memLp_coord a).const_mul _).integrable one_le_two]
  refine Finset.sum_eq_zero fun a _ => ?_
  rw [integral_const_mul, integral_coord_std, mul_zero]

/-- The centred Gaussian vector T w, w ~ N(0, I_A), has mean 0. -/
lemma mean_map_std {A ι : Type*} [Fintype A] [Fintype ι] [DecidableEq A] [DecidableEq ι]
    (T : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) : ((stdG A).map T)[id] = 0 := by
  have hm : Measurable T := (LinearMap.continuous_of_finiteDimensional T).measurable
  have hmap := integral_map (μ := stdG A) (φ := T) (f := fun y : ι → ℝ => y) hm.aemeasurable
    aestronglyMeasurable_id
  show ∫ y, y ∂((stdG A).map T) = 0
  rw [hmap]
  funext i
  have hi : ∀ j, Integrable (fun w => T w j) (stdG A) := fun j =>
    (Programs.memLp_linear T j).integrable one_le_two
  show (∫ x, T x ∂(stdG A)) i = (0 : ι → ℝ) i
  rw [eval_integral hi i, integral_lin_std T i]
  rfl

/-- cov(L₁ ∘ T, L₂ ∘ T) for a linear image of the standard Gaussian: Σ_ij L₁(e_i) L₂(e_j) (T Tᵀ)_ij. -/
lemma cov_comp_lin {C ι : Type*} [Fintype C] [Fintype ι] [DecidableEq C] [DecidableEq ι]
    (T : (C → ℝ) →ₗ[ℝ] (ι → ℝ)) (L₁ L₂ : StrongDual ℝ (ι → ℝ)) :
    cov[L₁ ∘ T, L₂ ∘ T; stdG C]
      = ∑ i, ∑ j, L₁ (Pi.single i 1) * L₂ (Pi.single j 1) * ∑ a, coefOf T i a * coefOf T j a := by
  let M₁ : (C → ℝ) →ₗ[ℝ] (Unit → ℝ) :=
    LinearMap.pi fun _ => ((L₁ : (ι → ℝ) →ₗ[ℝ] ℝ) ∘ₗ T)
  let M₂ : (C → ℝ) →ₗ[ℝ] (Unit → ℝ) :=
    LinearMap.pi fun _ => ((L₂ : (ι → ℝ) →ₗ[ℝ] ℝ) ∘ₗ T)
  have h := Programs.cov_linear M₁ M₂ () ()
  have hc : ∀ (L : StrongDual ℝ (ι → ℝ)) (a : C), L (T (Pi.single a 1))
      = ∑ i, L (Pi.single i 1) * coefOf T i a := by
    intro L a
    have hv : T (Pi.single a 1) = ∑ i, coefOf T i a • (Pi.single i (1 : ℝ) : ι → ℝ) := by
      funext j
      simp [coefOf, Finset.sum_apply, Pi.single_apply]
    rw [hv, map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul, smul_eq_mul, mul_comm]
  have e1 : ∀ a, coefOf M₁ () a = ∑ i, L₁ (Pi.single i 1) * coefOf T i a := fun a => hc L₁ a
  have e2 : ∀ a, coefOf M₂ () a = ∑ i, L₂ (Pi.single i 1) * coefOf T i a := fun a => hc L₂ a
  have hfun₁ : (L₁ ∘ T) = fun w => M₁ w () := rfl
  have hfun₂ : (L₂ ∘ T) = fun w => M₂ w () := rfl
  rw [hfun₁, hfun₂, h]
  simp_rw [e1, e2]
  exact gram_form T _ _

lemma map_eq_of_gram {A B ι : Type*} [Fintype A] [Fintype B] [Fintype ι] [DecidableEq A] [DecidableEq B]
    [DecidableEq ι] (T₁ : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (T₂ : (B → ℝ) →ₗ[ℝ] (ι → ℝ))
    (h : ∀ i j, ∑ a, coefOf T₁ i a * coefOf T₁ j a = ∑ b, coefOf T₂ i b * coefOf T₂ j b) :
    (stdG A).map T₁ = (stdG B).map T₂ := by
  have g₁ : IsGaussian ((stdG A).map T₁) := by
    have : IsGaussian ((stdG A).map (LinearMap.toContinuousLinearMap T₁)) := inferInstance
    exact this
  have g₂ : IsGaussian ((stdG B).map T₂) := by
    have : IsGaussian ((stdG B).map (LinearMap.toContinuousLinearMap T₂)) := inferInstance
    exact this
  refine IsGaussian.ext_covarianceBilinDual ?_ ?_
  · rw [mean_map_std T₁, mean_map_std T₂]
  · refine ContinuousLinearMap.ext fun L₁ => ContinuousLinearMap.ext fun L₂ => ?_
    have hm₁ : Measurable T₁ := (LinearMap.continuous_of_finiteDimensional T₁).measurable
    have hm₂ : Measurable T₂ := (LinearMap.continuous_of_finiteDimensional T₂).measurable
    rw [covarianceBilinDual_eq_covariance IsGaussian.memLp_two_id,
      covarianceBilinDual_eq_covariance IsGaussian.memLp_two_id,
      covariance_map L₁.continuous.aestronglyMeasurable L₂.continuous.aestronglyMeasurable hm₁.aemeasurable,
      covariance_map L₁.continuous.aestronglyMeasurable L₂.continuous.aestronglyMeasurable hm₂.aemeasurable,
      cov_comp_lin T₁, cov_comp_lin T₂]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [h i j]

end TensorEngine.RatesPair
