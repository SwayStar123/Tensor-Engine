/- Gaussian integration by parts for a centred Gaussian vector (used by the Gaussian product inequality, `ProductIneq.lean`, and by
   the ket law's eqn:dotket bridge, `OuterAS.PrimitiveProgram.HatClauses.normalEq_dotket`).

   For a centred Gaussian ν on ℝⁿ and Φ differentiable pseudo-Lipschitz, E[z_t Φ(z)] = Σ_s E[z_t z_s] E[∂_sΦ(z)]
   (`stein_isGaussian`). Proof: ν = R^{1/2}ξ with ξ ~ N(0, I) and R the second-moment matrix, and the
   standard-coordinate Stein identity `Programs.stein_stdPi_pl` applied to Φ ∘ R^{1/2}. For N(0, R) on Euclidean space
   and Φ with bounded partials (Lipschitz, so pseudo-Lipschitz) this is `stein_multivariateGaussian`. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Programs.General.X.MStein
import TensorEngine.Proofs.Programs.Training.Law

open MeasureTheory ProbabilityTheory Matrix
open scoped RealInnerProductSpace MatrixOrder

noncomputable section

namespace TensorEngine.Programs.Measurable

open Limits (PseudoLipschitz)

variable {n : ℕ}

/-- N(0, R) is the image of N(0, I) on `Fin n → ℝ` under ξ ↦ R^{1/2}ξ. -/
lemma multivariateGaussian_eq_map_stdPi (R : Matrix (Fin n) (Fin n) ℝ) :
    multivariateGaussian 0 R = (stdPi n).map fun ξ => WithLp.toLp 2 (CFC.sqrt R *ᵥ ξ) := by
  rw [multivariateGaussian, ← map_pi_eq_stdGaussian, Measure.map_map (by fun_prop) (by fun_prop)]
  congr 1
  ext ξ
  simp

/-- **Stein's identity for a centred Gaussian vector**: E[z_t Φ(z)] = Σ_s E[z_t z_s] E[∂_sΦ(z)] for Φ differentiable
    and pseudo-Lipschitz; ν is N(0, I)'s image under the square root S of its second-moment matrix R. -/
theorem stein_isGaussian {m : ℕ} (ν : Measure (Fin m → ℝ)) [IsGaussian ν] (h0 : ∀ i, ∫ z, z i ∂ν = 0)
    {Φ : (Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hpl : PseudoLipschitz Φ L p) (hd : Differentiable ℝ Φ) (t : Fin m) :
    ∫ z, z t * Φ z ∂ν = ∑ s, (∫ z, z t * z s ∂ν) * ∫ z, fderiv ℝ Φ z (Pi.single s 1) ∂ν := by
  set R : Matrix (Fin m) (Fin m) ℝ := Matrix.of fun i j => ∫ z, z i * z j ∂ν
  have hmem (a : Fin m) : MemLp (fun z : Fin m → ℝ => z a) 2 ν :=
    IsGaussian.memLp_dual ν (ContinuousLinearMap.proj a) 2 (by simp)
  have hR : R.PosSemidef := by
    refine Matrix.posSemidef_iff_dotProduct_mulVec.2 ⟨?_, fun x => ?_⟩
    · ext i j
      simp only [R, Matrix.conjTranspose_apply, Matrix.of_apply, star_trivial, mul_comm]
    have hint (i j : Fin m) : Integrable (fun z : Fin m → ℝ => x i * z i * (x j * z j)) ν :=
      ((hmem i).const_mul (x i)).integrable_mul ((hmem j).const_mul (x j))
    have e : star x ⬝ᵥ (R *ᵥ x) = ∫ z, (∑ i, x i * z i) ^ 2 ∂ν := by
      simp_rw [sq, Finset.sum_mul_sum]
      rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
      simp only [dotProduct, Matrix.mulVec, star_trivial, R, Matrix.of_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [integral_finsetSum _ fun j _ => hint i j]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [show x i * ((∫ z, z i * z j ∂ν) * x j) = ∫ z, x i * x j * (z i * z j) ∂ν by
        rw [integral_const_mul]
        ring]
      exact integral_congr_ae (ae_of_all _ fun z => by ring)
    rw [e]
    exact integral_nonneg fun z => sq_nonneg _
  set S := CFC.sqrt R
  have hS (a b : Fin m) : S b a = S a b := by
    have := (CFC.sqrt_nonneg R).isHermitian
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
    simpa [S] using congrFun (congrFun this a) b
  have hSS : S * S = R := CFC.sqrt_mul_sqrt_self R hR.nonneg
  set G : (Fin m → ℝ) →L[ℝ] (Fin m → ℝ) := LinearMap.toContinuousLinearMap (Matrix.toLin' S)
  have hG (ξ : Fin m → ℝ) : G ξ = S *ᵥ ξ := rfl
  have hνG : ν = (stdPi m).map G := by
    have : IsGaussian ((stdPi m).map G) := by
      rw [← stdG_fin]
      infer_instance
    refine Training.gaussian_ext_fin _ _ (fun a => ?_) fun a b => ?_
    · rw [h0, integral_map G.continuous.aemeasurable (measurable_pi_apply a).aestronglyMeasurable]
      simp only [hG, Matrix.mulVec, dotProduct]
      rw [integral_finsetSum _ fun b _ =>
        Integrable.const_mul (μ := stdPi m) ((memLp_coord (A := Fin m) b).integrable one_le_two) _]
      refine (Finset.sum_eq_zero fun b _ => ?_).symm
      rw [integral_const_mul, show ∫ ξ : Fin m → ℝ, ξ b ∂stdPi m = 0 from
        (integral_stdPi_coord b (f := id) measurable_id).trans integral_id_gaussianReal, mul_zero]
    · have hmv : (stdPi m).map G = (multivariateGaussian 0 R).map WithLp.ofLp := by
        rw [multivariateGaussian_eq_map_stdPi, Measure.map_map (by fun_prop) (by fun_prop)]
        rfl
      rw [hmv, covariance_map (measurable_pi_apply a).aestronglyMeasurable
        (measurable_pi_apply b).aestronglyMeasurable (by fun_prop)]
      refine Eq.trans ?_ (covariance_eval_multivariateGaussian hR a b).symm
      simp only [covariance, h0, sub_zero]
      rfl
  have hPG : PseudoLipschitz (fun ξ => Φ (G ξ)) _ p := PseudoLipschitz.comp_mv hpl S
  have hdG : Differentiable ℝ fun ξ => Φ (G ξ) := hd.comp G.differentiable
  have hfd (ξ v : Fin m → ℝ) : fderiv ℝ (fun ξ => Φ (G ξ)) ξ v = fderiv ℝ Φ (G ξ) (G v) := by
    rw [show (fun ξ => Φ (G ξ)) = Φ ∘ G from rfl, fderiv_comp ξ (hd _) G.differentiableAt, G.fderiv]
    rfl
  have hGe (a : Fin m) : G (Pi.single a 1) = ∑ s, S s a • Pi.single s 1 := by
    ext i
    simp [hG, Matrix.mulVec_single, Pi.single_apply]
  have hD (s : Fin m) : Integrable (fun ξ => fderiv ℝ Φ (G ξ) (Pi.single s 1)) (stdPi m) :=
    GenX.integrable_fderiv_comp_clm hpl G _
  have hRS (s : Fin m) : ∫ z, z t * z s ∂ν = (S * S) t s := by rw [hSS]; rfl
  simp_rw [hRS]
  have htΦ : Continuous fun z : Fin m → ℝ => z t * Φ z := (continuous_apply t).mul hpl.continuous
  rw [hνG, integral_map G.continuous.aemeasurable htΦ.aestronglyMeasurable]
  simp_rw [integral_map G.continuous.aemeasurable (measurable_fderiv_apply_const ℝ Φ _).aestronglyMeasurable]
  calc ∫ ξ, G ξ t * Φ (G ξ) ∂stdPi m = ∑ a, S t a * ∫ ξ, ξ a * Φ (G ξ) ∂stdPi m := by
        simp only [hG, Matrix.mulVec, dotProduct, Finset.sum_mul]
        rw [integral_finsetSum _ fun a _ => ((GenX.integrable_coord_mul_pl a hPG).const_mul (S t a)).congr
          (ae_of_all _ fun ξ => by simp only [hG]; ring)]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [← integral_const_mul]
        exact integral_congr_ae (ae_of_all _ fun ξ => by ring)
    _ = ∑ a, S t a * ∑ s, S s a * ∫ ξ, fderiv ℝ Φ (G ξ) (Pi.single s 1) ∂stdPi m := by
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [stein_stdPi_pl a hPG hdG]
        simp_rw [hfd, hGe, map_sum, map_smul, smul_eq_mul]
        rw [integral_finsetSum _ fun s _ => (hD s).const_mul _]
        simp_rw [integral_const_mul]
    _ = ∑ s, (S * S) t s * ∫ ξ, fderiv ℝ Φ (G ξ) (Pi.single s 1) ∂stdPi m := by
        simp_rw [Finset.mul_sum, Matrix.mul_apply, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
        rw [hS a s]
        ring

/-- E[T_i Φ(T)] = Σ_j R_ij E[∂_jΦ(T)] for T ~ N(0, R), Φ with bounded partials. -/
theorem stein_multivariateGaussian {R : Matrix (Fin n) (Fin n) ℝ} (hR : R.PosSemidef) (i : Fin n)
    {Φ : EuclideanSpace ℝ (Fin n) → ℝ} {Φ' : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) →L[ℝ] ℝ}
    (hΦ : ∀ T, HasFDerivAt Φ (Φ' T) T) {C : ℝ} (hb' : ∀ T j, |Φ' T (EuclideanSpace.single j 1)| ≤ C) :
    ∫ T, T i * Φ T ∂multivariateGaussian 0 R =
      ∑ j, R i j * ∫ T, Φ' T (EuclideanSpace.single j 1) ∂multivariateGaussian 0 R := by
  set μ := multivariateGaussian 0 R
  set e : EuclideanSpace ℝ (Fin n) ≃L[ℝ] (Fin n → ℝ) := EuclideanSpace.equiv (Fin n) ℝ
  have hμ0 (j : Fin n) : ∫ T, T j ∂μ = 0 := by
    have h := (measurePreserving_eval_multivariateGaussian (μ := 0) hR (i := j)).map_eq
    rw [show ∫ T, T j ∂μ = ∫ y, y ∂(μ.map fun T : EuclideanSpace ℝ (Fin n) => T j) from
      (integral_map (EuclideanSpace.proj (𝕜 := ℝ) j).continuous.aemeasurable aestronglyMeasurable_id).symm, h,
      integral_id_gaussianReal]
    simp
  set Ψ : (Fin n → ℝ) → ℝ := fun x => Φ (e.symm x)
  have hΨ (x : Fin n → ℝ) : HasFDerivAt Ψ ((Φ' (e.symm x)).comp (e.symm : (Fin n → ℝ) →L[ℝ] _)) x :=
    (hΦ _).comp x e.symm.hasFDerivAt
  have hΨ' (x : Fin n → ℝ) (j : Fin n) :
      fderiv ℝ Ψ x (Pi.single j 1) = Φ' (e.symm x) (EuclideanSpace.single j 1) := by
    have hs : e.symm (Pi.single j 1) = EuclideanSpace.single j 1 := by
      ext l
      simp [e]
    rw [(hΨ x).fderiv, ContinuousLinearMap.comp_apply, ContinuousLinearEquiv.coe_coe, hs]
  have hd : Differentiable ℝ Ψ := fun x => (hΨ x).differentiableAt
  have hnorm (x : Fin n → ℝ) : ‖fderiv ℝ Ψ x‖ ≤ n * max C 0 := by
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun v => ?_
    have hv : v = ∑ j, v j • (Pi.single j 1 : Fin n → ℝ) := by
      ext l
      simp [Pi.single_apply]
    calc ‖fderiv ℝ Ψ x v‖ = |∑ j, v j * Φ' (e.symm x) (EuclideanSpace.single j 1)| := by
          conv_lhs => rw [hv]
          rw [map_sum, Real.norm_eq_abs]
          simp_rw [map_smul, smul_eq_mul, hΨ']
      _ ≤ ∑ _j : Fin n, ‖v‖ * max C 0 := (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => by
          rw [abs_mul]
          exact mul_le_mul (by simpa [Real.norm_eq_abs] using norm_le_pi_norm v j)
            ((hb' _ j).trans (le_max_left C 0)) (abs_nonneg _) (norm_nonneg v))
      _ = n * max C 0 * ‖v‖ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  have hpl : PseudoLipschitz Ψ (n * max C 0) 0 := fun u u' => by
    rw [pow_zero, mul_one, ← Real.norm_eq_abs]
    exact convex_univ.norm_image_sub_le_of_norm_fderiv_le (fun x _ => hd x) (fun x _ => hnorm x)
      (Set.mem_univ _) (Set.mem_univ _)
  have hm : AEMeasurable e μ := e.continuous.aemeasurable
  have h0 (j : Fin n) : ∫ z, z j ∂μ.map e = 0 := by
    rw [integral_map hm (measurable_pi_apply j).aestronglyMeasurable]
    exact hμ0 j
  have h := stein_isGaussian (μ.map e) h0 hpl hd i
  have hts (j : Fin n) : Continuous fun z : Fin n → ℝ => z i * z j := (continuous_apply i).mul (continuous_apply j)
  have hiΨ : Continuous fun z : Fin n → ℝ => z i * Ψ z := (continuous_apply i).mul hd.continuous
  rw [integral_map hm hiΨ.aestronglyMeasurable] at h
  simp_rw [integral_map hm (hts _).aestronglyMeasurable,
    integral_map hm (measurable_fderiv_apply_const ℝ Ψ _).aestronglyMeasurable, hΨ'] at h
  simp only [Ψ, ContinuousLinearEquiv.symm_apply_apply] at h
  refine h.trans (Finset.sum_congr rfl fun j _ => ?_)
  have hc := covariance_eval_multivariateGaussian (μ := 0) hR i j
  rw [covariance, show multivariateGaussian 0 R = μ from rfl, hμ0, hμ0] at hc
  simp only [sub_zero] at hc
  exact congrArg (· * _) hc

end TensorEngine.Programs.Measurable
