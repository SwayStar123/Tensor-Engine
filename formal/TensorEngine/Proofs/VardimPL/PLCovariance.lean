/- p7c §8: the Gaussian-reflection coefficient bound for pseudo-Lipschitz tests, ‖c‖ ≤ K (1 + 2τ)^e E(1 + ‖g‖)^(e+2)
   when ‖A g‖ ≤ τ ‖g‖, and the square-root coupling bound ‖√V g‖ ≤ √(tr V) ‖g‖. -/
import TensorEngine.Proofs.VardimReal.IdentifyLemmas

noncomputable section

open MeasureTheory ProbabilityTheory Finset
open scoped RealInnerProductSpace MatrixOrder Matrix ENNReal

namespace TensorEngine.VardimReal.Identify

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
  {U : Type*} [MeasurableSpace U] (ν : Measure U) [IsProbabilityMeasure ν]

/-- Every power of 1 + ‖x‖ is integrable under a Gaussian. -/
theorem integrable_one_add_norm_pow
    (μ : Measure E) [IsGaussian μ] (n : ℕ) : Integrable (fun x => (1 + ‖x‖) ^ n) μ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have h : MemLp (fun x : E => 1 + ‖x‖) (n : ℝ≥0∞) μ :=
    (memLp_const (1 : ℝ)).add (IsGaussian.memLp_id μ (n : ℝ≥0∞) (ENNReal.natCast_ne_top n)).norm
  refine (h.integrable_norm_pow hn.ne').congr (ae_of_all _ fun x => ?_)
  simp only [Real.norm_eq_abs, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖x‖)]

/-- p7c §8: a pseudo-Lipschitz test has a covariance representative in the range, of explicit norm. -/
theorem gaussian_covariance_solution_pl (A : E →L[ℝ] E) (F : E → U → ℝ) {K τ : ℝ} {e : ℕ} (hK : 0 ≤ K)
    (hτ : 0 ≤ τ) (hA : ∀ g, ‖A g‖ ≤ τ * ‖g‖)
    (hPL : ∀ u x y, |F x u - F y u| ≤ K * (1 + ‖x‖ + ‖y‖) ^ e * ‖x - y‖)
    (hF : MemLp (fun p : E × U => F (A p.1) p.2) 2 ((stdGaussian E).prod ν)) :
    ∃ c ∈ (A.comp A.adjoint).range, A (A.adjoint c) = gaussianCovector ν A F ∧
      ‖c‖ ≤ K * (1 + 2 * τ) ^ e * ∫ g, (1 + ‖g‖) ^ (e + 2) ∂stdGaussian E := by
  set B := K * (1 + 2 * τ) ^ e * ∫ g, (1 + ‖g‖) ^ (e + 2) ∂stdGaussian E
  set Φ : E → ℝ := fun g => K * (1 + 2 * τ) ^ e * (1 + ‖g‖) ^ e
  have hK' : 0 ≤ K * (1 + 2 * τ) ^ e := by positivity
  have hint := integrable_one_add_norm_pow (stdGaussian E) (e + 2)
  have hle : ∀ q g, |Φ g * ⟪q, g⟫ ^ 2| ≤ ‖q‖ ^ 2 * (K * (1 + 2 * τ) ^ e * (1 + ‖g‖) ^ (e + 2)) := fun q g => by
    have h1 : ⟪q, g⟫ ^ 2 ≤ ‖q‖ ^ 2 * (1 + ‖g‖) ^ 2 := by
      rw [← mul_pow, ← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) ((abs_real_inner_le_norm q g).trans
        (mul_le_mul_of_nonneg_left (by linarith [norm_nonneg g]) (norm_nonneg q))) 2
    rw [abs_of_nonneg (by positivity), pow_add]
    calc Φ g * ⟪q, g⟫ ^ 2 ≤ Φ g * (‖q‖ ^ 2 * (1 + ‖g‖) ^ 2) := mul_le_mul_of_nonneg_left h1 (by positivity)
      _ = _ := by ring
  have hΦi : ∀ q, Integrable (fun g => Φ g * ⟪q, g⟫ ^ 2) (stdGaussian E) := fun q =>
    ((hint.const_mul (K * (1 + 2 * τ) ^ e)).const_mul (‖q‖ ^ 2)).mono'
      (by fun_prop) (ae_of_all _ fun g => (Real.norm_eq_abs _).trans_le (hle q g))
  apply bounded_range_solution (A.comp A.adjoint).toLinearMap
  · intro x y
    simp only [ContinuousLinearMap.coe_coe, ContinuousLinearMap.comp_apply,
      ← A.adjoint_inner_left, ← A.adjoint_inner_right]
  · exact mul_nonneg hK' (integral_nonneg fun _ => by positivity)
  · refine gaussian_covariance_bound_of_weight ν A F Φ B (fun u g g' hg => ?_) hΦi (fun q => ?_) hF
    · refine (hPL u _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
      change K * (1 + ‖A g‖ + ‖A g'‖) ^ e ≤ K * (1 + 2 * τ) ^ e * (1 + ‖g‖) ^ e
      rw [mul_assoc, ← mul_pow]
      refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ e) hK
      nlinarith [hA g, hA g', norm_nonneg g, hg]
    · calc ∫ g, Φ g * ⟪q, g⟫ ^ 2 ∂stdGaussian E
          ≤ ∫ g, ‖q‖ ^ 2 * (K * (1 + 2 * τ) ^ e * (1 + ‖g‖) ^ (e + 2)) ∂stdGaussian E :=
            integral_mono (hΦi q) ((hint.const_mul _).const_mul _) fun g => (le_abs_self _).trans (hle q g)
        _ = B * ‖q‖ ^ 2 := by rw [integral_const_mul, integral_const_mul]; ring

end TensorEngine.VardimReal.Identify

namespace TensorEngine.VardimReal

private theorem abs_sqrt_apply_le {m : ℕ} {V : Matrix (Fin m) (Fin m) ℝ} (hV : V.PosSemidef)
    (g : EuclideanSpace ℝ (Fin m)) (i : Fin m) :
    |Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V) g i| ≤ Real.sqrt (V i i) * ‖g‖ := by
  have hsym : (CFC.sqrt V).IsHermitian := (CFC.sqrt_nonneg V).isSelfAdjoint
  have hs : ∀ a b, CFC.sqrt V a b = CFC.sqrt V b a := fun a b => by simpa using (hsym.apply a b).symm
  have hrow : ∑ l, CFC.sqrt V i l ^ 2 = V i i := by
    conv_rhs => rw [← CFC.sqrt_mul_sqrt_self V hV.nonneg]
    simp only [Matrix.mul_apply, sq]
    exact sum_congr rfl fun l _ => by rw [hs l i]
  have hn : ‖(WithLp.toLp 2 fun l => CFC.sqrt V i l : EuclideanSpace ℝ (Fin m))‖ = Real.sqrt (V i i) := by
    rw [EuclideanSpace.norm_eq, ← hrow]
    simp [Real.norm_eq_abs, sq_abs]
  have h := abs_real_inner_le_norm (WithLp.toLp 2 fun l => CFC.sqrt V i l : EuclideanSpace ℝ (Fin m)) g
  rw [hn] at h
  convert h using 2
  simp [Matrix.ofLp_toEuclideanCLM, Matrix.mulVec, dotProduct, PiLp.inner_apply, mul_comm]

/-- The square-root coupling is bounded by the square root of the trace. -/
theorem norm_sqrt_apply_le {m : ℕ} {V : Matrix (Fin m) (Fin m) ℝ} (hV : V.PosSemidef)
    (g : EuclideanSpace ℝ (Fin m)) :
    ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V) g‖ ≤ Real.sqrt (∑ i, V i i) * ‖g‖ := by
  rw [EuclideanSpace.norm_eq, ← Real.sqrt_sq (norm_nonneg g),
    ← Real.sqrt_mul (sum_nonneg fun i _ => hV.diag_nonneg)]
  refine Real.sqrt_le_sqrt ?_
  rw [sum_mul]
  refine sum_le_sum fun i _ => ?_
  have h := pow_le_pow_left₀ (abs_nonneg _) (abs_sqrt_apply_le hV g i) 2
  rw [sq_abs, mul_pow, Real.sq_sqrt hV.diag_nonneg] at h
  rwa [Real.norm_eq_abs, sq_abs]

#print axioms Identify.gaussian_covariance_solution_pl
#print axioms norm_sqrt_apply_le

end TensorEngine.VardimReal
