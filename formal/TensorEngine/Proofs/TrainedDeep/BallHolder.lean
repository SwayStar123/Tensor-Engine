/- P154 B4: from displacement moments to the dyadic Hölder constant, without meshes. On a ball B_R (R ≥ 1) of a
   finite-dimensional space with normalized Lebesgue measure λ, a continuous f with value energy V = (∫ ‖f‖^p dλ)^(1/p)
   and increment energy A = (∫∫ (‖f u - f v‖ / ‖u - v‖^(7/8))^p dλ dλ)^(1/p) has ‖f x‖ and the 3/4-Hölder quotient
   at most 13 (2R)^(2n/p) (V + A) for 33 n ≤ p (`ball_holder`: patch masses ≥ (t/2R)^n, averages over two patches
   differ by D^(7/8) (masses)^(-1/p) A by Jensen, and patch averages telescope to the value by continuity).
   `dyadicHolder_of_moments` transports each dyadic displacement to Euclidean space by the RMS isometry (`rmsIso`),
   sums the energies of all intervals and radii 2^j into K^p, bounds E K^p by Tonelli and `DyMom` (only ratios of
   volumes enter, so the constant is dimension-free), and reads the `DyadicHolder` weights off `ball_holder` at the
   least radius 2^j ≥ 1 + |x| + |y|. -/
import TensorEngine.Proofs.TrainedDeep.InitMoments
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.Probability.ConditionalProbability
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.MeanInequalitiesPow
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm

open MeasureTheory ProbabilityTheory Metric Module
open scoped ENNReal

namespace TensorEngine.Rules.TrainedDeep

section Constants

/-- (x^n)^(-1/p) = x^(-n/p). -/
lemma npow_rpow_neg {x : ℝ} (hx : 0 ≤ x) (n p : ℕ) : (x ^ n) ^ (-(1 / p : ℝ)) = x ^ (-((n : ℝ) / p)) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hx]
  ring_nf

lemma div_rpow_neg {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (b : ℝ) : (x / y) ^ (-b) = y ^ b / x ^ b := by
  rw [Real.div_rpow hx.le hy.le, Real.rpow_neg hx.le, Real.rpow_neg hy.le]
  field_simp

variable {n p : ℕ} {R t : ℝ}

/-- For 33 n ≤ p: t^(7/8) ≤ t^(3/4) t^(n/p) t^(n/p) on (0, 1]. -/
lemma rpow_78_le (hp : 33 * n ≤ p) (ht0 : 0 < t) (ht1 : t ≤ 1) :
    t ^ (7 / 8 : ℝ) ≤ t ^ (3 / 4 : ℝ) * t ^ ((n : ℝ) / p) * t ^ ((n : ℝ) / p) := by
  rw [← Real.rpow_add ht0, ← Real.rpow_add ht0]
  refine Real.rpow_le_rpow_of_exponent_ge ht0 ht1 ?_
  rcases Nat.eq_zero_or_pos p with h | h
  · simp only [h, Nat.cast_zero, div_zero, add_zero]
    norm_num
  have : (n : ℝ) / p ≤ 1 / 33 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    exact_mod_cast (by omega : n * 33 ≤ 1 * p)
  linarith

/-- 2^(n/p) ≤ 4/3 for 33 n ≤ p. -/
lemma two_rpow_le (hp : 33 * n ≤ p) : (2 : ℝ) ^ ((n : ℝ) / p) ≤ 4 / 3 := by
  rcases Nat.eq_zero_or_pos p with h | h
  · simp only [h, Nat.cast_zero, div_zero, Real.rpow_zero]
    norm_num
  calc (2 : ℝ) ^ ((n : ℝ) / p) ≤ 2 ^ ((33 : ℝ)⁻¹) := by
        refine Real.rpow_le_rpow_of_exponent_le (by norm_num) ?_
        rw [div_le_iff₀ (by positivity)]
        have : (33 * n : ℝ) ≤ p := by exact_mod_cast hp
        linarith
    _ ≤ 4 / 3 := by
        rw [Real.rpow_inv_le_iff_of_pos (by norm_num) (by norm_num) (by norm_num)]
        norm_num

/-- One telescoping step: (3t/2)^(7/8) ((t/(2R))^n ((t/2)/(2R))^n)^(-1/p) ≤ 2 (2R)^(2n/p) t^(3/4). -/
lemma step_const (hp : 33 * n ≤ p) (ht0 : 0 < t) (ht1 : t ≤ 1) (hR : 1 ≤ R) :
    (3 / 2 * t) ^ (7 / 8 : ℝ) * ((t / (2 * R)) ^ n * (t / 2 / (2 * R)) ^ n) ^ (-(1 / p : ℝ))
      ≤ 2 * (2 * R) ^ (2 * ((n : ℝ) / p)) * t ^ (3 / 4 : ℝ) := by
  have hR0 : 0 < 2 * R := by linarith
  rw [Real.mul_rpow (by norm_num) ht0.le, Real.mul_rpow (by positivity) (by positivity), npow_rpow_neg (by positivity),
    npow_rpow_neg (by positivity), div_rpow_neg ht0 hR0, div_rpow_neg (by positivity) hR0,
    Real.div_rpow ht0.le (by norm_num), mul_comm 2 ((n : ℝ) / p), Real.rpow_mul hR0.le, Real.rpow_two]
  have h32 : (3 / 2 : ℝ) ^ (7 / 8 : ℝ) ≤ 3 / 2 := by
    simpa using Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 3 / 2) (by norm_num : (7 / 8 : ℝ) ≤ 1)
  have h78 := rpow_78_le hp ht0 ht1
  have h2 := two_rpow_le hp
  have htb : 0 < t ^ ((n : ℝ) / p) := by positivity
  have hRb : 0 < (2 * R) ^ ((n : ℝ) / p) := by positivity
  have h2b : 0 < (2 : ℝ) ^ ((n : ℝ) / p) := by positivity
  rw [show (3 / 2 : ℝ) ^ (7 / 8 : ℝ) * t ^ (7 / 8 : ℝ) * ((2 * R) ^ ((n : ℝ) / p) / t ^ ((n : ℝ) / p) *
      ((2 * R) ^ ((n : ℝ) / p) / (t ^ ((n : ℝ) / p) / 2 ^ ((n : ℝ) / p))))
      = ((3 / 2 : ℝ) ^ (7 / 8 : ℝ) * 2 ^ ((n : ℝ) / p)) * ((2 * R) ^ ((n : ℝ) / p)) ^ 2
        * (t ^ (7 / 8 : ℝ) / (t ^ ((n : ℝ) / p) * t ^ ((n : ℝ) / p))) by field_simp]
  gcongr
  · calc (3 / 2 : ℝ) ^ (7 / 8 : ℝ) * 2 ^ ((n : ℝ) / p) ≤ 3 / 2 * (4 / 3) := by gcongr
      _ = 2 := by norm_num
  · rw [div_le_iff₀ (by positivity)]
    linarith

/-- The pair step: (3d)^(7/8) ((d/(2R))^n (d/(2R))^n)^(-1/p) ≤ 3 (2R)^(2n/p) d^(3/4). -/
lemma pair_const (hp : 33 * n ≤ p) (ht0 : 0 < t) (ht1 : t ≤ 1) (hR : 1 ≤ R) :
    (3 * t) ^ (7 / 8 : ℝ) * ((t / (2 * R)) ^ n * (t / (2 * R)) ^ n) ^ (-(1 / p : ℝ))
      ≤ 3 * (2 * R) ^ (2 * ((n : ℝ) / p)) * t ^ (3 / 4 : ℝ) := by
  have hR0 : 0 < 2 * R := by linarith
  rw [Real.mul_rpow (by norm_num) ht0.le, Real.mul_rpow (by positivity) (by positivity), npow_rpow_neg (by positivity),
    div_rpow_neg ht0 hR0, mul_comm 2 ((n : ℝ) / p), Real.rpow_mul hR0.le, Real.rpow_two]
  have h3 : (3 : ℝ) ^ (7 / 8 : ℝ) ≤ 3 := by
    simpa using Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 3) (by norm_num : (7 / 8 : ℝ) ≤ 1)
  have h78 := rpow_78_le hp ht0 ht1
  have htb : 0 < t ^ ((n : ℝ) / p) := by positivity
  have hRb : 0 < (2 * R) ^ ((n : ℝ) / p) := by positivity
  rw [show (3 : ℝ) ^ (7 / 8 : ℝ) * t ^ (7 / 8 : ℝ) * ((2 * R) ^ ((n : ℝ) / p) / t ^ ((n : ℝ) / p) *
      ((2 * R) ^ ((n : ℝ) / p) / t ^ ((n : ℝ) / p)))
      = (3 : ℝ) ^ (7 / 8 : ℝ) * ((2 * R) ^ ((n : ℝ) / p)) ^ 2
        * (t ^ (7 / 8 : ℝ) / (t ^ ((n : ℝ) / p) * t ^ ((n : ℝ) / p))) by field_simp]
  gcongr
  rw [div_le_iff₀ (by positivity)]
  linarith

/-- The value step: ((1/(2R))^n)^(-1/p) ≤ (2R)^(2n/p). -/
lemma val_const (hR : 1 ≤ R) : ((1 / (2 * R)) ^ n) ^ (-(1 / p : ℝ)) ≤ (2 * R) ^ (2 * ((n : ℝ) / p)) := by
  rw [npow_rpow_neg (by positivity), div_rpow_neg one_pos (by positivity), Real.one_rpow, div_one]
  exact Real.rpow_le_rpow_of_exponent_le (by linarith) (by linarith [show (0 : ℝ) ≤ n / p by positivity])

end Constants

section Ball

variable {E W : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
  [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- The pair quotient ‖f u - f v‖ / ‖u - v‖^(7/8) (0 on the diagonal). -/
noncomputable def holdQ (f : E → W) (z : E × E) : ℝ≥0∞ := ‖f z.1 - f z.2‖ₑ / ‖z.1 - z.2‖ₑ ^ (7 / 8 : ℝ)

omit [NormedSpace ℝ W] in
/-- Jensen on a probability measure: ∫ ‖g‖ ≤ (∫ ‖g‖^p)^(1/p). -/
lemma lintegral_enorm_le_rpow {α : Type*} [MeasurableSpace α] {ν : Measure α} [IsProbabilityMeasure ν] {g : α → W}
    (hg : AEStronglyMeasurable g ν) {p : ℕ} (hp : 1 ≤ p) :
    ∫⁻ a, ‖g a‖ₑ ∂ν ≤ (∫⁻ a, ‖g a‖ₑ ^ (p : ℝ) ∂ν) ^ (1 / p : ℝ) := by
  have h := eLpNorm_le_eLpNorm_of_exponent_le (μ := ν) (f := g) (p := 1) (q := p) (by exact_mod_cast hp)
  rw [eLpNorm_one_eq_lintegral_enorm, eLpNorm_eq_lintegral_rpow_enorm_toReal (by positivity) (by simp) hg,
    ENNReal.toReal_natCast] at h
  exacts [h, hg]

/-- (D^p)^(1/p) = D. -/
lemma rpow_inv_pow {p : ℕ} (hp : 1 ≤ p) (D : ℝ≥0∞) : (D ^ (p : ℝ)) ^ (1 / p : ℝ) = D := by
  rw [← ENNReal.rpow_mul, mul_one_div_cancel (by positivity), ENNReal.rpow_one]

omit [NormedSpace ℝ W] in
/-- A continuous f is integrable for the conditioned measure on a part of a ball. -/
lemma integrable_cond {lam : Measure E} [IsFiniteMeasure lam] {f : E → W} (hf : Continuous f) {U : Set E} {R : ℝ}
    (hU : MeasurableSet U) (hUB : U ⊆ closedBall 0 R) (hU0 : lam U ≠ 0) : Integrable f (lam[|U]) := by
  have := cond_isProbabilityMeasure_of_finite hU0 (measure_ne_top lam U)
  obtain ⟨M, hM⟩ := (isCompact_closedBall (0 : E) R).exists_bound_of_continuousOn hf.continuousOn
  exact Integrable.mono' (integrable_const M) hf.aestronglyMeasurable
    ((ae_cond_mem hU).mono fun u hu => hM u (hUB hu))

/-- **The value of an average**: ‖∫ f dλ[|S]‖ ≤ (λ S)^(-1/p) (∫ ‖f‖^p dλ)^(1/p). -/
lemma avg_le {lam : Measure E} [IsFiniteMeasure lam] {f : E → W} (hf : Continuous f) {S : Set E}
    (hS0 : lam S ≠ 0) {p : ℕ} (hp : 1 ≤ p) :
    ‖∫ u, f u ∂lam[|S]‖ₑ ≤ lam S ^ (-(1 / p : ℝ)) * (∫⁻ u, ‖f u‖ₑ ^ (p : ℝ) ∂lam) ^ (1 / p : ℝ) := by
  have := cond_isProbabilityMeasure_of_finite hS0 (measure_ne_top lam S)
  refine (enorm_integral_le_lintegral_enorm _).trans ((lintegral_enorm_le_rpow hf.aestronglyMeasurable hp).trans ?_)
  rw [ProbabilityTheory.cond, lintegral_smul_measure, smul_eq_mul, ENNReal.mul_rpow_of_nonneg _ _ (by positivity),
    ENNReal.rpow_neg, ← ENNReal.inv_rpow]
  gcongr
  exact Measure.restrict_le_self

/-- **Two averages** over S, T (cross distances ≤ D) differ by at most D^(7/8) (λ S λ T)^(-1/p) (∫ q^p d(λ⊗λ))^(1/p). -/
lemma avg_sub_le {lam : Measure E} [IsFiniteMeasure lam] {f : E → W} (hf : Continuous f) {S T : Set E} {R D : ℝ}
    (hS : MeasurableSet S) (hT : MeasurableSet T) (hSB : S ⊆ closedBall 0 R) (hTB : T ⊆ closedBall 0 R)
    (hS0 : lam S ≠ 0) (hT0 : lam T ≠ 0) (hD : ∀ u ∈ S, ∀ v ∈ T, ‖u - v‖ ≤ D) {p : ℕ} (hp : 1 ≤ p) :
    ‖∫ u, f u ∂lam[|S] - ∫ v, f v ∂lam[|T]‖ₑ ≤ ENNReal.ofReal D ^ (7 / 8 : ℝ) * (lam S * lam T) ^ (-(1 / p : ℝ))
      * (∫⁻ z, holdQ f z ^ (p : ℝ) ∂lam.prod lam) ^ (1 / p : ℝ) := by
  have := cond_isProbabilityMeasure_of_finite hS0 (measure_ne_top lam S)
  have := cond_isProbabilityMeasure_of_finite hT0 (measure_ne_top lam T)
  have hsplit : ∫ u, f u ∂lam[|S] - ∫ v, f v ∂lam[|T] = ∫ z, (f z.1 - f z.2) ∂(lam[|S]).prod (lam[|T]) := by
    rw [integral_sub ((integrable_cond hf hS hSB hS0).comp_fst _) ((integrable_cond hf hT hTB hT0).comp_snd _),
      integral_fun_fst, integral_fun_snd]
    simp
  have hg : AEStronglyMeasurable (fun z : E × E => f z.1 - f z.2) ((lam[|S]).prod (lam[|T])) := by
    fun_prop
  rw [hsplit]
  refine (enorm_integral_le_lintegral_enorm _).trans ((lintegral_enorm_le_rpow hg hp).trans ?_)
  have hprod : (lam[|S]).prod (lam[|T]) = (lam S)⁻¹ • (lam T)⁻¹ • (lam.prod lam).restrict (S ×ˢ T) := by
    rw [ProbabilityTheory.cond, ProbabilityTheory.cond, Measure.prod_smul_left, Measure.prod_smul_right,
      Measure.prod_restrict]
  have hpt : ∀ z ∈ S ×ˢ T, ‖f z.1 - f z.2‖ₑ ^ (p : ℝ) ≤ (ENNReal.ofReal D ^ (7 / 8 : ℝ)) ^ (p : ℝ) * holdQ f z ^ (p : ℝ) := by
    intro z hz
    rw [← ENNReal.mul_rpow_of_nonneg _ _ (by positivity)]
    gcongr
    by_cases h : z.1 = z.2
    · simp [h]
    have h0 : ‖z.1 - z.2‖ₑ ^ (7 / 8 : ℝ) ≠ 0 := by
      simp [ENNReal.rpow_eq_zero_iff, sub_eq_zero, h]
    calc ‖f z.1 - f z.2‖ₑ = holdQ f z * ‖z.1 - z.2‖ₑ ^ (7 / 8 : ℝ) :=
          (ENNReal.div_mul_cancel h0 (ENNReal.rpow_ne_top_of_nonneg (by norm_num) enorm_ne_top)).symm
      _ ≤ holdQ f z * ENNReal.ofReal D ^ (7 / 8 : ℝ) := by
          gcongr
          rw [← ofReal_norm]
          exact ENNReal.ofReal_le_ofReal (hD _ hz.1 _ hz.2)
      _ = _ := mul_comm _ _
  have hq : Measurable (holdQ f) := by
    unfold holdQ
    fun_prop
  calc (∫⁻ z, ‖f z.1 - f z.2‖ₑ ^ (p : ℝ) ∂(lam[|S]).prod (lam[|T])) ^ (1 / p : ℝ)
      ≤ ((lam S)⁻¹ * ((lam T)⁻¹ * ((ENNReal.ofReal D ^ (7 / 8 : ℝ)) ^ (p : ℝ)
          * ∫⁻ z, holdQ f z ^ (p : ℝ) ∂lam.prod lam))) ^ (1 / p : ℝ) := by
        rw [hprod, lintegral_smul_measure, lintegral_smul_measure, smul_eq_mul, smul_eq_mul]
        gcongr
        refine (setLIntegral_mono' (hS.prod hT) hpt).trans ?_
        rw [lintegral_const_mul _ (hq.pow_const _)]
        gcongr
        exact Measure.restrict_le_self
    _ = _ := by
        rw [← mul_assoc, ← ENNReal.mul_inv (by simp [hS0]) (by simp [measure_ne_top]), ENNReal.mul_rpow_of_nonneg _ _
          (by positivity), ENNReal.mul_rpow_of_nonneg _ _ (by positivity), rpow_inv_pow hp, ENNReal.rpow_neg,
          ← ENNReal.inv_rpow]
        ring

/-- **Patch mass**: for ‖x‖ ≤ R and 0 < t ≤ 2R, the normalized ball measure of B_R ∩ B(x, t) is ≥ (t/(2R))^n; the
    patch contains the ball of radius t/2 about (1 - t/(2R)) x. -/
lemma patch_mass (μ : Measure E) [μ.IsAddHaarMeasure] {R t : ℝ} {x : E} (hx : ‖x‖ ≤ R) (ht : 0 < t)
    (htR : t ≤ 2 * R) :
    ENNReal.ofReal ((t / (2 * R)) ^ finrank ℝ E) ≤ μ[|closedBall 0 R] (closedBall x t ∩ closedBall 0 R) := by
  have hR : 0 < R := by linarith
  have hc0 : 0 ≤ 1 - t / (2 * R) := sub_nonneg.2 ((div_le_one (by positivity)).2 htR)
  have hsub : closedBall ((1 - t / (2 * R)) • x) (t / 2) ⊆ closedBall 0 R ∩ (closedBall x t ∩ closedBall 0 R) := by
    intro u hu
    rw [mem_closedBall, dist_eq_norm] at hu
    have hcx : ‖(1 - t / (2 * R)) • x - x‖ = t / (2 * R) * ‖x‖ := by
      rw [show (1 - t / (2 * R)) • x - x = -(t / (2 * R)) • x by module, norm_smul, Real.norm_eq_abs, abs_neg,
        abs_of_nonneg (by positivity)]
    have hc : ‖(1 - t / (2 * R)) • x‖ = (1 - t / (2 * R)) * ‖x‖ := by
      rw [norm_smul, Real.norm_of_nonneg hc0]
    have hux := norm_sub_le_norm_sub_add_norm_sub u ((1 - t / (2 * R)) • x) x
    have hu0 := norm_le_norm_add_norm_sub' u ((1 - t / (2 * R)) • x)
    have h1 : t / (2 * R) * ‖x‖ ≤ t / 2 := by
      calc t / (2 * R) * ‖x‖ ≤ t / (2 * R) * R := by gcongr
        _ = t / 2 := by field_simp
    have h2 : (1 - t / (2 * R)) * ‖x‖ ≤ R - t / 2 := by
      calc (1 - t / (2 * R)) * ‖x‖ ≤ (1 - t / (2 * R)) * R := by gcongr
        _ = R - t / 2 := by field_simp
    have hB : u ∈ closedBall (0 : E) R := by
      rw [mem_closedBall, dist_zero_right]
      linarith
    refine ⟨hB, ?_, hB⟩
    rw [mem_closedBall, dist_eq_norm]
    linarith
  have hm0 : μ (ball 0 1) ≠ 0 := (measure_ball_pos μ 0 one_pos).ne'
  have hmt : μ (ball 0 1) ≠ ⊤ := measure_ball_lt_top.ne
  rw [cond_apply measurableSet_closedBall]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (measure_mono hsub) (zero_le))
  rw [Measure.addHaar_closedBall μ _ hR.le, Measure.addHaar_closedBall μ _ (by positivity),
    ENNReal.mul_inv (by simp [hR]) (by simp), mul_mul_mul_comm, ENNReal.inv_mul_cancel hm0 hmt, mul_one,
    mul_comm, ← ENNReal.ofReal_inv_of_pos (by positivity), ← ENNReal.ofReal_mul (by positivity)]
  apply le_of_eq
  congr 1
  rw [inv_mul_eq_div, ← div_pow]
  congr 1
  field_simp

variable (μ : Measure E) [μ.IsAddHaarMeasure] (R : ℝ) (p : ℕ) (f : E → W)

/-- The average of f over the patch B(x, t) ∩ B_R under the normalized ball measure. -/
noncomputable def patchAvg (x : E) (t : ℝ) : W := ∫ u, f u ∂(μ[|closedBall 0 R])[|closedBall x t ∩ closedBall 0 R]

/-- The value energy (∫ ‖f‖^p dλ_R)^(1/p) and the increment energy (∫∫ q^p dλ_R dλ_R)^(1/p). -/
noncomputable def valE : ℝ := (∫⁻ u, ‖f u‖ₑ ^ (p : ℝ) ∂μ[|closedBall 0 R]).toReal ^ (1 / p : ℝ)
noncomputable def incE : ℝ :=
  (∫⁻ z, holdQ f z ^ (p : ℝ) ∂(μ[|closedBall 0 R]).prod (μ[|closedBall 0 R])).toReal ^ (1 / p : ℝ)

variable {μ R p f}

instance : IsFiniteMeasure (μ[|closedBall 0 R]) := by
  constructor
  rw [cond_apply measurableSet_closedBall, Set.inter_univ]
  by_cases h : μ (closedBall 0 R) = 0
  · simp [h]
  · rw [ENNReal.inv_mul_cancel h measure_closedBall_lt_top.ne]
    exact ENNReal.one_lt_top

lemma ofReal_rpow_inv_le {a : ℝ} (ha : 0 < a) {m : ℝ≥0∞} (hm : ENNReal.ofReal a ≤ m) {p : ℕ} :
    m ^ (-(1 / p : ℝ)) ≤ ENNReal.ofReal (a ^ (-(1 / p : ℝ))) := by
  rw [ENNReal.rpow_neg, ← ENNReal.ofReal_rpow_of_pos ha, ENNReal.rpow_neg]
  gcongr

/-- `avg_sub_le` on two patches with masses ≥ a, a', in real form. -/
lemma patch_sub (hf : Continuous f) (hp : 1 ≤ p)
    (hinc : ∫⁻ z, holdQ f z ^ (p : ℝ) ∂(μ[|closedBall 0 R]).prod (μ[|closedBall 0 R]) ≠ ⊤)
    {x y : E} {t s a a' D : ℝ} (ha : 0 < a) (ha' : 0 < a') (hD0 : 0 ≤ D)
    (hma : ENNReal.ofReal a ≤ μ[|closedBall 0 R] (closedBall x t ∩ closedBall 0 R))
    (hma' : ENNReal.ofReal a' ≤ μ[|closedBall 0 R] (closedBall y s ∩ closedBall 0 R))
    (hD : ∀ u ∈ closedBall x t ∩ closedBall 0 R, ∀ v ∈ closedBall y s ∩ closedBall 0 R, ‖u - v‖ ≤ D) :
    ‖patchAvg μ R f x t - patchAvg μ R f y s‖ ≤ D ^ (7 / 8 : ℝ) * (a * a') ^ (-(1 / p : ℝ)) * incE μ R p f := by
  have h := avg_sub_le (lam := μ[|closedBall 0 R]) hf (measurableSet_closedBall.inter measurableSet_closedBall)
    (measurableSet_closedBall.inter measurableSet_closedBall) Set.inter_subset_right Set.inter_subset_right
    ((ENNReal.ofReal_pos.2 ha).trans_le hma).ne' ((ENNReal.ofReal_pos.2 ha').trans_le hma').ne' hD hp
  have hA : 0 ≤ incE μ R p f := by
    unfold incE
    positivity
  rw [← ofReal_norm] at h
  refine (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (by positivity) hA)).1 (h.trans ?_)
  rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity), incE,
    ← ENNReal.ofReal_rpow_of_nonneg ENNReal.toReal_nonneg (by positivity), ENNReal.ofReal_toReal hinc,
    ← ENNReal.ofReal_rpow_of_nonneg hD0 (by norm_num)]
  gcongr
  exact ofReal_rpow_inv_le (mul_pos ha ha') ((ENNReal.ofReal_mul ha.le).trans_le (mul_le_mul' hma hma'))

/-- `avg_le` on a patch of mass ≥ a, in real form. -/
lemma patch_le (hf : Continuous f) (hp : 1 ≤ p) (hval : ∫⁻ u, ‖f u‖ₑ ^ (p : ℝ) ∂μ[|closedBall 0 R] ≠ ⊤)
    {x : E} {t a : ℝ} (ha : 0 < a) (hma : ENNReal.ofReal a ≤ μ[|closedBall 0 R] (closedBall x t ∩ closedBall 0 R)) :
    ‖patchAvg μ R f x t‖ ≤ a ^ (-(1 / p : ℝ)) * valE μ R p f := by
  have h := avg_le (lam := μ[|closedBall 0 R]) hf ((ENNReal.ofReal_pos.2 ha).trans_le hma).ne' hp
  have hV : 0 ≤ valE μ R p f := by
    unfold valE
    positivity
  rw [← ofReal_norm] at h
  refine (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (by positivity) hV)).1 (h.trans ?_)
  rw [ENNReal.ofReal_mul (by positivity), valE,
    ← ENNReal.ofReal_rpow_of_nonneg ENNReal.toReal_nonneg (by positivity), ENNReal.ofReal_toReal hval]
  gcongr
  exact ofReal_rpow_inv_le ha hma

lemma half_rpow_le : (1 / 2 : ℝ) ^ (3 / 4 : ℝ) ≤ 3 / 5 := by
  rw [show (3 / 4 : ℝ) = 3 * (4 : ℝ)⁻¹ by norm_num, Real.rpow_mul (by norm_num),
    Real.rpow_inv_le_iff_of_pos (by positivity) (by norm_num) (by norm_num)]
  norm_num

lemma patch_pos (hR : 1 ≤ R) {x : E} (hx : ‖x‖ ≤ R) {t : ℝ} (ht0 : 0 < t) (ht1 : t ≤ 1) :
    μ[|closedBall 0 R] (closedBall x t ∩ closedBall 0 R) ≠ 0 :=
  ((ENNReal.ofReal_pos.2 (by positivity)).trans_le (patch_mass μ hx ht0 (by linarith))).ne'

/-- Patch averages at shrinking radii converge to the value (continuity). -/
lemma patchAvg_tendsto [CompleteSpace W] (hf : Continuous f) (hR : 1 ≤ R) {x : E} (hx : ‖x‖ ≤ R) {t : ℝ} (ht0 : 0 < t)
    (ht1 : t ≤ 1) : Filter.Tendsto (fun j : ℕ => patchAvg μ R f x (t / 2 ^ j)) Filter.atTop (nhds (f x)) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨δ, hδ, hfδ⟩ := Metric.continuous_iff.1 hf x (ε / 2) (half_pos hε)
  obtain ⟨N, hN⟩ := exists_pow_lt_of_lt_one (div_pos hδ ht0) (by norm_num : (1 / 2 : ℝ) < 1)
  refine ⟨N, fun j hj => ?_⟩
  have hτ0 : 0 < t / 2 ^ j := by positivity
  have hτ1 : t / 2 ^ j ≤ 1 := (div_le_self ht0.le (one_le_pow₀ (by norm_num))).trans ht1
  have hτ : t / 2 ^ j < δ := by
    calc t / 2 ^ j = t * (1 / 2) ^ j := by rw [one_div_pow, div_eq_mul_one_div]
      _ ≤ t * (1 / 2) ^ N := mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one (by norm_num) (by norm_num) hj) ht0.le
      _ < t * (δ / t) := by gcongr
      _ = δ := by field_simp
  have hU : MeasurableSet (closedBall x (t / 2 ^ j) ∩ closedBall 0 R) :=
    measurableSet_closedBall.inter measurableSet_closedBall
  have hU0 := patch_pos (μ := μ) hR hx hτ0 hτ1
  have := cond_isProbabilityMeasure_of_finite hU0 (measure_ne_top _ _)
  have heq : patchAvg μ R f x (t / 2 ^ j) - f x
      = ∫ u, (f u - f x) ∂(μ[|closedBall 0 R])[|closedBall x (t / 2 ^ j) ∩ closedBall 0 R] := by
    rw [integral_sub (integrable_cond hf hU Set.inter_subset_right hU0) (integrable_const _), integral_const]
    simp [patchAvg]
  rw [dist_eq_norm, heq]
  refine (norm_integral_le_of_norm_le_const (C := ε / 2) ?_).trans_lt ?_
  · filter_upwards [ae_cond_mem hU] with u hu
    rw [← dist_eq_norm]
    exact (hfδ u ((mem_closedBall.1 hu.1).trans_lt hτ)).le
  · simp only [probReal_univ, mul_one]
    linarith

/-- **Telescoping at one center**: ‖f x - m_t(x)‖ ≤ 5 (2R)^(2n/p) A t^(3/4). -/
lemma tele [CompleteSpace W] (hf : Continuous f) (hp : 33 * finrank ℝ E ≤ p) (hp1 : 1 ≤ p)
    (hinc : ∫⁻ z, holdQ f z ^ (p : ℝ) ∂(μ[|closedBall 0 R]).prod (μ[|closedBall 0 R]) ≠ ⊤) (hR : 1 ≤ R) {x : E}
    (hx : ‖x‖ ≤ R) {t : ℝ} (ht0 : 0 < t) (ht1 : t ≤ 1) :
    ‖f x - patchAvg μ R f x t‖ ≤ 5 * (2 * R) ^ (2 * ((finrank ℝ E : ℝ) / p)) * incE μ R p f * t ^ (3 / 4 : ℝ) := by
  set c := 2 * (2 * R) ^ (2 * ((finrank ℝ E : ℝ) / p)) * incE μ R p f * t ^ (3 / 4 : ℝ)
  have hA : 0 ≤ incE μ R p f := by
    unfold incE
    positivity
  have hstep : ∀ j : ℕ, dist (patchAvg μ R f x (t / 2 ^ j)) (patchAvg μ R f x (t / 2 ^ (j + 1)))
      ≤ c * ((1 / 2 : ℝ) ^ (3 / 4 : ℝ)) ^ j := by
    intro j
    have hτ0 : 0 < t / 2 ^ j := by positivity
    have hτ1 : t / 2 ^ j ≤ 1 := (div_le_self ht0.le (one_le_pow₀ (by norm_num))).trans ht1
    rw [dist_eq_norm, pow_succ, ← div_div]
    refine (patch_sub (D := 3 / 2 * (t / 2 ^ j)) hf hp1 hinc (by positivity) (by positivity) (by positivity)
      (patch_mass μ hx hτ0 (by linarith)) (patch_mass μ hx (by positivity) (by linarith)) ?_).trans ?_
    · intro u hu v hv
      have h1 := mem_closedBall.1 hu.1
      have h2 := mem_closedBall.1 hv.1
      rw [dist_eq_norm] at h1 h2
      calc ‖u - v‖ ≤ ‖u - x‖ + ‖x - v‖ := norm_sub_le_norm_sub_add_norm_sub u x v
        _ ≤ 3 / 2 * (t / 2 ^ j) := by linarith [norm_sub_rev x v]
    · calc (3 / 2 * (t / 2 ^ j)) ^ (7 / 8 : ℝ) * ((t / 2 ^ j / (2 * R)) ^ finrank ℝ E
            * (t / 2 ^ j / 2 / (2 * R)) ^ finrank ℝ E) ^ (-(1 / p : ℝ)) * incE μ R p f
          ≤ 2 * (2 * R) ^ (2 * ((finrank ℝ E : ℝ) / p)) * (t / 2 ^ j) ^ (3 / 4 : ℝ) * incE μ R p f :=
            mul_le_mul_of_nonneg_right (step_const hp hτ0 hτ1 hR) hA
        _ = c * ((1 / 2 : ℝ) ^ (3 / 4 : ℝ)) ^ j := by
            have : (t / 2 ^ j) ^ (3 / 4 : ℝ) = t ^ (3 / 4 : ℝ) * ((1 / 2 : ℝ) ^ (3 / 4 : ℝ)) ^ j := by
              rw [div_eq_mul_one_div t, ← one_div_pow, Real.mul_rpow ht0.le (by positivity), ← Real.rpow_natCast,
                ← Real.rpow_mul (by norm_num), mul_comm (j : ℝ), Real.rpow_mul (by norm_num), Real.rpow_natCast]
            rw [this]
            ring
  have hr0 : 0 ≤ (1 / 2 : ℝ) ^ (3 / 4 : ℝ) := by positivity
  have hr1 : (1 / 2 : ℝ) ^ (3 / 4 : ℝ) < 1 := half_rpow_le.trans_lt (by norm_num)
  have h := dist_le_tsum_of_dist_le_of_tendsto₀ _ hstep
    ((summable_geometric_of_lt_one hr0 hr1).mul_left c) (patchAvg_tendsto hf hR hx ht0 ht1)
  rw [tsum_mul_left, tsum_geometric_of_lt_one hr0 hr1, pow_zero, div_one, dist_comm, dist_eq_norm] at h
  refine h.trans ?_
  have hc : 0 ≤ c := by positivity
  have : (1 - (1 / 2 : ℝ) ^ (3 / 4 : ℝ))⁻¹ ≤ 5 / 2 := by
    rw [inv_le_comm₀ (by linarith) (by norm_num)]
    linarith [half_rpow_le]
  calc c * (1 - (1 / 2 : ℝ) ^ (3 / 4 : ℝ))⁻¹ ≤ c * (5 / 2) := by gcongr
    _ = _ := by ring

/-- **Ball-average Hölder bound** (sol's θ = 7/8 lemma): for continuous f and 33 n ≤ p, on the ball B_R (R ≥ 1) both
    ‖f x‖ and ‖f x - f y‖ / ‖x - y‖^(3/4) are at most 13 (2R)^(2n/p) (V + A), V, A the value and increment energies. -/
theorem ball_holder [CompleteSpace W] (hf : Continuous f) (hp : 33 * finrank ℝ E ≤ p) (hp1 : 1 ≤ p) (hR : 1 ≤ R)
    (hval : ∫⁻ u, ‖f u‖ₑ ^ (p : ℝ) ∂μ[|closedBall 0 R] ≠ ⊤)
    (hinc : ∫⁻ z, holdQ f z ^ (p : ℝ) ∂(μ[|closedBall 0 R]).prod (μ[|closedBall 0 R]) ≠ ⊤)
    {x y : E} (hx : ‖x‖ ≤ R) (hy : ‖y‖ ≤ R) :
    ‖f x‖ ≤ 13 * (2 * R) ^ (2 * ((finrank ℝ E : ℝ) / p)) * (valE μ R p f + incE μ R p f) ∧
    ‖f x - f y‖ ≤ 13 * (2 * R) ^ (2 * ((finrank ℝ E : ℝ) / p)) * (valE μ R p f + incE μ R p f)
      * ‖x - y‖ ^ (3 / 4 : ℝ) := by
  set G := (2 * R) ^ (2 * ((finrank ℝ E : ℝ) / p))
  have hG : 0 ≤ G := by positivity
  have hV : 0 ≤ valE μ R p f := by
    unfold valE
    positivity
  have hA : 0 ≤ incE μ R p f := by
    unfold incE
    positivity
  have hvalue : ∀ z : E, ‖z‖ ≤ R → ‖f z‖ ≤ 5 * G * (valE μ R p f + incE μ R p f) := fun z hz => by
    have h1 := tele hf hp hp1 hinc hR hz one_pos le_rfl
    have h2 := patch_le hf hp1 hval (by positivity) (patch_mass μ hz one_pos (by linarith))
    have h3 := val_const (n := finrank ℝ E) (p := p) hR
    rw [Real.one_rpow, mul_one] at h1
    calc ‖f z‖ ≤ ‖patchAvg μ R f z 1‖ + ‖f z - patchAvg μ R f z 1‖ := norm_le_norm_add_norm_sub' _ _
      _ ≤ G * valE μ R p f + 5 * G * incE μ R p f := add_le_add (h2.trans (by gcongr)) h1
      _ ≤ _ := by nlinarith
  refine ⟨(hvalue x hx).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by norm_num) hG)
    (add_nonneg hV hA)), ?_⟩
  rcases eq_or_lt_of_le (norm_nonneg (x - y)) with hd | hd
  · rw [sub_eq_zero.1 (norm_eq_zero.1 hd.symm), sub_self, norm_zero]
    positivity
  rcases le_or_gt ‖x - y‖ 1 with hd1 | hd1
  · have hpair := patch_sub (D := 3 * ‖x - y‖) (a := (‖x - y‖ / (2 * R)) ^ finrank ℝ E)
      (a' := (‖x - y‖ / (2 * R)) ^ finrank ℝ E) hf hp1 hinc (by positivity) (by positivity) (by positivity)
      (patch_mass μ hx hd (by linarith)) (patch_mass μ hy hd (by linarith)) (fun u hu v hv => by
        have h1 := mem_closedBall.1 hu.1
        have h2 := mem_closedBall.1 hv.1
        rw [dist_eq_norm] at h1 h2
        calc ‖u - v‖ ≤ ‖u - x‖ + ‖x - v‖ := norm_sub_le_norm_sub_add_norm_sub u x v
          _ ≤ ‖u - x‖ + (‖x - y‖ + ‖y - v‖) := add_le_add le_rfl (norm_sub_le_norm_sub_add_norm_sub x y v)
          _ ≤ 3 * ‖x - y‖ := by linarith [norm_sub_rev y v])
    have hc := mul_le_mul_of_nonneg_right (pair_const hp hd hd1 hR) hA
    have hx' := tele hf hp hp1 hinc hR hx hd hd1
    have hy' := tele hf hp hp1 hinc hR hy hd hd1
    have hdq : 0 ≤ ‖x - y‖ ^ (3 / 4 : ℝ) := by positivity
    calc ‖f x - f y‖ ≤ ‖f x - patchAvg μ R f x ‖x - y‖‖ + ‖patchAvg μ R f x ‖x - y‖ - f y‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ ‖f x - patchAvg μ R f x ‖x - y‖‖ + (‖patchAvg μ R f x ‖x - y‖ - patchAvg μ R f y ‖x - y‖‖
          + ‖f y - patchAvg μ R f y ‖x - y‖‖) := by
          gcongr
          rw [norm_sub_rev (f y)]
          exact norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 13 * G * incE μ R p f * ‖x - y‖ ^ (3 / 4 : ℝ) := by nlinarith
      _ ≤ _ := by
          gcongr
          linarith
  · calc ‖f x - f y‖ ≤ ‖f x‖ + ‖f y‖ := norm_sub_le _ _
      _ ≤ 13 * G * (valE μ R p f + incE μ R p f) * 1 := by
          nlinarith [hvalue x hx, hvalue y hy, mul_nonneg hG (add_nonneg hV hA)]
      _ ≤ _ := mul_le_mul_of_nonneg_left (Real.one_le_rpow hd1.le (by norm_num)) (by positivity)

end Ball

section Chain

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n p : ℕ}

/-- **B2'**: the RMS isometry x ↦ x / √n onto Euclidean space, ‖rmsIso x‖ = rmsSN x. -/
noncomputable def rmsIso (hn : 0 < n) : (Fin n → ℝ) ≃L[ℝ] EuclideanSpace ℝ (Fin n) :=
  ((LinearEquiv.smulOfNeZero ℝ (Fin n → ℝ) (Real.sqrt n)⁻¹ (by positivity)).trans
    (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm).toContinuousLinearEquiv

lemma norm_rmsIso (hn : 0 < n) (x : Fin n → ℝ) : ‖rmsIso hn x‖ = rmsSN n x := by
  change ‖(WithLp.toLp 2 ((Real.sqrt n)⁻¹ • x) : EuclideanSpace ℝ (Fin n))‖ = Real.sqrt (ms n x)
  rw [EuclideanSpace.norm_eq, ms, Ops.meanSquare_eq]
  congr 1
  simp only [Pi.smul_apply, smul_eq_mul, Real.norm_eq_abs, sq_abs, mul_pow, inv_pow,
    Real.sq_sqrt n.cast_nonneg, ← Finset.mul_sum]
  ring

/-- A p-th moment bound as a lintegral bound. -/
lemma PBound.lintegral_le {X : Ω → ℝ} {c : ℝ} (h : PBound μ p X c) (hp : 1 ≤ p) :
    ∫⁻ ω, ‖X ω‖ₑ ^ (p : ℝ) ∂μ ≤ ENNReal.ofReal c ^ (p : ℝ) := by
  have he : eLpNorm X p μ ≤ ENNReal.ofReal c := by
    rw [← ofReal_lpNorm h.1]
    exact ENNReal.ofReal_le_ofReal h.2
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (by positivity) (by simp) h.1.aestronglyMeasurable,
    ENNReal.toReal_natCast] at he
  calc ∫⁻ ω, ‖X ω‖ₑ ^ (p : ℝ) ∂μ = ((∫⁻ ω, ‖X ω‖ₑ ^ (p : ℝ) ∂μ) ^ (1 / p : ℝ)) ^ (p : ℝ) := by
        rw [← ENNReal.rpow_mul, one_div_mul_cancel (by positivity), ENNReal.rpow_one]
    _ ≤ _ := by gcongr

/-- A lintegral bound as a p-th moment bound. -/
lemma PBound.of_lintegral {X : Ω → ℝ} {c : ℝ} (hX : AEStronglyMeasurable X μ) (hc : 0 ≤ c) (hp : 1 ≤ p)
    (h : ∫⁻ ω, ‖X ω‖ₑ ^ (p : ℝ) ∂μ ≤ ENNReal.ofReal c ^ (p : ℝ)) : PBound μ p X c := by
  have he : eLpNorm X p μ ≤ ENNReal.ofReal c := by
    rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (by positivity) (by simp) hX, ENNReal.toReal_natCast]
    calc (∫⁻ ω, ‖X ω‖ₑ ^ (p : ℝ) ∂μ) ^ (1 / p : ℝ) ≤ (ENNReal.ofReal c ^ (p : ℝ)) ^ (1 / p : ℝ) := by gcongr
      _ = _ := rpow_inv_pow hp _
  refine ⟨he.trans_lt ENNReal.ofReal_lt_top, ?_⟩
  rw [← toReal_eLpNorm]
  exact (ENNReal.toReal_le_toReal (he.trans_lt ENNReal.ofReal_lt_top).ne ENNReal.ofReal_ne_top).2 he
    |>.trans_eq (ENNReal.toReal_ofReal hc)

/-- The displacement of the dyadic interval (s, k) at draw ω, on the Euclidean model. -/
noncomputable def dispE (hn : 0 < n) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (s k : ℕ) (ω : Ω)
    (u : EuclideanSpace ℝ (Fin n)) : EuclideanSpace ℝ (Fin n) :=
  rmsIso hn (disp F s k ω ((rmsIso hn).symm u))

/-- The dyadic intervals of the grid of 2^r steps: level s ≤ r and index k < 2^(r - s). -/
abbrev DyIdx (r : ℕ) := Σ s : Fin (r + 1), Fin (2 ^ (r - s))

lemma dyadic_iff {r s k : ℕ} : (k + 1) * 2 ^ s ≤ 2 ^ r ↔ s ≤ r ∧ k < 2 ^ (r - s) := by
  constructor
  · intro h
    have hs : s ≤ r := (Nat.pow_le_pow_iff_right (by norm_num)).1
      ((Nat.le_mul_of_pos_left _ (Nat.succ_pos k)).trans h)
    refine ⟨hs, Nat.lt_of_succ_le (Nat.le_of_mul_le_mul_right ?_ (Nat.two_pow_pos s))⟩
    rwa [← pow_add, Nat.sub_add_cancel hs]
  · rintro ⟨hs, hk⟩
    calc (k + 1) * 2 ^ s ≤ 2 ^ (r - s) * 2 ^ s := Nat.mul_le_mul_right _ hk
      _ = 2 ^ r := by rw [← pow_add, Nat.sub_add_cancel hs]

variable (p) in
/-- The value energy of interval I on the ball of radius 2^j. -/
noncomputable def eVal (hn : 0 < n) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) {r : ℕ} (I : DyIdx r) (j : ℕ)
    (ω : Ω) : ℝ≥0∞ :=
  ∫⁻ u, ‖dispE hn F I.1 I.2 ω u‖ₑ ^ (p : ℝ) ∂(volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]

variable (p) in
/-- The increment energy of interval I on the ball of radius 2^j. -/
noncomputable def eInc (hn : 0 < n) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) {r : ℕ} (I : DyIdx r) (j : ℕ)
    (ω : Ω) : ℝ≥0∞ :=
  ∫⁻ z, holdQ (dispE hn F I.1 I.2 ω) z ^ (p : ℝ)
    ∂((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]).prod
      ((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)])

lemma hl_pos (r s : ℕ) : 0 < Sewing.hl r s := by
  unfold Sewing.hl
  positivity

variable (n p) in
/-- The chaining coefficient 16 h^(-3/8) R^(2n/p - 1/16) of level s and radius R = 2^j. -/
noncomputable def chainC (r s j : ℕ) : ℝ :=
  16 * Sewing.hl r s ^ (-(3 / 8 : ℝ)) * ((2 : ℝ) ^ j) ^ (2 * ((n : ℝ) / p) - 1 / 16)

lemma chainC_nonneg (r s j : ℕ) : 0 ≤ chainC n p r s j := by
  unfold chainC
  have := hl_pos r s
  positivity

variable (p) in
/-- K^p: the energies summed over intervals and radii with weights 2^(p-1) chainC^p. -/
noncomputable def chainKp (hn : 0 < n) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (r : ℕ) (ω : Ω) : ℝ≥0∞ :=
  ∑ I : DyIdx r, ∑' j, ENNReal.ofReal (2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ))
    * (eVal p hn F I j ω + eInc p hn F I j ω)

omit [MeasurableSpace Ω] in
/-- One chaining term is at most K = (K^p)^(1/p). -/
lemma chainC_mul_le (hn : 0 < n) (hp : 1 ≤ p) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) {r : ℕ} (I : DyIdx r)
    (j : ℕ) (ω : Ω) (hV : eVal p hn F I j ω ≠ ⊤) (hA : eInc p hn F I j ω ≠ ⊤) (hK : chainKp p hn F r ω ≠ ⊤) :
    chainC n p r I.1 j * ((eVal p hn F I j ω).toReal ^ (1 / p : ℝ) + (eInc p hn F I j ω).toReal ^ (1 / p : ℝ))
      ≤ (chainKp p hn F r ω ^ (1 / p : ℝ)).toReal := by
  have hc := chainC_nonneg (n := n) (p := p) r I.1 j
  have hp0 : (0 : ℝ) < p := by exact_mod_cast hp
  have hp1 : (1 : ℝ) ≤ p := by exact_mod_cast hp
  set X := ENNReal.ofReal (chainC n p r I.1 j) * (eVal p hn F I j ω ^ (1 / p : ℝ) + eInc p hn F I j ω ^ (1 / p : ℝ))
  have hX : X ≤ chainKp p hn F r ω ^ (1 / p : ℝ) := by
    rw [← rpow_inv_pow hp X]
    gcongr
    calc X ^ (p : ℝ) ≤ ENNReal.ofReal (chainC n p r I.1 j) ^ (p : ℝ)
          * (2 ^ ((p : ℝ) - 1) * (eVal p hn F I j ω + eInc p hn F I j ω)) := by
          rw [ENNReal.mul_rpow_of_nonneg _ _ hp0.le]
          gcongr
          refine (ENNReal.rpow_add_le_mul_rpow_add_rpow _ _ hp1).trans_eq ?_
          rw [← ENNReal.rpow_mul, ← ENNReal.rpow_mul, one_div_mul_cancel hp0.ne', ENNReal.rpow_one,
            ENNReal.rpow_one]
      _ = ENNReal.ofReal (2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ))
          * (eVal p hn F I j ω + eInc p hn F I j ω) := by
          rw [ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_rpow_of_nonneg hc hp0.le,
            ← ENNReal.ofReal_rpow_of_nonneg (by norm_num) (by linarith), ENNReal.ofReal_ofNat]
          ring
      _ ≤ chainKp p hn F r ω := by
          unfold chainKp
          refine le_trans ?_ (Finset.single_le_sum (fun I _ => zero_le) (Finset.mem_univ I))
          exact ENNReal.le_tsum (f := fun j => ENNReal.ofReal (2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ))
            * (eVal p hn F I j ω + eInc p hn F I j ω)) j
  have hfin : chainKp p hn F r ω ^ (1 / p : ℝ) ≠ ⊤ := ENNReal.rpow_ne_top_of_nonneg (by positivity) hK
  refine (ENNReal.toReal_mono hfin hX).trans_eq' ?_
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hc, ENNReal.toReal_add
    (ENNReal.rpow_ne_top_of_nonneg (by positivity) hV) (ENNReal.rpow_ne_top_of_nonneg (by positivity) hA),
    ← ENNReal.toReal_rpow, ← ENNReal.toReal_rpow]

/-- The chaining coefficient converts the ball bound 13 (2R)^(2n/p) X into the weights of `DyadicHolder`
    (R ≤ 2m, 33 n ≤ p). -/
lemma ball_to_dyadic (hp : 33 * n ≤ p) {r s j : ℕ} {m X K : ℝ} (hm : 1 ≤ m)
    (hR : (2 : ℝ) ^ j ≤ 2 * m) (hX : 0 ≤ X) (hK : chainC n p r s j * X ≤ K) :
    13 * (2 * (2 : ℝ) ^ j) ^ (2 * ((n : ℝ) / p)) * X ≤ K * Sewing.hl r s ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ) := by
  have hh := hl_pos r s
  have hR0 : (0 : ℝ) < 2 ^ j := by positivity
  have hb : 2 * ((n : ℝ) / p) ≤ 1 / 16 := by
    rcases Nat.eq_zero_or_pos p with h | h
    · simp [h]
    rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
    have : (33 * n : ℝ) ≤ p := by exact_mod_cast hp
    linarith
  set A := ((2 : ℝ) ^ j) ^ (2 * ((n : ℝ) / p))
  set Q := (2 : ℝ) ^ (1 / 16 : ℝ)
  have hA : 0 < A := by positivity
  have hP : (2 : ℝ) ^ (2 * ((n : ℝ) / p)) ≤ Q := Real.rpow_le_rpow_of_exponent_le (by norm_num) hb
  have hRm : ((2 : ℝ) ^ j) ^ (1 / 16 : ℝ) ≤ Q * m ^ (1 / 16 : ℝ) := by
    rw [← Real.mul_rpow (by norm_num) (by linarith)]
    exact Real.rpow_le_rpow hR0.le hR (by norm_num)
  have hQ : Q * Q ≤ 16 / 13 := by
    rw [← Real.rpow_add (by norm_num), show (1 / 16 + 1 / 16 : ℝ) = 8⁻¹ by norm_num,
      Real.rpow_inv_le_iff_of_pos (by norm_num) (by norm_num) (by norm_num)]
    norm_num
  have hkey : 13 * (2 * (2 : ℝ) ^ j) ^ (2 * ((n : ℝ) / p))
      ≤ chainC n p r s j * Sewing.hl r s ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ) := by
    have hcancel : Sewing.hl r s ^ (-(3 / 8 : ℝ)) * Sewing.hl r s ^ (3 / 8 : ℝ) = 1 := by
      rw [Real.rpow_neg hh.le, inv_mul_cancel₀ (by positivity)]
    have hRm0 : 0 < ((2 : ℝ) ^ j) ^ (1 / 16 : ℝ) := by positivity
    have hM0 : 0 < m ^ (1 / 16 : ℝ) := by positivity
    have hsplit : 16 * Sewing.hl r s ^ (-(3 / 8 : ℝ)) * ((2 : ℝ) ^ j) ^ (2 * ((n : ℝ) / p) - 1 / 16)
        * Sewing.hl r s ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ)
        = 16 * (Sewing.hl r s ^ (-(3 / 8 : ℝ)) * Sewing.hl r s ^ (3 / 8 : ℝ)) * (A * m ^ (1 / 16 : ℝ)
          / ((2 : ℝ) ^ j) ^ (1 / 16 : ℝ)) := by
      rw [Real.rpow_sub hR0]
      ring
    rw [chainC, hsplit, hcancel, Real.mul_rpow (by norm_num) hR0.le, mul_one]
    have h1 : 13 * ((2 : ℝ) ^ (2 * ((n : ℝ) / p)) * A) * ((2 : ℝ) ^ j) ^ (1 / 16 : ℝ)
        ≤ 13 * (Q * A) * (Q * m ^ (1 / 16 : ℝ)) := by gcongr
    have h2 : 13 * ((2 : ℝ) ^ (2 * ((n : ℝ) / p)) * A) * ((2 : ℝ) ^ j) ^ (1 / 16 : ℝ)
        ≤ 16 * (A * m ^ (1 / 16 : ℝ)) := by
      nlinarith [mul_le_mul_of_nonneg_right hQ (mul_nonneg hA.le hM0.le)]
    exact ((le_div_iff₀ hRm0).2 h2).trans_eq (mul_div_assoc _ _ _)
  calc 13 * (2 * (2 : ℝ) ^ j) ^ (2 * ((n : ℝ) / p)) * X
      ≤ chainC n p r s j * Sewing.hl r s ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ) * X := by gcongr
    _ = chainC n p r s j * X * (Sewing.hl r s ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ)) := by ring
    _ ≤ K * (Sewing.hl r s ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ)) := by gcongr
    _ = _ := by ring

lemma DyIdx.valid {r : ℕ} (I : DyIdx r) : ((I.2 : ℕ) + 1) * 2 ^ (I.1 : ℕ) ≤ 2 ^ r :=
  dyadic_iff.2 ⟨Nat.lt_succ_iff.1 I.1.2, I.2.2⟩

lemma rmsIso_sub_symm (hn : 0 < n) (u v : EuclideanSpace ℝ (Fin n)) :
    rmsSN n ((rmsIso hn).symm u - (rmsIso hn).symm v) = ‖u - v‖ := by
  rw [← norm_rmsIso hn, map_sub, ContinuousLinearEquiv.apply_symm_apply, ContinuousLinearEquiv.apply_symm_apply]

/-- At each draw the Euclidean displacement is bounded by B and B-Lipschitz-type with constant L (B, L ≥ 0). -/
lemma DrawRegular.bounds {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r) (hn : 0 < n)
    (I : DyIdx r) (ω : Ω) : ∃ B L : ℝ, 0 ≤ B ∧ 0 ≤ L ∧ (∀ u, ‖dispE hn F I.1 I.2 ω u‖ ≤ B) ∧
      ∀ u v, ‖dispE hn F I.1 I.2 ω u - dispE hn F I.1 I.2 ω v‖ ≤ L * ‖u - v‖ := by
  obtain ⟨⟨b, hb⟩, l, hl⟩ := (hreg _ _ I.valid).2 ω
  refine ⟨max b 0, max l 0, le_max_right _ _, le_max_right _ _, fun u => ?_, fun u v => ?_⟩
  · rw [dispE, norm_rmsIso]
    exact (hb _).trans (le_max_left _ _)
  · rw [dispE, dispE, ← map_sub, norm_rmsIso, ← rmsIso_sub_symm hn]
    exact (hl _ _).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (apply_nonneg _ _))

lemma DrawRegular.continuous {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) (I : DyIdx r) (ω : Ω) : Continuous (dispE hn F I.1 I.2 ω) := by
  obtain ⟨B, L, -, hL, -, hlip⟩ := hreg.bounds hn I ω
  refine (LipschitzWith.of_dist_le_mul (K := L.toNNReal) fun u v => ?_).continuous
  rw [dist_eq_norm, dist_eq_norm, Real.coe_toNNReal _ hL]
  exact hlip u v

lemma ball_prob (j : ℕ) : IsProbabilityMeasure ((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]) :=
  cond_isProbabilityMeasure_of_finite (measure_closedBall_pos _ _ (by positivity)).ne'
    measure_closedBall_lt_top.ne

/-- The pair quotient of a bounded, L-Lipschitz map is at most L + 2B. -/
lemma holdQ_le {E W : Type*} [NormedAddCommGroup E] [NormedAddCommGroup W] {g : E → W} {B L : ℝ}
    (hB0 : 0 ≤ B) (hL0 : 0 ≤ L) (hB : ∀ u, ‖g u‖ ≤ B) (hL : ∀ u v, ‖g u - g v‖ ≤ L * ‖u - v‖) (z : E × E) :
    holdQ g z ≤ ENNReal.ofReal (L + 2 * B) := by
  unfold holdQ
  rcases eq_or_lt_of_le (norm_nonneg (z.1 - z.2)) with hd | hd
  · rw [← ofReal_norm, ← ofReal_norm, ← hd]
    have : ‖g z.1 - g z.2‖ = 0 := le_antisymm ((hL _ _).trans_eq (by rw [← hd, mul_zero])) (norm_nonneg _)
    simp [this]
  rw [← ofReal_norm, ← ofReal_norm, ENNReal.ofReal_rpow_of_nonneg hd.le (by norm_num),
    ← ENNReal.ofReal_div_of_pos (by positivity)]
  refine ENNReal.ofReal_le_ofReal ((div_le_iff₀ (by positivity)).2 ?_)
  rcases le_or_gt ‖z.1 - z.2‖ 1 with hd1 | hd1
  · calc ‖g z.1 - g z.2‖ ≤ L * ‖z.1 - z.2‖ := hL _ _
      _ ≤ L * ‖z.1 - z.2‖ ^ (7 / 8 : ℝ) := by
          gcongr
          simpa using Real.rpow_le_rpow_of_exponent_ge hd hd1 (by norm_num : (7 / 8 : ℝ) ≤ 1)
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  · calc ‖g z.1 - g z.2‖ ≤ ‖g z.1‖ + ‖g z.2‖ := norm_sub_le _ _
      _ ≤ 2 * B * 1 := by linarith [hB z.1, hB z.2]
      _ ≤ _ := mul_le_mul (by linarith) (Real.one_le_rpow hd1.le (by norm_num)) zero_le_one (by positivity)

/-- Both energies are finite at every draw. -/
lemma DrawRegular.energies_le {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) (I : DyIdx r) (ω : Ω) :
    ∃ M : ℝ≥0∞, M ≠ ⊤ ∧ ∀ j, eVal p hn F I j ω + eInc p hn F I j ω ≤ M := by
  obtain ⟨B, L, hB0, hL0, hB, hL⟩ := hreg.bounds hn I ω
  refine ⟨ENNReal.ofReal B ^ (p : ℝ) + ENNReal.ofReal (L + 2 * B) ^ (p : ℝ), by simp, fun j => ?_⟩
  have := ball_prob (n := n) j
  gcongr
  · calc eVal p hn F I j ω ≤ ∫⁻ _, ENNReal.ofReal B ^ (p : ℝ)
          ∂(volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)] := by
          refine lintegral_mono fun u => ?_
          gcongr
          rw [← ofReal_norm]
          exact ENNReal.ofReal_le_ofReal (hB u)
      _ = _ := by simp
  · calc eInc p hn F I j ω ≤ ∫⁻ _, ENNReal.ofReal (L + 2 * B) ^ (p : ℝ)
          ∂((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]).prod
            ((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]) :=
          lintegral_mono fun z => ENNReal.rpow_le_rpow (holdQ_le hB0 hL0 hB hL z) (by positivity)
      _ = _ := by simp

variable (n p) in
/-- The radius ratio 2^((2n/p - 1/16) p) of the weights: chainC^p is geometric in j with this ratio. -/
noncomputable def chainRho : ℝ := (2 : ℝ) ^ ((2 * ((n : ℝ) / p) - 1 / 16) * p)

lemma chainRho_nonneg : 0 ≤ chainRho n p := by
  unfold chainRho
  positivity

lemma chainC_rpow (r s j : ℕ) :
    chainC n p r s j ^ (p : ℝ) = (16 * Sewing.hl r s ^ (-(3 / 8 : ℝ))) ^ (p : ℝ) * chainRho n p ^ j := by
  have hh := (hl_pos r s).le
  rw [chainC, Real.mul_rpow (by positivity) (by positivity), chainRho, ← Real.rpow_natCast ((2 : ℝ) ^ _),
    ← Real.rpow_natCast (2 : ℝ) j, ← Real.rpow_mul (by norm_num), ← Real.rpow_mul (by norm_num),
    ← Real.rpow_mul (by norm_num)]
  ring_nf

lemma chainRho_le (hn : 0 < n) (hp : 33 * n ≤ p) : chainRho n p ≤ (2 : ℝ) ^ (-(1 / 16 : ℝ)) := by
  refine Real.rpow_le_rpow_of_exponent_le (by norm_num) ?_
  have hp0 : (0 : ℝ) < p := by exact_mod_cast (show 0 < p by omega)
  have : (33 * n : ℝ) ≤ p := by exact_mod_cast hp
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  rw [sub_mul, mul_assoc, div_mul_cancel₀ _ hp0.ne']
  linarith

lemma chainRho_lt_one (hn : 0 < n) (hp : 33 * n ≤ p) : chainRho n p < 1 :=
  (chainRho_le hn hp).trans_lt (Real.rpow_lt_one_of_one_lt_of_neg (by norm_num) (by norm_num))

lemma summable_chainW (hn : 0 < n) (hp : 33 * n ≤ p) (r s : ℕ) :
    Summable fun j => 2 ^ ((p : ℝ) - 1) * chainC n p r s j ^ (p : ℝ) := by
  simp_rw [chainC_rpow]
  exact ((summable_geometric_of_lt_one chainRho_nonneg (chainRho_lt_one hn hp)).mul_left _).mul_left _

/-- K^p is finite at every draw. -/
lemma chainKp_ne_top {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r) (hn : 0 < n)
    (hp : 33 * n ≤ p) (ω : Ω) : chainKp p hn F r ω ≠ ⊤ := by
  refine ENNReal.sum_ne_top.2 fun I _ => ?_
  obtain ⟨M, hM, hle⟩ := hreg.energies_le (p := p) hn I ω
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum fun j => mul_le_mul_of_nonneg_left (hle j) zero_le)
  rw [ENNReal.tsum_mul_right, ← ENNReal.ofReal_tsum_of_nonneg (fun j => mul_nonneg (by positivity) (Real.rpow_nonneg (chainC_nonneg r I.1 j) _))
    (summable_chainW hn hp r I.1)]
  exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top hM

/-- The pointwise chaining bound at one point pair, with weight m ≥ 1 + |x|, 1 + |y|. -/
lemma chain_point {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r) (hn : 0 < n)
    (hp : 33 * n ≤ p) (I : DyIdx r) (ω : Ω) {x y : Fin n → ℝ} {m : ℝ} (hm : 1 ≤ m) (hx : rmsSN n x ≤ m)
    (hy : rmsSN n y ≤ m) :
    rmsSN n (disp F I.1 I.2 ω x) ≤ (chainKp p hn F r ω ^ (1 / p : ℝ)).toReal * Sewing.hl r I.1 ^ (3 / 8 : ℝ)
        * m ^ (1 / 16 : ℝ) ∧
      rmsSN n (disp F I.1 I.2 ω x - disp F I.1 I.2 ω y) ≤ (chainKp p hn F r ω ^ (1 / p : ℝ)).toReal
        * Sewing.hl r I.1 ^ (3 / 8 : ℝ) * m ^ (1 / 16 : ℝ) * rmsSN n (x - y) ^ (3 / 4 : ℝ) := by
  have hp1 : 1 ≤ p := by omega
  obtain ⟨k0, hk0l, hk0⟩ := exists_nat_pow_near hm (by norm_num : (1 : ℝ) < 2)
  have hR2 : (2 : ℝ) ^ (k0 + 1) ≤ 2 * m := by linarith [pow_succ' (2 : ℝ) k0]
  have hR1 : (1 : ℝ) ≤ 2 ^ (k0 + 1) := one_le_pow₀ (by norm_num)
  have hgx : ∀ z, dispE hn F I.1 I.2 ω (rmsIso hn z) = rmsIso hn (disp F I.1 I.2 ω z) := fun z => by
    simp [dispE]
  have hfin := chainKp_ne_top hreg hn hp ω
  obtain ⟨M, hM, hle⟩ := hreg.energies_le (p := p) hn I ω
  have hV : eVal p hn F I (k0 + 1) ω ≠ ⊤ := ne_top_of_le_ne_top hM (le_self_add.trans (hle _))
  have hA : eInc p hn F I (k0 + 1) ω ≠ ⊤ := ne_top_of_le_ne_top hM (le_add_self.trans (hle _))
  have hfr : finrank ℝ (EuclideanSpace ℝ (Fin n)) = n := finrank_euclideanSpace_fin
  have hb := ball_holder (μ := volume) (R := 2 ^ (k0 + 1)) (f := dispE hn F I.1 I.2 ω)
    (hreg.continuous hn I ω) (by rwa [hfr]) hp1 hR1 hV hA (x := rmsIso hn x) (y := rmsIso hn y)
    ((norm_rmsIso hn x).trans_le (by linarith)) ((norm_rmsIso hn y).trans_le (by linarith))
  rw [hfr, hgx, hgx, ← map_sub, ← map_sub, norm_rmsIso, norm_rmsIso, norm_rmsIso] at hb
  have hX : 0 ≤ (eVal p hn F I (k0 + 1) ω).toReal ^ (1 / p : ℝ) + (eInc p hn F I (k0 + 1) ω).toReal ^ (1 / p : ℝ) :=
    by positivity
  have hd := ball_to_dyadic hp hm hR2 hX (chainC_mul_le hn hp1 F I (k0 + 1) ω hV hA hfin)
  exact ⟨hb.1.trans hd, hb.2.trans (mul_le_mul_of_nonneg_right hd (by positivity))⟩

/-- The chaining constant K = (K^p)^(1/p) is a `DyadicHolder` constant at every draw. -/
lemma chain_dyadicHolder {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r) (hn : 0 < n)
    (hp : 33 * n ≤ p) (ω : Ω) :
    Sewing.DyadicHolder (rmsSN n) (F ω) r (chainKp p hn F r ω ^ (1 / p : ℝ)).toReal := by
  intro s k hsk x y
  obtain ⟨hs, hk⟩ := dyadic_iff.1 hsk
  have h0 := apply_nonneg (rmsSN n) x
  have h1 := apply_nonneg (rmsSN n) y
  exact ⟨(chain_point hreg hn hp ⟨⟨s, Nat.lt_succ_of_le hs⟩, ⟨k, hk⟩⟩ ω (y := x) (le_add_of_nonneg_right h0)
      (by linarith) (by linarith)).1,
    (chain_point hreg hn hp ⟨⟨s, Nat.lt_succ_of_le hs⟩, ⟨k, hk⟩⟩ ω (m := 1 + rmsSN n x + rmsSN n y)
      (by linarith) (by linarith) (by linarith)).2⟩

lemma DrawRegular.measurable_dispE {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) (I : DyIdx r) : Measurable fun q : Ω × EuclideanSpace ℝ (Fin n) => dispE hn F I.1 I.2 q.1 q.2 :=
  (rmsIso hn).continuous.measurable.comp ((hreg _ _ I.valid).1.comp
    (measurable_fst.prodMk ((rmsIso hn).symm.continuous.measurable.comp measurable_snd)))

lemma DrawRegular.measurable_eVal {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) (I : DyIdx r) (j : ℕ) : Measurable (eVal p hn F I j) :=
  ((hreg.measurable_dispE hn I).enorm.pow_const _).lintegral_prod_right'

lemma DrawRegular.measurable_holdQ {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) (I : DyIdx r) : Measurable fun q : Ω × (EuclideanSpace ℝ (Fin n) × EuclideanSpace ℝ (Fin n)) =>
      holdQ (dispE hn F I.1 I.2 q.1) q.2 ^ (p : ℝ) := by
  have hG := hreg.measurable_dispE hn I
  have h1 : Measurable fun q : Ω × (EuclideanSpace ℝ (Fin n) × EuclideanSpace ℝ (Fin n)) =>
      dispE hn F I.1 I.2 q.1 q.2.1 := hG.comp (measurable_fst.prodMk measurable_snd.fst)
  have h2 : Measurable fun q : Ω × (EuclideanSpace ℝ (Fin n) × EuclideanSpace ℝ (Fin n)) =>
      dispE hn F I.1 I.2 q.1 q.2.2 := hG.comp (measurable_fst.prodMk measurable_snd.snd)
  unfold holdQ
  fun_prop

lemma DrawRegular.measurable_eInc {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) (I : DyIdx r) (j : ℕ) : Measurable (eInc p hn F I j) :=
  (hreg.measurable_holdQ hn I).lintegral_prod_right'

lemma DrawRegular.measurable_chainKp {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} (hreg : DrawRegular F r)
    (hn : 0 < n) : Measurable (chainKp p hn F r) :=
  Finset.measurable_sum _ fun I _ => Measurable.tsum fun j =>
    measurable_const.mul ((hreg.measurable_eVal hn I j).add (hreg.measurable_eInc hn I j))

omit [MeasurableSpace Ω] in
lemma enorm_dispE (hn : 0 < n) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (s k : ℕ) (ω : Ω)
    (u : EuclideanSpace ℝ (Fin n)) : ‖dispE hn F s k ω u‖ₑ = ‖rmsSN n (disp F s k ω ((rmsIso hn).symm u))‖ₑ := by
  rw [dispE, ← ofReal_norm, norm_rmsIso, ← ofReal_norm, Real.norm_of_nonneg (apply_nonneg _ _)]

/-- E[value energy] ≤ (C √h)^p (Tonelli and the value moments). -/
lemma lintegral_eVal_le {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} {C : ℝ} (hreg : DrawRegular F r)
    (hm : DyMom μ F r p C) [SFinite μ] (hn : 0 < n) (hp1 : 1 ≤ p) (I : DyIdx r) (j : ℕ) :
    ∫⁻ ω, eVal p hn F I j ω ∂μ ≤ ENNReal.ofReal (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ) := by
  have := ball_prob (n := n) j
  unfold eVal
  rw [lintegral_lintegral_swap ((hreg.measurable_dispE hn I).enorm.pow_const _).aemeasurable]
  calc _ ≤ ∫⁻ _, ENNReal.ofReal (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ)
        ∂(volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)] := lintegral_mono fun u => by
        simp_rw [enorm_dispE]
        exact (hm _ _ I.valid _ ((rmsIso hn).symm u)).1.lintegral_le hp1
    _ = _ := by simp

/-- E[increment energy] ≤ (C √h)^p: min(1, d) ≤ d^(7/8). -/
lemma lintegral_eInc_le {F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ} {r : ℕ} {C : ℝ} (hreg : DrawRegular F r)
    (hm : DyMom μ F r p C) [SFinite μ] (hC : 0 ≤ C) (hn : 0 < n) (hp1 : 1 ≤ p) (I : DyIdx r) (j : ℕ) :
    ∫⁻ ω, eInc p hn F I j ω ∂μ ≤ ENNReal.ofReal (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ) := by
  have := ball_prob (n := n) j
  have hp0 : (0 : ℝ) < p := by exact_mod_cast hp1
  unfold eInc
  rw [lintegral_lintegral_swap (hreg.measurable_holdQ hn I).aemeasurable]
  calc _ ≤ ∫⁻ _, ENNReal.ofReal (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ)
        ∂((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]).prod
          ((volume : Measure (EuclideanSpace ℝ (Fin n)))[|closedBall 0 (2 ^ j)]) := lintegral_mono fun z => ?_
    _ = _ := by simp
  by_cases huv : z.1 = z.2
  · simp [holdQ, huv, ENNReal.zero_rpow_of_pos hp0]
  have hd : 0 < ‖z.1 - z.2‖ := norm_pos_iff.2 (sub_ne_zero.2 huv)
  set c := ENNReal.ofReal (‖z.1 - z.2‖ ^ (7 / 8 : ℝ))
  have hc0 : c ≠ 0 := (ENNReal.ofReal_pos.2 (by positivity)).ne'
  have hq : ∀ ω, holdQ (dispE hn F I.1 I.2 ω) z ^ (p : ℝ) = ‖rmsSN n (disp F I.1 I.2 ω ((rmsIso hn).symm z.1)
      - disp F I.1 I.2 ω ((rmsIso hn).symm z.2))‖ₑ ^ (p : ℝ) * c⁻¹ ^ (p : ℝ) := fun ω => by
    rw [holdQ, div_eq_mul_inv, ENNReal.mul_rpow_of_nonneg _ _ hp0.le, dispE, dispE, ← map_sub, ← ofReal_norm,
      norm_rmsIso, Real.enorm_of_nonneg (apply_nonneg _ _), ← ofReal_norm (z.1 - z.2),
      ENNReal.ofReal_rpow_of_nonneg hd.le (by norm_num)]
  simp_rw [hq]
  rw [lintegral_mul_const' _ _ (ENNReal.rpow_ne_top_of_nonneg hp0.le (ENNReal.inv_ne_top.2 hc0))]
  refine (mul_le_mul_of_nonneg_right ((hm _ _ I.valid _ _).2.lintegral_le hp1) zero_le).trans ?_
  rw [rmsIso_sub_symm, ← ENNReal.mul_rpow_of_nonneg _ _ hp0.le]
  gcongr
  rw [← div_eq_mul_inv, ENNReal.div_le_iff hc0 ENNReal.ofReal_ne_top, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ (by positivity))
  rcases le_total ‖z.1 - z.2‖ 1 with hd1 | hd1
  · rw [min_eq_right hd1]
    simpa using Real.rpow_le_rpow_of_exponent_ge hd hd1 (by norm_num : (7 / 8 : ℝ) ≤ 1)
  · rw [min_eq_left hd1]
    exact Real.one_le_rpow hd1 (by norm_num)

lemma chain_pow_eq {h C : ℝ} (hh : 0 < h) (hC : 0 ≤ C) :
    2 ^ ((p : ℝ) - 1) * (16 * h ^ (-(3 / 8 : ℝ))) ^ (p : ℝ) * (2 * (C * Real.sqrt h) ^ (p : ℝ))
      = (32 * C) ^ (p : ℝ) * h ^ ((p : ℝ) / 8) := by
  have e1 : (h ^ (-(3 / 8 : ℝ))) ^ (p : ℝ) * (h ^ (1 / 2 : ℝ)) ^ (p : ℝ) = h ^ ((p : ℝ) / 8) := by
    rw [← Real.rpow_mul hh.le, ← Real.rpow_mul hh.le, ← Real.rpow_add hh]
    ring_nf
  rw [Real.sqrt_eq_rpow, Real.mul_rpow (by norm_num) (by positivity), Real.mul_rpow hC (by positivity),
    show (32 : ℝ) * C = 2 * 16 * C by norm_num, Real.mul_rpow (by norm_num) hC, Real.mul_rpow (by norm_num) (by norm_num),
    Real.rpow_sub_one (by norm_num : (2 : ℝ) ≠ 0)]
  linear_combination (2 : ℝ) ^ (p : ℝ) * 16 ^ (p : ℝ) * C ^ (p : ℝ) * e1

/-- The weighted sum of the energy moments: Σ_I Σ_j 2^(p-1) chainC^p · 2 (C √h)^p ≤ (300 C)^p. -/
lemma chain_sum_le (hn : 0 < n) (hp : 33 * n ≤ p) {C : ℝ} (hC : 0 ≤ C) (r : ℕ) :
    ∑ I : DyIdx r, ∑' j, 2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ)
      * (2 * (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ)) ≤ (300 * C) ^ (p : ℝ) := by
  have hp16 : (16 : ℝ) ≤ p := by
    have : (33 * n : ℝ) ≤ p := by exact_mod_cast hp
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hρ0 : 0 ≤ chainRho n p := chainRho_nonneg
  have hρ1 := chainRho_lt_one hn hp
  have hρ : (1 - chainRho n p)⁻¹ ≤ 32 := by
    rw [inv_le_comm₀ (by linarith) (by norm_num)]
    have h1 := chainRho_le hn hp
    have h2 : (2 : ℝ) ^ (-(1 / 16 : ℝ)) ≤ 31 / 32 := by
      rw [Real.rpow_neg (by norm_num), inv_le_comm₀ (by positivity) (by norm_num),
        show (1 / 16 : ℝ) = 16⁻¹ by norm_num, Real.le_rpow_inv_iff_of_pos (by norm_num) (by norm_num) (by norm_num)]
      norm_num
    linarith
  have hs : ∀ s : ℕ, s ≤ r → ∑' j, 2 ^ ((p : ℝ) - 1) * chainC n p r s j ^ (p : ℝ)
      * (2 * (C * Real.sqrt (Sewing.hl r s)) ^ (p : ℝ)) ≤ 32 * (32 * C) ^ (p : ℝ) * Sewing.hl r s ^ 2 := by
    intro s hsr
    have hh := hl_pos r s
    have hh1 : Sewing.hl r s ≤ 1 := by
      unfold Sewing.hl
      rw [div_le_one (by positivity)]
      exact pow_le_pow_right₀ (by norm_num) hsr
    simp_rw [chainC_rpow]
    rw [show (fun j => 2 ^ ((p : ℝ) - 1) * ((16 * Sewing.hl r s ^ (-(3 / 8 : ℝ))) ^ (p : ℝ) * chainRho n p ^ j)
        * (2 * (C * Real.sqrt (Sewing.hl r s)) ^ (p : ℝ))) = fun j => (2 ^ ((p : ℝ) - 1)
          * (16 * Sewing.hl r s ^ (-(3 / 8 : ℝ))) ^ (p : ℝ) * (2 * (C * Real.sqrt (Sewing.hl r s)) ^ (p : ℝ)))
          * chainRho n p ^ j from funext fun j => by ring, tsum_mul_left, tsum_geometric_of_lt_one hρ0 hρ1,
      chain_pow_eq hh hC]
    have hpow : Sewing.hl r s ^ ((p : ℝ) / 8) ≤ Sewing.hl r s ^ 2 := by
      rw [← Real.rpow_two]
      exact Real.rpow_le_rpow_of_exponent_ge hh hh1 (by linarith)
    calc (32 * C) ^ (p : ℝ) * Sewing.hl r s ^ ((p : ℝ) / 8) * (1 - chainRho n p)⁻¹
        ≤ (32 * C) ^ (p : ℝ) * Sewing.hl r s ^ 2 * 32 := by gcongr
      _ = _ := by ring
  have hsum : ∑ s : Fin (r + 1), (2 : ℝ) ^ (r - (s : ℕ)) * Sewing.hl r s ^ 2 ≤ 2 := by
    have h : ∀ s : Fin (r + 1), (2 : ℝ) ^ (r - (s : ℕ)) * Sewing.hl r s ^ 2 = 2 ^ (s : ℕ) / 2 ^ r := fun s => by
      have hsr : (s : ℕ) ≤ r := Nat.lt_succ_iff.1 s.2
      have e : (2 : ℝ) ^ (r - (s : ℕ)) * 2 ^ (s : ℕ) = 2 ^ r := by rw [← pow_add, Nat.sub_add_cancel hsr]
      calc (2 : ℝ) ^ (r - (s : ℕ)) * Sewing.hl r s ^ 2
          = (2 ^ (r - (s : ℕ)) * 2 ^ (s : ℕ)) * 2 ^ (s : ℕ) / (2 ^ r * 2 ^ r) := by
            rw [Sewing.hl]
            ring
        _ = _ := by
            rw [e]
            field_simp
    simp_rw [h, ← Finset.sum_div]
    rw [Fin.sum_univ_eq_sum_range (fun s => (2 : ℝ) ^ s) (r + 1), geom_sum_eq (by norm_num),
      div_le_iff₀ (by positivity)]
    norm_num
    rw [pow_succ]
    linarith [pow_pos (by norm_num : (0 : ℝ) < 2) r]
  calc ∑ I : DyIdx r, ∑' j, 2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ)
        * (2 * (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ))
      ≤ ∑ I : DyIdx r, 32 * (32 * C) ^ (p : ℝ) * Sewing.hl r I.1 ^ 2 :=
        Finset.sum_le_sum fun I _ => hs I.1 (Nat.lt_succ_iff.1 I.1.2)
    _ = 32 * (32 * C) ^ (p : ℝ) * ∑ s : Fin (r + 1), (2 : ℝ) ^ (r - (s : ℕ)) * Sewing.hl r s ^ 2 := by
        rw [← Finset.mul_sum, Fintype.sum_sigma]
        simp
    _ ≤ 32 * (32 * C) ^ (p : ℝ) * 2 := by gcongr
    _ ≤ (300 * C) ^ (p : ℝ) := by
        have e : (300 * C) ^ (p : ℝ) = (75 / 8) ^ (p : ℝ) * (32 * C) ^ (p : ℝ) := by
          rw [← Real.mul_rpow (by norm_num) (by positivity)]
          ring_nf
        rw [e]
        have : (64 : ℝ) ≤ (75 / 8) ^ (p : ℝ) := by
          calc (64 : ℝ) ≤ (75 / 8) ^ (2 : ℝ) := by norm_num
            _ ≤ _ := Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)
        nlinarith [show 0 ≤ (32 * C) ^ (p : ℝ) by positivity]

/-- **B6' (exported)**: displacement moments `DyMom` at p ≥ 33 n and per-draw regularity give a measurable K ≥ 0 that
    is a `DyadicHolder` constant at every draw, with ‖K‖_p ≤ 300 C. K^p sums the ball energies over all dyadic
    intervals and radii 2^j with weights 2^(p-1) (16 h^(-3/8) 2^(j(2n/p - 1/16)))^p. -/
theorem dyadicHolder_of_moments [IsProbabilityMeasure μ] {r : ℕ} {C : ℝ} (hn : 0 < n) (hp : 33 * n ≤ p)
    (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (hC : 0 ≤ C) (hreg : DrawRegular F r) (hm : DyMom μ F r p C) :
    ∃ K : Ω → ℝ, Measurable K ∧ (∀ ω, 0 ≤ K ω) ∧ (∀ ω, Sewing.DyadicHolder (rmsSN n) (F ω) r (K ω)) ∧
      PBound μ p K (300 * C) := by
  have hp1 : 1 ≤ p := by omega
  have hp0 : (0 : ℝ) < p := by exact_mod_cast hp1
  have hKm := hreg.measurable_chainKp (p := p) hn
  refine ⟨fun ω => (chainKp p hn F r ω ^ (1 / p : ℝ)).toReal, (hKm.pow_const _).ennreal_toReal,
    fun ω => ENNReal.toReal_nonneg, chain_dyadicHolder hreg hn hp, ?_⟩
  refine PBound.of_lintegral (hKm.pow_const _).ennreal_toReal.aestronglyMeasurable (by positivity) hp1 ?_
  have hK : ∀ ω, ‖(chainKp p hn F r ω ^ (1 / p : ℝ)).toReal‖ₑ ^ (p : ℝ) = chainKp p hn F r ω := fun ω => by
    rw [Real.enorm_of_nonneg ENNReal.toReal_nonneg, ENNReal.ofReal_toReal (ENNReal.rpow_ne_top_of_nonneg
      (by positivity) (chainKp_ne_top hreg hn hp ω)), ← ENNReal.rpow_mul, one_div_mul_cancel hp0.ne',
      ENNReal.rpow_one]
  simp_rw [hK]
  have hmeas : ∀ (I : DyIdx r) j, Measurable fun ω => eVal p hn F I j ω + eInc p hn F I j ω := fun I j =>
    (hreg.measurable_eVal hn I j).add (hreg.measurable_eInc hn I j)
  have hW : ∀ (I : DyIdx r) j, 0 ≤ 2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ) := fun I j => by
    unfold chainC Sewing.hl
    positivity
  unfold chainKp
  rw [lintegral_finsetSum _ fun I _ => Measurable.tsum fun j => (hmeas I j).const_mul _]
  calc ∑ I : DyIdx r, ∫⁻ ω, ∑' j, ENNReal.ofReal (2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ))
        * (eVal p hn F I j ω + eInc p hn F I j ω) ∂μ
      ≤ ∑ I : DyIdx r, ∑' j, ENNReal.ofReal (2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ))
        * (2 * ENNReal.ofReal (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ)) := Finset.sum_le_sum fun I _ => by
        rw [lintegral_tsum fun j => ((hmeas I j).const_mul _).aemeasurable]
        refine ENNReal.tsum_le_tsum fun j => ?_
        rw [lintegral_const_mul _ (hmeas I j), lintegral_add_left (hreg.measurable_eVal hn I j), two_mul]
        gcongr
        exacts [lintegral_eVal_le hreg hm hn hp1 I j, lintegral_eInc_le hreg hm hC hn hp1 I j]
    _ = ENNReal.ofReal (∑ I : DyIdx r, ∑' j, 2 ^ ((p : ℝ) - 1) * chainC n p r I.1 j ^ (p : ℝ)
        * (2 * (C * Real.sqrt (Sewing.hl r I.1)) ^ (p : ℝ))) := by
        rw [ENNReal.ofReal_sum_of_nonneg fun I _ => tsum_nonneg fun j => mul_nonneg (hW I j) (by positivity)]
        refine Finset.sum_congr rfl fun I _ => ?_
        rw [ENNReal.ofReal_tsum_of_nonneg (fun j => mul_nonneg (hW I j) (by positivity))
          ((summable_chainW hn hp r I.1).mul_right _)]
        refine tsum_congr fun j => ?_
        rw [ENNReal.ofReal_mul (hW I j), ENNReal.ofReal_mul (p := 2) (by norm_num), ENNReal.ofReal_ofNat,
          ENNReal.ofReal_rpow_of_nonneg (by positivity) hp0.le]
    _ ≤ ENNReal.ofReal ((300 * C) ^ (p : ℝ)) := ENNReal.ofReal_le_ofReal (chain_sum_le hn hp hC r)
    _ = _ := (ENNReal.ofReal_rpow_of_nonneg (by positivity) hp0.le).symm

end Chain

end TensorEngine.Rules.TrainedDeep
