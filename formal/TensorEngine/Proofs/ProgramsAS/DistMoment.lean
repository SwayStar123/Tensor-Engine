/- Gaussian moments of the distance to a set of probability at least ½ (P68 (26)–(27)), dimension-free: the distance
   is 1-Lipschitz, so its centred moments obey the Gaussian Lipschitz moment bound; it vanishes on the set, so its
   mean is at most √2 (Poincaré); then Minkowski. -/
import TensorEngine.Proofs.Poincare.StdGaussian

open MeasureTheory ProbabilityTheory Metric

noncomputable section

namespace TensorEngine.ProgramsAS

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {A : Set E}

/-- The mean distance to a set of probability at least ½ is at most √2. -/
lemma integral_infDist_le_sqrt_two (hA : 1 / 2 ≤ (stdGaussian E).real A) :
    ∫ x, infDist x A ∂stdGaussian E ≤ √2 := by
  set μ := stdGaussian E
  set m := ∫ x, infDist x A ∂μ
  have hd : LipschitzWith 1 (infDist · A) := lipschitz_infDist_pt A
  set Z := {x | infDist x A = 0}
  have hZ : MeasurableSet Z := (continuous_infDist_pt A).measurable (measurableSet_singleton 0)
  have hAZ : μ.real A ≤ μ.real Z := measureReal_mono fun x hx => infDist_zero_of_mem hx
  have hle : ∀ x, Z.indicator (fun _ => m ^ 2) x ≤ (infDist x A - m) ^ 2 := fun x => by
    by_cases hx : x ∈ Z
    · rw [Set.indicator_of_mem hx, show infDist x A = 0 from hx]
      ring_nf
      rfl
    · rw [Set.indicator_of_notMem hx]
      positivity
  have hvar : ∫ x, (infDist x A - m) ^ 2 ∂μ ≤ 1 := by
    simpa using Poincare.integral_centered_pow_le_of_lipschitzWith hd 1 le_rfl
  have hZm : m ^ 2 * μ.real Z ≤ 1 := by
    refine le_trans ?_ hvar
    rw [mul_comm, ← smul_eq_mul, ← integral_indicator_const _ hZ]
    exact integral_mono ((integrable_const _).indicator hZ)
      (by simpa [sq_abs] using Poincare.integrable_abs_pow hd m 2) hle
  refine Real.le_sqrt_of_sq_le ?_
  nlinarith [sq_nonneg m]

/-- **Distance moments** (P68 (26), constant `(k + √2)^(2k)` in place of `4^k (k!)²`): for `A` of standard Gaussian
probability at least ½, `E d_A^(2k) ≤ (k + √2)^(2k)`, in every dimension. -/
theorem integral_infDist_pow_le (hA : 1 / 2 ≤ (stdGaussian E).real A) (k : ℕ) :
    ∫ x, infDist x A ^ (2 * k) ∂stdGaussian E ≤ (k + √2) ^ (2 * k) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  set m := ∫ x, infDist x A ∂stdGaussian E
  have hd : LipschitzWith 1 (infDist · A) := lipschitz_infDist_pt A
  have hm := integral_infDist_le_sqrt_two hA
  refine Poincare.integral_le_add_pow (Y := fun x => infDist x A - m) (by positivity) (fun _ => by positivity) k hk
    (Poincare.integrable_abs_pow hd m _) ?_ (fun x => pow_nonneg infDist_nonneg _) fun x => ?_
  · simpa [(even_two_mul k).pow_abs] using Poincare.integral_centered_pow_le_of_lipschitzWith hd k hk
  · refine pow_le_pow_left₀ infDist_nonneg ?_ _
    linarith [le_abs_self (infDist x A - m)]

/-- **Distance tail** (P68 (27)): `P(d_A ≥ r) ≤ (k + √2)^(2k) / r^(2k)`. -/
theorem measureReal_le_infDist_le (hA : 1 / 2 ≤ (stdGaussian E).real A) (k : ℕ) {r : ℝ} (hr : 0 < r) :
    (stdGaussian E).real {x | r ≤ infDist x A} ≤ (k + √2) ^ (2 * k) / r ^ (2 * k) := by
  have hd : LipschitzWith 1 (infDist · A) := lipschitz_infDist_pt A
  have hi : Integrable (fun x => infDist x A ^ (2 * k)) (stdGaussian E) := by
    simpa [abs_of_nonneg infDist_nonneg] using Poincare.integrable_abs_pow hd 0 (2 * k)
  have hM := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun x => pow_nonneg infDist_nonneg _)
    hi (r ^ (2 * k))
  rw [le_div_iff₀' (by positivity)]
  refine le_trans (mul_le_mul_of_nonneg_left (measureReal_mono fun x hx => ?_) (by positivity))
    (hM.trans (integral_infDist_pow_le hA k))
  exact pow_le_pow_left₀ hr.le hx _

end TensorEngine.ProgramsAS
