/- Gaussian Poincare and moment bounds for Lipschitz functions under Mathlib's `stdGaussian E`, transported from
   the product law along the standard orthonormal basis; the restricted-event moment bound; the linear witness. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Poincare.Moments

open MeasureTheory ProbabilityTheory Module
open scoped NNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Poincare

open Programs (stdPi)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {K : ℝ≥0} {f : E → ℝ}

/-- The point of `E` with coordinates `x` in the standard orthonormal basis; `stdGaussian E` is `stdPi` mapped
by it. -/
def stdGaussianCoords (x : Fin (finrank ℝ E) → ℝ) : E := ∑ i, x i • stdOrthonormalBasis ℝ E i

lemma measurable_stdGaussianCoords : Measurable (stdGaussianCoords (E := E)) := by
  unfold stdGaussianCoords
  fun_prop

lemma integral_stdGaussian {g : E → ℝ} (hg : Continuous g) :
    ∫ x, g x ∂stdGaussian E = ∫ x, g (stdGaussianCoords x) ∂stdPi (finrank ℝ E) :=
  integral_map measurable_stdGaussianCoords.aemeasurable hg.aestronglyMeasurable

omit [MeasurableSpace E] [BorelSpace E] in
/-- A `K`-Lipschitz function of `E` is Euclidean `K`-Lipschitz in orthonormal coordinates. -/
lemma euclLip_comp (hf : LipschitzWith K f) : EuclLip K (f ∘ stdGaussianCoords) := by
  intro x y
  have hn : ‖stdGaussianCoords x - stdGaussianCoords y‖ ^ 2 = ∑ i, (x i - y i) ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, stdGaussianCoords, stdGaussianCoords, ← Finset.sum_sub_distrib]
    simp_rw [← sub_smul]
    rw [(stdOrthonormalBasis ℝ E).orthonormal.inner_sum]
    simp [sq]
  rw [← Real.dist_eq, ← hn, Real.sqrt_sq (norm_nonneg _), ← dist_eq_norm]
  exact hf.dist_le_mul _ _

/-- **Gaussian moment bound** for Lipschitz `f` under `stdGaussian E`: `‖f - E f‖_{2r} ≤ r K`. -/
theorem integral_centered_pow_le_of_lipschitzWith (hf : LipschitzWith K f) (r : ℕ) (hr : 1 ≤ r) :
    ∫ x, (f x - ∫ y, f y ∂stdGaussian E) ^ (2 * r) ∂stdGaussian E ≤ (r * K) ^ (2 * r) := by
  rw [integral_stdGaussian hf.continuous,
    integral_stdGaussian (g := fun x => (f x - ∫ y, f (stdGaussianCoords y) ∂stdPi (finrank ℝ E)) ^ (2 * r))
      ((hf.continuous.sub continuous_const).pow _)]
  exact gaussian_lipschitz_moment (euclLip_comp hf) r hr

/-- **Gaussian Poincare inequality** for Lipschitz `f` under `stdGaussian E`. -/
theorem variance_le_of_lipschitzWith (hf : LipschitzWith K f) : Var[f; stdGaussian E] ≤ K ^ 2 := by
  rw [variance_eq_integral hf.continuous.aemeasurable]
  simpa using integral_centered_pow_le_of_lipschitzWith hf 1 le_rfl

/-- Absolute moments of a Lipschitz function are integrable under `stdGaussian E`. -/
lemma integrable_abs_pow (hf : LipschitzWith K f) (c : ℝ) (k : ℕ) :
    Integrable (fun x => |f x - c| ^ k) (stdGaussian E) :=
  (integrable_map_measure ((hf.continuous.sub continuous_const).abs.pow k).aestronglyMeasurable
    measurable_stdGaussianCoords.aemeasurable).2 ((euclLip_comp hf).integrable_abs_pow c k)

/-- `E g ≤ (A + c)^(2r)` for `0 ≤ g ≤ (|Y| + c)^(2r)` and `E |Y|^(2r) ≤ A^(2r)`, by `pow_add_le` at `c / A`. -/
lemma integral_le_add_pow {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {Y g : Ω → ℝ} {A c : ℝ} (hc : 0 ≤ c) (hA : 0 < c → 0 < A) (r : ℕ) (hr : 1 ≤ r)
    (hi : Integrable (fun x => |Y x| ^ (2 * r)) μ) (hY : ∫ x, |Y x| ^ (2 * r) ∂μ ≤ A ^ (2 * r))
    (hg0 : ∀ x, 0 ≤ g x) (hg : ∀ x, g x ≤ (|Y x| + c) ^ (2 * r)) : ∫ x, g x ∂μ ≤ (A + c) ^ (2 * r) := by
  rcases hc.eq_or_lt with rfl | hc
  · simpa using (integral_mono_of_nonneg (Filter.Eventually.of_forall hg0) hi
      (Filter.Eventually.of_forall fun x => by simpa using hg x)).trans hY
  have hA := hA hc
  obtain ⟨m, hm⟩ : ∃ m, 2 * r = m + 1 := ⟨2 * r - 1, by omega⟩
  have hη : 0 < c / A := div_pos hc hA
  rw [hm] at hi hY hg ⊢
  have hb : ∫ x, ((1 + c / A) ^ m * |Y x| ^ (m + 1) + (1 + 1 / (c / A)) ^ m * c ^ (m + 1)) ∂μ ≤
      (1 + c / A) ^ m * A ^ (m + 1) + (1 + 1 / (c / A)) ^ m * c ^ (m + 1) := by
    rw [integral_add (hi.const_mul _) (integrable_const _), integral_const_mul]
    simp only [integral_const, probReal_univ, one_smul]
    gcongr
  have e1 : (1 + c / A) ^ m * A ^ (m + 1) = (A + c) ^ m * A := by
    rw [show 1 + c / A = (A + c) / A by field_simp, div_pow, pow_succ]
    field_simp
  have e2 : (1 + 1 / (c / A)) ^ m * c ^ (m + 1) = (A + c) ^ m * c := by
    rw [show 1 + 1 / (c / A) = (A + c) / c by field_simp; ring, div_pow, pow_succ]
    field_simp
  refine (integral_mono_of_nonneg (Filter.Eventually.of_forall hg0) ((hi.const_mul _).add (integrable_const _))
    (Filter.Eventually.of_forall fun x => (hg x).trans (pow_add_le (abs_nonneg _) hc.le hη m))).trans
    (hb.trans_eq ?_)
  rw [e1, e2, pow_succ]
  ring

/-- **Restricted-event moment bound**: centred at its conditional mean on `S`, a function `K`-Lipschitz on `S` has
`‖1_S (f - E[f | S])‖_{2r} ≤ (r + P(S)^(-1/2)) K` under `stdGaussian E` (trivially when `P(S) = 0`). -/
theorem integral_indicator_centered_pow_le_of_lipschitzOnWith {S : Set E} (hS : MeasurableSet S)
    (hf : LipschitzOnWith K f S) (r : ℕ) (hr : 1 ≤ r) :
    ∫ x, (S.indicator (fun x => f x - ∫ y, f y ∂(stdGaussian E)[|S]) x) ^ (2 * r) ∂stdGaussian E ≤
      ((r + 1 / Real.sqrt ((stdGaussian E).real S)) * K) ^ (2 * r) := by
  set μ := stdGaussian E
  rcases (zero_le : 0 ≤ μ S).eq_or_lt with h0 | hS0
  · rw [integral_eq_zero_of_ae ((measure_eq_zero_iff_ae_notMem.1 h0.symm).mono fun x hx => by
      simp [Set.indicator_of_notMem hx, show 2 * r ≠ 0 by omega])]
    exact (even_two_mul r).pow_nonneg _
  set P := μ.real S
  have hP : 0 < P := ENNReal.toReal_pos hS0.ne' (measure_ne_top μ S)
  obtain ⟨F, hF, hfF⟩ := hf.extend_real
  set a := ∫ y, F y ∂μ
  set m := ∫ y, f y ∂μ[|S]
  have : IsProbabilityMeasure μ[|S] := cond_isProbabilityMeasure hS0.ne'
  have hmF : m = ∫ y, F y ∂μ[|S] :=
    integral_congr_ae ((ae_cond_mem hS).mono fun x hx => hfF hx)
  have hY2 : Integrable (fun x => (F x - a) ^ 2) μ := by
    simpa [sq_abs] using integrable_abs_pow hF a 2
  have hYν : MemLp (fun x => F x - a) 2 μ[|S] := by
    refine (memLp_two_iff_integrable_sq (hF.continuous.sub continuous_const).aestronglyMeasurable).2 ?_
    exact (hY2.restrict.smul_measure (ENNReal.inv_ne_top.2 hS0.ne'))
  have hint : ∫ x, (F x - a) ∂μ[|S] = m - a := by
    rw [integral_sub (f := F) (g := fun _ => a) (((hYν.integrable one_le_two).add (integrable_const a)).congr
      (Filter.Eventually.of_forall fun x => sub_add_cancel (F x) a)) (integrable_const a), hmF]
    simp
  have hsq : ∫ x, (F x - a) ^ 2 ∂μ[|S] ≤ K ^ 2 / P := by
    rw [ProbabilityTheory.cond, integral_smul_measure, ENNReal.toReal_inv, smul_eq_mul, inv_mul_eq_div,
      ← measureReal_def]
    gcongr
    refine (setIntegral_le_integral hY2 (Filter.Eventually.of_forall fun x => sq_nonneg _)).trans ?_
    simpa using integral_centered_pow_le_of_lipschitzWith hF 1 le_rfl
  set c := (K : ℝ) / Real.sqrt P
  have hc : |m - a| ≤ c := by
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    rw [← hint, div_pow, Real.sq_sqrt hP.le]
    exact (L2.sq_integral_le hYν).trans hsq
  have hpt : ∀ x, (S.indicator (fun x => f x - m) x) ^ (2 * r) ≤ (|F x - a| + c) ^ (2 * r) := by
    intro x
    by_cases hx : x ∈ S
    · rw [Set.indicator_of_mem hx, hfF hx, ← (even_two_mul r).pow_abs]
      refine pow_le_pow_left₀ (abs_nonneg _) ?_ _
      calc |F x - m| = |(F x - a) - (m - a)| := by congr 1; ring
        _ ≤ |F x - a| + |m - a| := abs_sub _ _
        _ ≤ _ := by gcongr
    · rw [Set.indicator_of_notMem hx, zero_pow (by omega)]
      positivity
  have hrhs : ((r + 1 / Real.sqrt P) * K) ^ (2 * r) = (r * K + c) ^ (2 * r) := by
    congr 1
    ring
  rw [hrhs]
  refine integral_le_add_pow (by positivity) (fun h => ?_) r hr (integrable_abs_pow hF a _) ?_
    (fun x => (even_two_mul r).pow_nonneg _) hpt
  · have hK : (0 : ℝ) < K := by
      by_contra hK
      simp [c, le_antisymm (not_lt.1 hK) K.2] at h
    positivity
  · simpa [(even_two_mul r).pow_abs] using integral_centered_pow_le_of_lipschitzWith hF r hr

/-- The Poincare bound is attained: for a unit vector `e`, `K ⟪e, x⟫` is `K`-Lipschitz with variance `K²`. -/
theorem lipschitzWith_inner_variance_eq {e : E} (he : ‖e‖ = 1) (K : ℝ≥0) :
    LipschitzWith K (fun x => K * ⟪e, x⟫) ∧ Var[fun x => K * ⟪e, x⟫; stdGaussian E] = K ^ 2 := by
  refine ⟨LipschitzWith.of_dist_le_mul fun x y => ?_, ?_⟩
  · rw [Real.dist_eq, ← mul_sub, ← inner_sub_right, abs_mul, NNReal.abs_eq, dist_eq_norm]
    gcongr
    simpa [he] using abs_real_inner_le_norm e (x - y)
  · rw [variance_const_mul, show inner ℝ e = ⇑(innerSL ℝ e) from rfl,
      variance_dual_stdGaussian, innerSL_apply_norm, he]
    simp

end TensorEngine.Poincare
