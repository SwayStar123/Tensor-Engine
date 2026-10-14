/- A walk on the unit sphere with ANY (e.g. momentum-correlated) tangent directions: x_{k+1} = cos(e_k) x_k + sin(e_k) n_k,
   ‖x_0‖ = 1, ‖n_k‖ = 1, n_k ⊥ x_k. With the flat displacement a = Σ_{k<T} e_k n_k:

   * ‖x_k‖ = 1 and ⟨x_T, x_0⟩ = 1 - ‖x_T - x_0‖²/2 (exact);
   * for |e_k| ≤ 1: |⟨x_T, x_0⟩ - (1 - ‖a‖²/2)| ≤ E₂ (2 ‖a‖ + E₂) / 2, E₂ = Σ_k e_k² (deterministic, per path);
   * ‖a‖² = Σ_i Σ_j e_i e_j ⟨n_i, n_j⟩;
   * in expectation: |E cos θ_T - (1 - ½ Σ_ij e_i e_j E⟨n_i, n_j⟩)| ≤ E₂ (2 √(Σ_ij e_i e_j E⟨n_i, n_j⟩) + E₂) / 2.
   With e_k = e and E⟨n_i, n_j⟩ = β^|i-j| the main term is 1 - e² S(T)/2, S(T) = Σ_ij β^|i-j| (`momentum_walk_variance`),
   and |exp(-u) - (1 - u)| ≤ u²/2 (u ≥ 0) compares it with torch_optim's exp(-Θ²/2), Θ² = e² S(T). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Probability.Moments.Variance
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Function.SpecialFunctions.Inner
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Measurability

open MeasureTheory ProbabilityTheory Real

namespace TensorEngine.Sched3

section Det

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

lemma sphere_norm (e : ℕ → ℝ) (x n : ℕ → V) (hx0 : ‖x 0‖ = 1) (hn : ∀ k, ‖n k‖ = 1)
    (horth : ∀ k, inner ℝ (x k) (n k) = 0) (hrec : ∀ k, x (k + 1) = cos (e k) • x k + sin (e k) • n k) :
    ∀ k, ‖x k‖ = 1 := by
  intro k
  induction k with
  | zero => exact hx0
  | succ k ih =>
    have h2 : ‖x (k + 1)‖ ^ 2 = 1 := by
      rw [hrec k, norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right, horth k, ih, hn k]
      simp only [Real.norm_eq_abs, mul_one, mul_zero, conj_trivial]
      rw [sq_abs, sq_abs]
      linarith [cos_sq_add_sin_sq (e k)]
    have h0 : 0 ≤ ‖x (k + 1)‖ := norm_nonneg _
    nlinarith [h2]

lemma cos_chord (a b : V) (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) : inner ℝ a b = 1 - ‖a - b‖ ^ 2 / 2 := by
  rw [norm_sub_sq_real, ha, hb]; ring

/-- One step's deviation from the flat tangent step: ‖(x_{k+1} - x_k) - e_k n_k‖ ≤ e_k² for |e_k| ≤ 1. -/
lemma step_dev (e : ℝ) (he : |e| ≤ 1) (xk nk : V) (hx : ‖xk‖ = 1) (hn : ‖nk‖ = 1) (horth : inner ℝ xk nk = 0) :
    ‖(cos e • xk + sin e • nk - xk) - e • nk‖ ≤ e ^ 2 := by
  have hv : cos e • xk + sin e • nk - xk - e • nk = (cos e - 1) • xk + (sin e - e) • nk := by
    rw [sub_smul, sub_smul, one_smul]; abel
  rw [hv]
  have hsq : ‖(cos e - 1) • xk + (sin e - e) • nk‖ ^ 2 = (cos e - 1) ^ 2 + (sin e - e) ^ 2 := by
    rw [norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right, horth, hx, hn]
    simp only [Real.norm_eq_abs, mul_one, mul_zero, conj_trivial, sq_abs]
    ring
  have hc1 : 1 - e ^ 2 / 2 ≤ cos e := one_sub_sq_div_two_le_cos
  have hc2 : cos e ≤ 1 := cos_le_one e
  have hs : |e - sin e| ≤ |e| ^ 3 / 6 := abs_sub_sin_le e
  have he2 : e ^ 2 ≤ 1 := by nlinarith [abs_nonneg e, sq_abs e]
  have hcs : (cos e - 1) ^ 2 ≤ (e ^ 2 / 2) ^ 2 := by nlinarith
  have hss : (sin e - e) ^ 2 ≤ (|e| ^ 3 / 6) ^ 2 := by
    rw [← sq_abs, abs_sub_comm]; exact pow_le_pow_left₀ (abs_nonneg _) hs 2
  have h6 : (|e| ^ 3 / 6) ^ 2 = e ^ 6 / 36 := by
    rw [div_pow, ← pow_mul, show 3 * 2 = 6 from rfl, pow_abs, abs_of_nonneg (by positivity)]; ring
  have hle : ‖(cos e - 1) • xk + (sin e - e) • nk‖ ^ 2 ≤ (e ^ 2) ^ 2 := by
    rw [hsq]
    have : e ^ 6 ≤ e ^ 4 := by
      have : e ^ 6 = e ^ 4 * e ^ 2 := by ring
      rw [this]; nlinarith [pow_nonneg (sq_nonneg e) 2]
    nlinarith
  exact (pow_le_pow_iff_left₀ (norm_nonneg _) (sq_nonneg e) two_ne_zero).mp hle

/-- Deterministic second-order form of the cosine. -/
theorem sphere_cos_second_order (T : ℕ) (e : ℕ → ℝ) (x n : ℕ → V) (hx0 : ‖x 0‖ = 1) (hn : ∀ k, ‖n k‖ = 1)
    (horth : ∀ k, inner ℝ (x k) (n k) = 0) (hrec : ∀ k, x (k + 1) = cos (e k) • x k + sin (e k) • n k)
    (he : ∀ k, k < T → |e k| ≤ 1) :
    |inner ℝ (x T) (x 0) - (1 - ‖∑ k ∈ Finset.range T, e k • n k‖ ^ 2 / 2)|
      ≤ (∑ k ∈ Finset.range T, e k ^ 2)
          * (2 * ‖∑ k ∈ Finset.range T, e k • n k‖ + ∑ k ∈ Finset.range T, e k ^ 2) / 2 := by
  have hxn := sphere_norm e x n hx0 hn horth hrec
  set a := ∑ k ∈ Finset.range T, e k • n k
  set E2 := ∑ k ∈ Finset.range T, e k ^ 2
  have hb : x T - x 0 = ∑ k ∈ Finset.range T, (x (k + 1) - x k) := (Finset.sum_range_sub x T).symm
  have hdev : ‖(x T - x 0) - a‖ ≤ E2 := by
    rw [hb, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun k hk => ?_)
    rw [hrec k]
    exact step_dev (e k) (he k (Finset.mem_range.mp hk)) (x k) (n k) (hxn k) (hn k) (horth k)
  have hc := cos_chord (x T) (x 0) (hxn T) hx0
  rw [hc]
  set b := x T - x 0
  have h1 : ‖b‖ ≤ ‖a‖ + E2 := by
    have := norm_le_insert' b a
    calc ‖b‖ = ‖a + (b - a)‖ := by rw [add_sub_cancel]
      _ ≤ ‖a‖ + ‖b - a‖ := norm_add_le _ _
      _ ≤ ‖a‖ + E2 := by linarith
  have h2 : ‖a‖ ≤ ‖b‖ + E2 := by
    calc ‖a‖ = ‖b - (b - a)‖ := by rw [sub_sub_cancel]
      _ ≤ ‖b‖ + ‖b - a‖ := norm_sub_le _ _
      _ ≤ ‖b‖ + E2 := by linarith
  have hE2 : 0 ≤ E2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hdiff : |‖b‖ ^ 2 - ‖a‖ ^ 2| ≤ E2 * (2 * ‖a‖ + E2) := by
    have e1 : ‖b‖ ^ 2 - ‖a‖ ^ 2 = (‖b‖ - ‖a‖) * (‖b‖ + ‖a‖) := by ring
    rw [e1, abs_mul]
    have hab : |‖b‖ - ‖a‖| ≤ E2 := abs_sub_le_iff.mpr ⟨by linarith, by linarith⟩
    have hs : |‖b‖ + ‖a‖| ≤ 2 * ‖a‖ + E2 := by
      rw [abs_of_nonneg (by positivity)]; linarith
    exact mul_le_mul hab hs (abs_nonneg _) hE2
  have : 1 - ‖b‖ ^ 2 / 2 - (1 - ‖a‖ ^ 2 / 2) = -((‖b‖ ^ 2 - ‖a‖ ^ 2) / 2) := by ring
  rw [this, abs_neg, abs_div, abs_two]
  linarith

lemma norm_combo_sq (T : ℕ) (e : ℕ → ℝ) (n : ℕ → V) :
    ‖∑ k ∈ Finset.range T, e k • n k‖ ^ 2
      = ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * inner ℝ (n i) (n j) := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [inner_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [inner_smul_left, inner_smul_right]
  simp only [conj_trivial]
  ring

end Det

/-- In expectation: |E cos θ_T - (1 - ½ Σ_ij e_i e_j E⟨n_i, n_j⟩)| ≤ E₂ (2 √(Σ_ij e_i e_j E⟨n_i, n_j⟩) + E₂) / 2. -/
theorem sphere_cos_expectation {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (D T : ℕ) (e : ℕ → ℝ) (x n : ℕ → Ω → EuclideanSpace ℝ (Fin D))
    (hxm : ∀ k, Measurable (x k)) (hnm : ∀ k, Measurable (n k))
    (hx0 : ∀ ω, ‖x 0 ω‖ = 1) (hn : ∀ k ω, ‖n k ω‖ = 1) (horth : ∀ k ω, inner ℝ (x k ω) (n k ω) = 0)
    (hrec : ∀ k ω, x (k + 1) ω = cos (e k) • x k ω + sin (e k) • n k ω) (he : ∀ k, k < T → |e k| ≤ 1) :
    |(∫ ω, inner ℝ (x T ω) (x 0 ω))
        - (1 - (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * ∫ ω, inner ℝ (n i ω) (n j ω)) / 2)|
      ≤ (∑ k ∈ Finset.range T, e k ^ 2)
          * (2 * Real.sqrt (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * ∫ ω, inner ℝ (n i ω) (n j ω))
              + ∑ k ∈ Finset.range T, e k ^ 2) / 2 := by
  set E2 := ∑ k ∈ Finset.range T, e k ^ 2
  have hE2 : 0 ≤ E2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  set A : Ω → EuclideanSpace ℝ (Fin D) := fun ω => ∑ k ∈ Finset.range T, e k • n k ω
  have hxn : ∀ ω k, ‖x k ω‖ = 1 := fun ω =>
    sphere_norm e (fun k => x k ω) (fun k => n k ω) (hx0 ω) (fun k => hn k ω) (fun k => horth k ω)
      (fun k => hrec k ω)
  -- measurability and bounds
  have hAm : Measurable A := Finset.measurable_sum _ fun k _ => (hnm k).const_smul (e k)
  have hf_m : Measurable (fun ω => inner ℝ (x T ω) (x 0 ω)) := (hxm T).inner (hxm 0)
  have hg_m : Measurable (fun ω => ‖A ω‖) := hAm.norm
  have hf_b : ∀ ω, |inner ℝ (x T ω) (x 0 ω)| ≤ 1 := fun ω => by
    have := abs_real_inner_le_norm (x T ω) (x 0 ω); rw [hxn ω T, hxn ω 0] at this; simpa using this
  set C := ∑ k ∈ Finset.range T, |e k|
  have hg_b : ∀ ω, ‖A ω‖ ≤ C := fun ω => by
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => ?_)
    rw [norm_smul, hn k ω, mul_one, Real.norm_eq_abs]
  have hf_int : Integrable (fun ω => inner ℝ (x T ω) (x 0 ω)) :=
    Integrable.of_bound (C := 1) hf_m.aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact hf_b ω)
  have hg_int : Integrable (fun ω => ‖A ω‖) :=
    Integrable.of_bound (C := C) hg_m.aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_norm]; exact hg_b ω)
  have hg2_int : Integrable (fun ω => ‖A ω‖ ^ 2) :=
    Integrable.of_bound (C := C ^ 2) (hg_m.pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
        exact pow_le_pow_left₀ (norm_nonneg _) (hg_b ω) 2)
  have hnn_int : ∀ i j, Integrable (fun ω => inner ℝ (n i ω) (n j ω)) := fun i j =>
    Integrable.of_bound (C := 1) ((hnm i).inner (hnm j)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs]
        have := abs_real_inner_le_norm (n i ω) (n j ω); rw [hn i ω, hn j ω] at this; simpa using this)
  -- E‖A‖² = Σ_ij e_i e_j E⟨n_i, n_j⟩
  have hEA2 : ∫ ω, ‖A ω‖ ^ 2
      = ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * ∫ ω, inner ℝ (n i ω) (n j ω) := by
    simp_rw [A, norm_combo_sq]
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hnn_int i j).const_mul _]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun j _ => (hnn_int i j).const_mul _]
    exact Finset.sum_congr rfl fun j _ => integral_const_mul _ _
  -- E‖A‖ ≤ √(E‖A‖²)
  have hJ : ∫ ω, ‖A ω‖ ≤ Real.sqrt (∫ ω, ‖A ω‖ ^ 2) := by
    have hL2 : MemLp (fun ω => ‖A ω‖) 2 :=
      (memLp_two_iff_integrable_sq hg_m.aestronglyMeasurable).mpr hg2_int
    have hv := ProbabilityTheory.variance_eq_sub hL2
    have h0 := ProbabilityTheory.variance_nonneg (fun ω => ‖A ω‖) volume
    rw [hv] at h0
    simp only [Pi.pow_apply] at h0
    apply Real.le_sqrt_of_sq_le
    linarith
  -- pointwise deterministic bound, integrated
  have hpt : ∀ ω, |inner ℝ (x T ω) (x 0 ω) - (1 - ‖A ω‖ ^ 2 / 2)| ≤ E2 * (2 * ‖A ω‖ + E2) / 2 := fun ω =>
    sphere_cos_second_order T e (fun k => x k ω) (fun k => n k ω) (hx0 ω) (fun k => hn k ω)
      (fun k => horth k ω) (fun k => hrec k ω) he
  have hdiff_int : Integrable (fun ω => inner ℝ (x T ω) (x 0 ω) - (1 - ‖A ω‖ ^ 2 / 2)) :=
    hf_int.sub ((integrable_const 1).sub (hg2_int.div_const 2))
  have hrhs_int : Integrable (fun ω => E2 * (2 * ‖A ω‖ + E2) / 2) :=
    (((hg_int.const_mul 2).add (integrable_const E2)).const_mul E2).div_const 2
  have hK : Integrable (fun ω => 1 - ‖A ω‖ ^ 2 / 2) := (integrable_const 1).sub (hg2_int.div_const 2)
  have hK2 : Integrable (fun ω => ‖A ω‖ ^ 2 / 2) := hg2_int.div_const 2
  have hI : ∫ ω, (inner ℝ (x T ω) (x 0 ω) - (1 - ‖A ω‖ ^ 2 / 2))
      = (∫ ω, inner ℝ (x T ω) (x 0 ω)) - (1 - (∫ ω, ‖A ω‖ ^ 2) / 2) := by
    rw [integral_sub hf_int hK, integral_sub (integrable_const 1) hK2, integral_div]
    simp
  have hL : Integrable (fun ω => 2 * ‖A ω‖) := hg_int.const_mul 2
  have hR : ∫ ω, E2 * (2 * ‖A ω‖ + E2) / 2 = E2 * (2 * (∫ ω, ‖A ω‖) + E2) / 2 := by
    rw [integral_div, integral_const_mul, integral_add hL (integrable_const E2), integral_const_mul]
    simp
  have habs : |∫ ω, (inner ℝ (x T ω) (x 0 ω) - (1 - ‖A ω‖ ^ 2 / 2))|
      ≤ ∫ ω, E2 * (2 * ‖A ω‖ + E2) / 2 := by
    refine (abs_integral_le_integral_abs).trans (integral_mono hdiff_int.abs hrhs_int hpt)
  rw [hI, hR, hEA2] at habs
  rw [hEA2] at hJ
  refine habs.trans ?_
  have := mul_le_mul_of_nonneg_left (by linarith : 2 * (∫ ω, ‖A ω‖) + E2
    ≤ 2 * Real.sqrt (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e i * e j * ∫ ω, inner ℝ (n i ω) (n j ω)) + E2) hE2
  linarith

/-- |exp(-u) - (1 - u)| ≤ u²/2 for u ≥ 0. -/
lemma exp_neg_sub_linear (u : ℝ) (hu : 0 ≤ u) : |exp (-u) - (1 - u)| ≤ u ^ 2 / 2 := by
  have h1 : 1 - u ≤ exp (-u) := by have := Real.add_one_le_exp (-u); linarith
  have h2 : exp (-u) ≤ 1 - u + u ^ 2 / 2 := by
    have h := Real.quadratic_le_exp_of_nonneg hu
    rw [Real.exp_neg, inv_eq_one_div, div_le_iff₀ (exp_pos u)]
    have : 1 ≤ (1 - u + u ^ 2 / 2) * (1 + u + u ^ 2 / 2) := by nlinarith [sq_nonneg (u ^ 2)]
    have h2 : 0 ≤ 1 - u + u ^ 2 / 2 := by nlinarith [sq_nonneg (u - 1)]
    nlinarith [mul_le_mul_of_nonneg_left h h2]
  rw [abs_le]; constructor <;> linarith

/-- Momentum-correlated steps of constant angle e (|e| ≤ 1) whose tangent directions have E⟨n_i, n_j⟩ = β^|i-j| (β ≥ 0),
    S = Σ_{i,j<T} β^|i-j|: |E cos θ_T - exp(-e² S / 2)| ≤ T e² (2 |e| √S + T e²) / 2 + (e² S)² / 8. -/
theorem sphere_cos_momentum {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (D T : ℕ) (e β : ℝ) (x n : ℕ → Ω → EuclideanSpace ℝ (Fin D))
    (hxm : ∀ k, Measurable (x k)) (hnm : ∀ k, Measurable (n k))
    (hx0 : ∀ ω, ‖x 0 ω‖ = 1) (hn : ∀ k ω, ‖n k ω‖ = 1) (horth : ∀ k ω, inner ℝ (x k ω) (n k ω) = 0)
    (hrec : ∀ k ω, x (k + 1) ω = cos e • x k ω + sin e • n k ω) (he : |e| ≤ 1) (hβ : 0 ≤ β)
    (hcorr : ∀ i j, i < T → j < T → ∫ ω, inner ℝ (n i ω) (n j ω) = β ^ Int.natAbs ((i : ℤ) - j)) :
    |(∫ ω, inner ℝ (x T ω) (x 0 ω))
        - exp (-(e ^ 2 * ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j)) / 2)|
      ≤ T * e ^ 2 * (2 * |e| * Real.sqrt (∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j))
            + T * e ^ 2) / 2
        + (e ^ 2 * ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j)) ^ 2 / 8 := by
  set S := ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, β ^ Int.natAbs ((i : ℤ) - j) with hSdef
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => pow_nonneg hβ _
  have h := sphere_cos_expectation D T (fun _ => e) x n hxm hnm hx0 hn horth hrec (fun _ _ => he)
  have hsum : ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, e * e * ∫ ω, inner ℝ (n i ω) (n j ω) = e ^ 2 * S := by
    rw [hSdef, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [hcorr i j (Finset.mem_range.mp hi) (Finset.mem_range.mp hj)]; ring
  have hE2 : ∑ k ∈ Finset.range T, (fun _ => e) k ^ 2 = T * e ^ 2 := by simp
  rw [hsum, hE2, Real.sqrt_mul (sq_nonneg e), Real.sqrt_sq_eq_abs] at h
  have hx := exp_neg_sub_linear (e ^ 2 * S / 2) (by positivity)
  have e1 : -(e ^ 2 * S) / 2 = -(e ^ 2 * S / 2) := by ring
  rw [e1]
  have e2 : (e ^ 2 * S / 2) ^ 2 / 2 = (e ^ 2 * S) ^ 2 / 8 := by ring
  rw [e2] at hx
  calc |(∫ ω, inner ℝ (x T ω) (x 0 ω)) - exp (-(e ^ 2 * S / 2))|
      ≤ |(∫ ω, inner ℝ (x T ω) (x 0 ω)) - (1 - e ^ 2 * S / 2)| + |exp (-(e ^ 2 * S / 2)) - (1 - e ^ 2 * S / 2)| := by
        have := abs_sub_le (∫ ω, inner ℝ (x T ω) (x 0 ω)) (1 - e ^ 2 * S / 2) (exp (-(e ^ 2 * S / 2)))
        rwa [abs_sub_comm (1 - e ^ 2 * S / 2)] at this
    _ ≤ _ := by
        have h' : |(∫ ω, inner ℝ (x T ω) (x 0 ω)) - (1 - e ^ 2 * S / 2)|
            ≤ T * e ^ 2 * (2 * (|e| * Real.sqrt S) + T * e ^ 2) / 2 := h
        have : 2 * (|e| * Real.sqrt S) = 2 * |e| * Real.sqrt S := by ring
        rw [this] at h'
        linarith

end TensorEngine.Sched3
