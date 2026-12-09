/- Stretched-exponential tails of i.i.d. averages (P444 B Lemma T1.2 at a fixed threshold, the case the referee
   keeps): truncation at the sample size and a Chernoff bound at λ = b n^(α-1); the Gaussian moment it needs. -/
import Mathlib.Algebra.Order.Star.Real
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

/-- On `[0, ∞)`, every natural power is bounded by a constant multiple of `exp (c x ^ α)`. -/
private lemma pow_le_const_mul_exp_rpow {α c : ℝ} (hα : 0 < α) (hc : 0 < c) (p : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ x : ℝ, 0 ≤ x → x ^ p ≤ C * Real.exp (c * x ^ α) := by
  obtain ⟨k, hk⟩ := exists_nat_ge ((p : ℝ) / α)
  have hpk : (p : ℝ) ≤ (k : ℝ) * α := (div_le_iff₀ hα).1 hk
  refine ⟨1 + (k.factorial : ℝ) / c ^ k, by positivity, fun x hx => ?_⟩
  rcases le_total x 1 with hx1 | hx1
  · calc
      x ^ p ≤ 1 := pow_le_one₀ hx hx1
      _ ≤ 1 * Real.exp (c * x ^ α) := by
        rw [one_mul]
        exact Real.one_le_exp (by positivity)
      _ ≤ (1 + (k.factorial : ℝ) / c ^ k) * Real.exp (c * x ^ α) :=
        mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (by positivity)) (Real.exp_pos _).le
  · have hfac : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
    -- Bound x^p by (x^α)^k and absorb the latter into the k-th Taylor term of exp (c x^α).
    have hpow : x ^ p ≤ (x ^ α) ^ k := by
      calc
        x ^ p = x ^ (p : ℝ) := (Real.rpow_natCast x p).symm
        _ ≤ x ^ ((k : ℝ) * α) := Real.rpow_le_rpow_of_exponent_le hx1 hpk
        _ = x ^ (α * (k : ℝ)) := by rw [mul_comm]
        _ = (x ^ α) ^ (k : ℝ) := Real.rpow_mul hx α k
        _ = (x ^ α) ^ k := Real.rpow_natCast _ k
    have hexp_k : (c * x ^ α) ^ k / (k.factorial : ℝ) ≤ Real.exp (c * x ^ α) :=
      Real.pow_div_factorial_le_exp _ (by positivity) k
    have hxk : (x ^ α) ^ k ≤ ((k.factorial : ℝ) / c ^ k) * Real.exp (c * x ^ α) := by
      rw [mul_pow, div_le_iff₀ hfac] at hexp_k
      rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hc k), mul_comm ((x ^ α) ^ k),
        mul_comm (k.factorial : ℝ)]
      exact hexp_k
    calc
      x ^ p ≤ (x ^ α) ^ k := hpow
      _ ≤ ((k.factorial : ℝ) / c ^ k) * Real.exp (c * x ^ α) := hxk
      _ ≤ (1 + (k.factorial : ℝ) / c ^ k) * Real.exp (c * x ^ α) :=
        mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) (Real.exp_pos _).le

/-- Global quadratic remainder bound for the real exponential. -/
private lemma exp_le_one_add_add_sq_mul_exp_abs (x : ℝ) :
    Real.exp x ≤ 1 + x + x ^ 2 * Real.exp |x| := by
  have h := Complex.norm_exp_sub_sum_le_norm_mul_exp (x : ℂ) 2
  have hsum : (∑ m ∈ Finset.range 2, (x : ℂ) ^ m / (m.factorial : ℂ)) = ((1 + x : ℝ) : ℂ) := by
    rw [show (2 : ℕ) = 1 + 1 from rfl, Finset.sum_range_succ, Finset.sum_range_one]
    simp only [pow_zero, pow_one, Nat.factorial_zero, Nat.factorial_one, Nat.cast_one, div_one,
      Complex.ofReal_add, Complex.ofReal_one]
  rw [hsum, ← Complex.ofReal_exp, ← Complex.ofReal_sub] at h
  simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs] at h
  linarith [(abs_le.1 h).2]

/-- Single-variable MGF bound for the truncated variable `f · 1_{|f| ≤ n}` at scale `b n^(α-1)`. -/
private lemma truncated_mgf_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : Measurable f) {a α b : ℝ} (ha : 0 < a) (hα1 : α ≤ 1)
    (hb0 : 0 < b) (hba : b ≤ a / 2)
    (hexp : Integrable (fun x => Real.exp (a * |f x| ^ α)) μ)
    (hf_int : Integrable f μ)
    (hV_int : Integrable (fun x => f x ^ 2 * Real.exp ((a / 2) * |f x| ^ α)) μ)
    {n : ℕ} (hn : 0 < n) :
    Integrable (fun y => Real.exp (b * (n : ℝ) ^ (α - 1) * {z | |f z| ≤ (n : ℝ)}.indicator f y)) μ ∧
      ∫ y, Real.exp (b * (n : ℝ) ^ (α - 1) * {z | |f z| ≤ (n : ℝ)}.indicator f y) ∂μ ≤
        Real.exp (b * (n : ℝ) ^ (α - 1) * (∫ y, {z | |f z| ≤ (n : ℝ)}.indicator f y ∂μ) +
          (b * (n : ℝ) ^ (α - 1)) ^ 2 * ∫ y, f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α) ∂μ) := by
  set A : Set Ω := {z | |f z| ≤ (n : ℝ)}
  set Y : Ω → ℝ := A.indicator f
  set lam : ℝ := b * (n : ℝ) ^ (α - 1)
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hlam0 : 0 < lam := mul_pos hb0 (Real.rpow_pos_of_pos hnR _)
  have hA_meas : MeasurableSet A := measurableSet_le hf.abs measurable_const
  have hY_meas : Measurable Y := hf.indicator hA_meas
  have hY_int : Integrable Y μ := hf_int.indicator hA_meas
  -- Truncation at n makes λ |Y| = b |Y|^α (|Y| / n)^(1 - α) ≤ (a / 2) |f|^α.
  have hlamY (y : Ω) : lam * |Y y| ≤ (a / 2) * |f y| ^ α := by
    by_cases hy : y ∈ A
    · have hy_le : |f y| ≤ (n : ℝ) := hy
      rw [show Y y = f y from Set.indicator_of_mem hy f]
      rcases (abs_nonneg (f y)).eq_or_lt with h0 | hpos
      · rw [← h0, mul_zero]
        exact mul_nonneg (half_pos ha).le (Real.rpow_nonneg le_rfl _)
      · have hr : (n : ℝ) ^ (α - 1) * |f y| ≤ |f y| ^ α := by
          calc
            (n : ℝ) ^ (α - 1) * |f y|
                = ((n : ℝ) ^ (1 - α))⁻¹ * (|f y| ^ α * |f y| ^ (1 - α)) := by
                  rw [show α - 1 = -(1 - α) by ring, Real.rpow_neg hnR.le,
                    ← Real.rpow_add hpos, show α + (1 - α) = 1 by ring, Real.rpow_one]
            _ ≤ ((n : ℝ) ^ (1 - α))⁻¹ * (|f y| ^ α * (n : ℝ) ^ (1 - α)) :=
                  mul_le_mul_of_nonneg_left
                    (mul_le_mul_of_nonneg_left
                      (Real.rpow_le_rpow (abs_nonneg _) hy_le (sub_nonneg.2 hα1))
                      (Real.rpow_nonneg (abs_nonneg _) _))
                    (inv_nonneg.2 (Real.rpow_nonneg hnR.le _))
            _ = |f y| ^ α := by
                  rw [mul_left_comm, inv_mul_cancel₀ (Real.rpow_pos_of_pos hnR _).ne', mul_one]
        calc
          lam * |f y| = b * ((n : ℝ) ^ (α - 1) * |f y|) := by rw [mul_assoc]
          _ ≤ b * |f y| ^ α := mul_le_mul_of_nonneg_left hr hb0.le
          _ ≤ (a / 2) * |f y| ^ α := mul_le_mul_of_nonneg_right hba (Real.rpow_nonneg (abs_nonneg _) _)
    · rw [show Y y = 0 from Set.indicator_of_notMem hy f, abs_zero, mul_zero]
      exact mul_nonneg (half_pos ha).le (Real.rpow_nonneg (abs_nonneg _) _)
  have hExpY_int : Integrable (fun y => Real.exp (lam * Y y)) μ := by
    refine hexp.mono' (Real.measurable_exp.comp (hY_meas.const_mul lam)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun y => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    have ha_half : a / 2 ≤ a := by linarith
    calc
      Real.exp (lam * Y y) ≤ Real.exp (lam * |Y y|) :=
        Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (le_abs_self _) hlam0.le)
      _ ≤ Real.exp ((a / 2) * |f y| ^ α) := Real.exp_le_exp.2 (hlamY y)
      _ ≤ Real.exp (a * |f y| ^ α) :=
        Real.exp_le_exp.2 (mul_le_mul_of_nonneg_right ha_half (Real.rpow_nonneg (abs_nonneg _) _))
  refine ⟨hExpY_int, ?_⟩
  -- Apply e^u ≤ 1 + u + u² e^{|u|} pointwise and integrate.
  have hpt (y : Ω) : Real.exp (lam * Y y) ≤
      (1 + lam * Y y) + lam ^ 2 * (f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α)) := by
    have hYsq : Y y ^ 2 ≤ f y ^ 2 := by
      by_cases hy : y ∈ A
      · rw [show Y y = f y from Set.indicator_of_mem hy f]
      · rw [show Y y = 0 from Set.indicator_of_notMem hy f, zero_pow two_ne_zero]
        exact sq_nonneg _
    calc
      Real.exp (lam * Y y) ≤ 1 + lam * Y y + (lam * Y y) ^ 2 * Real.exp |lam * Y y| :=
        exp_le_one_add_add_sq_mul_exp_abs (lam * Y y)
      _ = 1 + lam * Y y + lam ^ 2 * (Y y ^ 2 * Real.exp (lam * |Y y|)) := by
        rw [abs_mul, abs_of_pos hlam0]
        ring
      _ ≤ 1 + lam * Y y + lam ^ 2 * (f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α)) :=
        add_le_add le_rfl
          (mul_le_mul_of_nonneg_left
            (mul_le_mul hYsq (Real.exp_le_exp.2 (hlamY y)) (Real.exp_pos _).le (sq_nonneg _))
            (sq_nonneg _))
  have hrhs_int : Integrable (fun y => (1 + lam * Y y) +
      lam ^ 2 * (f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α))) μ :=
    ((integrable_const (1 : ℝ)).fun_add (hY_int.const_mul lam)).fun_add (hV_int.const_mul (lam ^ 2))
  have hint := integral_mono hExpY_int hrhs_int hpt
  rw [integral_add ((integrable_const (1 : ℝ)).fun_add (hY_int.const_mul lam)) (hV_int.const_mul (lam ^ 2)),
    integral_add (integrable_const (1 : ℝ)) (hY_int.const_mul lam),
    integral_const, probReal_univ, smul_eq_mul, mul_one,
    integral_const_mul, integral_const_mul] at hint
  calc
    ∫ y, Real.exp (lam * Y y) ∂μ
        ≤ (lam * (∫ y, Y y ∂μ) + lam ^ 2 * ∫ y, f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α) ∂μ) + 1 := by
          linarith
    _ ≤ Real.exp (lam * (∫ y, Y y ∂μ) + lam ^ 2 * ∫ y, f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α) ∂μ) :=
          Real.add_one_le_exp _

/-- Union bound on the truncation event `{∃ i, |f (x i)| > n}` via Markov on `exp (a |f|^α)`. -/
private lemma truncation_tail_bound {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : Measurable f) {a α : ℝ} (ha : 0 < a) (hα0 : 0 < α)
    (hexp : Integrable (fun x => Real.exp (a * |f x| ^ α)) μ) :
    ∃ K₁ : ℝ, 0 ≤ K₁ ∧ ∀ n : ℕ, 0 < n →
      (Measure.pi fun _ : Fin n => μ) {x | ∃ i : Fin n, (n : ℝ) < |f (x i)|} ≤
        ENNReal.ofReal (K₁ * Real.exp (-((a / 2) * (n : ℝ) ^ α))) := by
  obtain ⟨C, hC0, hC⟩ := pow_le_const_mul_exp_rpow hα0 (half_pos ha) 1
  set M := ∫ y, Real.exp (a * |f y| ^ α) ∂μ
  have hM0 : 0 ≤ M := integral_nonneg fun _ => (Real.exp_pos _).le
  refine ⟨C * M, mul_nonneg hC0 hM0, fun n _hn => ?_⟩
  let P := Measure.pi fun _ : Fin n => μ
  have hset : {x : Fin n → Ω | ∃ i : Fin n, (n : ℝ) < |f (x i)|} =
      ⋃ i : Fin n, (fun x : Fin n → Ω => x i) ⁻¹' {y | (n : ℝ) < |f y|} := by
    ext x
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_preimage]
  have hmeas : MeasurableSet {y : Ω | (n : ℝ) < |f y|} := measurableSet_lt measurable_const hf.abs
  -- Markov on exp (a |f|^α) bounds the single-coordinate exceedance probability.
  have hsingle : μ {y : Ω | (n : ℝ) < |f y|} ≤ ENNReal.ofReal (M * Real.exp (-(a * (n : ℝ) ^ α))) := by
    have hsub : {y : Ω | (n : ℝ) < |f y|} ⊆
        {y | Real.exp (a * (n : ℝ) ^ α) ≤ Real.exp (a * |f y| ^ α)} := fun y hy =>
      Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
        (Real.rpow_le_rpow (Nat.cast_nonneg n) (le_of_lt hy) hα0.le) ha.le)
    refine (measure_mono hsub).trans
      ((Univ.meas_ge_le_ofReal_integral hexp (fun _ => (Real.exp_pos _).le)
        (Real.exp_pos (a * (n : ℝ) ^ α))).trans_eq ?_)
    rw [div_eq_mul_inv, ← Real.exp_neg]
  -- Sum over the n coordinates and absorb the factor n into exp (-(a / 2) n^α).
  have hunion : P {x : Fin n → Ω | ∃ i : Fin n, (n : ℝ) < |f (x i)|} ≤
      ENNReal.ofReal ((n : ℝ) * (M * Real.exp (-(a * (n : ℝ) ^ α)))) := by
    calc
      P {x | ∃ i : Fin n, (n : ℝ) < |f (x i)|}
          = P (⋃ i : Fin n, (fun x : Fin n → Ω => x i) ⁻¹' {y | (n : ℝ) < |f y|}) := by rw [hset]
      _ ≤ ∑ i : Fin n, P ((fun x : Fin n → Ω => x i) ⁻¹' {y | (n : ℝ) < |f y|}) :=
            measure_iUnion_fintype_le P _
      _ = ∑ _i : Fin n, μ {y | (n : ℝ) < |f y|} :=
            Finset.sum_congr rfl fun i _ =>
              (measurePreserving_eval (fun _ : Fin n => μ) i).measure_preimage hmeas.nullMeasurableSet
      _ ≤ ∑ _i : Fin n, ENNReal.ofReal (M * Real.exp (-(a * (n : ℝ) ^ α))) :=
            Finset.sum_le_sum fun _ _ => hsingle
      _ = ENNReal.ofReal ((n : ℝ) * (M * Real.exp (-(a * (n : ℝ) ^ α)))) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
              ← ENNReal.ofReal_natCast n, ← ENNReal.ofReal_mul (Nat.cast_nonneg n)]
  refine hunion.trans (ENNReal.ofReal_le_ofReal ?_)
  have hnC : (n : ℝ) ≤ C * Real.exp ((a / 2) * (n : ℝ) ^ α) := by
    simpa only [pow_one] using hC (n : ℝ) (Nat.cast_nonneg n)
  calc
    (n : ℝ) * (M * Real.exp (-(a * (n : ℝ) ^ α)))
        ≤ (C * Real.exp ((a / 2) * (n : ℝ) ^ α)) * (M * Real.exp (-(a * (n : ℝ) ^ α))) :=
          mul_le_mul_of_nonneg_right hnC (mul_nonneg hM0 (Real.exp_pos _).le)
    _ = C * M * (Real.exp ((a / 2) * (n : ℝ) ^ α) * Real.exp (-(a * (n : ℝ) ^ α))) := by ring
    _ = C * M * Real.exp (-((a / 2) * (n : ℝ) ^ α)) := by
          rw [← Real.exp_add,
            show (a / 2) * (n : ℝ) ^ α + -(a * (n : ℝ) ^ α) = -((a / 2) * (n : ℝ) ^ α) by ring]

/-- One-sided stretched-exponential upper tail for i.i.d. averages. -/
private lemma iid_average_stretched_upper_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (f : Ω → ℝ) (hf : Measurable f) {a α : ℝ} (ha : 0 < a) (hα0 : 0 < α)
    (hα1 : α ≤ 1) (hexp : Integrable (fun x => Real.exp (a * |f x| ^ α)) μ) {t : ℝ} (ht : 0 < t) :
    ∃ c > (0 : ℝ), ∃ K : ℝ, 0 ≤ K ∧ ∀ n : ℕ, 0 < n →
      (Measure.pi fun _ : Fin n => μ) {x | t ≤ (∑ i, f (x i)) / n - ∫ y, f y ∂μ} ≤
        ENNReal.ofReal (K * Real.exp (-(c * (n : ℝ) ^ α))) := by
  -- Integrability of f and of the weighted second moment V = ∫ f² exp ((a / 2) |f|^α) dμ.
  have hf_int : Integrable f μ := by
    obtain ⟨C₁, _, hC₁⟩ := pow_le_const_mul_exp_rpow hα0 ha 1
    refine (hexp.const_mul C₁).mono' hf.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs]
    simpa only [pow_one] using hC₁ |f x| (abs_nonneg _)
  have hf_rpow : Measurable fun x => |f x| ^ α :=
    (continuous_abs.rpow_const fun _ => Or.inr hα0.le).measurable.comp hf
  have hV_int : Integrable (fun x => f x ^ 2 * Real.exp ((a / 2) * |f x| ^ α)) μ := by
    obtain ⟨C₂, _, hC₂⟩ := pow_le_const_mul_exp_rpow hα0 (half_pos ha) 2
    have hmeas : Measurable fun x => f x ^ 2 * Real.exp ((a / 2) * |f x| ^ α) :=
      (hf.pow_const 2).mul (Real.measurable_exp.comp (hf_rpow.const_mul (a / 2)))
    refine (hexp.const_mul C₂).mono' hmeas.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (Real.exp_pos _).le)]
    calc
      f x ^ 2 * Real.exp ((a / 2) * |f x| ^ α)
          = |f x| ^ 2 * Real.exp ((a / 2) * |f x| ^ α) := by rw [sq_abs]
      _ ≤ (C₂ * Real.exp ((a / 2) * |f x| ^ α)) * Real.exp ((a / 2) * |f x| ^ α) :=
            mul_le_mul_of_nonneg_right (hC₂ |f x| (abs_nonneg _)) (Real.exp_pos _).le
      _ = C₂ * Real.exp (a * |f x| ^ α) := by
            rw [mul_assoc, ← Real.exp_add,
              show (a / 2) * |f x| ^ α + (a / 2) * |f x| ^ α = a * |f x| ^ α by ring]
  set m := ∫ y, f y ∂μ
  set V := ∫ y, f y ^ 2 * Real.exp ((a / 2) * |f y| ^ α) ∂μ
  have hV0 : 0 ≤ V := integral_nonneg fun _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le
  let A (n : ℕ) : Set Ω := {y | |f y| ≤ (n : ℝ)}
  have hA_meas (n : ℕ) : MeasurableSet (A n) := measurableSet_le hf.abs measurable_const
  let Y (n : ℕ) : Ω → ℝ := (A n).indicator f
  -- Dominated convergence: the discarded tail integral ∫ f 1_{|f| > n} dμ tends to 0.
  have htail_tendsto : Filter.Tendsto (fun n : ℕ => ∫ y, (A n)ᶜ.indicator f y ∂μ) Filter.atTop (nhds 0) := by
    rw [show (0 : ℝ) = ∫ _ : Ω, (0 : ℝ) ∂μ by simp only [integral_zero]]
    refine tendsto_integral_of_dominated_convergence (fun y => |f y|)
      (fun n => (hf_int.indicator (hA_meas n).compl).aestronglyMeasurable) hf_int.abs
      (fun n => Filter.Eventually.of_forall fun y => ?_)
      (Filter.Eventually.of_forall fun y => ?_)
    · by_cases hy : y ∈ (A n)ᶜ
      · rw [Set.indicator_of_mem hy, Real.norm_eq_abs]
      · rw [Set.indicator_of_notMem hy, norm_zero]
        exact abs_nonneg _
    · obtain ⟨N, hN⟩ := exists_nat_ge |f y|
      refine tendsto_const_nhds.congr' (Filter.eventually_atTop.2 ⟨N, fun n hn => ?_⟩)
      have hyn : y ∈ A n := hN.trans (Nat.cast_le.2 hn)
      exact (Set.indicator_of_notMem (show y ∉ (A n)ᶜ from fun h => h hyn) f).symm
  obtain ⟨N₀, hN₀⟩ := Filter.eventually_atTop.1
    ((tendsto_order.1 htail_tendsto).1 (-(t / 4)) (by linarith))
  have hmean_le {n : ℕ} (hn : N₀ ≤ n) : ∫ y, Y n y ∂μ ≤ m + t / 4 := by
    have hsplit : (∫ y, Y n y ∂μ) + (∫ y, (A n)ᶜ.indicator f y ∂μ) = m := by
      rw [← integral_add (hf_int.indicator (hA_meas n)) (hf_int.indicator (hA_meas n).compl)]
      refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
      show (A n).indicator f y + (A n)ᶜ.indicator f y = f y
      by_cases hy : y ∈ A n
      · rw [Set.indicator_of_mem hy, Set.indicator_of_notMem (show y ∉ (A n)ᶜ from fun h => h hy), add_zero]
      · rw [Set.indicator_of_notMem hy, Set.indicator_of_mem (show y ∈ (A n)ᶜ from hy), zero_add]
    linarith [hN₀ n hn]
  -- Choose the Chernoff scale b ≤ min (a / 2) (t / (4 V + 1)) and combine with the truncation bound.
  obtain ⟨K₁, hK₁0, hK₁⟩ := truncation_tail_bound hf ha hα0 hexp
  let b := min (a / 2) (t / (4 * V + 1))
  have hb0 : 0 < b := lt_min (half_pos ha) (div_pos ht (by positivity))
  have hba : b ≤ a / 2 := min_le_left _ _
  have hbV : b * V ≤ t / 4 := by
    have h1 : b * (4 * V + 1) ≤ t := (le_div_iff₀ (by positivity : (0 : ℝ) < 4 * V + 1)).1 (min_le_right _ _)
    have h2 : 4 * (b * V) + b = b * (4 * V + 1) := by ring
    linarith
  let c := min (a / 2) (b * t / 2)
  have hc0 : 0 < c := lt_min (half_pos ha) (by positivity)
  let K := K₁ + 1 + Real.exp (c * (N₀ : ℝ) ^ α)
  have hK0 : 0 ≤ K := add_nonneg (add_nonneg hK₁0 zero_le_one) (Real.exp_pos _).le
  refine ⟨c, hc0, K, hK0, fun n hn => ?_⟩
  let P := Measure.pi fun _ : Fin n => μ
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  by_cases hnN : N₀ ≤ n
  · -- Large sample regime n ≥ N₀: split into the truncation event and the truncated Chernoff bound.
    let lam := b * (n : ℝ) ^ (α - 1)
    have hlam0 : 0 < lam := mul_pos hb0 (Real.rpow_pos_of_pos hnR _)
    have hlam_le_b : lam ≤ b := by
      have hr : (n : ℝ) ^ (α - 1) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hn1 (sub_nonpos.2 hα1)
      simpa only [mul_one] using mul_le_mul_of_nonneg_left hr hb0.le
    have hlam_n : lam * (n : ℝ) = b * (n : ℝ) ^ α := by
      dsimp only [lam]
      rw [mul_assoc, ← Real.rpow_add_one hnR.ne', sub_add_cancel]
    have hsplit_ev : {x : Fin n → Ω | t ≤ (∑ i, f (x i)) / n - m} ⊆
        {x | ∃ i : Fin n, (n : ℝ) < |f (x i)|} ∪
        {x | (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m} := by
      intro x hx
      by_cases hB : ∃ i : Fin n, (n : ℝ) < |f (x i)|
      · exact Or.inl hB
      · right
        have hall : ∀ i : Fin n, x i ∈ A n := fun i => not_lt.1 fun h => hB ⟨i, h⟩
        have hsum_eq : ∑ i : Fin n, Y n (x i) = ∑ i : Fin n, f (x i) :=
          Finset.sum_congr rfl fun i _ => Set.indicator_of_mem (hall i) f
        change t ≤ (∑ i, f (x i)) / (n : ℝ) - m at hx
        have hdiv : (t + m) * (n : ℝ) ≤ ∑ i, f (x i) := (le_div_iff₀ hnR).1 (by linarith)
        have hmul : (n : ℝ) * t + (n : ℝ) * m = (t + m) * (n : ℝ) := by ring
        change (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m
        rw [hsum_eq]
        linarith
    obtain ⟨hExpY_int, hmgf⟩ := truncated_mgf_le hf ha hα1 hb0 hba hexp hf_int hV_int hn
    -- Chernoff bound on the truncated sum via product-measure factorization.
    have hchernoff : P {x | (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m} ≤
        ENNReal.ofReal (Real.exp (-((b * t / 2) * (n : ℝ) ^ α))) := by
      have hprod_int : Integrable (fun x : Fin n → Ω => ∏ i : Fin n, Real.exp (lam * Y n (x i))) P :=
        Integrable.fintype_prod (μ := fun _ : Fin n => μ)
          (f := fun _ y => Real.exp (lam * Y n y)) fun _ => hExpY_int
      have hsub_ch : {x : Fin n → Ω | (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m} ⊆
          {x | Real.exp (lam * (n : ℝ) * (m + t)) ≤ ∏ i : Fin n, Real.exp (lam * Y n (x i))} := by
        intro x hx
        change (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m at hx
        change Real.exp (lam * (n : ℝ) * (m + t)) ≤ ∏ i : Fin n, Real.exp (lam * Y n (x i))
        rw [← Real.exp_sum, ← Finset.mul_sum]
        refine Real.exp_le_exp.2 ?_
        rw [mul_assoc, mul_add]
        exact mul_le_mul_of_nonneg_left (by linarith) hlam0.le
      refine (measure_mono hsub_ch).trans
        ((Univ.meas_ge_le_ofReal_integral hprod_int
          (fun _ => Finset.prod_nonneg fun _ _ => (Real.exp_pos _).le)
          (Real.exp_pos (lam * (n : ℝ) * (m + t)))).trans (ENNReal.ofReal_le_ofReal ?_))
      have hprod_eq : ∫ x : Fin n → Ω, ∏ i : Fin n, Real.exp (lam * Y n (x i)) ∂P =
          (∫ y, Real.exp (lam * Y n y) ∂μ) ^ n := by
        simpa only [Fintype.card_fin] using
          integral_fintype_prod_eq_pow (ι := Fin n) (μ := μ) (fun y => Real.exp (lam * Y n y))
      have hexp_one : ∫ y, Real.exp (lam * Y n y) ∂μ ≤ Real.exp (lam * (m + t / 2)) := by
        refine hmgf.trans (Real.exp_le_exp.2 ?_)
        have hlamV : lam * V ≤ t / 4 := (mul_le_mul_of_nonneg_right hlam_le_b hV0).trans hbV
        have hY_le : ∫ y, Y n y ∂μ ≤ m + t / 4 := hmean_le hnN
        have hlin : ∫ y, Y n y ∂μ + lam * V ≤ m + t / 2 := by linarith
        calc
          lam * (∫ y, Y n y ∂μ) + lam ^ 2 * V = lam * ((∫ y, Y n y ∂μ) + lam * V) := by ring
          _ ≤ lam * (m + t / 2) := mul_le_mul_of_nonneg_left hlin hlam0.le
      have hprod_le : ∫ x : Fin n → Ω, ∏ i : Fin n, Real.exp (lam * Y n (x i)) ∂P ≤
          Real.exp ((n : ℝ) * (lam * (m + t / 2))) := by
        rw [hprod_eq, Real.exp_nat_mul]
        exact pow_le_pow_left₀ (integral_nonneg fun _ => (Real.exp_pos _).le) hexp_one n
      calc
        (∫ x, ∏ i : Fin n, Real.exp (lam * Y n (x i)) ∂P) / Real.exp (lam * (n : ℝ) * (m + t))
            ≤ Real.exp ((n : ℝ) * (lam * (m + t / 2))) / Real.exp (lam * (n : ℝ) * (m + t)) :=
              div_le_div_of_nonneg_right hprod_le (Real.exp_pos _).le
        _ = Real.exp ((n : ℝ) * (lam * (m + t / 2)) - lam * (n : ℝ) * (m + t)) :=
              (Real.exp_sub _ _).symm
        _ = Real.exp (-((b * t / 2) * (n : ℝ) ^ α)) := by
              congr 1
              calc
                (n : ℝ) * (lam * (m + t / 2)) - lam * (n : ℝ) * (m + t)
                    = -(lam * (n : ℝ) * (t / 2)) := by ring
                _ = -(b * (n : ℝ) ^ α * (t / 2)) := by rw [hlam_n]
                _ = -((b * t / 2) * (n : ℝ) ^ α) := by ring
    -- Combine both tail bounds at rate c = min (a / 2) (b t / 2).
    have hrate1 : Real.exp (-((a / 2) * (n : ℝ) ^ α)) ≤ Real.exp (-(c * (n : ℝ) ^ α)) :=
      Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_left _ _) (Real.rpow_nonneg hnR.le _)))
    have hrate2 : Real.exp (-((b * t / 2) * (n : ℝ) ^ α)) ≤ Real.exp (-(c * (n : ℝ) ^ α)) :=
      Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_right _ _) (Real.rpow_nonneg hnR.le _)))
    calc
      P {x | t ≤ (∑ i, f (x i)) / n - m}
          ≤ P ({x | ∃ i : Fin n, (n : ℝ) < |f (x i)|} ∪
              {x | (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m}) := measure_mono hsplit_ev
      _ ≤ P {x | ∃ i : Fin n, (n : ℝ) < |f (x i)|} +
            P {x | (n : ℝ) * t ≤ (∑ i, Y n (x i)) - (n : ℝ) * m} := measure_union_le _ _
      _ ≤ ENNReal.ofReal (K₁ * Real.exp (-((a / 2) * (n : ℝ) ^ α))) +
            ENNReal.ofReal (Real.exp (-((b * t / 2) * (n : ℝ) ^ α))) :=
            add_le_add (hK₁ n hn) hchernoff
      _ ≤ ENNReal.ofReal (K₁ * Real.exp (-(c * (n : ℝ) ^ α))) +
            ENNReal.ofReal (Real.exp (-(c * (n : ℝ) ^ α))) :=
            add_le_add (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left hrate1 hK₁0))
              (ENNReal.ofReal_le_ofReal hrate2)
      _ = ENNReal.ofReal ((K₁ + 1) * Real.exp (-(c * (n : ℝ) ^ α))) := by
            rw [← ENNReal.ofReal_add (mul_nonneg hK₁0 (Real.exp_pos _).le) (Real.exp_pos _).le]
            congr 1
            ring
      _ ≤ ENNReal.ofReal (K * Real.exp (-(c * (n : ℝ) ^ α))) := by
            refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le)
            exact le_add_of_nonneg_right (Real.exp_pos _).le
  · -- Small sample regime n < N₀: bound the probability by 1 and absorb exp (c N₀^α) into K.
    have hn_le : (n : ℝ) ≤ (N₀ : ℝ) := by exact_mod_cast (show n ≤ N₀ by omega)
    have hone : (1 : ℝ) ≤ K * Real.exp (-(c * (n : ℝ) ^ α)) := by
      have hexp_le : Real.exp (c * (n : ℝ) ^ α) ≤ Real.exp (c * (N₀ : ℝ) ^ α) :=
        Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
          (Real.rpow_le_rpow (Nat.cast_nonneg n) hn_le hα0.le) hc0.le)
      calc
        (1 : ℝ) = Real.exp (c * (n : ℝ) ^ α) * Real.exp (-(c * (n : ℝ) ^ α)) := by
          rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
        _ ≤ Real.exp (c * (N₀ : ℝ) ^ α) * Real.exp (-(c * (n : ℝ) ^ α)) :=
          mul_le_mul_of_nonneg_right hexp_le (Real.exp_pos _).le
        _ ≤ K * Real.exp (-(c * (n : ℝ) ^ α)) :=
          mul_le_mul_of_nonneg_right (le_add_of_nonneg_left (add_nonneg hK₁0 zero_le_one))
            (Real.exp_pos _).le
    exact prob_le_one.trans (ENNReal.ofReal_one.symm.trans_le (ENNReal.ofReal_le_ofReal hone))

/-- i.i.d. averages of a variable with a finite `exp (a |f|^α)` moment, `0 < α ≤ 1`, deviate from the mean by `t`
    with probability at most `K exp (-c n^α)`, `c` depending on `t`. -/
theorem iid_average_stretched_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) (hf : Measurable f) {a α : ℝ} (ha : 0 < a) (hα0 : 0 < α) (hα1 : α ≤ 1)
    (hexp : Integrable (fun x => Real.exp (a * |f x| ^ α)) μ) {t : ℝ} (ht : 0 < t) :
    ∃ c > (0 : ℝ), ∃ K : ℝ, 0 ≤ K ∧ ∀ n : ℕ, 0 < n →
      (Measure.pi fun _ : Fin n => μ) {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ≤
        ENNReal.ofReal (K * Real.exp (-(c * (n : ℝ) ^ α))) := by
  obtain ⟨c₁, hc₁, K₁, hK₁, hupper⟩ := iid_average_stretched_upper_tail μ f hf ha hα0 hα1 hexp ht
  have hexp_neg : Integrable (fun x => Real.exp (a * |-f x| ^ α)) μ := by
    simpa only [abs_neg] using hexp
  obtain ⟨c₂, hc₂, K₂, hK₂, hlower⟩ :=
    iid_average_stretched_upper_tail μ (fun y => -f y) hf.neg ha hα0 hα1 hexp_neg ht
  let c := min c₁ c₂
  refine ⟨c, lt_min hc₁ hc₂, K₁ + K₂, add_nonneg hK₁ hK₂, fun n hn => ?_⟩
  let P := Measure.pi fun _ : Fin n => μ
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  -- Split |avg - m| ≥ t into upper and lower tails.
  have hsub : {x : Fin n → Ω | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ⊆
      {x | t ≤ (∑ i, f (x i)) / n - ∫ y, f y ∂μ} ∪
      {x | t ≤ (∑ i, -f (x i)) / n - ∫ y, -f y ∂μ} := by
    intro x hx
    change t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ| at hx
    rcases le_abs.1 hx with hpos | hneg
    · exact Or.inl hpos
    · right
      change t ≤ (∑ i, -f (x i)) / n - ∫ y, -f y ∂μ
      rw [Finset.sum_neg_distrib, neg_div, integral_neg]
      linarith
  have hrate1 : Real.exp (-(c₁ * (n : ℝ) ^ α)) ≤ Real.exp (-(c * (n : ℝ) ^ α)) :=
    Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_left _ _) (Real.rpow_nonneg hnR.le _)))
  have hrate2 : Real.exp (-(c₂ * (n : ℝ) ^ α)) ≤ Real.exp (-(c * (n : ℝ) ^ α)) :=
    Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_right _ _) (Real.rpow_nonneg hnR.le _)))
  calc
    P {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|}
        ≤ P ({x | t ≤ (∑ i, f (x i)) / n - ∫ y, f y ∂μ} ∪
            {x | t ≤ (∑ i, -f (x i)) / n - ∫ y, -f y ∂μ}) := measure_mono hsub
    _ ≤ P {x | t ≤ (∑ i, f (x i)) / n - ∫ y, f y ∂μ} +
          P {x | t ≤ (∑ i, -f (x i)) / n - ∫ y, -f y ∂μ} := measure_union_le _ _
    _ ≤ ENNReal.ofReal (K₁ * Real.exp (-(c₁ * (n : ℝ) ^ α))) +
          ENNReal.ofReal (K₂ * Real.exp (-(c₂ * (n : ℝ) ^ α))) :=
          add_le_add (hupper n hn) (hlower n hn)
    _ ≤ ENNReal.ofReal (K₁ * Real.exp (-(c * (n : ℝ) ^ α))) +
          ENNReal.ofReal (K₂ * Real.exp (-(c * (n : ℝ) ^ α))) :=
          add_le_add (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left hrate1 hK₁))
            (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left hrate2 hK₂))
    _ = ENNReal.ofReal ((K₁ + K₂) * Real.exp (-(c * (n : ℝ) ^ α))) := by
          rw [← ENNReal.ofReal_add (mul_nonneg hK₁ (Real.exp_pos _).le) (mul_nonneg hK₂ (Real.exp_pos _).le),
            add_mul]

/-- `exp (x² / 4)` is integrable under the standard 1D Gaussian `N(0, 1)`. -/
private lemma integrable_exp_quarter_sq_gaussianReal :
    Integrable (fun x : ℝ => Real.exp ((1 / 4 : ℝ) * x ^ 2)) (gaussianReal 0 1) := by
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)]
  have h : (fun x : ℝ => (gaussianPDF 0 1 x).toReal • Real.exp ((1 / 4 : ℝ) * x ^ 2)) =
      fun x => (Real.sqrt (2 * Real.pi * 1))⁻¹ * Real.exp (-(1 / 4 : ℝ) * x ^ 2) := by
    funext x
    rw [toReal_gaussianPDF, gaussianPDFReal, smul_eq_mul, NNReal.coe_one, sub_zero, mul_assoc,
      ← Real.exp_add, show -x ^ 2 / (2 * (1 : ℝ)) + (1 / 4 : ℝ) * x ^ 2 = -(1 / 4 : ℝ) * x ^ 2 by ring]
  rw [h]
  exact (integrable_exp_neg_mul_sq (by norm_num : (0 : ℝ) < 1 / 4)).const_mul _

/-- `exp (‖u‖² / 4)` is integrable under the standard Gaussian vector law `N(0, I_k)`. -/
private lemma integrable_exp_quarter_norm_sq_stdPi (k : ℕ) :
    Integrable (fun u : Fin k → ℝ => Real.exp ((1 / 4 : ℝ) * ‖u‖ ^ 2)) (stdPi k) := by
  have hprod : Integrable (fun u : Fin k → ℝ => ∏ i : Fin k, Real.exp ((1 / 4 : ℝ) * u i ^ 2)) (stdPi k) :=
    Integrable.fintype_prod (μ := fun _ : Fin k => gaussianReal 0 1)
      (f := fun _ x => Real.exp ((1 / 4 : ℝ) * x ^ 2)) fun _ => integrable_exp_quarter_sq_gaussianReal
  have hm : Continuous fun u : Fin k → ℝ => Real.exp ((1 / 4 : ℝ) * ‖u‖ ^ 2) :=
    Real.continuous_exp.comp (continuous_const.mul (continuous_norm.pow 2))
  refine hprod.mono' hm.aestronglyMeasurable (Filter.Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), ← Real.exp_sum, ← Finset.mul_sum]
  refine Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left ?_ (by norm_num))
  -- Bound the sup norm squared by the sum of squared coordinates.
  have hnorm : ‖u‖ ≤ Real.sqrt (∑ i : Fin k, u i ^ 2) := by
    refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i => ?_
    rw [Real.norm_eq_abs]
    exact Real.abs_le_sqrt (Finset.single_le_sum (fun j _ => sq_nonneg (u j)) (Finset.mem_univ i))
  calc
    ‖u‖ ^ 2 ≤ Real.sqrt (∑ i : Fin k, u i ^ 2) ^ 2 := pow_le_pow_left₀ (norm_nonneg u) hnorm 2
    _ = ∑ i : Fin k, u i ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg (u i))

/-- A function of growth degree `q + 1` of a standard Gaussian vector has a finite `exp (a |f|^α)` moment at
    `α = min 1 (2 / (q + 1))`. -/
theorem integrable_exp_rpow_of_growth {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {A : ℝ} {q : ℕ}
    (hg : ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ (q + 1)) :
    ∃ a > (0 : ℝ), Integrable (fun u => Real.exp (a * |f u| ^ min 1 (2 / ((q : ℝ) + 1)))) (stdPi k) := by
  let α := min (1 : ℝ) (2 / ((q : ℝ) + 1))
  have hq : (0 : ℝ) < (q : ℝ) + 1 := by positivity
  have hα0 : 0 < α := lt_min zero_lt_one (div_pos zero_lt_two hq)
  have hαq : α * ((q : ℝ) + 1) ≤ 2 := by
    calc
      α * ((q : ℝ) + 1) ≤ (2 / ((q : ℝ) + 1)) * ((q : ℝ) + 1) :=
        mul_le_mul_of_nonneg_right (min_le_right _ _) hq.le
      _ = 2 := div_mul_cancel₀ 2 hq.ne'
  let A' := max A 0 ^ α
  have hA' : 0 ≤ A' := Real.rpow_nonneg (le_max_right A 0) α
  let a := (1 / 4 : ℝ) / (2 * A' + 1)
  have ha0 : 0 < a := div_pos (by norm_num) (by positivity)
  have haA' : a * (2 * A') ≤ 1 / 4 := by
    have hdenom : (0 : ℝ) < 2 * A' + 1 := by positivity
    calc
      a * (2 * A') ≤ a * (2 * A' + 1) := mul_le_mul_of_nonneg_left (le_add_of_nonneg_right zero_le_one) ha0.le
      _ = 1 / 4 := div_mul_cancel₀ (1 / 4 : ℝ) hdenom.ne'
  refine ⟨a, ha0, ?_⟩
  have hf_meas : Measurable fun u => Real.exp (a * |f u| ^ α) :=
    Real.measurable_exp.comp (((continuous_abs.rpow_const fun _ => Or.inr hα0.le).measurable.comp hf).const_mul a)
  refine ((integrable_exp_quarter_norm_sq_stdPi k).const_mul (Real.exp (2 * a * A'))).mono'
    hf_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), ← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  -- Raise the polynomial growth bound to power α ≤ 2 / (q + 1), giving at most quadratic growth.
  have hpow_le : |f u| ^ α ≤ 2 * A' * (1 + ‖u‖ ^ 2) := by
    have h1 : 1 ≤ 1 + ‖u‖ := le_add_of_nonneg_right (norm_nonneg u)
    have hquad : (1 + ‖u‖) ^ (2 : ℕ) ≤ 2 * (1 + ‖u‖ ^ 2) := by nlinarith [sq_nonneg (1 - ‖u‖)]
    calc
      |f u| ^ α ≤ (max A 0 * (1 + ‖u‖) ^ (q + 1)) ^ α :=
        Real.rpow_le_rpow (abs_nonneg _)
          ((hg u).trans (mul_le_mul_of_nonneg_right (le_max_left A 0) (by positivity))) hα0.le
      _ = A' * ((1 + ‖u‖) ^ (q + 1)) ^ α := Real.mul_rpow (le_max_right A 0) (by positivity)
      _ = A' * (1 + ‖u‖) ^ (((q + 1 : ℕ) : ℝ) * α) := by
        rw [← Real.rpow_natCast (1 + ‖u‖) (q + 1), ← Real.rpow_mul (add_nonneg zero_le_one (norm_nonneg u))]
      _ ≤ A' * (1 + ‖u‖) ^ (2 : ℝ) := by
        refine mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le h1 ?_) hA'
        rw [Nat.cast_add, Nat.cast_one, mul_comm]
        exact hαq
      _ = A' * (1 + ‖u‖) ^ (2 : ℕ) := by rw [Real.rpow_two]
      _ ≤ A' * (2 * (1 + ‖u‖ ^ 2)) := mul_le_mul_of_nonneg_left hquad hA'
      _ = 2 * A' * (1 + ‖u‖ ^ 2) := by ring
  calc
    a * |f u| ^ α ≤ a * (2 * A' * (1 + ‖u‖ ^ 2)) := mul_le_mul_of_nonneg_left hpow_le ha0.le
    _ = 2 * a * A' + a * (2 * A') * ‖u‖ ^ 2 := by ring
    _ ≤ 2 * a * A' + (1 / 4 : ℝ) * ‖u‖ ^ 2 :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_right haA' (sq_nonneg ‖u‖))

end TensorEngine.VardimReal.Forward
