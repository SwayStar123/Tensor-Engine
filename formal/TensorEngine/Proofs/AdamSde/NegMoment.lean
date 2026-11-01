/- The negative moment of the Adam denominator (`claims/adam_sde.py`): for V = Σ_k c_k (τ + x_k)² under iid N(0, 1)
   and m ≥ 3 weights c_k ≥ c_* > 0, E[1/V] ≤ 1/((m − 2) c_*), at every shift τ. Route: 1/V = ∫_0^∞ e^{−λV} dλ
   (Tonelli), E e^{−λ c (τ + ξ)²} ≤ (1 + 2λc)^{−1/2} (completing the square), the product over the m large weights,
   and ∫_0^∞ (1 + 2λc_*)^{−m/2} dλ = 1/((m − 2) c_*). For the shipped β2 rows at step ≥ 3 a block of
   min(t + 1, ⌊1/(1 − β2)⌋ + 2) newest weights gives 3 e^{1/β2} / β2², uniform in t. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Integral.Pi
import TensorEngine.Proofs.AdamSde.Basic
import TensorEngine.Proofs.AdamSde.Tie

open MeasureTheory ProbabilityTheory Filter Topology Set

noncomputable section

namespace TensorEngine.AdamSde

/-- ∫_{(0, ∞)} g' = l − g 0 as a lintegral, for g' ≥ 0 and g → l. -/
lemma lintegral_Ioi_deriv {g g' : ℝ → ℝ} {l : ℝ} (hd : ∀ x ∈ Ici (0 : ℝ), HasDerivAt g (g' x) x)
    (hpos : ∀ x ∈ Ioi (0 : ℝ), 0 ≤ g' x) (hl : Tendsto g atTop (𝓝 l)) :
    ∫⁻ x in Ioi 0, ENNReal.ofReal (g' x) = ENNReal.ofReal (l - g 0) := by
  rw [← integral_Ioi_of_hasDerivAt_of_nonneg' hd hpos hl,
    ofReal_integral_eq_lintegral_ofReal (integrableOn_Ioi_deriv_of_nonneg' hd hpos hl)
      ((ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ hpos))]

/-- 1/v = ∫_0^∞ e^{−λ v} dλ for v > 0. -/
lemma lintegral_exp_neg_mul {v : ℝ} (hv : 0 < v) :
    ∫⁻ l in Ioi 0, ENNReal.ofReal (Real.exp (-(l * v))) = ENNReal.ofReal (1 / v) := by
  have hd : ∀ x ∈ Ici (0 : ℝ), HasDerivAt (fun l => -Real.exp (-(l * v)) / v) (Real.exp (-(x * v))) x := by
    intro x _
    have h : HasDerivAt (fun l => -(l * v)) (-v) x := by
      convert (hasDerivAt_id' x).mul_const (-v) using 1
      · funext l
        ring
      · ring
    convert (h.exp.neg).div_const v using 1
    field_simp
  have hl : Tendsto (fun l => -Real.exp (-(l * v)) / v) atTop (𝓝 0) := by
    have h := (Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hv)).neg.div_const v
    simpa using h
  rw [lintegral_Ioi_deriv hd (fun x _ => (Real.exp_pos _).le) hl]
  simp [neg_div]

/-- ∫_0^∞ (1 + 2λc)^{−p} dλ = 1/(2c(p − 1)) for c > 0, p > 1. -/
lemma lintegral_rpow_neg {c p : ℝ} (hc : 0 < c) (hp : 1 < p) :
    ∫⁻ l in Ioi 0, ENNReal.ofReal ((1 + 2 * l * c) ^ (-p)) = ENNReal.ofReal (1 / (2 * c * (p - 1))) := by
  have hd : ∀ x ∈ Ici (0 : ℝ), HasDerivAt (fun l => -(1 + 2 * l * c) ^ (1 - p) / (2 * c * (p - 1)))
      ((1 + 2 * x * c) ^ (-p)) x := by
    intro x hx
    have hx0 : 0 < 1 + 2 * x * c := by have := mem_Ici.1 hx; positivity
    have h1 : HasDerivAt (fun l : ℝ => 1 + 2 * l * c) (2 * c) x := by
      simpa using (((hasDerivAt_id' x).const_mul 2).mul_const c).const_add 1
    have := ((h1.rpow_const (p := 1 - p) (Or.inl hx0.ne')).neg).div_const (2 * c * (p - 1))
    have hp1 : p - 1 ≠ 0 := by linarith
    convert this using 1
    rw [show 1 - p - 1 = -p by ring]
    field_simp
    ring
  have hl : Tendsto (fun l => -(1 + 2 * l * c) ^ (1 - p) / (2 * c * (p - 1))) atTop (𝓝 0) := by
    have hlin : Tendsto (fun l : ℝ => 1 + 2 * l * c) atTop atTop :=
      tendsto_atTop_add_const_left _ 1 ((tendsto_id.const_mul_atTop two_pos).atTop_mul_const hc)
    have h := ((tendsto_rpow_neg_atTop (by linarith : 0 < p - 1)).comp hlin).neg.div_const (2 * c * (p - 1))
    simpa [neg_sub] using h
  rw [lintegral_Ioi_deriv hd (fun x hx => Real.rpow_nonneg (by have := mem_Ioi.1 hx; positivity) _) hl]
  congr 1
  simp only [mul_zero, zero_mul, add_zero, Real.one_rpow, zero_sub, neg_div, neg_neg]

/-- E e^{−a (τ + ξ)²} ≤ (1 + 2a)^{−1/2} for a ≥ 0: completing the square, the integrand against the N(0, 1) density
    is at most e^{−b (y + h)²}/√(2π) with b = a + 1/2, h = aτ/b. -/
lemma integral_exp_shift_le {a : ℝ} (ha : 0 ≤ a) (τ : ℝ) :
    ∫ y, Real.exp (-(a * (τ + y) ^ 2)) ∂N1 ≤ (1 + 2 * a) ^ (-(1 / 2 : ℝ)) := by
  set b := a + 1 / 2
  have hb : 0 < b := by positivity
  set h := a * τ / b
  have hsq : -(a * τ ^ 2) / (2 * b) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by nlinarith) (by positivity)
  have hexp : ∀ y, -(y - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ)) + -(a * (τ + y) ^ 2) ≤ -b * (y + h) ^ 2 := fun y => by
    have : -(y - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ)) + -(a * (τ + y) ^ 2) =
        -b * (y + h) ^ 2 + -(a * τ ^ 2) / (2 * b) := by
      simp only [h, b, NNReal.coe_one]
      field_simp
      ring
    linarith
  have hpt : ∀ y, gaussianPDFReal 0 1 y • Real.exp (-(a * (τ + y) ^ 2)) ≤
      (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-b * (y + h) ^ 2) := fun y => by
    rw [gaussianPDFReal, smul_eq_mul, mul_assoc, ← Real.exp_add, NNReal.coe_one, mul_one]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by simpa using hexp y)) (by positivity)
  have hint : Integrable (fun y => (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-b * (y + h) ^ 2)) :=
    ((integrable_exp_neg_mul_sq hb).comp_add_right h).const_mul _
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  calc ∫ y, gaussianPDFReal 0 1 y • Real.exp (-(a * (τ + y) ^ 2))
      ≤ ∫ y, (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-b * (y + h) ^ 2) :=
        integral_mono_of_nonneg (ae_of_all _ fun y => smul_nonneg (gaussianPDFReal_nonneg 0 1 y)
          (Real.exp_pos _).le) hint (ae_of_all _ hpt)
    _ = (Real.sqrt (2 * Real.pi))⁻¹ * Real.sqrt (Real.pi / b) := by
        rw [integral_const_mul, integral_add_right_eq_self (fun y => Real.exp (-b * y ^ 2)) h,
          integral_gaussian]
    _ = (1 + 2 * a) ^ (-(1 / 2 : ℝ)) := by
        rw [Real.rpow_neg (by positivity), ← Real.sqrt_eq_rpow,
          show Real.pi / b = 2 * Real.pi / (1 + 2 * a) by simp only [b]; field_simp; ring,
          Real.sqrt_div (by positivity)]
        have : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
        have : 0 < Real.sqrt (1 + 2 * a) := Real.sqrt_pos.2 (by positivity)
        field_simp

/-- E e^{−λ V} ≤ (1 + 2λc_*)^{−m/2} for λ ≥ 0, V = Σ c (τ + x)², when at least m weights are ≥ c_* ≥ 0: the
    expectation factorises, each factor is ≤ (1 + 2λc_k)^{−1/2} ≤ 1. -/
lemma integral_exp_neg_V_le {n : ℕ} {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) {cs l : ℝ} (hcs : 0 ≤ cs) (hl : 0 ≤ l)
    {m : ℕ} (hS : m ≤ (Finset.univ.filter fun k => cs ≤ c k).card) (τ : ℝ) :
    ∫ x, Real.exp (-(l * ∑ k, c k * (τ + x k) ^ 2)) ∂γ n ≤ (1 + 2 * l * cs) ^ (-((m : ℝ) / 2)) := by
  have hprod : ∀ x : Fin n → ℝ, Real.exp (-(l * ∑ k, c k * (τ + x k) ^ 2)) =
      ∏ k, Real.exp (-((l * c k) * (τ + x k) ^ 2)) := fun x => by
    rw [← Real.exp_sum, Finset.mul_sum, ← Finset.sum_neg_distrib]
    exact congrArg Real.exp (Finset.sum_congr rfl fun k _ => by ring)
  simp_rw [hprod]
  rw [integral_fintype_prod_eq_prod (fun k y => Real.exp (-((l * c k) * (τ + y) ^ 2)))]
  set G := (1 + 2 * l * cs) ^ (-(1 / 2 : ℝ))
  have hG0 : 0 ≤ G := Real.rpow_nonneg (by positivity) _
  have hG1 : G ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos (by nlinarith) (by norm_num)
  have hfac : ∀ k, ∫ y, Real.exp (-((l * c k) * (τ + y) ^ 2)) ∂N1 ≤ if cs ≤ c k then G else 1 := fun k => by
    refine (integral_exp_shift_le (mul_nonneg hl (hc0 k)) τ).trans ?_
    split_ifs with hk
    · exact Real.rpow_le_rpow_of_nonpos (by positivity) (by nlinarith) (by norm_num)
    · exact Real.rpow_le_one_of_one_le_of_nonpos (by nlinarith [hc0 k]) (by norm_num)
  calc ∏ k, ∫ y, Real.exp (-((l * c k) * (τ + y) ^ 2)) ∂N1
      ≤ ∏ k, (if cs ≤ c k then G else 1) :=
        Finset.prod_le_prod₀ (fun k _ => integral_nonneg fun y => (Real.exp_pos _).le) fun k _ => hfac k
    _ = G ^ (Finset.univ.filter fun k => cs ≤ c k).card := by
        rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]
    _ ≤ G ^ m := pow_le_pow_of_le_one hG0 hG1 hS
    _ = (1 + 2 * l * cs) ^ (-((m : ℝ) / 2)) := by
        rw [← Real.rpow_mul_natCast (by positivity)]
        ring_nf

/-- E[1/V] ≤ 1/((m − 2) c_*) for V = Σ c (τ + x)² under iid N(0, 1), at every shift τ, when at least m ≥ 3 weights
    are ≥ c_* > 0 (and 1/V is integrable). -/
theorem neg_moment {n : ℕ} {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) {cs : ℝ} (hcs : 0 < cs) {m : ℕ} (hm : 3 ≤ m)
    (hS : m ≤ (Finset.univ.filter fun k => cs ≤ c k).card) (τ : ℝ) :
    Integrable (fun x : Fin n → ℝ => 1 / ∑ k, c k * (τ + x k) ^ 2) (γ n) ∧
      ∫ x, 1 / ∑ k, c k * (τ + x k) ^ 2 ∂γ n ≤ 1 / (((m : ℝ) - 2) * cs) := by
  set V : (Fin n → ℝ) → ℝ := fun x => ∑ k, c k * (τ + x k) ^ 2
  have hV0 : ∀ x, 0 ≤ V x := fun x => Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k) (sq_nonneg _)
  have hm3 : (3 : ℝ) ≤ m := by exact_mod_cast hm
  have hpt : ∀ x, ENNReal.ofReal (1 / V x) ≤ ∫⁻ l in Ioi 0, ENNReal.ofReal (Real.exp (-(l * V x))) := fun x => by
    rcases (hV0 x).eq_or_lt with h | h
    · rw [← h]
      simp
    · rw [lintegral_exp_neg_mul h]
  have hmeas : Measurable fun p : (Fin n → ℝ) × ℝ => ENNReal.ofReal (Real.exp (-(p.2 * V p.1))) := by
    simp only [V]
    fun_prop
  have hlin : ∫⁻ x, ENNReal.ofReal (1 / V x) ∂γ n ≤ ENNReal.ofReal (1 / (((m : ℝ) - 2) * cs)) := by
    calc ∫⁻ x, ENNReal.ofReal (1 / V x) ∂γ n
        ≤ ∫⁻ x, (∫⁻ l in Ioi 0, ENNReal.ofReal (Real.exp (-(l * V x)))) ∂γ n := lintegral_mono hpt
      _ = ∫⁻ l in Ioi 0, ∫⁻ x, ENNReal.ofReal (Real.exp (-(l * V x))) ∂γ n :=
          lintegral_lintegral_swap hmeas.aemeasurable
      _ ≤ ∫⁻ l in Ioi 0, ENNReal.ofReal ((1 + 2 * l * cs) ^ (-((m : ℝ) / 2))) := by
          refine setLIntegral_mono' measurableSet_Ioi fun l hl => ?_
          have hi : Integrable (fun x => Real.exp (-(l * V x))) (γ n) :=
            Integrable.of_bound (by fun_prop) 1 (ae_of_all _ fun x => by
              rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
              exact neg_nonpos.2 (mul_nonneg (mem_Ioi.1 hl).le (hV0 x)))
          rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun x => (Real.exp_pos _).le)]
          exact ENNReal.ofReal_le_ofReal (integral_exp_neg_V_le hc0 hcs.le (mem_Ioi.1 hl).le hS τ)
      _ = ENNReal.ofReal (1 / (((m : ℝ) - 2) * cs)) := by
          rw [lintegral_rpow_neg hcs (by linarith)]
          congr 1
          field_simp
  have hint : Integrable (fun x => 1 / V x) (γ n) := by
    have hm : Measurable fun x => ENNReal.ofReal (1 / V x) := by
      simp only [V]
      fun_prop
    have h := integrable_toReal_of_lintegral_ne_top hm.aemeasurable (ne_top_of_le_ne_top ENNReal.ofReal_ne_top hlin)
    simp only [ENNReal.toReal_ofReal (div_nonneg zero_le_one (hV0 _))] at h
    exact h
  refine ⟨hint, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun x => div_nonneg zero_le_one (hV0 x))
    hint.aestronglyMeasurable]
  have : (0 : ℝ) < (m : ℝ) - 2 := by linarith
  exact ENNReal.toReal_le_of_le_ofReal (by positivity) hlin

/-- exp(−1/b) ≤ b^j when j (1 − b) ≤ 1: log b ≥ 1 − 1/b. -/
lemma exp_neg_inv_le_pow {b : ℝ} (hb0 : 0 < b) {j : ℕ} (hj : (j : ℝ) * (1 - b) ≤ 1) :
    Real.exp (-(1 / b)) ≤ b ^ j := by
  rw [← Real.rpow_natCast, Real.rpow_def_of_pos hb0, Real.exp_le_exp]
  have hlog := Real.one_sub_inv_le_log_of_pos hb0
  have h1 : (j : ℝ) * (1 - b⁻¹) = -((j * (1 - b)) / b) := by
    field_simp
    ring
  have h2 : (j * (1 - b)) / b ≤ 1 / b := div_le_div_of_nonneg_right hj hb0.le
  nlinarith [mul_le_mul_of_nonneg_left hlog (Nat.cast_nonneg j)]

/-- The EMA bound (1 − b^(t+1)) / (j (1 − b) b^(j+1)) ≤ 3 e^{1/b} / b², when 1 ≤ j, j (1 − b) ≤ 1, and either the
    block is the whole window (t + 1 ≤ j + 2) or it spans 1/(1 − b) steps (b < j (1 − b)). -/
lemma ema_block_le {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {t j : ℕ} (hj1 : 1 ≤ j) (hj : (j : ℝ) * (1 - b) ≤ 1)
    (hcase : t + 1 ≤ j + 2 ∨ b < j * (1 - b)) :
    (1 - b ^ (t + 1)) / (j * (1 - b) * b ^ (j + 1)) ≤ 3 * Real.exp (1 / b) / b ^ 2 := by
  have hδ : 0 < 1 - b := by linarith
  have hj1' : (1 : ℝ) ≤ j := by exact_mod_cast hj1
  have hbj : 0 < b ^ j := pow_pos hb0 j
  -- 1 − b^(t+1) ≤ 3 j (1 − b) / b
  have hnum : 1 - b ^ (t + 1) ≤ 3 * (j * (1 - b)) / b := by
    rw [le_div_iff₀ hb0]
    rcases hcase with h | h
    · have hb := one_add_mul_le_pow (a := -(1 - b)) (by linarith) (t + 1)
      have ht : ((t + 1 : ℕ) : ℝ) ≤ j + 2 := by exact_mod_cast h
      rw [show 1 + -(1 - b) = b by ring] at hb
      have h1 : 1 - b ^ (t + 1) ≤ 3 * (j * (1 - b)) := by
        nlinarith [mul_le_mul_of_nonneg_right ht hδ.le]
      have h0 : 0 ≤ 1 - b ^ (t + 1) := by linarith [pow_le_one₀ hb0.le hb1.le (n := t + 1)]
      nlinarith [mul_le_mul_of_nonneg_left hb1.le h0]
    · nlinarith [pow_nonneg hb0.le (t + 1)]
  have hexp := exp_neg_inv_le_pow hb0 hj
  rw [Real.exp_neg, inv_le_iff_one_le_mul₀ (Real.exp_pos _)] at hexp
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  calc (1 - b ^ (t + 1)) * b ^ 2 ≤ 3 * (j * (1 - b)) / b * b ^ 2 :=
        mul_le_mul_of_nonneg_right hnum (by positivity)
    _ = 3 * (j * (1 - b)) * b * 1 := by field_simp
    _ ≤ 3 * (j * (1 - b)) * b * (b ^ j * Real.exp (1 / b)) := by gcongr
    _ = 3 * Real.exp (1 / b) * (j * (1 - b) * b ^ (j + 1)) := by ring

/-- For the shipped β2 row at step t + 1 ≥ 3 (`emaRow`, 0 < b < 1) and every shift τ: E[1/V] ≤ 3 e^{1/b} / b², uniform
    in t. The block of the j + 2 newest weights, j = min(t − 1, ⌊1/(1 − b)⌋), all ≥ (1 − b) b^(j+1)/(1 − b^(t+1)). -/
theorem ema_neg_moment {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {K : ℕ} (t : Fin K) (ht : 2 ≤ (t : ℕ)) (τ : ℝ) :
    Integrable (fun x : Fin K → ℝ => 1 / ∑ k, emaRow b t k * (τ + x k) ^ 2) (γ K) ∧
      ∫ x, 1 / ∑ k, emaRow b t k * (τ + x k) ^ 2 ∂γ K ≤ 3 * Real.exp (1 / b) / b ^ 2 := by
  have hδ : 0 < 1 - b := by linarith
  set N := ⌊1 / (1 - b)⌋₊
  have hN1 : 1 ≤ N := Nat.le_floor (by rw [Nat.cast_one, le_div_iff₀ hδ]; linarith)
  have hNle : (N : ℝ) * (1 - b) ≤ 1 := by
    have := Nat.floor_le (one_div_pos.2 hδ).le
    rwa [le_div_iff₀ hδ] at this
  have hNgt : b < N * (1 - b) := by
    have := Nat.lt_floor_add_one (1 / (1 - b))
    rw [div_lt_iff₀ hδ] at this
    linarith
  set j := min ((t : ℕ) - 1) N
  have hj1 : 1 ≤ j := le_min (by omega) hN1
  have hjt : j + 1 ≤ (t : ℕ) := by omega
  have hj : (j : ℝ) * (1 - b) ≤ 1 :=
    le_trans (mul_le_mul_of_nonneg_right (by exact_mod_cast min_le_right _ _) hδ.le) hNle
  have hcase : (t : ℕ) + 1 ≤ j + 2 ∨ b < j * (1 - b) := by
    rcases le_total ((t : ℕ) - 1) N with h | h
    · left
      have : j = (t : ℕ) - 1 := min_eq_left h
      omega
    · right
      have : j = N := min_eq_right h
      rw [this]
      exact hNgt
  have hbt : b ^ ((t : ℕ) + 1) < 1 := pow_lt_one₀ hb0.le hb1 (by omega)
  set cs := (1 - b) * b ^ (j + 1) / (1 - b ^ ((t : ℕ) + 1))
  have hcs : 0 < cs := div_pos (mul_pos hδ (pow_pos hb0 _)) (by linarith)
  -- the j + 2 newest weights are ≥ cs
  have hS : j + 2 ≤ (Finset.univ.filter fun k => cs ≤ emaRow b t k).card := by
    set k0 : Fin K := ⟨(t : ℕ) - (j + 1), by omega⟩
    have hsub : Finset.Icc k0 t ⊆ Finset.univ.filter fun k => cs ≤ emaRow b t k := fun k hk => by
      rw [Finset.mem_Icc] at hk
      have hk0 : (t : ℕ) - (j + 1) ≤ k := hk.1
      have hkt : (k : ℕ) ≤ t := hk.2
      rw [Finset.mem_filter]
      refine ⟨Finset.mem_univ _, ?_⟩
      simp only [emaRow, hk.2, ↓reduceIte, Ops.emaWeight, cs]
      refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_of_le_one hb0.le hb1.le (by omega)) hδ.le) (by linarith)
    have hcard := Finset.card_le_card hsub
    rw [Fin.card_Icc] at hcard
    have : (t : ℕ) + 1 - k0 = j + 2 := by simp only [k0]; omega
    omega
  obtain ⟨hint, hle⟩ := neg_moment (fun k => emaRow_nonneg hb0.le hb1 t k) hcs (by omega : 3 ≤ j + 2) hS τ
  refine ⟨hint, hle.trans (le_of_eq_of_le ?_ (ema_block_le hb0 hb1 hj1 hj hcase))⟩
  have hj0 : (j : ℝ) ≠ 0 := by positivity
  have h1 : 1 - b ^ ((t : ℕ) + 1) ≠ 0 := by linarith
  have h2 : (1 - b) * b ^ (j + 1) ≠ 0 := by positivity
  rw [show ((j + 2 : ℕ) : ℝ) - 2 = j by push_cast; ring]
  simp only [cs]
  field_simp

end TensorEngine.AdamSde
