/- Negative moments of the Adam denominator (`claims/adam_sde.py`): for V = Σ_k c_k (τ + x_k)² under iid N(0, 1) and
   m > 2p weights c_k ≥ c_* > 0, E[1/V^p] ≤ (p/((m − 2p) c_*))^p/(p − 1)!, at every shift τ. Route:
   1/V^p = ∫_0^∞ λ^{p−1} e^{−λV} dλ/(p − 1)! (Γ integral, Tonelli), E e^{−a(τ + ξ)²} ≤ (1 + 2a)^{−1/2} (completing the
   square), the product over the m large weights, Bernoulli λ^{p−1} ≤ ((1 + 2λc_*)^α/(2c_*(α − 1)))^{p−1} at α = m/(2p),
   and ∫_0^∞ (1 + 2λc_*)^{−α} dλ = 1/(2c_*(α − 1)). For the shipped β2 rows at step ≥ 2p + 1 a block of
   min(t + 1, ⌊1/(1 − β2)⌋ + 2p) newest weights gives (p (2p + 1) e^{1/β2}/β2^{2p})^p/(p − 1)!, uniform in t. -/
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

/-- q!/v^(q+1) = ∫_0^∞ λ^q e^{−λ v} dλ for v > 0 (the Γ integral). -/
lemma lintegral_pow_mul_exp_neg_mul {v : ℝ} (hv : 0 < v) (q : ℕ) :
    ∫⁻ l in Ioi 0, ENNReal.ofReal (l ^ q * Real.exp (-(l * v))) = ENNReal.ofReal (q.factorial / v ^ (q + 1)) := by
  have h : ∫ l in Ioi 0, l ^ q * Real.exp (-(l * v)) = q.factorial / v ^ (q + 1) := by
    rw [setIntegral_congr_fun measurableSet_Ioi (g := fun l => l ^ ((q : ℝ) + 1 - 1) * Real.exp (-(v * l)))
        fun l _ => by simp only [add_sub_cancel_right, Real.rpow_natCast, mul_comm v l],
      Real.integral_rpow_mul_exp_neg_mul_Ioi (by positivity) hv, Real.Gamma_nat_eq_factorial, ← Nat.cast_add_one,
      Real.rpow_natCast, one_div_pow]
    field_simp
  have hpos : 0 < (q.factorial : ℝ) / v ^ (q + 1) := by positivity
  rw [← ofReal_integral_eq_lintegral_ofReal (Integrable.of_integral_ne_zero (h ▸ hpos.ne'))
    ((ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun l hl => by have := mem_Ioi.1 hl; positivity)), h]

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

/-- l^q (1 + 2lc)^{−α(q+1)} ≤ (2c(α − 1))^{−q} (1 + 2lc)^{−α} for l ≥ 0, c > 0, α > 1: by Bernoulli,
    2lc(α − 1) ≤ (1 + 2lc)^α. -/
lemma pow_mul_rpow_le {c l α : ℝ} (hc : 0 < c) (hl : 0 ≤ l) (hα : 1 < α) (q : ℕ) :
    l ^ q * (1 + 2 * l * c) ^ (-(α * (q + 1))) ≤ (1 / (2 * c * (α - 1))) ^ q * (1 + 2 * l * c) ^ (-α) := by
  set y := 1 + 2 * l * c
  have hlc : 0 ≤ 2 * l * c := by positivity
  have hy : 0 < y := by positivity
  have hα1 : 0 < 2 * c * (α - 1) := mul_pos (by positivity) (by linarith)
  have hb := one_add_mul_self_le_rpow_one_add (s := 2 * l * c) (by linarith) hα.le
  have hl' : l ≤ 1 / (2 * c * (α - 1)) * y ^ α := by
    rw [one_div_mul_eq_div, le_div_iff₀ hα1]
    nlinarith
  calc l ^ q * y ^ (-(α * (q + 1))) ≤ (1 / (2 * c * (α - 1)) * y ^ α) ^ q * y ^ (-(α * (q + 1))) := by
        gcongr
    _ = (1 / (2 * c * (α - 1))) ^ q * y ^ (-α) := by
        rw [mul_pow, mul_assoc, ← Real.rpow_natCast (y ^ α), ← Real.rpow_mul hy.le, ← Real.rpow_add hy]
        congr 2
        ring

/-- E[1/V^p] ≤ (p/((m − 2p) c_*))^p / (p − 1)! for V = Σ c (τ + x)² under iid N(0, 1), at every shift τ, when at least
    m > 2p weights are ≥ c_* > 0: 1/V^p = ∫_0^∞ λ^{p−1} e^{−λV} dλ/(p − 1)!, Tonelli, `integral_exp_neg_V_le`, and
    `pow_mul_rpow_le` at α = m/(2p). -/
theorem neg_moment {n : ℕ} {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) {cs : ℝ} (hcs : 0 < cs) {p m : ℕ} (hp : 1 ≤ p)
    (hm : 2 * p < m) (hS : m ≤ (Finset.univ.filter fun k => cs ≤ c k).card) (τ : ℝ) :
    Integrable (fun x : Fin n → ℝ => 1 / (∑ k, c k * (τ + x k) ^ 2) ^ p) (γ n) ∧
      ∫ x, 1 / (∑ k, c k * (τ + x k) ^ 2) ^ p ∂γ n ≤
        ((p : ℝ) / (((m : ℝ) - 2 * p) * cs)) ^ p / (p - 1).factorial := by
  obtain ⟨q, rfl⟩ : ∃ q, p = q + 1 := ⟨p - 1, by omega⟩
  rw [Nat.add_sub_cancel]
  set V : (Fin n → ℝ) → ℝ := fun x => ∑ k, c k * (τ + x k) ^ 2
  have hV0 : ∀ x, 0 ≤ V x := fun x => Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k) (sq_nonneg _)
  have hmq : 2 * ((q : ℝ) + 1) < m := by exact_mod_cast hm
  set α : ℝ := (m : ℝ) / (2 * ((q : ℝ) + 1))
  have hα : 1 < α := by rw [lt_div_iff₀ (by positivity)]; linarith
  have hmα : (m : ℝ) / 2 = α * ((q : ℝ) + 1) := by simp only [α]; field_simp
  set F : ENNReal := ENNReal.ofReal (1 / q.factorial)
  have hpt : ∀ x, ENNReal.ofReal (1 / V x ^ (q + 1)) ≤
      F * ∫⁻ l in Ioi 0, ENNReal.ofReal (l ^ q * Real.exp (-(l * V x))) := fun x => by
    rcases (hV0 x).eq_or_lt with h | h
    · rw [← h]
      simp
    · rw [lintegral_pow_mul_exp_neg_mul h, ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
      field_simp
  have hmeas : Measurable fun p : (Fin n → ℝ) × ℝ => ENNReal.ofReal (p.2 ^ q * Real.exp (-(p.2 * V p.1))) := by
    simp only [V]
    fun_prop
  have hinner : ∀ l ∈ Ioi (0 : ℝ), ∫⁻ x, ENNReal.ofReal (l ^ q * Real.exp (-(l * V x))) ∂γ n ≤
      ENNReal.ofReal (l ^ q * (1 + 2 * l * cs) ^ (-((m : ℝ) / 2))) := fun l hl => by
    have hl0 : 0 ≤ l := (mem_Ioi.1 hl).le
    have hi : Integrable (fun x => Real.exp (-(l * V x))) (γ n) :=
      Integrable.of_bound (by fun_prop) 1 (ae_of_all _ fun x => by
        rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
        exact neg_nonpos.2 (mul_nonneg hl0 (hV0 x)))
    rw [← ofReal_integral_eq_lintegral_ofReal (hi.const_mul _)
      (ae_of_all _ fun x => mul_nonneg (pow_nonneg hl0 q) (Real.exp_pos _).le), integral_const_mul]
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (integral_exp_neg_V_le hc0 hcs.le hl0 hS τ)
      (pow_nonneg hl0 q))
  set B : ℝ := 1 / (2 * cs * (α - 1))
  have hB : (((q + 1 : ℕ) : ℝ) / (((m : ℝ) - 2 * ((q + 1 : ℕ) : ℝ)) * cs)) = B := by
    have : (0 : ℝ) < m - 2 * ((q : ℝ) + 1) := by linarith
    simp only [B, α]
    push_cast
    field_simp
  have hlin : ∫⁻ x, ENNReal.ofReal (1 / V x ^ (q + 1)) ∂γ n ≤ ENNReal.ofReal (B ^ (q + 1) / q.factorial) := by
    calc ∫⁻ x, ENNReal.ofReal (1 / V x ^ (q + 1)) ∂γ n
        ≤ ∫⁻ x, F * (∫⁻ l in Ioi 0, ENNReal.ofReal (l ^ q * Real.exp (-(l * V x)))) ∂γ n := lintegral_mono hpt
      _ = F * ∫⁻ l in Ioi 0, ∫⁻ x, ENNReal.ofReal (l ^ q * Real.exp (-(l * V x))) ∂γ n := by
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_lintegral_swap hmeas.aemeasurable]
      _ ≤ F * ∫⁻ l in Ioi 0, ENNReal.ofReal (B ^ q * (1 + 2 * l * cs) ^ (-α)) := by
          refine mul_le_mul_right (setLIntegral_mono' measurableSet_Ioi fun l hl => (hinner l hl).trans ?_) F
          rw [hmα]
          exact ENNReal.ofReal_le_ofReal (pow_mul_rpow_le hcs (mem_Ioi.1 hl).le hα q)
      _ = ENNReal.ofReal (B ^ (q + 1) / q.factorial) := by
          simp_rw [ENNReal.ofReal_mul (pow_nonneg (by positivity : 0 ≤ B) q)]
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_rpow_neg hcs hα, ← ENNReal.ofReal_mul
            (pow_nonneg (by positivity) q), ← ENNReal.ofReal_mul (by positivity)]
          congr 1
          simp only [B]
          ring
  have hint : Integrable (fun x => 1 / V x ^ (q + 1)) (γ n) := by
    have hmV : Measurable fun x => ENNReal.ofReal (1 / V x ^ (q + 1)) := by
      simp only [V]
      fun_prop
    have h := integrable_toReal_of_lintegral_ne_top hmV.aemeasurable (ne_top_of_le_ne_top ENNReal.ofReal_ne_top hlin)
    simp only [ENNReal.toReal_ofReal (div_nonneg zero_le_one (pow_nonneg (hV0 _) _))] at h
    exact h
  refine ⟨hint, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun x => div_nonneg zero_le_one (pow_nonneg (hV0 x) _))
    hint.aestronglyMeasurable, hB]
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

/-- The EMA block bound (1 − b^(t+1)) / (j (1 − b) b^(j+r)) ≤ (r + 2) e^{1/b} / b^(r+1), when 1 ≤ j, j (1 − b) ≤ 1,
    and either the block of j + r + 1 weights is the whole window (t + 1 ≤ j + r + 1) or j spans 1/(1 − b) steps
    (b < j (1 − b)). -/
lemma ema_block_le {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {t j r : ℕ} (hj1 : 1 ≤ j) (hj : (j : ℝ) * (1 - b) ≤ 1)
    (hcase : t + 1 ≤ j + r + 1 ∨ b < j * (1 - b)) :
    (1 - b ^ (t + 1)) / (j * (1 - b) * b ^ (j + r)) ≤ (r + 2) * Real.exp (1 / b) / b ^ (r + 1) := by
  have hδ : 0 < 1 - b := by linarith
  have hj1' : (1 : ℝ) ≤ j := by exact_mod_cast hj1
  have hbj : 0 < b ^ j := pow_pos hb0 j
  have hr0 : (0 : ℝ) ≤ r := Nat.cast_nonneg r
  -- 1 − b^(t+1) ≤ (r + 2) j (1 − b) / b
  have hnum : 1 - b ^ (t + 1) ≤ (r + 2) * (j * (1 - b)) / b := by
    rw [le_div_iff₀ hb0]
    rcases hcase with h | h
    · have hb := one_add_mul_le_pow (a := -(1 - b)) (by linarith) (t + 1)
      have ht : ((t + 1 : ℕ) : ℝ) ≤ j + r + 1 := by exact_mod_cast h
      rw [show 1 + -(1 - b) = b by ring] at hb
      have hjr : ((j : ℝ) + r + 1) * (1 - b) ≤ (r + 2) * (j * (1 - b)) := by
        have : (j : ℝ) + r + 1 ≤ (r + 2) * j := by nlinarith
        nlinarith
      have h1 : 1 - b ^ (t + 1) ≤ (r + 2) * (j * (1 - b)) := by
        nlinarith [mul_le_mul_of_nonneg_right ht hδ.le]
      have h0 : 0 ≤ 1 - b ^ (t + 1) := by linarith [pow_le_one₀ hb0.le hb1.le (n := t + 1)]
      nlinarith [mul_le_mul_of_nonneg_left hb1.le h0]
    · nlinarith [pow_nonneg hb0.le (t + 1), mul_nonneg hr0 (mul_nonneg (by linarith : (0 : ℝ) ≤ j) hδ.le)]
  have hexp := exp_neg_inv_le_pow hb0 hj
  rw [Real.exp_neg, inv_le_iff_one_le_mul₀ (Real.exp_pos _)] at hexp
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  calc (1 - b ^ (t + 1)) * b ^ (r + 1) ≤ (r + 2) * (j * (1 - b)) / b * b ^ (r + 1) :=
        mul_le_mul_of_nonneg_right hnum (by positivity)
    _ = (r + 2) * (j * (1 - b)) * b ^ r * 1 := by field_simp; ring
    _ ≤ (r + 2) * (j * (1 - b)) * b ^ r * (b ^ j * Real.exp (1 / b)) := by gcongr
    _ = (r + 2) * Real.exp (1 / b) * (j * (1 - b) * b ^ (j + r)) := by ring

/-- E[1/V^p] for the shipped β2 row at step t + 1 ≥ 2p + 1 (`emaRow`, 0 < b < 1), every shift τ, uniform in t:
    ≤ (p (2p + 1) e^{1/b} / b^(2p))^p / (p − 1)!. The block of the j + 2p newest weights, j = min(t + 1 − 2p, ⌊1/(1 − b)⌋),
    all ≥ (1 − b) b^(j+2p−1)/(1 − b^(t+1)). -/
theorem ema_neg_moment {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {p : ℕ} (hp : 1 ≤ p) {K : ℕ} (t : Fin K)
    (ht : 2 * p ≤ (t : ℕ)) (τ : ℝ) :
    Integrable (fun x : Fin K → ℝ => 1 / (∑ k, emaRow b t k * (τ + x k) ^ 2) ^ p) (γ K) ∧
      ∫ x, 1 / (∑ k, emaRow b t k * (τ + x k) ^ 2) ^ p ∂γ K ≤
        ((p : ℝ) * (2 * p + 1) * Real.exp (1 / b) / b ^ (2 * p)) ^ p / (p - 1).factorial := by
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
  set j := min ((t : ℕ) + 1 - 2 * p) N
  have hj1 : 1 ≤ j := le_min (by omega) hN1
  have hjt : j + 2 * p ≤ (t : ℕ) + 1 := by omega
  have hj : (j : ℝ) * (1 - b) ≤ 1 :=
    le_trans (mul_le_mul_of_nonneg_right (by exact_mod_cast min_le_right _ _) hδ.le) hNle
  have hcase : (t : ℕ) + 1 ≤ j + (2 * p - 1) + 1 ∨ b < j * (1 - b) := by
    rcases le_total ((t : ℕ) + 1 - 2 * p) N with h | h
    · left
      have : j = (t : ℕ) + 1 - 2 * p := min_eq_left h
      omega
    · right
      have : j = N := min_eq_right h
      rw [this]
      exact hNgt
  have hbt : b ^ ((t : ℕ) + 1) < 1 := pow_lt_one₀ hb0.le hb1 (by omega)
  set cs := (1 - b) * b ^ (j + (2 * p - 1)) / (1 - b ^ ((t : ℕ) + 1))
  have hcs : 0 < cs := div_pos (mul_pos hδ (pow_pos hb0 _)) (by linarith)
  -- the j + 2p newest weights are ≥ cs
  have hS : j + 2 * p ≤ (Finset.univ.filter fun k => cs ≤ emaRow b t k).card := by
    set k0 : Fin K := ⟨(t : ℕ) + 1 - (j + 2 * p), by omega⟩
    have hsub : Finset.Icc k0 t ⊆ Finset.univ.filter fun k => cs ≤ emaRow b t k := fun k hk => by
      rw [Finset.mem_Icc] at hk
      have hk0 : (t : ℕ) + 1 - (j + 2 * p) ≤ k := hk.1
      have hkt : (k : ℕ) ≤ t := hk.2
      rw [Finset.mem_filter]
      refine ⟨Finset.mem_univ _, ?_⟩
      simp only [emaRow, hk.2, ↓reduceIte, Ops.emaWeight, cs]
      refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_of_le_one hb0.le hb1.le (by omega)) hδ.le) (by linarith)
    have hcard := Finset.card_le_card hsub
    rw [Fin.card_Icc] at hcard
    have : (t : ℕ) + 1 - k0 = j + 2 * p := by simp only [k0]; omega
    omega
  obtain ⟨hint, hle⟩ := neg_moment (fun k => emaRow_nonneg hb0.le hb1 t k) hcs hp (by omega : 2 * p < j + 2 * p) hS τ
  have hjc : ((j + 2 * p : ℕ) : ℝ) - 2 * p = j := by push_cast; ring
  rw [hjc] at hle
  refine ⟨hint, hle.trans (div_le_div_of_nonneg_right (pow_le_pow_left₀ (by positivity) ?_ p) (by positivity))⟩
  have hblock := ema_block_le hb0 hb1 hj1 hj hcase
  have hr : ((2 * p - 1 : ℕ) : ℝ) = 2 * p - 1 := by rw [Nat.cast_sub (by omega)]; push_cast; ring
  rw [hr, show 2 * p - 1 + 1 = 2 * p by omega, show (2 * (p : ℝ) - 1 + 2) = 2 * p + 1 by ring] at hblock
  have h1 : 1 - b ^ ((t : ℕ) + 1) ≠ 0 := by linarith
  calc (p : ℝ) / (j * cs) = p * ((1 - b ^ ((t : ℕ) + 1)) / (j * (1 - b) * b ^ (j + (2 * p - 1)))) := by
        simp only [cs]
        field_simp
    _ ≤ p * ((2 * p + 1) * Real.exp (1 / b) / b ^ (2 * p)) := by gcongr
    _ = p * (2 * p + 1) * Real.exp (1 / b) / b ^ (2 * p) := by ring

end TensorEngine.AdamSde
