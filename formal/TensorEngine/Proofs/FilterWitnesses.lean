/- Proofs for `tensor_engine/claims/filter_witnesses.py`: counterexamples to universal readings of response
   assumptions. -/
import TensorEngine.Generated.FilterWitnesses
import TensorEngine.OpsReal.Updates
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

open MeasureTheory

namespace TensorEngine

/-- The derivative at r = 0 of a two-step window's step (a0 (r + x) + a1 (r + y)) / (sqrt (c0 (r + x)^2 +
    c1 (r + y)^2) + e): the shape of `Ops.adamUpdate_eq` at t = 2. -/
noncomputable def Hs (a0 a1 c0 c1 e x y : ℝ) : ℝ :=
  (a0 + a1) / (Real.sqrt (c0 * x ^ 2 + c1 * y ^ 2) + e) -
    (a0 * x + a1 * y) * ((c0 * x + c1 * y) / Real.sqrt (c0 * x ^ 2 + c1 * y ^ 2)) /
      (Real.sqrt (c0 * x ^ 2 + c1 * y ^ 2) + e) ^ 2

lemma window_step_deriv {a0 a1 c0 c1 e x y : ℝ} (he : 0 < e) (hq : 0 < c0 * x ^ 2 + c1 * y ^ 2) :
    HasDerivAt (fun r : ℝ => (a0 * (r + x) + a1 * (r + y)) /
      (Real.sqrt (c0 * (r + x) ^ 2 + c1 * (r + y) ^ 2) + e)) (Hs a0 a1 c0 c1 e x y) 0 := by
  have hx : HasDerivAt (fun r : ℝ => r + x) 1 0 := (hasDerivAt_id 0).add_const x
  have hy : HasDerivAt (fun r : ℝ => r + y) 1 0 := (hasDerivAt_id 0).add_const y
  have hq2 : HasDerivAt (fun r : ℝ => c0 * (r + x) ^ 2 + c1 * (r + y) ^ 2)
      (c0 * (2 * x) + c1 * (2 * y)) 0 := by
    have := HasDerivAt.fun_add (HasDerivAt.const_mul c0 (hx.pow 2)) (HasDerivAt.const_mul c1 (hy.pow 2))
    simpa using this
  have hs := hq2.sqrt (by simpa using hq.ne')
  have hn : HasDerivAt (fun r : ℝ => a0 * (r + x) + a1 * (r + y)) (a0 + a1) 0 := by
    have := HasDerivAt.fun_add (HasDerivAt.const_mul a0 hx) (HasDerivAt.const_mul a1 hy)
    simpa using this
  have hD : Real.sqrt (c0 * x ^ 2 + c1 * y ^ 2) + e ≠ 0 := by positivity
  have := HasDerivAt.fun_div hn (HasDerivAt.add_const e hs) (by simpa using hD)
  convert this using 1
  have hsq : Real.sqrt (c0 * x ^ 2 + c1 * y ^ 2) ≠ 0 := (Real.sqrt_pos.2 hq).ne'
  unfold Hs
  simp only [zero_add]
  field_simp

lemma Hs_le {a0 a1 c0 c1 e x y lo hi : ℝ} (hs : 0 ≤ a0 + a1) (he : 0 < e) (hlo : 0 < lo) (hhi : 0 < hi)
    (hl : lo ^ 2 ≤ c0 * x ^ 2 + c1 * y ^ 2) (hh : c0 * x ^ 2 + c1 * y ^ 2 ≤ hi ^ 2)
    (hNS : 0 ≤ (a0 * x + a1 * y) * (c0 * x + c1 * y)) :
    Hs a0 a1 c0 c1 e x y ≤
      (a0 + a1) / (lo + e) - (a0 * x + a1 * y) * (c0 * x + c1 * y) / (hi * (hi + e) ^ 2) := by
  set q := c0 * x ^ 2 + c1 * y ^ 2
  have h1 : lo ≤ Real.sqrt q := Real.le_sqrt_of_sq_le hl
  have h2 : Real.sqrt q ≤ hi := Real.sqrt_le_iff.2 ⟨hhi.le, hh⟩
  have hD : 0 < Real.sqrt q := hlo.trans_le h1
  unfold Hs
  have e1 : (a0 + a1) / (Real.sqrt q + e) ≤ (a0 + a1) / (lo + e) :=
    div_le_div_of_nonneg_left hs (by linarith) (by linarith)
  have e2 : (a0 * x + a1 * y) * (c0 * x + c1 * y) / (hi * (hi + e) ^ 2) ≤
      (a0 * x + a1 * y) * ((c0 * x + c1 * y) / Real.sqrt q) / (Real.sqrt q + e) ^ 2 := by
    have hq : (a0 * x + a1 * y) * ((c0 * x + c1 * y) / Real.sqrt q) / (Real.sqrt q + e) ^ 2 =
        (a0 * x + a1 * y) * (c0 * x + c1 * y) / (Real.sqrt q * (Real.sqrt q + e) ^ 2) := by
      field_simp
    rw [hq]
    apply div_le_div_of_nonneg_left hNS (by positivity)
    have : Real.sqrt q * (Real.sqrt q + e) ^ 2 ≤ hi * (hi + e) ^ 2 := by
      apply mul_le_mul h2 (pow_le_pow_left₀ (by positivity) (by linarith) 2) (by positivity) hhi.le
    linarith
  linarith

lemma emaWeights_two {b : ℝ} (hb : 0 ≤ b) (hb1 : b < 1) :
    Ops.emaWeights b 2 0 = b / (1 + b) ∧ Ops.emaWeights b 2 1 = 1 / (1 + b) := by
  have h1 : (1 - b) ≠ 0 := by linarith
  have h2 : (1 + b) ≠ 0 := by linarith
  have h3 : 1 - b ^ 2 = (1 - b) * (1 + b) := by ring
  simp only [Ops.emaWeights, Ops.emaWeight]
  norm_num
  rw [h3]
  constructor <;> field_simp

theorem adam_negative_susceptibility_identity_holds : adam_negative_susceptibility_identity := by
  refine ⟨![1, 3, -1000], ![500 / 1002, 500 / 1002, 2 / 1002], 1 / 10, 1 / 100, 1 / 1000, ?_, ?_, ?_, ?_,
    by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, ?_⟩
  · intro i; fin_cases i <;> norm_num
  · simp [Fin.sum_univ_three]; norm_num
  · simp [Fin.sum_univ_three]; norm_num
  · simp [Fin.sum_univ_three]; norm_num
  have hw0 := (emaWeights_two (b := 1 / 10) (by norm_num) (by norm_num)).1
  have hw1 := (emaWeights_two (b := 1 / 10) (by norm_num) (by norm_num)).2
  have hv0 := (emaWeights_two (b := 1 / 100) (by norm_num) (by norm_num)).1
  have hv1 := (emaWeights_two (b := 1 / 100) (by norm_num) (by norm_num)).2
  have hstep : ∀ (r x y : ℝ), Ops.adamUpdate (1 / 10) (1 / 100) (1 / 1000)
      (fun k => if k = 1 then r + x else r + y) 2 =
      ((1 / 11 : ℝ) * (r + x) + (10 / 11 : ℝ) * (r + y)) /
        (Real.sqrt ((1 / 101 : ℝ) * (r + x) ^ 2 + (100 / 101 : ℝ) * (r + y) ^ 2) + 1 / 1000) := by
    intro r x y
    rw [Ops.adamUpdate_eq]
    simp only [Fin.sum_univ_two, hw0, hw1, hv0, hv1]
    norm_num
  have hder : ∀ i j : Fin 3, HasDerivAt (fun r : ℝ => (![500 / 1002, 500 / 1002, 2 / 1002] : Fin 3 → ℝ) i *
      (![500 / 1002, 500 / 1002, 2 / 1002] : Fin 3 → ℝ) j *
      Ops.adamUpdate (1 / 10) (1 / 100) (1 / 1000) (fun k => if k = 1 then r + (![1, 3, -1000] : Fin 3 → ℝ) i
        else r + (![1, 3, -1000] : Fin 3 → ℝ) j) 2)
      ((![500 / 1002, 500 / 1002, 2 / 1002] : Fin 3 → ℝ) i * (![500 / 1002, 500 / 1002, 2 / 1002] : Fin 3 → ℝ) j *
        Hs (1 / 11) (10 / 11) (1 / 101) (100 / 101) (1 / 1000) ((![1, 3, -1000] : Fin 3 → ℝ) i)
          ((![1, 3, -1000] : Fin 3 → ℝ) j)) 0 := by
    intro i j
    simp only [hstep]
    refine HasDerivAt.const_mul _ (window_step_deriv (by norm_num) ?_)
    fin_cases i <;> fin_cases j <;> norm_num
  have hsum := HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin 3))) fun i _ =>
    HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin 3))) fun j _ => hder i j
  refine ⟨_, ?_, hsum⟩
  simp only [Fin.sum_univ_three]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
  have h00 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (1)) (y := (1)) (lo := (1)) (hi := ((1001 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h01 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (1)) (y := (3)) (lo := ((1493 : ℝ) / 500)) (hi := ((2987 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h02 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (1)) (y := (-1000)) (lo := ((995037 : ℝ) / 1000)) (hi := ((497519 : ℝ) / 500)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h10 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (3)) (y := (1)) (lo := ((519 : ℝ) / 500)) (hi := ((1039 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h11 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (3)) (y := (3)) (lo := (3)) (hi := ((3001 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h12 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (3)) (y := (-1000)) (lo := ((995037 : ℝ) / 1000)) (hi := ((497519 : ℝ) / 500)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h20 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (-1000)) (y := (1)) (lo := ((24877 : ℝ) / 250)) (hi := ((99509 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h21 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (-1000)) (y := (3)) (lo := ((24887 : ℝ) / 250)) (hi := ((99549 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h22 := Hs_le (a0 := (1/11 : ℝ)) (a1 := (10/11 : ℝ)) (c0 := (1/101 : ℝ)) (c1 := (100/101 : ℝ)) (e := (1/1000 : ℝ)) (x := (-1000)) (y := (-1000)) (lo := (1000)) (hi := ((1000001 : ℝ) / 1000)) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

  norm_num at *
  linarith

section Sign


lemma sign_indicator (r x : ℝ) : Real.sign (x + r) =
    Set.indicator (Set.Ioi (-r)) (fun _ => (1 : ℝ)) x - Set.indicator (Set.Iio (-r)) (fun _ => (1 : ℝ)) x := by
  rcases lt_trichotomy (x + r) 0 with h | h | h
  · rw [Real.sign_of_neg h]
    simp [Set.indicator, show x < -r by linarith, show ¬ (-r < x) by linarith]
  · rw [h, Real.sign_zero]
    simp [Set.indicator, show x = -r by linarith]
  · rw [Real.sign_of_pos h]
    simp [Set.indicator, show -r < x by linarith, show ¬ (x < -r) by linarith]

lemma sign_integral (μ : Measure ℝ) [IsProbabilityMeasure μ] (r : ℝ) :
    ∫ x, Real.sign (x + r) ∂μ = μ.real (Set.Ioi (-r)) - μ.real (Set.Iio (-r)) := by
  simp_rw [sign_indicator]
  rw [integral_sub ((integrable_const (1 : ℝ)).indicator measurableSet_Ioi)
      ((integrable_const (1 : ℝ)).indicator measurableSet_Iio),
    integral_indicator_const _ measurableSet_Ioi, integral_indicator_const _ measurableSet_Iio]
  simp

/-! The uniform law on [-1, 1]. -/

noncomputable def unif : Measure ℝ := ENNReal.ofReal (1 / 2) • volume.restrict (Set.Icc (-1 : ℝ) 1)

lemma unif_real {s : Set ℝ} (hs : MeasurableSet s) :
    unif.real s = (volume (s ∩ Set.Icc (-1 : ℝ) 1)).toReal / 2 := by
  simp [unif, Measure.real, Measure.smul_apply, Measure.restrict_apply hs, ENNReal.toReal_inv, div_eq_inv_mul]

instance : IsProbabilityMeasure unif :=
  ⟨by
    simp only [unif, Measure.smul_apply, Measure.restrict_apply MeasurableSet.univ, Set.univ_inter, Real.volume_Icc,
      smul_eq_mul]
    rw [← ENNReal.ofReal_mul (by norm_num)]
    norm_num⟩

lemma unif_Iic {x : ℝ} (h1 : -1 ≤ x) (h2 : x ≤ 1) : unif.real (Set.Iic x) = (x + 1) / 2 := by
  have hset : Set.Iic x ∩ Set.Icc (-1 : ℝ) 1 = Set.Icc (-1) x := by
    ext y
    simp only [Set.mem_inter_iff, Set.mem_Iic, Set.mem_Icc]
    constructor
    · rintro ⟨a, b, c⟩
      exact ⟨b, a⟩
    · rintro ⟨a, b⟩
      exact ⟨b, a, by linarith⟩
  rw [unif_real measurableSet_Iic, hset, Real.volume_Icc, ENNReal.toReal_ofReal (by linarith)]
  ring

lemma unif_sign {r : ℝ} (h1 : -1 ≤ r) (h2 : r ≤ 1) : ∫ x, Real.sign (x + r) ∂unif = r := by
  have hs1 : Set.Ioi (-r) ∩ Set.Icc (-1 : ℝ) 1 = Set.Ioc (-r) 1 := by
    ext y
    simp only [Set.mem_inter_iff, Set.mem_Ioi, Set.mem_Icc, Set.mem_Ioc]
    constructor
    · rintro ⟨a, b, c⟩
      exact ⟨a, c⟩
    · rintro ⟨a, c⟩
      exact ⟨a, by linarith, c⟩
  have hs2 : Set.Iio (-r) ∩ Set.Icc (-1 : ℝ) 1 = Set.Ico (-1) (-r) := by
    ext y
    simp only [Set.mem_inter_iff, Set.mem_Iio, Set.mem_Icc, Set.mem_Ico]
    constructor
    · rintro ⟨a, b, c⟩
      exact ⟨b, a⟩
    · rintro ⟨b, a⟩
      exact ⟨a, b, by linarith⟩
  rw [sign_integral, unif_real measurableSet_Ioi, unif_real measurableSet_Iio, hs1, hs2, Real.volume_Ioc,
    Real.volume_Ico, ENNReal.toReal_ofReal (by linarith), ENNReal.toReal_ofReal (by linarith)]
  ring

lemma unif_facts : HasDerivAt (fun x => unif.real (Set.Iic x)) (1 / 2) 0 ∧
    HasDerivAt (fun r => ∫ x, Real.sign (x + r) ∂unif) 1 0 := by
  constructor
  · have : HasDerivAt (fun x : ℝ => (x + 1) / 2) (1 / 2) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).add_const 1).div_const 2
    refine this.congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds (by norm_num : (-1 : ℝ) < 0) (by norm_num : (0 : ℝ) < 1)] with x hx
    exact unif_Iic hx.1.le hx.2.le
  · refine (hasDerivAt_id (0 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds (by norm_num : (-1 : ℝ) < 0) (by norm_num : (0 : ℝ) < 1)] with x hx
    exact unif_sign hx.1.le hx.2.le

/-! Finite mixtures of point masses. -/

open Classical in
lemma real_dirac2 {a b : ℝ} {ca cb : ENNReal} (hca : ca ≠ ⊤) (hcb : cb ≠ ⊤) {s : Set ℝ} (hs : MeasurableSet s) :
    (ca • Measure.dirac a + cb • Measure.dirac b).real s =
      ca.toReal * (if a ∈ s then 1 else 0) + cb.toReal * (if b ∈ s then 1 else 0) := by
  simp only [Measure.real, Measure.add_apply, Measure.smul_apply, Measure.dirac_apply' _ hs, smul_eq_mul,
    Set.indicator, Pi.one_apply]
  split_ifs <;> simp [ENNReal.toReal_add, hca, hcb]

open Classical in
lemma real_dirac3 {a b c : ℝ} {ca cb cc : ENNReal} (hca : ca ≠ ⊤) (hcb : cb ≠ ⊤) (hcc : cc ≠ ⊤) {s : Set ℝ}
    (hs : MeasurableSet s) :
    (ca • Measure.dirac a + cb • Measure.dirac b + cc • Measure.dirac c).real s =
      ca.toReal * (if a ∈ s then 1 else 0) + cb.toReal * (if b ∈ s then 1 else 0) +
        cc.toReal * (if c ∈ s then 1 else 0) := by
  simp only [Measure.real, Measure.add_apply, Measure.smul_apply, Measure.dirac_apply' _ hs, smul_eq_mul,
    Set.indicator, Pi.one_apply]
  split_ifs <;> simp [ENNReal.toReal_add, hca, hcb, hcc]

lemma integral_dirac2 (f : ℝ → ℝ) (a b : ℝ) {ca cb : ENNReal} (hca : ca ≠ ⊤) (hcb : cb ≠ ⊤) :
    ∫ x, f x ∂(ca • Measure.dirac a + cb • Measure.dirac b) = ca.toReal * f a + cb.toReal * f b := by
  rw [integral_add_measure ((integrable_dirac (by simp)).smul_measure hca)
    ((integrable_dirac (by simp)).smul_measure hcb), integral_smul_measure, integral_smul_measure,
    integral_dirac, integral_dirac]
  simp

noncomputable def rad : Measure ℝ := ENNReal.ofReal (1 / 2) • Measure.dirac (1 : ℝ) + ENNReal.ofReal (1 / 2) • Measure.dirac (-1)

instance : IsProbabilityMeasure rad :=
  ⟨by
    simp only [rad, Measure.add_apply, Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    norm_num⟩

lemma rad_facts : ∫ x, x ^ 2 ∂rad = 1 ∧ ∫ x, x ^ 4 ∂rad = 1 ∧
    HasDerivAt (fun x => rad.real (Set.Iic x)) 0 0 ∧ HasDerivAt (fun r => ∫ x, Real.sign (x + r) ∂rad) 0 0 := by
  have h2 : ENNReal.ofReal (1 / 2) ≠ ⊤ := ENNReal.ofReal_ne_top
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [rad, integral_dirac2 _ _ _ h2 h2]; norm_num
  · rw [rad, integral_dirac2 _ _ _ h2 h2]; norm_num
  · refine (hasDerivAt_const (0 : ℝ) (1 / 2 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds (by norm_num : (-1 : ℝ) < 0) (by norm_num : (0 : ℝ) < 1)] with x hx
    rw [rad, real_dirac2 h2 h2 measurableSet_Iic]
    have h1 : ¬ (1 : ℝ) ≤ x := by linarith [hx.2]
    have h3 : (-1 : ℝ) ≤ x := hx.1.le
    simp [h1, h3]
  · refine (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds (by norm_num : (-1 : ℝ) < 0) (by norm_num : (0 : ℝ) < 1)] with x hx
    rw [sign_integral, rad, real_dirac2 h2 h2 measurableSet_Ioi, real_dirac2 h2 h2 measurableSet_Iio]
    have h1 : (-x : ℝ) < 1 := by linarith [hx.1]
    have h3 : ¬ (-x : ℝ) < -1 := by linarith [hx.2]
    have h4 : ¬ (1 : ℝ) < -x := by linarith [hx.1]
    have h5 : (-1 : ℝ) < -x := by linarith [hx.2]
    simp [h1, h3, h4, h5]

noncomputable def atom : Measure ℝ := ENNReal.ofReal (1 / 2) • Measure.dirac (0 : ℝ) +
    ENNReal.ofReal (1 / 4) • Measure.dirac (Real.sqrt 2) + ENNReal.ofReal (1 / 4) • Measure.dirac (-Real.sqrt 2)

instance : IsProbabilityMeasure atom :=
  ⟨by
    simp only [atom, Measure.add_apply, Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    norm_num⟩

open Classical in
lemma atom_real {s : Set ℝ} (hs : MeasurableSet s) :
    atom.real s = (1 / 2) * (if (0 : ℝ) ∈ s then 1 else 0) + (1 / 4) * (if Real.sqrt 2 ∈ s then 1 else 0) +
      (1 / 4) * (if -Real.sqrt 2 ∈ s then 1 else 0) := by
  rw [atom, real_dirac3 ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top hs]
  rw [ENNReal.toReal_ofReal (by norm_num), ENNReal.toReal_ofReal (by norm_num)]

lemma atom_sign_zero : ∫ x, Real.sign (x + 0) ∂atom = 0 := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.2 (by norm_num)
  rw [sign_integral, atom_real measurableSet_Ioi, atom_real measurableSet_Iio]
  simp [h2, h2.le, not_lt.2 h2.le]

lemma atom_sign {r : ℝ} (h0 : 0 < r) (h1 : r < Real.sqrt 2) : ∫ x, Real.sign (x + r) ∂atom = 1 / 2 := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.2 (by norm_num)
  rw [sign_integral, atom_real measurableSet_Ioi, atom_real measurableSet_Iio]
  have a1 : (-r : ℝ) < 0 := by linarith
  have a2 : (-r : ℝ) < Real.sqrt 2 := by linarith
  have a3 : ¬ (-r : ℝ) < -Real.sqrt 2 := by linarith
  have a4 : ¬ (0 : ℝ) < -r := by linarith
  have a5 : ¬ Real.sqrt 2 < -r := by linarith
  have a6 : -Real.sqrt 2 < -r := by linarith
  simp [a1, a2, a3, a4, a5, a6]

lemma atom_not_diff : ¬ DifferentiableAt ℝ (fun r => ∫ x, Real.sign (x + r) ∂atom) 0 := by
  intro hd
  have h2 : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.2 (by norm_num)
  have h1 := hd.continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
  have h3 : Filter.Tendsto (fun r => ∫ x, Real.sign (x + r) ∂atom) (nhdsWithin 0 (Set.Ioi 0)) (nhds (1 / 2)) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [Ioo_mem_nhdsGT h2] with r hr
    exact (atom_sign hr.1 hr.2).symm
  have := tendsto_nhds_unique h1 h3
  rw [atom_sign_zero] at this
  norm_num at this

theorem sign_response_cdf_identity_holds : sign_response_cdf_identity := by
  refine ⟨fun μ _ r => sign_integral μ r, ?_, ?_, ?_⟩
  · exact ⟨(inferInstance : IsProbabilityMeasure unif), unif_facts⟩
  · exact ⟨(inferInstance : IsProbabilityMeasure rad), rad_facts⟩
  · exact ⟨(inferInstance : IsProbabilityMeasure atom), atom_not_diff⟩

end Sign

end TensorEngine
