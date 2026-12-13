import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import TensorEngine.Core.Series
import TensorEngine.Proofs.Core.Elementary

open MeasureTheory Set

noncomputable section

namespace TensorEngine.Core.Interval

/-- A function measurable and enclosed on [l, r] is integrable there. -/
lemma intervalIntegrable_of_mem {f : ℝ → ℝ} (hf : Measurable f) {l r : ℝ} (hlr : l ≤ r) {J : Ival}
    (hJ : ∀ x ∈ Icc l r, J.Mem (f x)) : IntervalIntegrable f volume l r := by
  rw [intervalIntegrable_iff_integrableOn_Ioc_of_le hlr]
  refine Measure.integrableOn_of_bounded (M := (J.mag : ℝ) / 2 ^ P) measure_Ioc_lt_top.ne
    hf.aestronglyMeasurable ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun x hx => ?_))
  rw [Real.norm_eq_abs]
  exact Ival.abs_le_mag (hJ x (Ioc_subset_Icc_self hx))

namespace Nest.Series

/-- Each evaluation may pick its own coefficients inside the intervals. -/
def Fits (x : ℝ) : Series → ℝ → Prop
  | [], y => y = 0
  | a :: p, y => ∃ c t, a.Mem c ∧ Fits x p t ∧ y = c + x * t

variable {x a b : ℝ} {p q : Series} {I : Ival}

lemma single (ha : I.Mem a) : Fits x [I] a :=
  ⟨a, 0, ha, rfl, by ring⟩

lemma mem_unit (hx : x ∈ Icc (0 : ℝ) 1) : unit.Mem x := by
  simpa [unit, Ival.MemAt, Ival.pow2_eq] using hx

lemma Fits.eval_mem (ha : Fits x p a) (hx : I.Mem x) : (eval I p).Mem a := by
  induction p generalizing a with
  | nil =>
    obtain rfl : a = 0 := ha
    exact Ival.mem_zero
  | cons c p ih =>
    obtain ⟨u, t, hu, ht, rfl⟩ := ha
    exact Ival.memAt_add hu (Ival.mem_mul hx (ih ht))

lemma Fits.add (ha : Fits x p a) (hb : Fits x q b) : Fits x (plus p q) (a + b) := by
  induction p generalizing a q b with
  | nil =>
    obtain rfl : a = 0 := ha
    simpa [plus] using hb
  | cons c p ih =>
    cases q with
    | nil =>
      obtain rfl : b = 0 := hb
      simpa [plus] using ha
    | cons d q =>
      obtain ⟨u, t, hu, ht, rfl⟩ := ha
      obtain ⟨v, w, hv, hw, rfl⟩ := hb
      exact ⟨_, _, Ival.memAt_add hu hv, ih ht hw, by ring⟩

lemma Fits.neg (ha : Fits x p a) : Fits x (p.map Ival.neg) (-a) := by
  induction p generalizing a with
  | nil =>
    obtain rfl : a = 0 := ha
    simp [Fits]
  | cons c p ih =>
    obtain ⟨u, t, hu, ht, rfl⟩ := ha
    exact ⟨_, _, Ival.memAt_neg hu, ih ht, by ring⟩

lemma Fits.scaled (ha : Fits x p a) (hb : I.Mem b) : Fits x (scale I p) (b * a) := by
  induction p generalizing a with
  | nil =>
    obtain rfl : a = 0 := ha
    simp [Fits, scale]
  | cons c p ih =>
    obtain ⟨u, t, hu, ht, rfl⟩ := ha
    exact ⟨_, _, Ival.mem_mul hb hu, ih ht, by ring⟩

lemma Fits.mul (ha : Fits x p a) (hb : Fits x q b) : Fits x (Series.mul p q) (a * b) := by
  induction p generalizing a with
  | nil =>
    obtain rfl : a = 0 := ha
    simp [Fits, Series.mul]
  | cons c p ih =>
    obtain ⟨u, t, hu, ht, rfl⟩ := ha
    have h : Fits x (if p.isEmpty then [] else Ival.zero :: Series.mul p q) (x * (t * b)) := by
      split
      · rename_i he
        obtain rfl := List.isEmpty_iff.mp he
        simp [Fits] at ht ⊢
        simp [ht]
      · exact ⟨_, _, Ival.mem_zero, ih ht, by ring⟩
    rw [add_mul, mul_assoc]
    exact (hb.scaled hu).add h

lemma Fits.trim (ha : Fits x p a) (hx : unit.Mem x) (n : ℕ) : Fits x (cut n p) a := by
  induction n generalizing p a with
  | zero =>
    cases p with
    | nil => exact ha
    | cons => exact single (ha.eval_mem hx)
  | succ n ih =>
    cases p with
    | nil => exact ha
    | cons =>
      obtain ⟨u, t, hu, ht, rfl⟩ := ha
      exact ⟨_, _, hu, ih ht, rfl⟩

lemma Fits.compose (ha : Fits x p a) (hb : Fits (x * a) q b) (hx : unit.Mem x) :
    Fits x (horner p q) b := by
  induction q generalizing b with
  | nil => exact hb
  | cons c q ih =>
    obtain ⟨u, t, hu, ht, rfl⟩ := hb
    exact ⟨_, _, hu, (ha.mul (ih ht)).trim hx _, by ring⟩

lemma fact_eq (n : ℕ) : fact n = n.factorial := by
  induction n with
  | zero => rfl
  | succ n ih => rw [fact, ih, Nat.factorial_succ]

lemma fact_pos (n : ℕ) : 0 < fact n := by
  rw [fact_eq]
  exact Nat.factorial_pos n

/-- The order-n remainder coefficient is bounded even when the argument is zero. -/
lemma exp_remainder (h : |x| ≤ 6) :
    |Real.exp x - ∑ j ∈ Finset.range order, x ^ j / j.factorial| ≤ |x|^order / order.factorial * 2 := by
  have hc : ‖(x : ℂ)‖ / (order.succ : ℝ) ≤ 1 / 2 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    norm_num [order]
    linarith
  convert Complex.exp_bound' hc using 1 <;> norm_cast

lemma mem_error {d : ℝ} (hd : |d| ≤ 2 / (order.factorial : ℝ)) : error.Mem d := by
  have hu : 2 / (order.factorial : ℝ) ≤ (error.hi : ℝ) / 2 ^ P := by
    refine le_trans ?_ (div_le_div_of_nonneg_right
      (Ival.le_cdiv (2 * Ival.pow2 P) (fact order) (by exact_mod_cast fact_pos order)) (Ival.two_pow_pos P).le)
    rw [Ival.pow2_eq, fact_eq]
    push_cast
    field_simp
    exact le_rfl
  simpa only [error, Ival.Mem, Ival.MemAt, Int.cast_neg, neg_div] using abs_le.mp (hd.trans hu)

lemma error_zero : error.Mem 0 := by
  apply mem_error
  rw [abs_zero]
  positivity

lemma remainder_mem {e : ℝ} (he : |e| ≤ |x|^order / order.factorial * 2) :
    ∃ d, error.Mem d ∧ e = d * x ^ order := by
  by_cases hx : x = 0
  · subst x
    simp [order] at he
    exact ⟨0, error_zero, by simp [he]⟩
  refine ⟨e / x ^ order, mem_error ?_, (div_mul_cancel₀ _ (pow_ne_zero _ hx)).symm⟩
  rw [abs_div, abs_pow, div_le_iff₀ (by positivity)]
  exact he.trans_eq (by ring)

def sum (x : ℝ) (i n : ℕ) : ℝ := ∑ j ∈ Finset.range n, x ^ j / (i + j).factorial

lemma sum_succ (x : ℝ) (i n : ℕ) : sum x i (n + 1) = 1 / (i.factorial : ℝ) + x * sum x (i + 1) n := by
  rw [sum, Finset.sum_range_succ', sum, Finset.mul_sum, add_comm]
  simp only [pow_zero, add_zero, pow_succ', mul_div_assoc, Nat.add_right_comm i 1, Nat.add_assoc]

lemma coeffs_mem {d : ℝ} (hd : error.Mem d) (i n : ℕ) :
    Fits x (coeffs i n) (sum x i n + d * x ^ n) := by
  induction n generalizing i with
  | zero => simpa [sum, coeffs] using single (x := x) hd
  | succ n ih =>
    refine ⟨_, _, Ival.memAt_divNat Ival.mem_one (fact_pos i), ih (i + 1), ?_⟩
    rw [sum_succ, fact_eq, pow_succ]
    ring

lemma Fits.exponential (ha : Fits x p a) (hx : unit.Mem x) : Fits x (exp p) (Real.exp a) := by
  cases p with
  | nil =>
    obtain rfl : a = 0 := ha
    rw [Real.exp_zero]
    exact single Ival.mem_one
  | cons c p =>
    obtain ⟨u, t, hu, ht, rfl⟩ := ha
    have hr := Ival.mem_mul hx (ht.eval_mem hx)
    simp only [exp]
    split
    · rename_i he
      obtain rfl := List.isEmpty_iff.mp he
      obtain rfl : t = 0 := ht
      simpa using single (x := x) (Ival.mem_exp hu)
    split
    · rename_i he
      have h : |x * t| ≤ 6 := by
        have h1 := (Ival.abs_le_mag hr).trans (div_le_div_of_nonneg_right
          (show (((unit.mul (eval unit p)).mag : ℤ) : ℝ) ≤ (Ival.pow2 P : ℝ) by exact_mod_cast he)
          (Ival.two_pow_pos P).le)
        rw [Ival.pow2_eq] at h1
        push_cast at h1
        rw [div_self (Ival.two_pow_pos P).ne'] at h1
        linarith
      obtain ⟨d, hd, heq⟩ := remainder_mem (exp_remainder h)
      have e : Real.exp (x * t) = sum (x * t) 0 order + d * (x * t) ^ order := by
        simpa [sum, add_comm] using sub_eq_iff_eq_add.mp heq
      rw [Real.exp_add, e]
      exact (ht.compose (coeffs_mem hd 0 order) hx).scaled (Ival.mem_exp hu)
    · exact single (Ival.mem_exp (Ival.memAt_add hu hr))


def side (e : Ival → ℤ) : Series → ℝ → ℝ
  | [], _ => 0
  | c :: p, t => e c / 2 ^ P + t * side e p t

lemma continuous_side (e : Ival → ℤ) (p : Series) : Continuous (side e p) := by
  induction p with
  | nil => exact continuous_const
  | cons c p ih => exact continuous_const.add (continuous_id'.mul ih)

lemma Fits.between (ha : Fits x p a) (hx : 0 ≤ x) :
    side Ival.lo p x ≤ a ∧ a ≤ side Ival.hi p x := by
  induction p generalizing a with
  | nil =>
    obtain rfl : a = 0 := ha
    exact ⟨le_rfl, le_rfl⟩
  | cons c p ih =>
    obtain ⟨u, t, hu, ht, rfl⟩ := ha
    exact ⟨add_le_add hu.1 (mul_le_mul_of_nonneg_left (ih ht).1 hx),
      add_le_add hu.2 (mul_le_mul_of_nonneg_left (ih ht).2 hx)⟩

lemma side_integral (e : Ival → ℤ) (i : ℕ) (c : Ival) (p : Series) :
    (∫ x in (0 : ℝ)..1, x ^ i * side e (c :: p) x) =
    (e c : ℝ) / 2 ^ P / (i + 1 : ℕ) + ∫ x in (0 : ℝ)..1, x ^ (i + 1) * side e p x := by
  have hc := continuous_side e p
  simp_rw [side, mul_add, ← mul_assoc, ← pow_succ]
  rw [intervalIntegral.integral_add (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_mul_const, integral_pow]
  simp
  ring

lemma integral_bounds (i : ℕ) (p : Series) :
    ((integral i p).lo : ℝ) / 2 ^ P ≤ (∫ x in (0 : ℝ)..1, x ^ i * side Ival.lo p x) ∧
    (∫ x in (0 : ℝ)..1, x ^ i * side Ival.hi p x) ≤ ((integral i p).hi : ℝ) / 2 ^ P := by
  induction p generalizing i with
  | nil => simp [side, integral, Ival.zero]
  | cons c p ih =>
    rw [side_integral, side_integral]
    have h := ih (i + 1)
    have hl := Ival.ediv_le c.lo (i + 1 : ℕ) (by positivity)
    have hh := Ival.le_cdiv c.hi (i + 1 : ℕ) (by positivity)
    simp only [integral, Ival.add, Ival.divNat, Int.cast_add, add_div]
    constructor
    · refine add_le_add ?_ h.1
      rw [div_right_comm]
      exact div_le_div_of_nonneg_right hl (by positivity)
    · refine add_le_add ?_ h.2
      rw [div_right_comm]
      exact div_le_div_of_nonneg_right hh (by positivity)

lemma integral_mem {f : ℝ → ℝ} (hf : Measurable f) (hp : ∀ t ∈ Icc (0 : ℝ) 1, Fits t p (f t)) :
    (integral 0 p).Mem (∫ t in (0 : ℝ)..1, f t) := by
  have hi := intervalIntegrable_of_mem hf zero_le_one fun t ht => (hp t ht).eval_mem (mem_unit ht)
  have h := integral_bounds 0 p
  simp only [pow_zero, one_mul] at h
  exact ⟨h.1.trans (intervalIntegral.integral_mono_on zero_le_one
      ((continuous_side _ _).intervalIntegrable _ _) hi fun t ht => ((hp t ht).between ht.1).1),
    (intervalIntegral.integral_mono_on zero_le_one hi
      ((continuous_side _ _).intervalIntegrable _ _) fun t ht => ((hp t ht).between ht.1).2).trans h.2⟩

/-- A tilted Gaussian expansion with an integrated remainder, valid at each δ. -/
lemma moments_mem {f z : ℝ → ℝ} {Z : Series} {δ : ℝ}
    (hf : Measurable f) (hz : Measurable z)
    (hp : ∀ t ∈ Icc (0 : ℝ) 1, Fits t p (f t)) (hZ : ∀ t ∈ Icc (0 : ℝ) 1, Fits t Z (z t))
    (hr : ∀ t ∈ Icc (0 : ℝ) 1, |δ * z t| ≤ 6) :
    Fits δ (moments Z 0 p order) (∫ t in (0 : ℝ)..1, f t * Real.exp (δ * z t)) := by
  let d := fun t => (Real.exp (δ * z t) - sum (δ * z t) 0 order) / (δ * z t) ^ order
  have hd : Measurable d := by
    unfold d sum
    fun_prop
  have he (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
      error.Mem (d t) ∧ Real.exp (δ * z t) = sum (δ * z t) 0 order + d t * (δ * z t) ^ order := by
    have hh := exp_remainder (hr t ht)
    change |Real.exp (δ * z t) - ∑ j ∈ Finset.range order, (δ * z t) ^ j / j.factorial| ≤ _ at hh
    have hb : |Real.exp (δ * z t) - sum (δ * z t) 0 order| ≤ |δ * z t|^order / order.factorial * 2 := by
      simpa [sum] using hh
    obtain ⟨u, hu, h⟩ := remainder_mem hb
    by_cases h0 : δ * z t = 0
    · have hpow : (δ * z t) ^ order = 0 := by simp [h0, order]
      simp only [d, hpow, div_zero, mul_zero, add_zero]
      exact ⟨error_zero, sub_eq_zero.mp (by simpa [hpow] using h)⟩
    · have hdu : d t = u := by
        unfold d
        rw [h, mul_div_cancel_right₀ _ (pow_ne_zero _ h0)]
      rw [hdu]
      exact ⟨hu, by linarith⟩
  let F := fun (i n : ℕ) (g : ℝ → ℝ) t => g t * (sum (δ * z t) i n + d t * (δ * z t) ^ n)
  have aux (n i : ℕ) (g : ℝ → ℝ) (P : Series) (hg : Measurable g)
      (hP : ∀ t ∈ Icc (0 : ℝ) 1, Fits t P (g t)) :
      IntervalIntegrable (F i n g) volume 0 1 ∧
      Fits δ (moments Z i P n) (∫ t in (0 : ℝ)..1, F i n g t) := by
    induction n generalizing i g P with
    | zero =>
      have hb : ∀ t ∈ Icc (0 : ℝ) 1, Fits t (scale error P) (F i 0 g t) := by
        intro t ht
        simpa [F, sum, mul_comm] using (hP t ht).scaled (he t ht).1
      have hm : Measurable (F i 0 g) := by
        simp [F, sum]
        fun_prop
      exact ⟨intervalIntegrable_of_mem hm zero_le_one fun t ht => (hb t ht).eval_mem (mem_unit ht),
        single (integral_mem hm hb)⟩
    | succ n ih =>
      have hi := intervalIntegrable_of_mem hg zero_le_one fun t ht => (hP t ht).eval_mem (mem_unit ht)
      obtain ⟨hi', hm⟩ := ih (i + 1) (fun t => z t * g t) _ (hz.mul hg)
        fun t ht => ((hZ t ht).mul (hP t ht)).trim (mem_unit ht) degree
      have eq : F i (n + 1) g = fun t => g t / i.factorial + δ * F (i + 1) n (fun u => z u * g u) t := by
        funext t
        simp only [F, sum_succ, pow_succ]
        ring
      rw [eq]
      have h1 := hi.div_const (i.factorial : ℝ)
      have h2 := hi'.const_mul δ
      refine ⟨h1.add h2, ?_⟩
      rw [intervalIntegral.integral_add h1 h2, intervalIntegral.integral_div, intervalIntegral.integral_const_mul]
      refine ⟨_, _, Ival.memAt_divNat (integral_mem hg hP) (fact_pos i), hm, ?_⟩
      rw [fact_eq]
  have h := (aux order 0 f p hf hp).2
  rw [intervalIntegral.integral_congr (g := F 0 order f) (by
    rw [uIcc_of_le zero_le_one]
    exact fun t ht => congrArg (f t * ·) (he t ht).2)]
  exact h

end Nest.Series
end TensorEngine.Core.Interval
