/- The rate ideals `ProbRate`, `SummableRate`, `InvSqRate`, `InvRate` and the closure lemmas the
   rate-ideal version of the in-probability proof uses (zero, domination, finite sums, C/n^k bounds). -/
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import TensorEngine.Proofs.Programs.Rate.Defs

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

lemma ofReal_div_pow (C : ℝ) {m : ℕ} (hm : m ≠ 0) (s : ℕ) :
    ENNReal.ofReal (C / (m : ℝ) ^ s) = ENNReal.ofReal C / (m : ℝ≥0∞) ^ s := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast Nat.pos_of_ne_zero hm
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hm'.le, ENNReal.ofReal_natCast]

lemma div_sq_eq {C : ℝ≥0∞} (hC : C ≠ ∞) {m : ℕ} (hm : m ≠ 0) :
    C / (m : ℝ≥0∞) ^ 2 = ENNReal.ofReal (C.toReal / (m : ℝ) ^ 2) := by
  rw [ofReal_div_pow _ hm 2, ENNReal.ofReal_toReal hC]

lemma tendsto_div_sq {C : ℝ≥0∞} (hC : C ≠ ∞) : Tendsto (fun n : ℕ => C / (n : ℝ≥0∞) ^ 2) atTop (𝓝 0) := by
  have h : Tendsto (fun n : ℕ => C.toReal / (n : ℝ) ^ 2) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop ((tendsto_pow_atTop two_ne_zero).comp tendsto_natCast_atTop_atTop)
  have := ENNReal.tendsto_ofReal h
  rw [ENNReal.ofReal_zero] at this
  exact this.congr' ((eventually_ge_atTop 1).mono fun n hn => (div_sq_eq hC (by omega)).symm)

lemma tsum_inv_sq_ne_top {C : ℝ≥0∞} (hC : C ≠ ∞) : ∑' n : ℕ, C / ((n : ℝ≥0∞) + 1) ^ 2 ≠ ∞ := by
  have hs : Summable fun n : ℕ => C.toReal / ((n + 1 : ℕ) : ℝ) ^ 2 :=
    ((summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 one_lt_two)).mul_left C.toReal
      |>.congr fun n => by ring
  have heq : ∀ n : ℕ, C / ((n : ℝ≥0∞) + 1) ^ 2 = ENNReal.ofReal (C.toReal / ((n + 1 : ℕ) : ℝ) ^ 2) := fun n => by
    rw [← div_sq_eq hC (Nat.succ_ne_zero n)]
    push_cast
    rfl
  simp_rw [heq]
  rw [← ENNReal.ofReal_tsum_of_nonneg (fun n => by positivity) hs]
  exact ENNReal.ofReal_ne_top

theorem rateIdeal_probRate : RateIdeal ProbRate 2 where
  null h := h
  mono h hb := tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hb (fun n => zero_le) h
  add ha hb := by
    have h := Tendsto.add ha hb
    rw [add_zero] at h
    exact h
  inv_pow C hC := (tsum_inv_sq_ne_top hC |> ENNReal.tendsto_atTop_zero_of_tsum_ne_top)

theorem rateIdeal_summableRate : RateIdeal SummableRate 2 where
  null := ENNReal.tendsto_atTop_zero_of_tsum_ne_top
  mono h hb := ne_top_of_le_ne_top hb (ENNReal.tsum_le_tsum h)
  add {a b} ha hb := by
    show ∑' n, (a n + b n) ≠ ∞
    rw [ENNReal.tsum_add]
    exact ENNReal.add_ne_top.2 ⟨ha, hb⟩
  inv_pow C hC := tsum_inv_sq_ne_top hC

theorem rateIdeal_invSqRate : RateIdeal InvSqRate 2 where
  null {a} := by
    rintro ⟨C, hC, h⟩
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (tendsto_div_sq hC)
      (Eventually.of_forall fun n => zero_le) ((eventually_ge_atTop 1).mono h)
  mono h := fun ⟨C, hC, hb⟩ => ⟨C, hC, fun n hn => (h n).trans (hb n hn)⟩
  add := by
    rintro a b ⟨C, hC, ha⟩ ⟨D, hD, hb⟩
    refine ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, fun n hn => ?_⟩
    rw [Pi.add_apply, ENNReal.add_div]
    exact add_le_add (ha n hn) (hb n hn)
  inv_pow C hC := ⟨C, hC, fun n hn => by
    refine ENNReal.div_le_div_left ?_ C
    exact_mod_cast Nat.pow_le_pow_left (Nat.le_succ n) 2⟩

theorem rateIdeal_invRate : RateIdeal InvRate 2 where
  null {a} := by
    rintro ⟨C, hC, h⟩
    have h0 : Tendsto (fun n : ℕ => C / (n : ℝ≥0∞)) atTop (𝓝 0) := by
      simpa only [mul_zero, div_eq_mul_inv] using
        ENNReal.Tendsto.const_mul ENNReal.tendsto_inv_nat_nhds_zero (Or.inr hC)
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h0
      (Eventually.of_forall fun n => zero_le) ((eventually_ge_atTop 1).mono h)
  mono h := fun ⟨C, hC, hb⟩ => ⟨C, hC, fun n hn => (h n).trans (hb n hn)⟩
  add := by
    rintro a b ⟨C, hC, ha⟩ ⟨D, hD, hb⟩
    refine ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, fun n hn => ?_⟩
    rw [Pi.add_apply, ENNReal.add_div]
    exact add_le_add (ha n hn) (hb n hn)
  inv_pow C hC := ⟨C, hC, fun n _ => by
    refine ENNReal.div_le_div_left ?_ C
    exact_mod_cast (by nlinarith : n ≤ (n + 1) ^ 2)⟩

namespace RateIdeal

variable {I : (ℕ → ℝ≥0∞) → Prop} {k : ℕ}

lemma zero (hI : RateIdeal I k) : I 0 := by
  have h := hI.inv_pow 0 ENNReal.zero_ne_top
  simp only [ENNReal.zero_div] at h
  exact h

lemma of_eq_zero (hI : RateIdeal I k) {a : ℕ → ℝ≥0∞} (h : ∀ n, a n = 0) : I a :=
  hI.mono (fun n => (h n).le) hI.zero

/-- Eventual domination of a sequence bounded by 1: off the first N terms it is dominated, and those are at most
    N^k/(n+1)^k. -/
lemma mono_eventually (hI : RateIdeal I k) {a b : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) (h : ∀ᶠ n in atTop, a n ≤ b n)
    (hb : I b) : I a := by
  obtain ⟨N, hN⟩ := eventually_atTop.1 h
  refine hI.mono (fun n => ?_) (hI.add hb (hI.inv_pow ((N : ℝ≥0∞) ^ k) (by simp)))
  rw [Pi.add_apply]
  by_cases hn : N ≤ n
  · exact (hN n hn).trans le_self_add
  · refine (h1 n).trans (le_add_left ?_)
    rw [ENNReal.le_div_iff_mul_le (Or.inl (by positivity)) (Or.inl (by simp)), one_mul]
    exact_mod_cast Nat.pow_le_pow_left (by omega : n + 1 ≤ N) k

lemma finset_sum (hI : RateIdeal I k) {ι : Type*} {a : ι → ℕ → ℝ≥0∞} (s : Finset ι) (h : ∀ i ∈ s, I (a i)) :
    I fun n => ∑ i ∈ s, a i n := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp only [Finset.sum_empty]
      exact hI.zero
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact hI.add (h j (Finset.mem_insert_self j s)) (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- A bound C/n^k at positive widths on a sequence bounded by 1 puts it in the ideal. -/
lemma of_le_div_pow (hI : RateIdeal I k) {a : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) {C : ℝ≥0∞} (hC : C ≠ ∞)
    (h : ∀ n, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ k) : I a := by
  let D : ℝ≥0∞ := 1 + 2 ^ k * C
  refine hI.mono (fun n => ?_) (hI.inv_pow D (by simp [D, hC, ENNReal.mul_ne_top]))
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa [D] using (h1 0).trans le_self_add
  -- Widths are at least one, so n + 1 ≤ 2n.
  have h2 : ((n : ℝ≥0∞) + 1) ^ k ≤ 2 ^ k * (n : ℝ≥0∞) ^ k := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ zero_le (by
      rw [two_mul]
      exact add_le_add_right ((Nat.one_le_cast (α := ℝ≥0∞)).mpr hn) _) _
  calc a n ≤ C / (n : ℝ≥0∞) ^ k := h n hn
    _ = 2 ^ k * C / (2 ^ k * (n : ℝ≥0∞) ^ k) := (ENNReal.mul_div_mul_left _ _ (by simp) (by simp)).symm
    _ ≤ 2 ^ k * C / ((n : ℝ≥0∞) + 1) ^ k := ENNReal.div_le_div_left h2 _
    _ ≤ D / ((n : ℝ≥0∞) + 1) ^ k := ENNReal.div_le_div_right le_add_self _

lemma ofReal_inv_pow (hI : RateIdeal I k) {a : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) {C : ℝ}
    (h : ∀ n, 0 < n → a n ≤ ENNReal.ofReal (C / (n : ℝ) ^ k)) : I a :=
  hI.of_le_div_pow h1 ENNReal.ofReal_ne_top fun n hn => by
    rw [← ofReal_div_pow C (by omega)]
    exact h n hn

/-- A geometric tail lies in every rate ideal. -/
theorem of_geometric (hI : RateIdeal I k) {a : ℕ → ℝ≥0∞} {r : ℝ} (hr₀ : 0 ≤ r)
    (hr : r < 1) (h : ∀ n, a n ≤ ENNReal.ofReal (r ^ n)) : I a := by
  have hr' : |r| < 1 := by rwa [abs_of_nonneg hr₀]
  have h1 (n : ℕ) : a n ≤ 1 :=
    (h n).trans (ENNReal.ofReal_le_one.2 (pow_le_one₀ hr₀ hr.le))
  obtain ⟨C, hC⟩ := (tendsto_pow_const_mul_const_pow_of_abs_lt_one k hr').bddAbove_range
  refine hI.ofReal_inv_pow h1 (C := C) fun n hn => (h n).trans (ENNReal.ofReal_le_ofReal ?_)
  rw [le_div_iff₀ (by positivity), mul_comm]
  exact hC ⟨n, rfl⟩

end RateIdeal

theorem invSq_summable {a : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) : InvSqRate a → SummableRate a := by
  rintro ⟨C, hC, h⟩
  exact rateIdeal_summableRate.of_le_div_pow h1 hC h

end TensorEngine.Rate
