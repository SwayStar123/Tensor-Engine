/- The rate ideals `ProbRate`, `SummableRate`, `InvSqRate`, `InvRate` and the closure lemmas the
   rate-ideal version of the in-probability proof uses (zero, domination, finite sums, C/n² bounds). -/
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import TensorEngine.Proofs.Programs.Rate.Defs

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

lemma ofReal_div_sq (C : ℝ) {m : ℕ} (hm : m ≠ 0) :
    ENNReal.ofReal (C / (m : ℝ) ^ 2) = ENNReal.ofReal C / (m : ℝ≥0∞) ^ 2 := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast Nat.pos_of_ne_zero hm
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hm'.le, ENNReal.ofReal_natCast]

lemma div_sq_eq {C : ℝ≥0∞} (hC : C ≠ ∞) {m : ℕ} (hm : m ≠ 0) :
    C / (m : ℝ≥0∞) ^ 2 = ENNReal.ofReal (C.toReal / (m : ℝ) ^ 2) := by
  rw [ofReal_div_sq _ hm, ENNReal.ofReal_toReal hC]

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

theorem rateIdeal_probRate : RateIdeal ProbRate where
  null h := h
  mono h1 hev hb := tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hb
    (Eventually.of_forall fun n => zero_le) hev
  add ha hb := by
    have h := Tendsto.add ha hb
    rw [add_zero] at h
    exact h
  inv_sq C hC := (tsum_inv_sq_ne_top hC |> ENNReal.tendsto_atTop_zero_of_tsum_ne_top)

theorem rateIdeal_summableRate : RateIdeal SummableRate where
  null := ENNReal.tendsto_atTop_zero_of_tsum_ne_top
  mono {a b} h1 hev hb := by
    obtain ⟨N, hN⟩ := eventually_atTop.1 hev
    let c : ℕ → ℝ≥0∞ := fun n => if n < N then 1 else 0
    have hc : ∑' n, c n ≠ ∞ := by
      rw [tsum_eq_sum (s := Finset.range N) fun n hn => by simp [c, show ¬ n < N by simpa using hn]]
      exact ENNReal.sum_ne_top.2 fun n _ => by
        simp only [c]
        split_ifs <;> simp
    have hle : ∀ n, a n ≤ b n + c n := fun n => by
      by_cases hn : n < N
      · simpa [c, hn] using (h1 n).trans le_add_self
      · simpa [c, hn] using hN n (not_lt.1 hn)
    refine ne_top_of_le_ne_top (ENNReal.add_ne_top.2 ⟨hb, hc⟩) ?_
    rw [← ENNReal.tsum_add]
    exact ENNReal.tsum_le_tsum hle
  add {a b} ha hb := by
    show ∑' n, (a n + b n) ≠ ∞
    rw [ENNReal.tsum_add]
    exact ENNReal.add_ne_top.2 ⟨ha, hb⟩
  inv_sq C hC := tsum_inv_sq_ne_top hC

theorem rateIdeal_invSqRate : RateIdeal InvSqRate where
  null {a} := by
    rintro ⟨C, hC, h⟩
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (tendsto_div_sq hC)
      (Eventually.of_forall fun n => zero_le) ((eventually_ge_atTop 1).mono h)
  mono {a b} h1 hev := by
    rintro ⟨C, hC, hb⟩
    obtain ⟨N, hN⟩ := eventually_atTop.1 hev
    refine ⟨C + (N : ℝ≥0∞) ^ 2, ENNReal.add_ne_top.2 ⟨hC, by simp⟩, fun n hn => ?_⟩
    have hn0 : (n : ℝ≥0∞) ^ 2 ≠ 0 := by positivity
    by_cases hnN : N ≤ n
    · exact ((hN n hnN).trans (hb n hn)).trans (ENNReal.div_le_div_right le_self_add _)
    · refine (h1 n).trans ?_
      rw [ENNReal.le_div_iff_mul_le (Or.inl hn0) (Or.inl (by simp)), one_mul]
      refine le_trans ?_ le_add_self
      exact_mod_cast Nat.pow_le_pow_left (not_le.1 hnN).le 2
  add := by
    rintro a b ⟨C, hC, ha⟩ ⟨D, hD, hb⟩
    refine ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, fun n hn => ?_⟩
    rw [Pi.add_apply, ENNReal.add_div]
    exact add_le_add (ha n hn) (hb n hn)
  inv_sq C hC := ⟨C, hC, fun n hn => by
    refine ENNReal.div_le_div_left ?_ C
    exact_mod_cast Nat.pow_le_pow_left (Nat.le_succ n) 2⟩

theorem rateIdeal_invRate : RateIdeal InvRate where
  null {a} := by
    rintro ⟨C, hC, h⟩
    have h0 : Tendsto (fun n : ℕ => C / (n : ℝ≥0∞)) atTop (𝓝 0) := by
      simpa only [mul_zero, div_eq_mul_inv] using
        ENNReal.Tendsto.const_mul ENNReal.tendsto_inv_nat_nhds_zero (Or.inr hC)
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h0
      (Eventually.of_forall fun n => zero_le) ((eventually_ge_atTop 1).mono h)
  mono {a b} h1 hev := by
    rintro ⟨C, hC, hb⟩
    obtain ⟨N, hN⟩ := eventually_atTop.1 hev
    refine ⟨C + N, ENNReal.add_ne_top.2 ⟨hC, by simp⟩, fun n hn => ?_⟩
    by_cases hnN : N ≤ n
    · exact ((hN n hnN).trans (hb n hn)).trans (ENNReal.div_le_div_right le_self_add _)
    · refine (h1 n).trans ?_
      rw [ENNReal.le_div_iff_mul_le (Or.inl (Nat.cast_ne_zero.2 (by omega))) (Or.inl (by simp)), one_mul]
      exact le_add_left (by exact_mod_cast (not_le.1 hnN).le)
  add := by
    rintro a b ⟨C, hC, ha⟩ ⟨D, hD, hb⟩
    refine ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, fun n hn => ?_⟩
    rw [Pi.add_apply, ENNReal.add_div]
    exact add_le_add (ha n hn) (hb n hn)
  inv_sq C hC := ⟨C, hC, fun n _ => by
    refine ENNReal.div_le_div_left ?_ C
    exact_mod_cast (by nlinarith : n ≤ (n + 1) ^ 2)⟩

namespace RateIdeal

variable {I : (ℕ → ℝ≥0∞) → Prop}

lemma zero (hI : RateIdeal I) : I 0 := by
  have h := hI.inv_sq 0 ENNReal.zero_ne_top
  simp only [ENNReal.zero_div] at h
  exact h

lemma of_le (hI : RateIdeal I) {a b : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) (h : ∀ n, a n ≤ b n) (hb : I b) : I a :=
  hI.mono h1 (Eventually.of_forall h) hb

lemma finset_sum (hI : RateIdeal I) {ι : Type*} {a : ι → ℕ → ℝ≥0∞} (s : Finset ι) (h : ∀ i ∈ s, I (a i)) :
    I fun n => ∑ i ∈ s, a i n := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp only [Finset.sum_empty]
      exact hI.zero
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact hI.add (h j (Finset.mem_insert_self j s)) (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- A bound C/n² (n ≥ 1) on a sequence bounded by 1 puts it in the ideal. -/
lemma of_inv_sq (hI : RateIdeal I) {a : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) {C : ℝ≥0∞} (hC : C ≠ ∞)
    (h : ∀ n, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ 2) : I a := by
  refine hI.mono h1 ((eventually_ge_atTop 1).mono fun n hn => (h n hn).trans ?_) (hI.inv_sq (4 * C) (ENNReal.mul_ne_top (by simp) hC))
  have h4 : ((n : ℝ≥0∞) + 1) ^ 2 ≤ 4 * (n : ℝ≥0∞) ^ 2 := by
    exact_mod_cast (by nlinarith : (n + 1) ^ 2 ≤ 4 * n ^ 2)
  calc C / (n : ℝ≥0∞) ^ 2 = 4 * C / (4 * (n : ℝ≥0∞) ^ 2) := (ENNReal.mul_div_mul_left _ _ (by simp) (by simp)).symm
    _ ≤ 4 * C / ((n : ℝ≥0∞) + 1) ^ 2 := ENNReal.div_le_div_left h4 _

lemma ofReal_inv_sq (hI : RateIdeal I) {a : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) {C : ℝ}
    (h : ∀ n, 0 < n → a n ≤ ENNReal.ofReal (C / (n : ℝ) ^ 2)) : I a :=
  hI.of_inv_sq h1 ENNReal.ofReal_ne_top fun n hn => by
    rw [← ofReal_div_sq C (by omega)]
    exact h n hn

lemma measure_zero (hI : RateIdeal I) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {A : ∀ n, Set (Ω n)} (h : ∀ n, μ n (A n) = 0) : I fun n => μ n (A n) := by
  rw [show (fun n => μ n (A n)) = 0 from funext h]
  exact hI.zero

end RateIdeal

theorem invSq_summable {a : ℕ → ℝ≥0∞} (h1 : ∀ n, a n ≤ 1) : InvSqRate a → SummableRate a := by
  rintro ⟨C, hC, h⟩
  exact rateIdeal_summableRate.of_inv_sq h1 hC h

end TensorEngine.Rate
