-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerDefs
import TensorEngine.Proofs.StableDegree.Moments.GVar
import TensorEngine.Proofs.Programs.Rate.Fast
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- The Gaussian tail at the T2.1 projection threshold is bounded by the explicit polynomial tail. -/
lemma projection_exp_bound {r : ℕ} (hr : 0 < r) (hn : 0 < n) (p : ℕ)
    {R : ℝ} (hR : 0 < R) (hRp : R ^ (2 * r) = n) :
    2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  let x := R ^ 2 / 2
  have hx : 0 < x := by dsimp [x]; positivity
  let k := p * r
  have hxpow : x ^ k = (n : ℝ) ^ p / 2 ^ k := by
    dsimp [x]
    rw [div_pow, ← pow_mul, show 2 * k = (2 * r) * p by dsimp [k]; ring, pow_mul, hRp]
  have hk : (0 : ℝ) < Nat.factorial k := by positivity
  have h := (div_le_iff₀ hk).mp (Real.pow_div_factorial_le_exp x hx.le k)
  have ht : x ^ k * Real.exp (-x) ≤ Nat.factorial k := by
    calc
      _ ≤ (Real.exp x * Nat.factorial k) * Real.exp (-x) :=
        mul_le_mul_of_nonneg_right h (Real.exp_nonneg _)
      _ = _ := by rw [mul_comm (Real.exp x), mul_assoc, ← Real.exp_add]; simp
  rw [hxpow, div_mul_eq_mul_div] at ht
  have ht' := (div_le_iff₀ (by positivity : (0 : ℝ) < 2 ^ k)).mp ht
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have ht'' : 2 * Real.exp (-x) ≤ (2 * 2 ^ k * (Nat.factorial k : ℝ)) / (n : ℝ) ^ p := by
    apply (le_div_iff₀ (pow_pos hn' _)).2
    nlinarith only [ht']
  have hcast : ENNReal.ofReal (2 * 2 ^ k * (Nat.factorial k : ℝ)) =
      2 * 2 ^ k * (Nat.factorial k : ℝ≥0∞) := by
    rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity)]
    simp [ENNReal.ofReal_pow]
  calc
    _ = ENNReal.ofReal (2 * Real.exp (-x)) := by
      rw [ENNReal.ofReal_mul (by norm_num)]
      simp [x, neg_div]
    _ ≤ ENNReal.ofReal ((2 * 2 ^ k * (Nat.factorial k : ℝ)) / (n : ℝ) ^ p) :=
      ENNReal.ofReal_le_ofReal ht''
    _ = _ := by rw [Rate.ofReal_div_pow _ (by omega : n ≠ 0), hcast]


lemma projection_coefficient_tail (hX : GenX.Meas X) {s t r : ℕ} (ht : t < s) (hs : s < K)
    (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E |
      (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  let R : ℝ := (n : ℝ) ^ (((2 * r : ℕ) : ℝ)⁻¹)
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hR : 0 < R := Real.rpow_pos_of_pos hnR _
  have hRp : R ^ (2 * r) = n := Real.rpow_inv_natCast_pow hnR.le (by omega)
  let take := StableDeg.firstCols (n := n) (Nat.succ_le_of_lt hs)
  let u (E : Fin n → Row s) := GenX.qd (cls mat tr) X (GenX.resGen mat tr X s E) t
  let S : Set (Fin n → Row (s + 1)) := {E | R ≤ |dot (u (initCol E)) (lastCol E)|}
  have hu : Measurable u := StableDeg.measurable_qd_resGen mat tr hX s t
  have hS : MeasurableSet S := measurableSet_le measurable_const
    (GenX.measurable_dot_of (hu.comp (measurable_initCol n s)) (StableDeg.measurable_lastCol n s)).abs
  refine (measure_mono (t := take ⁻¹' S) ?_).trans ?_
  · intro E hE
    have ha : initCol (take E) = fun (i : Fin n) (j : Fin s) => eg (E i) j := by
      funext i j
      simp only [take, initCol, StableDeg.firstCols, eg, dite_eq_left (j.isLt.trans hs)]
      rfl
    have hb : lastCol (take E) = GenX.colOf E s := by
      funext i
      simp only [take, lastCol, StableDeg.firstCols, GenX.colOf, dite_eq_left hs]
      rfl
    change R ≤ |dot (u (initCol (take E))) (lastCol (take E))|
    rw [ha, hb]
    apply le_of_lt
    apply lt_of_pow_lt_pow_left₀ (2 * r) (abs_nonneg _)
    rwa [hRp]
  · change Limits.weightLaw n K (StableDeg.firstCols (Nat.succ_le_of_lt hs) ⁻¹' S) ≤ _
    rw [← Measure.map_apply (StableDeg.measurable_firstCols (Nat.succ_le_of_lt hs)) hS,
      StableDeg.weightLaw_map_firstCols]
    exact (StableDeg.dot_indep_tail hu (fun G => StableDeg.sum_qd_sq_le mat tr X _ t) hR.le).trans
      (projection_exp_bound hr hn p hR hRp)

/-- Common deterministic bound for both the masked and unmasked projections. -/
lemma step_answer_moments {s r : ℕ} (G : Fin n → Row s) (e : Row n) (hr : 0 < r) :
    max (mom (2 * r) (GenX.ansStepS mat tr X G e))
        (mom (2 * r) (GenX.projOut mat tr X G (oppClass mat tr s) s e)) ≤
      ((s : ℝ) + 1) ^ (2 * r) * (mom (2 * r) e +
        ∑ t ∈ Finset.range s, dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n) := by
  apply max_le (StableDeg.mom_ansStepS_le mat tr X G e hr)
  unfold GenX.projOut
  refine (StableDeg.mom_sub_sum_le e Finset.univ _ hr).trans ?_
  rw [Finset.card_univ, Fintype.card_fin, Finset.sum_range]
  refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (Finset.sum_le_sum fun t _ => ?_)) (by positivity)
  split_ifs
  · exact StableDeg.mom_dot_qd_le mat tr X G e t hr
  · rw [StableDeg.mom_zero_of_ne (by omega)]
    exact div_nonneg ((even_two_mul r).pow_nonneg _) (Nat.cast_nonneg n)

lemma unit_direction_spike {q : Row n} (hq : ip q q ≤ 1) (hn : 0 < n) {r : ℕ} (hr : 0 < r) :
    ‖q‖ ≤ √(n : ℝ) ∧ mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) ∧
      (mom (2 * r) q) ^ ((2 * (r : ℝ))⁻¹) ≤ (n : ℝ) ^ (1 / 2 - 1 / (2 * (r : ℝ))) ∧
      (mom (2 * r) q) / (n : ℝ) ^ r ≤ 1 / n := by
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hs : ∑ i, (q i) ^ 2 ≤ (n : ℝ) := by
    have h := (div_le_iff₀ hnR).mp hq
    simpa only [ip, sq, one_mul] using h
  have hq2 (i : Fin n) : (q i) ^ 2 ≤ (n : ℝ) :=
    (single_le_sum (f := fun j : Fin n => (q j) ^ 2) (fun j _ => sq_nonneg (q j)) (mem_univ i)).trans hs
  have hm : mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) := by
    unfold mom
    apply (div_le_iff₀ hnR).2
    calc
      (∑ i, |q i| ^ (2 * r)) ≤ ∑ i, (q i) ^ 2 * (n : ℝ) ^ (r - 1) := by
        apply Finset.sum_le_sum
        intro i _
        rw [show 2 * r = 2 + 2 * (r - 1) by omega, pow_add, pow_mul, sq_abs]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (sq_nonneg _) (hq2 i) _) (sq_nonneg _)
      _ ≤ (n : ℝ) ^ (r - 1) * n := by
        rw [← Finset.sum_mul, mul_comm ((n : ℝ) ^ (r - 1))]
        exact mul_le_mul_of_nonneg_right hs (by positivity)
  refine ⟨?_, hm, ?_, ?_⟩
  · refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i => ?_
    rw [Real.norm_eq_abs, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (hq2 i)
  · calc
      _ ≤ (((n : ℝ) ^ (r - 1)) : ℝ) ^ ((2 * (r : ℝ))⁻¹) :=
        Real.rpow_le_rpow (StableDeg.mom_nonneg _ _) hm (by positivity)
      _ = _ := by
        rw [← Real.rpow_natCast (n : ℝ) (r - 1), ← Real.rpow_mul hnR.le, Nat.cast_sub hr]
        congr 1
        have hrR : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
        field_simp
        ring
  · refine (div_le_div_of_nonneg_right hm (by positivity)).trans_eq ?_
    have hpw : (n : ℝ) ^ r = (n : ℝ) ^ (r - 1) * n := by
      rw [← pow_succ, Nat.sub_add_cancel hr]
    rw [hpw]
    field_simp

end TensorEngine.Programs.RankFree
