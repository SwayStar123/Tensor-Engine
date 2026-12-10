import TensorEngine.Core.Cell
import TensorEngine.Proofs.Core.Dyadic
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec

/-! Soundness of the cell rules (`Core/Cell.lean`) on [a·2^−g, b·2^−g]. -/

open MeasureTheory Set TensorEngine.LearningRateTransfer.Instance.Window

namespace TensorEngine.Core.Interval

/-- The rounded multiple of an interval by w·2^−g = h contains what lies between the h-multiples of its ends. -/
lemma scale_mem {g : ℕ} {I : Ival} {w : ℤ} {h y : ℝ} (hh : h = (w : ℝ) / 2 ^ g)
    (hlo : (I.lo : ℝ) / 2 ^ P * h ≤ y) (hhi : y ≤ (I.hi : ℝ) / 2 ^ P * h) :
    (((I.lo * w) >>> g : ℤ) : ℝ) / 2 ^ P ≤ y ∧ y ≤ (Ival.ce g (I.hi * w) : ℝ) / 2 ^ P := by
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  constructor
  · calc _ ≤ ((I.lo * w : ℤ) : ℝ) / 2 ^ g / 2 ^ P := div_le_div_of_nonneg_right (Ival.shiftRight_le _ _) hp.le
      _ = (I.lo : ℝ) / 2 ^ P * h := by
          rw [hh, Int.cast_mul]
          ring
      _ ≤ y := hlo
  · calc y ≤ (I.hi : ℝ) / 2 ^ P * h := hhi
      _ = ((I.hi * w : ℤ) : ℝ) / 2 ^ g / 2 ^ P := by
          rw [hh, Int.cast_mul]
          ring
      _ ≤ _ := div_le_div_of_nonneg_right (Ival.le_ce _ _) hp.le

lemma width_div (g : ℕ) (a b : ℤ) : (b : ℝ) / 2 ^ g - a / 2 ^ g = (((b - a : ℤ)) : ℝ) / 2 ^ g := by
  push_cast
  ring

/-- The flat rule: h times an enclosure over the cell encloses the integral of an integrable function. -/
theorem flatOf_mem {f : ℝ → ℝ} {g : ℕ} {a b : ℤ} (hab : a ≤ b)
    (hf : IntervalIntegrable f volume ((a : ℝ) / 2 ^ g) ((b : ℝ) / 2 ^ g)) {I : Ival}
    (hI : ∀ x ∈ Icc ((a : ℝ) / 2 ^ g) ((b : ℝ) / 2 ^ g), I.Mem (f x)) :
    (flatOf g (b - a) I).Mem (∫ x in (a : ℝ) / 2 ^ g..(b : ℝ) / 2 ^ g, f x) := by
  set l : ℝ := (a : ℝ) / 2 ^ g
  set r : ℝ := (b : ℝ) / 2 ^ g
  have hlr : l ≤ r := div_le_div_of_nonneg_right (by exact_mod_cast hab) (Ival.two_pow_pos g).le
  have h1 := intervalIntegral.integral_mono_on hlr intervalIntegrable_const hf fun x hx => (hI x hx).1
  have h2 := intervalIntegral.integral_mono_on hlr hf intervalIntegrable_const fun x hx => (hI x hx).2
  rw [intervalIntegral.integral_const, smul_eq_mul] at h1 h2
  exact scale_mem (h := r - l) (width_div g a b) (by linarith) (by linarith)

/-- The midpoint rule: an enclosure of f at the midpoint and of f″/2 over the cell enclose the integral. -/
theorem midOf_mem (hM : MidpointRule) {f f1 f2 : ℝ → ℝ} {g : ℕ} {a b : ℤ} (hab : a ≤ b) {V : Ival} {A : IJ}
    (hV : V.Mem (f (((a : ℝ) / 2 ^ g + b / 2 ^ g) / 2)))
    (hA : ∀ x ∈ Icc ((a : ℝ) / 2 ^ g) ((b : ℝ) / 2 ^ g),
      A.d2.Mem (f2 x) ∧ HasDerivAt f (f1 x) x ∧ HasDerivAt f1 (2 * f2 x) x) :
    (midOf g (b - a) V A).Mem (∫ x in (a : ℝ) / 2 ^ g..(b : ℝ) / 2 ^ g, f x) := by
  set l : ℝ := (a : ℝ) / 2 ^ g
  set r : ℝ := (b : ℝ) / 2 ^ g
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  have hlr : l ≤ r := div_le_div_of_nonneg_right (by exact_mod_cast hab) (Ival.two_pow_pos g).le
  have hmid := hM f f1 (fun x => 2 * f2 x) l r (2 * (A.d2.mag / 2 ^ P)) hlr
    (fun x hx => (hA x hx).2.1) (fun x hx => (hA x hx).2.2) (fun x hx => by
      rw [abs_mul, abs_two]
      exact mul_le_mul_of_nonneg_left (Ival.abs_le_mag (hA x hx).1) (by norm_num))
  set e := Ival.cdiv (A.d2.mag * ((b - a) * (b - a) * (b - a))) (12 * Ival.pow2 (3 * g))
  have hrl : r - l = (((b - a : ℤ)) : ℝ) / 2 ^ g := width_div g a b
  have he : 2 * ((A.d2.mag : ℝ) / 2 ^ P) * (r - l) ^ 3 / 24 ≤ (e : ℝ) / 2 ^ P := by
    have hd : (0 : ℤ) < 12 * Ival.pow2 (3 * g) := by
      rw [Ival.pow2_eq]
      positivity
    refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right (Ival.le_cdiv _ _ hd) hp.le)
    rw [hrl, Ival.pow2_eq]
    push_cast
    rw [pow_mul']
    field_simp
    ring
  obtain ⟨hlo, hhi⟩ := scale_mem hrl (y := (r - l) * f ((l + r) / 2))
    ((mul_le_mul_of_nonneg_right hV.1 (sub_nonneg.mpr hlr)).trans_eq (mul_comm _ _))
    ((mul_comm _ _).trans_le (mul_le_mul_of_nonneg_right hV.2 (sub_nonneg.mpr hlr)))
  rw [abs_le] at hmid
  constructor
  · simp only [midOf, Int.cast_sub, sub_div]
    linarith [hmid.1]
  · simp only [midOf, Int.cast_add, add_div]
    linarith [hmid.2]

end TensorEngine.Core.Interval
