import TensorEngine.Proofs.DyckTower.Simple
import TensorEngine.Proofs.DyckTower.Chain

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

variable {n m N : ℕ}

/-- Active row window in the padded GenX array (not a class-indexed Vec). -/
def crop (h : n ≤ N) (v : Row N) : Row n := fun i => v (Fin.castLE h i)

/-- Embed a row with the normalization needed to preserve its mean square. -/
def pad (N : ℕ) (u : Row n) : Row N := fun i =>
  if h : i.val < n then √((N:ℝ)/n) * u ⟨i.val,h⟩ else 0

lemma cropPad (h : n ≤ N) (u : Row n) : crop h (pad N u) = √((N:ℝ)/n) • u := by
  funext i
  simp [crop, pad]

private lemma cross (hn : 0 < n) (h : n ≤ N) (u : Row n) (v : Row N) :
    ip v (pad N u) = √((n:ℝ)/N) * ip (crop h v) u := by
  have hn' : 0 < (n:ℝ) := by positivity
  have hN : 0 < (N:ℝ) := Nat.cast_pos.mpr (hn.trans_le h)
  let a := fun i : Fin N => v i * pad N u i
  have hsum : ∑ i, a i = √((N:ℝ)/n) * ∑ i, crop h v i * u i := by
    rw [← sum_filter_of_ne (p := fun i : Fin N => i.val < n) (by
      intro i _ hi
      by_contra he
      simp [a,pad,he] at hi), filter_val_lt h, sum_map, mul_sum]
    refine sum_congr rfl fun i _ => ?_
    simp [a,pad,crop,mul_left_comm]
  change (∑ i, a i) / N = √((n:ℝ)/N) * ((∑ i, crop h v i * u i) / n)
  rw [hsum, sqrt_div hn'.le, sqrt_div hN.le]
  field_simp
  simp [sq_sqrt hn'.le, sq_sqrt hN.le]
  ring

lemma cancelRatio (hn : 0 < n) (hN : 0 < N) : √((n:ℝ)/N) * √((N:ℝ)/n) = 1 := by
  rw [ ← sqrt_mul (by positivity), div_mul_div_cancel₀ (by positivity),
    div_self (by positivity), sqrt_one]

lemma padIp (hn : 0 < n) (h : n ≤ N) (x : Row n) :
    ip (pad N x) (pad N x) = ip x x := by
  rw [cross hn h, cropPad, ip_smul_left, ← mul_assoc, cancelRatio hn (hn.trans_le h), one_mul]

lemma padRms (hn : 0 < n) (h : n ≤ N) (x : Row n) : rms (pad N x) = rms x := by
  rw [rms, padIp hn h]
  rfl

lemma rmsScale {a : ℝ} (ha : 0 ≤ a) (x : Row n) : rms (a • x) = a * rms x := by
  rw [rms, ip_smul_left, ip_smul_right, ← mul_assoc, sqrt_mul (by positivity), sqrt_mul_self ha]
  rfl

private lemma cropPerp (hn : 0 < n) (h : n ≤ N) {a : ℝ} (ha : a ≠ 0) (x : Row n) (w : Row N) :
    crop h (perp (pad N (a • x)) w) = perp x (crop h w) := by
  rw [perp, ip_comm, cross hn h, padIp hn h, ip_smul_left, ip_smul_right, ip_smul_right]
  funext i
  simp only [crop, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, pad, Fin.val_castLE, dite_eq_left i.isLt]
  rw [perp, ip_comm x (crop h w), Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have e := cancelRatio hn (hn.trans_le h)
  simp only [crop]
  by_cases hz : ip x x = 0
  · simp [hz]
  congr 1
  field_simp
  linear_combination (ip (crop h w) x * x i) * e

/-- Cancel both padding factors on the active return, including a zero input block. -/
lemma unpad (hn : 0 < n) (h : n ≤ N) (hm : 0 < m) (g : m ≤ N)
    (x : Row n) (y : Row m) (f w : Row N) {a : ℝ} (ha : 0 ≤ a) :
    let u := pad N (a • x)
    let v := pad N (rms u • y)
    crop h ((ip f v / rms u) • u + rms v • perp u w) =
      a • Forest.close x (crop g f) y (crop h w) := by
  intro u v
  by_cases hz : a = 0 ∨ rms x = 0
  · have hu : u = 0 := by
      have hax : a • x = 0 := by
        rcases hz with hh | hh
        · rw [hh, zero_smul]
        rw [eq_zero_of_ip_self x ((sqrt_eq_zero (ip_self_nonneg _)).mp hh), smul_zero]
      unfold u
      rw [hax]
      funext i
      simp [pad]
    have hv : rms v = 0 := by
      unfold v
      rw [padRms hm g, hu]
      simp [rms, ip_zero_left]
    rw [hu, hv, smul_zero, zero_smul, add_zero]
    rcases hz with hh | hh
    · rw [hh, zero_smul]
      rfl
    have he := eq_zero_of_ip_self x ((sqrt_eq_zero (ip_self_nonneg _)).mp hh)
    rw [he, Forest.close]
    simp [ip_zero_left]
    rfl
  push Not at hz
  have hu : rms u = a * rms x := (padRms hn h _).trans (rmsScale ha x)
  have hpos : 0 ≤ rms u := sqrt_nonneg _
  have hv : rms v = a * √(ip x x * ip y y) := by
    unfold v
    rw [padRms hm g, rmsScale hpos, hu, mul_assoc, sqrt_mul (ip_self_nonneg x)]
    rfl
  have he : ip f v / rms u = √((m:ℝ)/N) * ip (crop g f) y := by
    unfold v
    rw [cross hm g, ip_smul_right, mul_left_comm, mul_div_cancel_left₀ _
      (hu.symm ▸ mul_ne_zero hz.1 hz.2)]
  have he' : √((m:ℝ)/N) * √((N:ℝ)/n) = √((m:ℝ)/n) := by
    rw [← sqrt_mul (by positivity),div_mul_div_cancel₀
      (Nat.cast_ne_zero.mpr (hn.trans_le h).ne')]
  rw [hv, he]
  funext i
  have hw := congrFun (cropPerp hn h hz.1 x w) i
  have hx := congrFun (cropPad h (a • x)) i
  change _ * crop h u i + _ * crop h (perp u w) i = _
  rw [show crop h u i = _ from hx, show crop h (perp u w) i = _ from hw, Forest.close, ← he']
  simp only [Pi.smul_apply, smul_eq_mul, Pi.add_apply]
  ring

end TensorEngine.BorelFeedback.VarDim.Tower
