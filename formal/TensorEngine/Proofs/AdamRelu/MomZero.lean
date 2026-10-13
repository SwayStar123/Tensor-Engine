/- Adam with momentum on a FROZEN gradient history: the level sets of the accumulated displacement are null.

   A frozen history (`frz g r a k`) is g_0, …, g_(r-1), then a at step r, then zeros up to step k: the gradient
   history of a first-layer row that was last active at step r (relu' = 0 afterwards). Its accumulated Adam
   displacement from step r to step s is `frzSum c g r s a = Σ_(k ∈ [r, s]) adS(frz g r a k)`. With momentum the
   updates after step r are not 0 (the first moment keeps the entry a), so h1 keeps moving after its gradient
   entry vanished; the no-atom argument needs that a ↦ C − η frzSum(a) has a null zero set (`frz_null`).

   Closed form (`adS_frz`): the EMA moments of a frozen history are β^(k−r) (M_β + (1 − β) a) and
   β₂^(k−r) (V + (1 − β₂) a²), M_β, V moments of the earlier entries (`mB`). Two cases:
   * V > 0: every summand is real-analytic in a on all of ℝ (√ of a positive analytic function, ε > 0 outside the
     root), the function is not identically zero (its values at a = 1 and a = −1 differ, by
     2η Σ_k β₁^(k−r)(1 − β₁)/((1 − β₁^(k+1))(√… + ε)) ≠ 0), so its zero set is codiscrete's complement
     (identity theorem, `AnalyticOnNhd.preimage_zero_mem_codiscrete`) hence Lebesgue-null
     (`ae_restrict_le_codiscreteWithin`);
   * V = 0: all earlier entries vanish, so M_β = 0 and every summand is p_k a/(√(δ_k a²) + ε), strictly increasing
     for k = r and nondecreasing for k > r: at most one zero.
   Used with the argument a an affine function α + L x of one Gaussian coordinate x (L ≠ 0). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import TensorEngine.Proofs.AdamRelu.Cfg
import Mathlib.Analysis.Analytic.Order
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Topology

open MeasureTheory Finset Filter

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp

/-! ### Frozen histories -/

/-- The frozen history of length k + 1: g_i below r, a at r, 0 above r. -/
def frz (g : ℕ → ℝ) (r : ℕ) (a : ℝ) (k : ℕ) : Fin (k + 1) → ℝ :=
  fun i => if (i : ℕ) < r then g i else if (i : ℕ) = r then a else 0

/-- The accumulated Adam displacement of a row last active at step r, from step r to step s. -/
def frzSum (c : Cfg) (g : ℕ → ℝ) (r s : ℕ) (a : ℝ) : ℝ := ∑ k ∈ Icc r s, adS c (frz g r a k)

/-- The EMA weight sum of the entries below r: Σ_(i<r) (1 − β) β^(r−i) g_i. -/
def mB (β : ℝ) (g : ℕ → ℝ) (r : ℕ) : ℝ := ∑ i ∈ range r, (1 - β) * β ^ (r - i) * g i

lemma ema_frz (β : ℝ) (g : ℕ → ℝ) {r k : ℕ} (hrk : r ≤ k) (a : ℝ) :
    ema β (frz g r a k) = β ^ (k - r) * (mB β g r + (1 - β) * a) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hrk
  unfold ema frz mB
  rw [Fin.sum_univ_eq_sum_range (fun i => (1 - β) * β ^ (r + d + 1 - 1 - i)
    * (if i < r then g i else if i = r then a else 0)) (r + d + 1)]
  rw [show r + d + 1 = (r + 1) + d by ring, sum_range_add, sum_range_succ]
  have htail : ∑ x ∈ range d, (1 - β) * β ^ (r + 1 + d - 1 - (r + 1 + x))
      * (if r + 1 + x < r then g (r + 1 + x) else if r + 1 + x = r then a else 0) = 0 :=
    sum_eq_zero fun x _ => by
      rw [if_neg (by omega), if_neg (by omega)]
      ring
  rw [htail, if_neg (lt_irrefl r), if_pos rfl]
  have hhead : ∑ x ∈ range r, (1 - β) * β ^ (r + 1 + d - 1 - x)
      * (if x < r then g x else if x = r then a else 0)
      = ∑ x ∈ range r, β ^ (r + d - r) * ((1 - β) * β ^ (r - x) * g x) := by
    refine sum_congr rfl fun x hx => ?_
    have hx' : x < r := mem_range.1 hx
    rw [if_pos hx', show r + 1 + d - 1 - x = (r + d - r) + (r - x) by omega, pow_add]
    ring
  rw [hhead, ← mul_sum, show r + 1 + d - 1 - r = r + d - r by omega]
  ring

lemma frz_sq (g : ℕ → ℝ) (r : ℕ) (a : ℝ) (k : ℕ) :
    (fun i : Fin (k + 1) => frz g r a k i * frz g r a k i) = frz (fun i => g i * g i) r (a * a) k := by
  funext i
  unfold frz
  split_ifs <;> simp

/-- **Closed form of Adam's update of a frozen history.** -/
lemma adS_frz (c : Cfg) (g : ℕ → ℝ) {r k : ℕ} (hrk : r ≤ k) (a : ℝ) :
    adS c (frz g r a k) = Training.adamUpd c.β₁ c.β₂ c.ε (k + 1)
      (c.β₁ ^ (k - r) * (mB c.β₁ g r + (1 - c.β₁) * a))
      (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * (a * a))) := by
  unfold adS
  rw [ema_frz _ _ hrk, frz_sq, ema_frz _ _ hrk]

lemma mB2_nonneg {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (g : ℕ → ℝ) (r : ℕ) :
    0 ≤ mB β (fun i => g i * g i) r :=
  sum_nonneg fun i _ => mul_nonneg (mul_nonneg (by linarith) (pow_nonneg h0 _)) (mul_self_nonneg _)

/-- V = 0 forces every earlier entry, hence the first moment, to vanish. -/
lemma mB_zero_of_mB2_zero {β₁ β₂ : ℝ} (h0 : 0 < β₂) (h1 : β₂ < 1) (g : ℕ → ℝ) (r : ℕ)
    (hV : mB β₂ (fun i => g i * g i) r = 0) : mB β₁ g r = 0 := by
  unfold mB at hV ⊢
  have hterm := (sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (mul_nonneg (by linarith)
    (pow_nonneg h0.le _)) (mul_self_nonneg (g i))).1 hV
  refine sum_eq_zero fun i hi => ?_
  have hw : 0 < (1 - β₂) * β₂ ^ (r - i) := mul_pos (by linarith) (pow_pos h0 _)
  have := hterm i hi
  have hg : g i * g i = 0 := (mul_eq_zero.1 this).resolve_left hw.ne'
  rw [mul_self_eq_zero.1 hg, mul_zero]

/-! ### Analyticity -/

lemma analyticAt_sqrt_pos {q : ℝ → ℝ} {x : ℝ} (hq : AnalyticAt ℝ q x) (hpos : ∀ y, 0 < q y) :
    AnalyticAt ℝ (fun y => Real.sqrt (q y)) x := by
  have e : (fun y => Real.sqrt (q y)) = fun y => Real.exp (Real.log (q y) * (1 / 2)) := by
    funext y
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos (hpos y)]
  rw [e]
  exact ((hq.log (hpos x)).mul analyticAt_const).rexp'

/-! ### Strict monotonicity of a ↦ a/(√(D + δa²) + ε) -/

lemma rho_strict_nonneg {D δ ε : ℝ} (hD : 0 ≤ D) (hδ : 0 < δ) (hε : 0 < ε) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) :
    a / (Real.sqrt (D + δ * a ^ 2) + ε) < b / (Real.sqrt (D + δ * b ^ 2) + ε) := by
  have hb : 0 < b := ha.trans_lt hab
  have hNa : 0 ≤ Real.sqrt (D + δ * a ^ 2) := Real.sqrt_nonneg _
  have hNb : 0 ≤ Real.sqrt (D + δ * b ^ 2) := Real.sqrt_nonneg _
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have hsq : a * Real.sqrt (D + δ * b ^ 2) ≤ b * Real.sqrt (D + δ * a ^ 2) := by
    have h1 : a * Real.sqrt (D + δ * b ^ 2) = Real.sqrt (a ^ 2 * (D + δ * b ^ 2)) := by
      rw [Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq ha]
    have h2 : b * Real.sqrt (D + δ * a ^ 2) = Real.sqrt (b ^ 2 * (D + δ * a ^ 2)) := by
      rw [Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq hb.le]
    rw [h1, h2]
    refine Real.sqrt_le_sqrt ?_
    have : a ^ 2 ≤ b ^ 2 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this hD]
  nlinarith

lemma rho_strictMono {D δ ε : ℝ} (hD : 0 ≤ D) (hδ : 0 < δ) (hε : 0 < ε) :
    StrictMono fun a : ℝ => a / (Real.sqrt (D + δ * a ^ 2) + ε) := by
  intro a b hab
  simp only
  by_cases ha : 0 ≤ a
  · exact rho_strict_nonneg hD hδ hε ha hab
  · push Not at ha
    by_cases hb : 0 < b
    · have h1 : a / (Real.sqrt (D + δ * a ^ 2) + ε) < 0 := div_neg_of_neg_of_pos ha (by positivity)
      have h2 : 0 < b / (Real.sqrt (D + δ * b ^ 2) + ε) := div_pos hb (by positivity)
      linarith
    · push Not at hb
      have h := rho_strict_nonneg hD hδ hε (a := -b) (b := -a) (by linarith) (by linarith)
      simp only [neg_sq, neg_div] at h
      linarith

/-! ### The zero set of C − η frzSum(α + L x) is null -/

section Null

variable {c : Cfg} (hc : RegR c) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hβ0 hβ1

/-- The case V = 0 (no earlier nonzero entry): the displacement is strictly increasing in a. -/
lemma frzSum_strictMono (g : ℕ → ℝ) {r s : ℕ} (hrs : r ≤ s)
    (hV : mB c.β₂ (fun i => g i * g i) r = 0) : StrictMono (frzSum c g r s) := by
  have hM : mB c.β₁ g r = 0 := mB_zero_of_mB2_zero hc.β₂pos hc.β₂lt g r hV
  -- each summand is p_k · ρ_k(a)
  have hterm : ∀ k ∈ Icc r s, ∀ a : ℝ, adS c (frz g r a k)
      = (c.β₁ ^ (k - r) * (1 - c.β₁) / (1 - c.β₁ ^ (k + 1)))
        * (a / (Real.sqrt (0 + (c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1))) * a ^ 2) + c.ε)) := by
    intro k hk a
    have hrk : r ≤ k := (mem_Icc.1 hk).1
    rw [adS_frz c g hrk, hM, hV]
    unfold Training.adamUpd
    have e : c.β₂ ^ (k - r) * (0 + (1 - c.β₂) * (a * a)) / (1 - c.β₂ ^ (k + 1))
        = 0 + c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1)) * a ^ 2 := by ring
    rw [e]
    ring
  have hpos1 : ∀ k, 0 < 1 - c.β₁ ^ (k + 1) := fun k => by
    have := pow_lt_one₀ hβ0 hβ1 (by omega : k + 1 ≠ 0)
    linarith
  have hpos2 : ∀ k, 0 < 1 - c.β₂ ^ (k + 1) := fun k => by
    have := pow_lt_one₀ hc.β₂pos.le hc.β₂lt (by omega : k + 1 ≠ 0)
    linarith
  have hδ : ∀ k, 0 < c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1)) := fun k =>
    div_pos (mul_pos (pow_pos hc.β₂pos _) (by linarith [hc.β₂lt])) (hpos2 k)
  have hp : ∀ k, 0 ≤ c.β₁ ^ (k - r) * (1 - c.β₁) / (1 - c.β₁ ^ (k + 1)) := fun k =>
    div_nonneg (mul_nonneg (pow_nonneg hβ0 _) (by linarith)) (hpos1 k).le
  have hρ : ∀ k, StrictMono fun a : ℝ =>
      a / (Real.sqrt (0 + (c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1))) * a ^ 2) + c.ε) :=
    fun k => rho_strictMono le_rfl (hδ k) hc.εpos
  intro a b hab
  unfold frzSum
  rw [sum_congr rfl fun k hk => hterm k hk a, sum_congr rfl fun k hk => hterm k hk b,
    Icc_eq_cons_Ioc hrs, sum_cons, sum_cons]
  have h0 : c.β₁ ^ (r - r) * (1 - c.β₁) / (1 - c.β₁ ^ (r + 1)) > 0 := by
    rw [Nat.sub_self, pow_zero, one_mul]
    exact div_pos (by linarith) (hpos1 r)
  have hfirst := mul_lt_mul_of_pos_left (hρ r hab) h0
  have hrest : ∑ k ∈ Ioc r s, (c.β₁ ^ (k - r) * (1 - c.β₁) / (1 - c.β₁ ^ (k + 1)))
        * (a / (Real.sqrt (0 + (c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1))) * a ^ 2) + c.ε))
      ≤ ∑ k ∈ Ioc r s, (c.β₁ ^ (k - r) * (1 - c.β₁) / (1 - c.β₁ ^ (k + 1)))
        * (b / (Real.sqrt (0 + (c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1))) * b ^ 2) + c.ε)) :=
    sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hρ k hab).le (hp k)
  linarith

omit hβ0 hβ1 in
/-- The case V > 0: C − η frzSum(α + L x), written in closed form, is analytic on ℝ. -/
lemma frz_closed_analytic (g : ℕ → ℝ) (r s : ℕ) (C α L : ℝ)
    (hV : 0 < mB c.β₂ (fun i => g i * g i) r) :
    AnalyticOnNhd ℝ (fun x : ℝ => C - c.η * ∑ k ∈ Icc r s, Training.adamUpd c.β₁ c.β₂ c.ε (k + 1)
      (c.β₁ ^ (k - r) * (mB c.β₁ g r + (1 - c.β₁) * (α + L * x)))
      (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * ((α + L * x) * (α + L * x)))))
      Set.univ := by
  intro x0 _
  refine analyticAt_const.sub (analyticAt_const.mul (Finset.analyticAt_fun_sum _ fun k _ => ?_))
  unfold Training.adamUpd
  have hpos2 : 0 < 1 - c.β₂ ^ (k + 1) := by
    have := pow_lt_one₀ hc.β₂pos.le hc.β₂lt (by omega : k + 1 ≠ 0)
    linarith
  have hw : ∀ y : ℝ, 0 < c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * ((α + L * y)
      * (α + L * y))) / (1 - c.β₂ ^ (k + 1)) := fun y =>
    div_pos (mul_pos (pow_pos hc.β₂pos _) (add_pos_of_pos_of_nonneg hV
      (mul_nonneg (by linarith [hc.β₂lt]) (mul_self_nonneg _)))) hpos2
  have haff : AnalyticAt ℝ (fun y : ℝ => α + L * y) x0 :=
    analyticAt_const.add (analyticAt_const.mul analyticAt_id)
  have hnum : AnalyticAt ℝ (fun y : ℝ => c.β₁ ^ (k - r) * (mB c.β₁ g r + (1 - c.β₁) * (α + L * y))
      / (1 - c.β₁ ^ (k + 1))) x0 :=
    (analyticAt_const.mul (analyticAt_const.add (analyticAt_const.mul haff))).div_const
  have hin : AnalyticAt ℝ (fun y : ℝ => c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂)
      * ((α + L * y) * (α + L * y))) / (1 - c.β₂ ^ (k + 1))) x0 :=
    (analyticAt_const.mul (analyticAt_const.add (analyticAt_const.mul (haff.mul haff)))).div_const
  have hden : AnalyticAt ℝ (fun y : ℝ => Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r
      + (1 - c.β₂) * ((α + L * y) * (α + L * y))) / (1 - c.β₂ ^ (k + 1))) + c.ε) x0 :=
    (analyticAt_sqrt_pos hin hw).add analyticAt_const
  exact hnum.div hden (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos).ne'

variable (hη : c.η ≠ 0)
include hη

/-- **The level sets of the frozen-history displacement are null**: for 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0, η ≠ 0,
    any earlier entries g, r ≤ s, any level C and any affine argument α + L x (L ≠ 0),
    volume {x | C − η Σ_(k ∈ [r,s]) adS(frz g r (α + L x) k) = 0} = 0. -/
theorem frz_null (g : ℕ → ℝ) {r s : ℕ} (hrs : r ≤ s) (C α L : ℝ) (hL : L ≠ 0) :
    volume {x : ℝ | C - c.η * frzSum c g r s (α + L * x) = 0} = 0 := by
  rcases (mB2_nonneg hc.β₂pos.le hc.β₂lt.le g r).lt_or_eq with hV | hV
  · -- analytic case
    set ψ : ℝ → ℝ := fun x : ℝ => C - c.η * ∑ k ∈ Icc r s, Training.adamUpd c.β₁ c.β₂ c.ε (k + 1)
      (c.β₁ ^ (k - r) * (mB c.β₁ g r + (1 - c.β₁) * (α + L * x)))
      (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * ((α + L * x) * (α + L * x))))
      with hψ
    have hset : {x : ℝ | C - c.η * frzSum c g r s (α + L * x) = 0} = ψ ⁻¹' {0} := by
      ext x
      simp only [Set.mem_setOf_eq, Set.mem_preimage, Set.mem_singleton_iff, hψ, frzSum]
      rw [sum_congr rfl fun k hk => adS_frz c g (mem_Icc.1 hk).1 (α + L * x)]
    have han := frz_closed_analytic hc g r s C α L hV
    -- ψ is not identically zero: its values at the points a = 1 and a = −1 differ
    set x1 : ℝ := (1 - α) / L
    set x2 : ℝ := (-1 - α) / L
    have ha1 : α + L * x1 = 1 := by simp only [x1]; field_simp; ring
    have ha2 : α + L * x2 = -1 := by simp only [x2]; field_simp; ring
    have hpos1 : ∀ k, 0 < 1 - c.β₁ ^ (k + 1) := fun k => by
      have := pow_lt_one₀ hβ0 hβ1 (by omega : k + 1 ≠ 0)
      linarith
    have hdiff : ψ x2 - ψ x1 = c.η * ∑ k ∈ Icc r s, 2 * (c.β₁ ^ (k - r) * (1 - c.β₁)) / (1 - c.β₁ ^ (k + 1))
        / (Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * (1 * 1))
          / (1 - c.β₂ ^ (k + 1))) + c.ε) := by
      simp only [hψ, ha1, ha2, show (-1 : ℝ) * -1 = 1 * 1 by norm_num]
      rw [show ∀ A B : ℝ, (C - c.η * A) - (C - c.η * B) = c.η * (B - A) from fun A B => by ring,
        ← sum_sub_distrib]
      congr 1
      refine sum_congr rfl fun k _ => ?_
      unfold Training.adamUpd
      have hd : 0 < Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * (1 * 1))
          / (1 - c.β₂ ^ (k + 1))) + c.ε := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
      have := (hpos1 k).ne'
      field_simp
      ring
    have hsum : 0 < ∑ k ∈ Icc r s, 2 * (c.β₁ ^ (k - r) * (1 - c.β₁)) / (1 - c.β₁ ^ (k + 1))
        / (Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * (1 * 1))
          / (1 - c.β₂ ^ (k + 1))) + c.ε) := by
      refine sum_pos' (fun k _ => ?_) ⟨r, mem_Icc.2 ⟨le_rfl, hrs⟩, ?_⟩
      · exact div_nonneg (div_nonneg (mul_nonneg zero_le_two (mul_nonneg (pow_nonneg hβ0 _) (by linarith)))
          (hpos1 k).le) (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos).le
      · rw [Nat.sub_self, pow_zero, one_mul]
        exact div_pos (div_pos (by linarith) (hpos1 r)) (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos)
    have hne : ψ x1 ≠ 0 ∨ ψ x2 ≠ 0 := by
      by_contra hcon
      push Not at hcon
      have h0 : ψ x2 - ψ x1 = 0 := by rw [hcon.1, hcon.2, sub_self]
      rw [hdiff] at h0
      exact (mul_ne_zero hη hsum.ne') h0
    obtain ⟨x0, hx0⟩ : ∃ x0, ψ x0 ≠ 0 := hne.elim (fun h => ⟨x1, h⟩) (fun h => ⟨x2, h⟩)
    have hcd : ψ ⁻¹' {0}ᶜ ∈ Filter.codiscrete ℝ := han.preimage_zero_mem_codiscrete hx0
    have hle := ae_restrict_le_codiscreteWithin (μ := (volume : Measure ℝ)) MeasurableSet.univ
    rw [Measure.restrict_univ] at hle
    have hae : ψ ⁻¹' {0}ᶜ ∈ ae (volume : Measure ℝ) := hle hcd
    rw [mem_ae_iff, Set.preimage_compl, compl_compl] at hae
    rw [hset]
    exact hae
  · -- V = 0: strictly monotone, at most one zero
    have hmono := frzSum_strictMono hc hβ0 hβ1 g hrs hV.symm
    refine Set.Subsingleton.measure_zero (fun x1 hx1 x2 hx2 => ?_) volume
    simp only [Set.mem_setOf_eq] at hx1 hx2
    have h := mul_left_cancel₀ hη (show c.η * frzSum c g r s (α + L * x1) = c.η * frzSum c g r s (α + L * x2)
      by linarith)
    have h' := hmono.injective h
    exact mul_left_cancel₀ hL (by linarith)

end Null

end TensorEngine.Programs.AdamRelu
