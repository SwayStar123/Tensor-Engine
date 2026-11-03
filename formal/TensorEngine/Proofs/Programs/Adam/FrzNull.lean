/- Adam with momentum on a FROZEN gradient history: the level sets of the accumulated displacement are null.

   A frozen history (`frz g r a k`) is g_0, …, g_(r-1), then a at step r, then zeros up to step k: the gradient
   history of a first-layer row that was last active at step r (act' = 0 afterwards). Its accumulated displacement
   from step r to step s under an update map A is `frzSum A g r s a = Σ_(k ∈ [r, s]) A(frz g r a k)`. With momentum
   the updates after step r are not 0 (the first moment keeps the entry a), so the row keeps moving after its gradient
   entry vanished; the no-atom argument needs that a ↦ C − η frzSum(a) has a null zero set.

   Two update maps: `adS c` (one coordinate) and `adSw c w` (a row whose coordinate j reads the history through the
   weight w_j, the displacement of h1 = Σ_j w_j U_j when the gradient of U_j is w_j times a common scalar history).
   Closed form (`adS_frz`): the EMA moments of a frozen history are β^(k−r) (M_β + (1 − β) a) and
   β₂^(k−r) (V + (1 − β₂) a²), M_β, V moments of the earlier entries (`mB`); the weight scales them by w and w².
   Two cases (`frz_null_w`, some weight nonzero):
   * V > 0: every summand is real-analytic in a on all of ℝ (√ of a positive analytic function, ε > 0 outside the
     root), the function is not identically zero (its values at a = 1 and a = −1 differ, by
     2η Σ_k Σ_j w_j² β₁^(k−r)(1 − β₁)/((1 − β₁^(k+1))(√… + ε)) ≠ 0), so its zero set is codiscrete's complement
     (identity theorem, `AnalyticOnNhd.preimage_zero_mem_codiscrete`) hence Lebesgue-null
     (`ae_restrict_le_codiscreteWithin`);
   * V = 0: all earlier entries vanish, so M_β = 0 and every summand is p_k w_j ρ_k(w_j a) with ρ_k(y) =
     y/(√(δ_k y²) + ε) strictly increasing: the displacement is strictly increasing, at most one zero.
   Used with the argument a an affine function α + L x of one Gaussian coordinate x (L ≠ 0). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Analytic.Order
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Topology
import TensorEngine.Proofs.Programs.Adam.IdealPL

open MeasureTheory Finset Filter

noncomputable section

namespace TensorEngine.Programs.AdamMlp

/-! ### Frozen histories -/

/-- The frozen history of length k + 1: g_i below r, a at r, 0 above r. -/
def frz (g : ℕ → ℝ) (r : ℕ) (a : ℝ) (k : ℕ) : Fin (k + 1) → ℝ :=
  fun i => if (i : ℕ) < r then g i else if (i : ℕ) = r then a else 0

/-- The accumulated displacement of a row last active at step r under the update map A, from step r to step s. -/
def frzSum (A : ∀ {t : ℕ}, (Fin t → ℝ) → ℝ) (g : ℕ → ℝ) (r s : ℕ) (a : ℝ) : ℝ := ∑ k ∈ Icc r s, A (frz g r a k)

/-- The update of a row whose coordinate j reads the history through the weight w_j: Σ_j w_j adS(w_j g). -/
def adSw (c : Cfg) {m : ℕ} (w : Fin m → ℝ) {t : ℕ} (g : Fin t → ℝ) : ℝ := ∑ j, w j * adS c fun i => w j * g i

lemma adSw_one (c : Cfg) {t : ℕ} (g : Fin t → ℝ) : adSw c (fun _ : Fin 1 => (1 : ℝ)) g = adS c g := by
  simp [adSw]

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
      simp only [show ¬ r + 1 + x < r by omega, show ¬ r + 1 + x = r by omega, ite_false]
      ring
  rw [htail]
  simp only [lt_irrefl r, ite_false, ite_true]
  have hhead : ∑ x ∈ range r, (1 - β) * β ^ (r + 1 + d - 1 - x)
      * (if x < r then g x else if x = r then a else 0)
      = ∑ x ∈ range r, β ^ (r + d - r) * ((1 - β) * β ^ (r - x) * g x) := by
    refine sum_congr rfl fun x hx => ?_
    have hx' : x < r := mem_range.1 hx
    simp only [hx', ite_true]
    rw [show r + 1 + d - 1 - x = (r + d - r) + (r - x) by omega, pow_add]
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

lemma frz_smul (w : ℝ) (g : ℕ → ℝ) (r : ℕ) (a : ℝ) (k : ℕ) :
    (fun i : Fin (k + 1) => w * frz g r a k i) = frz (fun i => w * g i) r (w * a) k := by
  funext i
  unfold frz
  split_ifs <;> simp

lemma mB2_smul (β w : ℝ) (g : ℕ → ℝ) (r : ℕ) :
    mB β (fun i => (w * g i) * (w * g i)) r = w ^ 2 * mB β (fun i => g i * g i) r := by
  unfold mB
  rw [mul_sum]
  exact sum_congr rfl fun i _ => by ring

lemma adSw_frz (c : Cfg) {m : ℕ} (w : Fin m → ℝ) (g : ℕ → ℝ) (r : ℕ) (a : ℝ) (k : ℕ) :
    adSw c w (frz g r a k) = ∑ j, w j * adS c (frz (fun i => w j * g i) r (w j * a) k) := by
  unfold adSw
  exact sum_congr rfl fun j _ => by rw [frz_smul]

lemma adSw_abs_le {c : Cfg} {m : ℕ} (w : Fin m → ℝ) {t : ℕ} {Bd : ℝ} (hB : ∀ g : Fin t → ℝ, |adS c g| ≤ Bd)
    (g : Fin t → ℝ) : |adSw c w g| ≤ (∑ j, |w j|) * Bd := by
  unfold adSw
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [sum_mul]
  refine sum_le_sum fun j _ => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

lemma continuous_adSw {c : Cfg} (hc : RegA c) {m : ℕ} (w : Fin m → ℝ) (t : ℕ) :
    Continuous fun g : Fin t → ℝ => adSw c w g := by
  obtain ⟨L, hL⟩ := adS_pl hc t
  unfold adSw
  exact continuous_finsetSum _ fun j _ => continuous_const.mul
    (hL.continuous.comp (continuous_pi fun i => continuous_const.mul (continuous_apply i)))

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

/-- a ↦ w ρ(w a) is strictly increasing for w ≠ 0 and ρ strictly increasing, and constant 0 for w = 0. -/
lemma wmul_mono {ρ : ℝ → ℝ} (hρ : StrictMono ρ) (w : ℝ) {a b : ℝ} (hab : a < b) :
    w * ρ (w * a) ≤ w * ρ (w * b) := by
  rcases lt_trichotomy w 0 with hw | hw | hw
  · exact (mul_lt_mul_of_neg_left (hρ (by nlinarith)) hw).le
  · simp [hw]
  · exact (mul_lt_mul_of_pos_left (hρ (by nlinarith)) hw).le

lemma wmul_strict {ρ : ℝ → ℝ} (hρ : StrictMono ρ) {w : ℝ} (hw : w ≠ 0) {a b : ℝ} (hab : a < b) :
    w * ρ (w * a) < w * ρ (w * b) := by
  rcases lt_or_gt_of_ne hw with hw | hw
  · exact mul_lt_mul_of_neg_left (hρ (by nlinarith)) hw
  · exact mul_lt_mul_of_pos_left (hρ (by nlinarith)) hw

/-! ### The zero set of C − η frzSum(α + L x) is null -/

section Null

variable {c : Cfg} (hc : RegA c) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)

include hβ0 hβ1 in
lemma pos1 (k : ℕ) : 0 < 1 - c.β₁ ^ (k + 1) := by
  have := pow_lt_one₀ hβ0 hβ1 (by omega : k + 1 ≠ 0)
  linarith

include hc in
lemma pos2 (k : ℕ) : 0 < 1 - c.β₂ ^ (k + 1) := by
  have := pow_lt_one₀ hc.β₂pos.le hc.β₂lt (by omega : k + 1 ≠ 0)
  linarith

include hc in
/-- The case V = 0 (no earlier nonzero entry): the update of the frozen history is p_k ρ_k(a). -/
lemma adS_frz_V0 (g : ℕ → ℝ) {r k : ℕ} (hrk : r ≤ k) (hV : mB c.β₂ (fun i => g i * g i) r = 0) (a : ℝ) :
    adS c (frz g r a k)
      = (c.β₁ ^ (k - r) * (1 - c.β₁) / (1 - c.β₁ ^ (k + 1)))
        * (a / (Real.sqrt (0 + (c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1))) * a ^ 2) + c.ε)) := by
  rw [adS_frz c g hrk, mB_zero_of_mB2_zero hc.β₂pos hc.β₂lt g r hV, hV]
  unfold Training.adamUpd
  have e : c.β₂ ^ (k - r) * (0 + (1 - c.β₂) * (a * a)) / (1 - c.β₂ ^ (k + 1))
      = 0 + c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1)) * a ^ 2 := by ring
  rw [e]
  ring

include hc hβ0 hβ1 in
/-- The case V = 0 for every weighted row: the displacement is strictly increasing in a. -/
lemma frzSum_strictMono {m : ℕ} (w : Fin m → ℝ) (hw : ∃ j, w j ≠ 0) (g : ℕ → ℝ) {r s : ℕ} (hrs : r ≤ s)
    (hV : mB c.β₂ (fun i => g i * g i) r = 0) : StrictMono (frzSum (adSw c w) g r s) := by
  set p : ℕ → ℝ := fun k => c.β₁ ^ (k - r) * (1 - c.β₁) / (1 - c.β₁ ^ (k + 1)) with hp
  set ρ : ℕ → ℝ → ℝ := fun k y =>
    y / (Real.sqrt (0 + (c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1))) * y ^ 2) + c.ε) with hρ
  have hterm : ∀ k ∈ Icc r s, ∀ a : ℝ, adSw c w (frz g r a k) = ∑ j, p k * (w j * ρ k (w j * a)) := by
    intro k hk a
    have hrk : r ≤ k := (mem_Icc.1 hk).1
    rw [adSw_frz]
    refine sum_congr rfl fun j _ => ?_
    rw [adS_frz_V0 hc _ hrk (by rw [mB2_smul, hV, mul_zero]) (w j * a)]
    ring
  have hp0 : ∀ k, 0 ≤ p k := fun k =>
    div_nonneg (mul_nonneg (pow_nonneg hβ0 _) (by linarith)) (pos1 hβ0 hβ1 k).le
  have hδ : ∀ k, 0 < c.β₂ ^ (k - r) * (1 - c.β₂) / (1 - c.β₂ ^ (k + 1)) := fun k =>
    div_pos (mul_pos (pow_pos hc.β₂pos _) (by linarith [hc.β₂lt])) (pos2 hc k)
  have hρs : ∀ k, StrictMono (ρ k) := fun k => rho_strictMono le_rfl (hδ k) hc.εpos
  obtain ⟨j0, hj0⟩ := hw
  intro a b hab
  unfold frzSum
  rw [sum_congr rfl fun k hk => hterm k hk a, sum_congr rfl fun k hk => hterm k hk b]
  refine sum_lt_sum (fun k _ => sum_le_sum fun j _ => ?_) ⟨r, mem_Icc.2 ⟨le_rfl, hrs⟩, ?_⟩
  · exact mul_le_mul_of_nonneg_left (wmul_mono (hρs k) (w j) hab) (hp0 k)
  · refine sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (wmul_mono (hρs r) (w j) hab) (hp0 r))
      ⟨j0, mem_univ _, mul_lt_mul_of_pos_left (wmul_strict (hρs r) hj0 hab) ?_⟩
    have : 0 < p r := by
      rw [hp]
      simp only [Nat.sub_self, pow_zero, one_mul]
      exact div_pos (by linarith) (pos1 hβ0 hβ1 r)
    exact this

include hc in
/-- The case V > 0: the update of a frozen history is real-analytic in the affine argument α + L x. -/
lemma adS_frz_analytic (g : ℕ → ℝ) {r k : ℕ} (hrk : r ≤ k) (hV : 0 < mB c.β₂ (fun i => g i * g i) r) (α L : ℝ) :
    AnalyticOnNhd ℝ (fun x : ℝ => adS c (frz g r (α + L * x) k)) Set.univ := by
  intro x0 _
  have e : (fun x : ℝ => adS c (frz g r (α + L * x) k)) = fun x : ℝ => Training.adamUpd c.β₁ c.β₂ c.ε (k + 1)
      (c.β₁ ^ (k - r) * (mB c.β₁ g r + (1 - c.β₁) * (α + L * x)))
      (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * ((α + L * x) * (α + L * x)))) :=
    funext fun x => adS_frz c g hrk _
  rw [e]
  unfold Training.adamUpd
  have hpos2 := pos2 hc k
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

include hc hβ0 hβ1 in
/-- The update of a frozen history at a and at −a differ by 2 p_k a/(√… + ε). -/
lemma adS_frz_flip (g : ℕ → ℝ) {r k : ℕ} (hrk : r ≤ k) (a : ℝ) :
    adS c (frz g r a k) - adS c (frz g r (-a) k)
      = 2 * (c.β₁ ^ (k - r) * (1 - c.β₁)) * a / (1 - c.β₁ ^ (k + 1))
        / (Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * (a * a))
          / (1 - c.β₂ ^ (k + 1))) + c.ε) := by
  rw [adS_frz c g hrk, adS_frz c g hrk, neg_mul_neg]
  unfold Training.adamUpd
  have hd : 0 < Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => g i * g i) r + (1 - c.β₂) * (a * a))
      / (1 - c.β₂ ^ (k + 1))) + c.ε := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
  have := (pos1 hβ0 hβ1 k).ne'
  field_simp
  ring

include hc hβ0 hβ1 in
/-- Flipping a > 0 to −a raises the weighted displacement (any earlier entries, some weight nonzero). -/
lemma frzSum_flip_pos {m : ℕ} (w : Fin m → ℝ) (hw : ∃ j, w j ≠ 0) (g : ℕ → ℝ) {r s : ℕ} (hrs : r ≤ s) {a : ℝ}
    (ha : 0 < a) : 0 < frzSum (adSw c w) g r s a - frzSum (adSw c w) g r s (-a) := by
  have hterm : ∀ k ∈ Icc r s, ∀ j, 0 ≤ w j * (adS c (frz (fun i => w j * g i) r (w j * a) k)
      - adS c (frz (fun i => w j * g i) r (-(w j * a)) k)) := by
    intro k hk j
    rw [adS_frz_flip hc hβ0 hβ1 _ (mem_Icc.1 hk).1]
    have hpos1 := pos1 hβ0 hβ1 k
    have hd : 0 < Real.sqrt (c.β₂ ^ (k - r) * (mB c.β₂ (fun i => (w j * g i) * (w j * g i)) r
        + (1 - c.β₂) * ((w j * a) * (w j * a))) / (1 - c.β₂ ^ (k + 1))) + c.ε :=
      add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
    have hnum : 0 ≤ w j * (2 * (c.β₁ ^ (k - r) * (1 - c.β₁)) * (w j * a)) := by
      have : 0 ≤ c.β₁ ^ (k - r) * (1 - c.β₁) := mul_nonneg (pow_nonneg hβ0 _) (by linarith)
      nlinarith [mul_nonneg (mul_nonneg this (mul_self_nonneg (w j))) ha.le]
    rw [mul_div_assoc', mul_div_assoc']
    exact div_nonneg (div_nonneg hnum hpos1.le) hd.le
  have hsum : frzSum (adSw c w) g r s a - frzSum (adSw c w) g r s (-a)
      = ∑ k ∈ Icc r s, ∑ j, w j * (adS c (frz (fun i => w j * g i) r (w j * a) k)
        - adS c (frz (fun i => w j * g i) r (-(w j * a)) k)) := by
    unfold frzSum
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun k _ => ?_
    change adSw c w (frz g r a k) - adSw c w (frz g r (-a) k) = _
    rw [adSw_frz, adSw_frz, ← sum_sub_distrib]
    exact sum_congr rfl fun j _ => by rw [mul_neg, ← mul_sub]
  rw [hsum]
  obtain ⟨j0, hj0⟩ := hw
  refine sum_pos' (fun k hk => sum_nonneg fun j _ => hterm k hk j) ⟨r, mem_Icc.2 ⟨le_rfl, hrs⟩, ?_⟩
  refine sum_pos' (fun j _ => hterm r (mem_Icc.2 ⟨le_rfl, hrs⟩) j) ⟨j0, mem_univ _, ?_⟩
  rw [adS_frz_flip hc hβ0 hβ1 _ le_rfl]
  have hpos1 := pos1 hβ0 hβ1 r
  have hd : 0 < Real.sqrt (c.β₂ ^ (r - r) * (mB c.β₂ (fun i => (w j0 * g i) * (w j0 * g i)) r
      + (1 - c.β₂) * ((w j0 * a) * (w j0 * a))) / (1 - c.β₂ ^ (r + 1))) + c.ε :=
    add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
  have hnum : 0 < w j0 * (2 * (c.β₁ ^ (r - r) * (1 - c.β₁)) * (w j0 * a)) := by
    simp only [Nat.sub_self, pow_zero, one_mul]
    have : 0 < 1 - c.β₁ := by linarith
    nlinarith [mul_pos (mul_pos this (mul_self_pos.2 hj0)) ha]
  rw [mul_div_assoc', mul_div_assoc']
  exact div_pos (div_pos hnum hpos1) hd

include hc hβ0 hβ1 in
/-- The weighted update separates the newest entry from its negative (some weight nonzero, a ≠ 0). -/
lemma adSw_newest_ne {m : ℕ} (w : Fin m → ℝ) (hw : ∃ j, w j ≠ 0) {t : ℕ} (g : Fin (t + 1) → ℝ) {a : ℝ}
    (ha : a ≠ 0) :
    adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then a else g r)
      ≠ adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then -a else g r) := by
  set g' : ℕ → ℝ := fun i => if h : i < t + 1 then g ⟨i, h⟩ else 0
  have e : ∀ b : ℝ, (fun r : Fin (t + 1) => if (r : ℕ) = t then b else g r) = frz g' t b t := fun b => by
    funext r
    by_cases h : (r : ℕ) = t
    · simp [frz, h]
    · have hlt : (r : ℕ) < t := lt_of_le_of_ne (Nat.lt_succ_iff.1 r.isLt) h
      simp only [frz, g', h, hlt, ite_true, ite_false, r.isLt, dite_true]
  have key : ∀ b : ℝ, frzSum (adSw c w) g' t t b = adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then b else g r) :=
    fun b => by
      rw [e]
      simp [frzSum]
  intro h
  rcases ha.lt_or_gt with hneg | hpos
  · have := frzSum_flip_pos hc hβ0 hβ1 w hw g' (r := t) (s := t) le_rfl (neg_pos.2 hneg)
    rw [neg_neg, key, key, h, sub_self] at this
    exact lt_irrefl _ this
  · have := frzSum_flip_pos hc hβ0 hβ1 w hw g' (r := t) (s := t) le_rfl hpos
    rw [key, key, h, sub_self] at this
    exact lt_irrefl _ this

variable (hη : c.η ≠ 0)
include hc hβ0 hβ1 hη

/-- **The level sets of the weighted frozen-history displacement are null**: for 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0,
    η ≠ 0, some weight nonzero, any earlier entries g, r ≤ s, any level C and any affine argument α + L x (L ≠ 0),
    volume {x | C − η Σ_(k ∈ [r,s]) Σ_j w_j adS(w_j frz g r (α + L x) k) = 0} = 0. -/
theorem frz_null_w {m : ℕ} (w : Fin m → ℝ) (hw : ∃ j, w j ≠ 0) (g : ℕ → ℝ) {r s : ℕ} (hrs : r ≤ s)
    (C α L : ℝ) (hL : L ≠ 0) :
    volume {x : ℝ | C - c.η * frzSum (adSw c w) g r s (α + L * x) = 0} = 0 := by
  rcases (mB2_nonneg hc.β₂pos.le hc.β₂lt.le g r).lt_or_eq with hV | hV
  · -- analytic case
    set ψ : ℝ → ℝ := fun x : ℝ => C - c.η * frzSum (adSw c w) g r s (α + L * x) with hψ
    have hterm : ∀ k ∈ Icc r s, ∀ j, AnalyticOnNhd ℝ
        (fun x : ℝ => w j * adS c (frz (fun i => w j * g i) r (w j * (α + L * x)) k)) Set.univ := by
      intro k hk j
      by_cases hwj : w j = 0
      · simp only [hwj, zero_mul]
        exact fun x _ => analyticAt_const
      · have hV' : 0 < mB c.β₂ (fun i => (w j * g i) * (w j * g i)) r := by
          rw [mB2_smul]
          exact mul_pos (by positivity) hV
        have han := adS_frz_analytic hc (fun i => w j * g i) (mem_Icc.1 hk).1 hV' (w j * α) (w j * L)
        have e : (fun x : ℝ => w j * adS c (frz (fun i => w j * g i) r (w j * (α + L * x)) k))
            = fun x : ℝ => w j * adS c (frz (fun i => w j * g i) r (w j * α + w j * L * x) k) :=
          funext fun x => by rw [mul_add, mul_assoc]
        rw [e]
        exact fun x0 hx0 => analyticAt_const.mul (han x0 hx0)
    have han : AnalyticOnNhd ℝ ψ Set.univ := by
      have e : ψ = fun x : ℝ => C - c.η * ∑ k ∈ Icc r s, ∑ j, w j * adS c
          (frz (fun i => w j * g i) r (w j * (α + L * x)) k) :=
        funext fun x => by simp only [hψ, frzSum, adSw_frz]
      rw [e]
      intro x0 hx0
      refine analyticAt_const.sub (analyticAt_const.mul (Finset.analyticAt_fun_sum _ fun k hk => ?_))
      exact Finset.analyticAt_fun_sum _ fun j _ => hterm k hk j x0 hx0
    set x1 : ℝ := (1 - α) / L
    set x2 : ℝ := (-1 - α) / L
    have ha1 : α + L * x1 = 1 := by
      simp only [x1]
      field_simp
      ring
    have ha2 : α + L * x2 = -1 := by
      simp only [x2]
      field_simp
      ring
    have hdiff : ψ x2 - ψ x1 = c.η * (frzSum (adSw c w) g r s 1 - frzSum (adSw c w) g r s (-1)) := by
      simp only [hψ, ha1, ha2]
      ring
    have hne : ψ x1 ≠ 0 ∨ ψ x2 ≠ 0 := by
      by_contra hcon
      push Not at hcon
      have h0 : ψ x2 - ψ x1 = 0 := by rw [hcon.1, hcon.2, sub_self]
      rw [hdiff] at h0
      exact (mul_ne_zero hη (frzSum_flip_pos hc hβ0 hβ1 w hw g hrs one_pos).ne') h0
    obtain ⟨x0, hx0⟩ : ∃ x0, ψ x0 ≠ 0 := hne.elim (fun h => ⟨x1, h⟩) (fun h => ⟨x2, h⟩)
    have hcd : ψ ⁻¹' {0}ᶜ ∈ Filter.codiscrete ℝ := han.preimage_zero_mem_codiscrete hx0
    have hle := ae_restrict_le_codiscreteWithin (μ := (volume : Measure ℝ)) MeasurableSet.univ
    rw [Measure.restrict_univ] at hle
    have hae : ψ ⁻¹' {0}ᶜ ∈ ae (volume : Measure ℝ) := hle hcd
    rw [mem_ae_iff, Set.preimage_compl, compl_compl] at hae
    exact hae
  · -- V = 0: strictly monotone, at most one zero
    have hmono := frzSum_strictMono hc hβ0 hβ1 w hw g hrs hV.symm
    refine Set.Subsingleton.measure_zero (fun x1 hx1 x2 hx2 => ?_) volume
    have hx1' : C - c.η * frzSum (adSw c w) g r s (α + L * x1) = 0 := hx1
    have hx2' : C - c.η * frzSum (adSw c w) g r s (α + L * x2) = 0 := hx2
    have h := mul_left_cancel₀ hη (show c.η * frzSum (adSw c w) g r s (α + L * x1)
      = c.η * frzSum (adSw c w) g r s (α + L * x2) by linarith)
    have h' := hmono.injective h
    exact mul_left_cancel₀ hL (by linarith)

/-- The one-coordinate case (w = 1). -/
theorem frz_null (g : ℕ → ℝ) {r s : ℕ} (hrs : r ≤ s) (C α L : ℝ) (hL : L ≠ 0) :
    volume {x : ℝ | C - c.η * frzSum (adS c) g r s (α + L * x) = 0} = 0 := by
  have := frz_null_w hc hβ0 hβ1 hη (fun _ : Fin 1 => (1 : ℝ)) ⟨0, one_ne_zero⟩ g hrs C α L hL
  simpa only [frzSum, adSw_one] using this

end Null

end TensorEngine.Programs.AdamMlp
