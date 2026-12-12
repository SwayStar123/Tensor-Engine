import TensorEngine.Proofs.VardimRate.BorelTails.Model

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

/-- The two scales for unconditional i.i.d. truncation. -/
inductive TailScale
  | power (β : ℝ)
  | logarithmic (γ : ℝ)

/-- Real exponent scale, evaluated on nonnegative arguments. -/
def TailScale.eval : TailScale → ℝ → ℝ
  | .power β => fun x => x ^ β
  | .logarithmic γ => logScale γ

/-- Allowed range before applying dominated truncation. -/
def TailScale.Valid : TailScale → Prop
  | .power β => 0 < β ∧ β ≤ 1
  | .logarithmic γ => 1 < γ

/-- Both admissible scales increase with nonnegative width. -/
theorem TailScale.eval_mono (H : TailScale) (hH : H.Valid) {x y : ℝ}
    (hx : 0 ≤ x) (hxy : x ≤ y) : H.eval x ≤ H.eval y := by
  cases H with
  | power β =>
    exact Real.rpow_le_rpow hx hxy hH.1.le
  | logarithmic γ =>
    have hγ : 0 ≤ γ := zero_le_one.trans hH.le
    exact Real.rpow_le_rpow (Real.log_nonneg (by linarith))
      (Real.log_le_log (by linarith) (by linarith)) hγ

private theorem terminalExponent_pos {b r : ℝ} (hb : 0 ≤ b) (hr : 0 < r) :
    0 < (if b = 0 then 1 else 2 / (b*r)) := by
  split_ifs with h
  · exact one_pos
  · exact div_pos (by norm_num) (mul_pos (lt_of_le_of_ne hb (Ne.symm h)) hr)

theorem polynomial_exponent_valid (D : ℕ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    (TailScale.power (exponent D q b)).Valid := by
  have hq₀ := zero_lt_one.trans_le hq
  refine ⟨?_, min_le_left _ _⟩
  unfold exponent
  exact lt_min one_pos (lt_min (by positivity) (terminalExponent_pos hb (pow_pos hq₀ _)))

theorem forward_exponent_valid (D : ℕ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    (TailScale.power (forwardExponent D q b)).Valid := by
  have hq₀ := zero_lt_one.trans_le hq
  have hp : 0 < (if b = 0 then 1 else 2 / b) := by simpa only [mul_one] using terminalExponent_pos hb one_pos
  by_cases h : D ≤ 1
  · change 0 < forwardExponent D q b ∧ forwardExponent D q b ≤ 1
    rw [forwardExponent, ite_eq_left h]
    exact ⟨lt_min one_pos hp, min_le_left _ _⟩
  · change 0 < forwardExponent D q b ∧ forwardExponent D q b ≤ 1
    rw [forwardExponent, ite_eq_right h]
    exact ⟨lt_min (lt_min one_pos (by positivity)) hp, (min_le_left _ _).trans (min_le_left _ _)⟩

lemma TailScale.eventually_log (H : TailScale) (hH : H.Valid) (s a : ℝ) (hs : 0 < s) (ha : 0 < a) :
  ∀ᶠ x : ℝ in atTop, s * Real.log x ≤ a * H.eval x := by
  cases H with
  | power β =>
    filter_upwards [(isLittleO_log_rpow_atTop hH.1).def (div_pos ha hs),
      eventually_gt_atTop 0] with x h hx
    simp only [Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg hx.le β)] at h
    apply le_trans (mul_le_mul_of_nonneg_left ((le_abs_self _).trans h) hs.le)
    rw [← mul_assoc, mul_div_cancel₀ _ hs.ne']
    exact le_rfl
  | logarithmic γ =>
    have ht : Tendsto (fun x : ℝ => Real.log (2+x)) atTop atTop :=
      Real.tendsto_log_atTop.comp (tendsto_atTop_mono (fun x : ℝ => show x ≤ 2+x by linarith) tendsto_id)
    filter_upwards [((tendsto_rpow_atTop (sub_pos.2 hH)).comp ht).eventually_ge_atTop
      (s/a), eventually_gt_atTop 0] with x h hx
    have hx' : 0 < Real.log (2+x) := Real.log_pos (by linarith)
    have hm := mul_le_mul_of_nonneg_right ((div_le_iff₀' ha).1 h) hx'.le
    change _ ≤ a * Real.log (2+x) ^ (γ-1) * Real.log (2+x) at hm
    rw [mul_assoc, ← Real.rpow_add_one hx'.ne', sub_add_cancel] at hm
    exact (mul_le_mul_of_nonneg_left (Real.log_le_log hx (show x ≤ 2 + x by linarith)) hs.le).trans hm

lemma TailScale.nonneg (H : TailScale) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ H.eval x := by
  cases H with
  | power β => exact Real.rpow_nonneg hx _
  | logarithmic γ => exact Real.rpow_nonneg (Real.log_nonneg (by linarith)) _

lemma TailScale.attains (H : TailScale) (hH : H.Valid) {u : ℝ} (hu : H.eval 0 ≤ u) :
    ∃ t ≥ 0, H.eval t = u := by
  have hc : ContinuousOn H.eval (Set.Ici 0) := by
    cases H with
    | power β => exact (continuous_id.rpow_const (fun _ => Or.inr hH.1.le)).continuousOn
    | logarithmic γ =>
      have hγ : 0 ≤ γ := zero_le_one.trans hH.le
      exact ((continuousOn_const.add continuousOn_id).log
        (fun x hx => ne_of_gt (by
          change 0 < 2+x
          linarith [show 0 ≤ x from hx]))).rpow_const (fun _ _ => Or.inr hγ)
  obtain ⟨x, hx, h₁, h₂⟩ := ((H.eventually_log hH 1 1 one_pos one_pos).and
    ((eventually_ge_atTop (0:ℝ)).and (Real.tendsto_log_atTop.eventually_ge_atTop u))).exists
  obtain ⟨t, ht, he⟩ := intermediate_value_Icc h₁ (hc.mono Set.Icc_subset_Ici_self)
    (show u ∈ Set.Icc (H.eval 0) (H.eval x) from ⟨hu, by linarith⟩)
  exact ⟨t, ht.1, he⟩

/-- Both scales have decreasing cost per unit up to a constant. -/
lemma TailScale.slope (H : TailScale) (hH : H.Valid) :
    ∃ B > (0:ℝ), ∀ x ≥ (1:ℝ), ∀ y ≥ (0:ℝ), y ≤ x → H.eval x * y ≤ B * x * H.eval y := by
  cases H with
  | power β =>
    refine ⟨1,one_pos,fun x hx y hy hyx => ?_⟩
    simp only [TailScale.eval, one_mul]
    rcases hy.eq_or_lt with he | hp
    · rw [← he, mul_zero]
      exact mul_nonneg (by linarith) (Real.rpow_nonneg le_rfl _)
    have h := Real.rpow_le_rpow hy hyx (sub_nonneg.2 hH.2)
    have hx₀ := zero_lt_one.trans_le hx
    have hh := mul_le_mul_of_nonneg_left h (mul_nonneg
      (Real.rpow_nonneg hx₀.le β) (Real.rpow_nonneg hy β))
    calc
      _ = (x^β * y^β) * y^(1-β) := by
        rw [mul_assoc, ← Real.rpow_add hp, show β + (1-β) = 1 by ring, Real.rpow_one]
      _ ≤ _ := hh
      _ = _ := by
        rw [mul_right_comm, ← Real.rpow_add hx₀, show β + (1-β) = 1 by ring, Real.rpow_one]
  | logarithmic γ =>
    have hγ : 0 < γ := zero_lt_one.trans hH
    have hl : 0 < Real.log 2 := Real.log_pos one_lt_two
    let B := 1 + γ / Real.log 2
    have hb : 0 < B := by
      unfold B
      positivity
    refine ⟨B^γ,by positivity,fun x hx y hy hyx => ?_⟩
    have hx₀ := zero_lt_one.trans_le hx
    rcases hy.eq_or_lt with he | hp
    · rw [← he, mul_zero]
      exact mul_nonneg (by positivity) (TailScale.nonneg _ le_rfl)
    let r := x/y
    have hr : 1 ≤ r := (one_le_div hp).2 hyx
    have hr₀ := zero_lt_one.trans_le hr
    let t := r^(1/γ)
    have ht : 1 ≤ t := Real.one_le_rpow hr (by positivity)
    have htγ : t^γ = r := by
      unfold t
      rw [← Real.rpow_mul hr₀.le, one_div, inv_mul_cancel₀ hγ.ne', Real.rpow_one]
    have hlog : Real.log r ≤ γ * t := by
      have hh := Real.log_le_sub_one_of_pos (zero_lt_one.trans_le ht)
      rw [show t = r^(1/γ) from rfl, Real.log_rpow hr₀] at hh
      have he := mul_le_mul_of_nonneg_left hh hγ.le
      rw [← mul_assoc, mul_one_div_cancel hγ.ne', one_mul] at he
      unfold t
      linarith
    have hsmall := Real.log_le_log (by norm_num : (0:ℝ) < 2) (le_add_of_nonneg_right hy)
    have hbig := Real.log_le_log (show (0:ℝ) < 2+x by positivity)
      (show 2+x ≤ r*(2+y) by
          rw [mul_add, show r*y = x from div_mul_cancel₀ _ hp.ne']
          linarith)
    rw [Real.log_mul hr₀.ne' (by positivity)] at hbig
    have hratio : γ ≤ γ / Real.log 2 * Real.log (2+y) :=
      (div_mul_cancel₀ γ hl.ne').symm.le.trans (mul_le_mul_of_nonneg_left hsmall (by positivity))
    have hle : Real.log (2+x) ≤ B * t * Real.log (2+y) := by
      unfold B
      nlinarith [mul_le_mul_of_nonneg_right hratio (zero_le_one.trans ht),
        mul_le_mul_of_nonneg_left ht (hl.le.trans hsmall)]
    change Real.log (2+x)^γ * y ≤ B^γ * x * Real.log (2+y)^γ
    refine (mul_le_mul_of_nonneg_right (Real.rpow_le_rpow
      (Real.log_nonneg (by linarith)) hle hγ.le) hy).trans_eq ?_
    rw [Real.mul_rpow (by positivity) (hl.le.trans hsmall),
      Real.mul_rpow hb.le (zero_le_one.trans ht), htγ, mul_right_comm, mul_assoc (B^γ) r y,
      show r*y = x from div_mul_cancel₀ _ hp.ne']

end TensorEngine.VardimReal.BorelTails
