/- The deterministic core of one backprop step `bp_m = φ'(h_m) ⊙ Wᵀ bp_{m+1}`: with `Wᵀ y` conditioned to
   `u (G·y) + |y| (ζ − u (u·ζ))` (`lawVec`), the RMS is bounded below and the normalised fourth moment above in terms
   of the sample mean `Λ` of `D² ζ²` (`tendsto_lam_bad`: `Λ ≥ P/2` with probability → 1), plus transport and Gaussian
   tools. -/
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd

open Finset MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

variable {n : ℕ}

/-- The conditioned `Wᵀ y`: `u (G·y) + |y| (ζ − u (u·ζ))`. -/
def lawVec (u G y ζ : Fin n → ℝ) : Fin n → ℝ := fun j =>
  u j * ∑ i, G i * y i + Real.sqrt (∑ i, y i ^ 2) * (ζ j - u j * ∑ l, u l * ζ l)

/-- The normalised Gaussian dot `⟨c, ζ⟩ / |c|` (0 for c = 0). -/
def theta (c ζ : Fin n → ℝ) : ℝ := |∑ j, c j * ζ j| / Real.sqrt (∑ j, c j ^ 2)

lemma sq_dot_le_theta (c ζ : Fin n → ℝ) : (∑ j, c j * ζ j) ^ 2 ≤ theta c ζ ^ 2 * ∑ j, c j ^ 2 := by
  by_cases h : ∑ j, c j ^ 2 = 0
  · have hc : ∀ j, c j = 0 := fun j => by
      have := (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (c j)).1 h j (mem_univ j)
      simpa using this
    simp [hc]
  · have hpos : 0 < ∑ j, c j ^ 2 := lt_of_le_of_ne (sum_nonneg fun j _ => sq_nonneg (c j)) (Ne.symm h)
    rw [theta, div_pow, sq_abs, Real.sq_sqrt hpos.le, div_mul_cancel₀ _ h]

/-- The vector entering a backprop step splits as `s D ζ + β D u`; its squared norm exceeds the part orthogonal
    to `D u`. -/
lemma sum_sq_lawVec_ge {D u : Fin n → ℝ} {L : ℝ} (hD : ∀ j, |D j| ≤ L) (G y ζ : Fin n → ℝ) :
    (∑ i, y i ^ 2) * (∑ j, D j ^ 2 * ζ j ^ 2 - L ^ 2 * theta (fun j => D j ^ 2 * u j) ζ ^ 2)
      ≤ ∑ j, (D j * lawVec u G y ζ j) ^ 2 := by
  set s := Real.sqrt (∑ i, y i ^ 2) with hs
  have hs2 : s ^ 2 = ∑ i, y i ^ 2 := Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg (y i))
  set β := ∑ i, G i * y i - s * ∑ l, u l * ζ l with hβ
  have hw : ∀ j, D j * lawVec u G y ζ j = s * D j * ζ j + β * (D j * u j) := fun j => by
    simp only [lawVec, hβ, ← hs]
    ring
  simp_rw [hw]
  by_cases hq : (fun j => D j * u j) = 0
  · have hq' : ∀ j, D j * u j = 0 := fun j => congrFun hq j
    simp only [hq', mul_zero, add_zero]
    have : ∑ j, (s * D j * ζ j) ^ 2 = s ^ 2 * ∑ j, D j ^ 2 * ζ j ^ 2 := by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring
    rw [this, ← hs2]
    nlinarith [mul_nonneg (sq_nonneg s) (mul_nonneg (sq_nonneg L) (sq_nonneg (theta (fun j => D j ^ 2 * u j) ζ)))]
  · have hge := sum_sq_add_smul_ge (fun j => s * D j * ζ j) (fun j => D j * u j) hq β
    refine le_trans ?_ hge
    set c : Fin n → ℝ := fun j => D j ^ 2 * u j with hc
    set Q := ∑ j, (D j * u j) ^ 2 with hQ
    have hQpos : 0 < Q := by
      obtain ⟨j, hj⟩ := Function.ne_iff.1 hq
      have hj' : D j * u j ≠ 0 := hj
      exact lt_of_lt_of_le (by positivity)
        (single_le_sum (f := fun i => (D i * u i) ^ 2) (fun i _ => sq_nonneg _) (mem_univ j))
    have hvq : ∑ j, s * D j * ζ j * (D j * u j) = s * ∑ j, c j * ζ j := by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by
        simp only [hc]
        ring
    have hv2 : ∑ j, (s * D j * ζ j) ^ 2 = s ^ 2 * ∑ j, D j ^ 2 * ζ j ^ 2 := by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring
    have hc2 : ∑ j, c j ^ 2 ≤ L ^ 2 * Q := by
      rw [hQ, mul_sum]
      refine sum_le_sum fun j _ => ?_
      have : D j ^ 2 ≤ L ^ 2 := sq_le_sq' (neg_le_of_abs_le (hD j)) (le_of_abs_le (hD j))
      have h1 : c j ^ 2 = D j ^ 2 * (D j * u j) ^ 2 := by
        simp only [hc]
        ring
      rw [h1]
      exact mul_le_mul_of_nonneg_right this (sq_nonneg _)
    have hdot := sq_dot_le_theta c ζ
    have hT : (s * ∑ j, c j * ζ j) ^ 2 / Q ≤ s ^ 2 * (L ^ 2 * theta c ζ ^ 2) := by
      rw [div_le_iff₀ hQpos, mul_pow]
      have h0 : 0 ≤ s ^ 2 * theta c ζ ^ 2 := by positivity
      calc s ^ 2 * (∑ j, c j * ζ j) ^ 2 ≤ s ^ 2 * (theta c ζ ^ 2 * ∑ j, c j ^ 2) :=
            mul_le_mul_of_nonneg_left hdot (sq_nonneg s)
        _ ≤ s ^ 2 * (theta c ζ ^ 2 * (L ^ 2 * Q)) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hc2 (sq_nonneg _)) (sq_nonneg s)
        _ = _ := by ring
    rw [hvq, hv2, ← hs2]
    nlinarith [hT]

lemma add_pow_four_le (x y : ℝ) : (x + y) ^ 4 ≤ 8 * (x ^ 4 + y ^ 4) := by
  have h1 : (x + y) ^ 2 ≤ 2 * (x ^ 2 + y ^ 2) := by nlinarith [sq_nonneg (x - y)]
  have h2 : (x ^ 2 + y ^ 2) ^ 2 ≤ 2 * (x ^ 4 + y ^ 4) := by nlinarith [sq_nonneg (x ^ 2 - y ^ 2)]
  calc (x + y) ^ 4 = ((x + y) ^ 2) ^ 2 := by ring
    _ ≤ (2 * (x ^ 2 + y ^ 2)) ^ 2 := pow_le_pow_left₀ (sq_nonneg _) h1 2
    _ ≤ 8 * (x ^ 4 + y ^ 4) := by nlinarith [h2]

/-- Cauchy–Schwarz: `|Σ a b| ≤ √Σa² √Σb²`. -/
lemma abs_dot_le_sqrt (a b : Fin n → ℝ) :
    |∑ j, a j * b j| ≤ Real.sqrt (∑ j, a j ^ 2) * Real.sqrt (∑ j, b j ^ 2) := by
  rw [← Real.sqrt_mul (sum_nonneg fun j _ => sq_nonneg (a j))]
  exact Real.abs_le_sqrt (sum_mul_sq_le_sq_mul_sq _ _ _)

/-- The fourth moment of the conditioned step vector (Cauchy–Schwarz on `G·y` and `u·ζ`). -/
lemma sum_pow4_lawVec_le {D u : Fin n → ℝ} {L : ℝ} (hD : ∀ j, |D j| ≤ L) (hu : ∑ j, u j ^ 2 = 1)
    (G y ζ : Fin n → ℝ) :
    ∑ j, (D j * lawVec u G y ζ j) ^ 4 ≤ 8 * L ^ 4 * (∑ i, y i ^ 2) ^ 2 *
      (∑ j, ζ j ^ 4 + (Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2)) ^ 4 * ∑ j, u j ^ 4) := by
  set s := Real.sqrt (∑ i, y i ^ 2) with hs
  have hs4 : s ^ 4 = (∑ i, y i ^ 2) ^ 2 := by
    rw [show 4 = 2 * 2 from rfl, pow_mul, Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg (y i))]
  set β := ∑ i, G i * y i - s * ∑ l, u l * ζ l with hβ
  have hw : ∀ j, D j * lawVec u G y ζ j = D j * (s * ζ j + β * u j) := fun j => by
    simp only [lawVec, hβ, ← hs]
    ring
  have hβb : |β| ≤ s * (Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2)) := by
    have h1 : |∑ i, G i * y i| ≤ s * Real.sqrt (∑ i, G i ^ 2) := by
      rw [mul_comm]
      exact abs_dot_le_sqrt G y
    have h2 : |∑ l, u l * ζ l| ≤ Real.sqrt (∑ j, ζ j ^ 2) := by
      simpa [hu] using abs_dot_le_sqrt u ζ
    have h3 : |s * ∑ l, u l * ζ l| ≤ s * Real.sqrt (∑ j, ζ j ^ 2) := by
      rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
      exact mul_le_mul_of_nonneg_left h2 (Real.sqrt_nonneg _)
    calc |β| ≤ |∑ i, G i * y i| + |s * ∑ l, u l * ζ l| := abs_sub _ _
      _ ≤ _ := by nlinarith [h1, h3]
  have hβ4 : β ^ 4 ≤ s ^ 4 * (Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2)) ^ 4 := by
    rw [← mul_pow, ← Even.pow_abs (n := 4) (by decide) β]
    exact pow_le_pow_left₀ (abs_nonneg _) hβb 4
  have hpt : ∀ j, (D j * lawVec u G y ζ j) ^ 4 ≤
      8 * L ^ 4 * (s ^ 4 * ζ j ^ 4 + s ^ 4 * (Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2)) ^ 4 * u j ^ 4) := by
    intro j
    rw [hw, mul_pow]
    have hDj : D j ^ 4 ≤ L ^ 4 := by
      rw [← Even.pow_abs (n := 4) (by decide) (D j)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hD j) 4
    have hA := add_pow_four_le (s * ζ j) (β * u j)
    have hB : (β * u j) ^ 4 ≤ s ^ 4 * (Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2)) ^ 4 * u j ^ 4 := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right hβ4 (by positivity)
    rw [mul_pow] at hA
    calc D j ^ 4 * (s * ζ j + β * u j) ^ 4 ≤ L ^ 4 * (8 * ((s ^ 4 * ζ j ^ 4) + (β * u j) ^ 4)) := by
          refine mul_le_mul hDj (by simpa [mul_pow] using hA) (by positivity) (by positivity)
      _ ≤ _ := by nlinarith [pow_nonneg (le_trans (abs_nonneg _) (hD j)) 4]
  calc ∑ j, (D j * lawVec u G y ζ j) ^ 4
      ≤ ∑ j, 8 * L ^ 4 *
          (s ^ 4 * ζ j ^ 4 + s ^ 4 * (Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2)) ^ 4 * u j ^ 4) :=
        sum_le_sum fun j _ => hpt j
    _ = _ := by
        rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum, hs4]
        ring

/-- The RMS of the conditioned step vector is at least `rms y √(n Λ)`. -/
lemma rms_lawVec_ge (hn : 0 < n) {D u : Fin n → ℝ} {L : ℝ} (hD : ∀ j, |D j| ≤ L) (G y ζ : Fin n → ℝ) {Λ : ℝ}
    (hΛ : Λ ≤ (∑ j, D j ^ 2 * ζ j ^ 2 - L ^ 2 * theta (fun j => D j ^ 2 * u j) ζ ^ 2) / n) :
    rms y * Real.sqrt n * Real.sqrt Λ ≤ rms fun j => D j * lawVec u G y ζ j := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h := sum_sq_lawVec_ge (u := u) hD G y ζ
  rw [rms]
  refine Real.le_sqrt_of_sq_le ?_
  rw [le_div_iff₀ hn']
  rcases le_or_gt Λ 0 with hΛ0 | hΛ0
  · rw [Real.sqrt_eq_zero_of_nonpos hΛ0, mul_zero]
    simpa using sum_nonneg fun j _ => sq_nonneg (D j * lawVec u G y ζ j)
  · have hY : ∑ i, y i ^ 2 = n * rms y ^ 2 := by
      rw [rms_sq, mul_div_cancel₀ _ hn'.ne']
    have hΛ' : Λ * n ≤ ∑ j, D j ^ 2 * ζ j ^ 2 - L ^ 2 * theta (fun j => D j ^ 2 * u j) ζ ^ 2 :=
      (le_div_iff₀ hn').1 hΛ
    calc (rms y * Real.sqrt n * Real.sqrt Λ) ^ 2 * n = (∑ i, y i ^ 2) * (Λ * n) := by
          rw [hY, mul_pow, mul_pow, Real.sq_sqrt hn'.le, Real.sq_sqrt hΛ0.le]
          ring
      _ ≤ _ := le_trans (mul_le_mul_of_nonneg_left hΛ' (sum_nonneg fun i _ => sq_nonneg (y i))) h

/-- The normalised fourth moment of the conditioned step vector. -/
lemma kurt_lawVec_le (hn : 0 < n) {D u : Fin n → ℝ} {L : ℝ} (hD : ∀ j, |D j| ≤ L) (hu : ∑ j, u j ^ 2 = 1)
    (G y ζ : Fin n → ℝ) {Λ κ : ℝ} (hΛ0 : 0 < Λ)
    (hΛ : Λ ≤ (∑ j, D j ^ 2 * ζ j ^ 2 - L ^ 2 * theta (fun j => D j ^ 2 * u j) ζ ^ 2) / n)
    (hκ : ∑ j, u j ^ 4 ≤ κ / n) :
    kurt (fun j => D j * lawVec u G y ζ j) ≤
      8 * L ^ 4 * ((∑ j, ζ j ^ 4) / n + (rms G + rms ζ) ^ 4 * κ) / Λ ^ 2 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set w : Fin n → ℝ := fun j => D j * lawVec u G y ζ j with hw
  set Y2 := ∑ i, y i ^ 2 with hY2
  have hY0 : 0 ≤ Y2 := sum_nonneg fun i _ => sq_nonneg (y i)
  have hκ0 : 0 ≤ κ := by
    have : 0 ≤ ∑ j, u j ^ 4 := sum_nonneg fun j _ => by positivity
    have := this.trans hκ
    rwa [le_div_iff₀ hn', zero_mul] at this
  have hM0 : 0 ≤ (∑ j, ζ j ^ 4) / n + (rms G + rms ζ) ^ 4 * κ := by
    have : 0 ≤ ∑ j, ζ j ^ 4 := sum_nonneg fun j _ => by positivity
    have := rms_nonneg G
    have := rms_nonneg ζ
    positivity
  set M := (∑ j, ζ j ^ 4) / n + (rms G + rms ζ) ^ 4 * κ with hM
  have hL4 : 0 ≤ L ^ 4 := by
    have := (abs_nonneg _).trans (hD ⟨0, hn⟩)
    positivity
  have h4 : (∑ j, w j ^ 4) / n ≤ 8 * L ^ 4 * Y2 ^ 2 * M := by
    have hb := sum_pow4_lawVec_le hD hu G y ζ
    rw [div_le_iff₀ hn']
    refine hb.trans ?_
    have e1 : Real.sqrt (∑ i, G i ^ 2) + Real.sqrt (∑ j, ζ j ^ 2) = Real.sqrt n * (rms G + rms ζ) := by
      rw [(sqrt_mul_rms G).symm, (sqrt_mul_rms ζ).symm]
      ring
    have e2 : (Real.sqrt n * (rms G + rms ζ)) ^ 4 = n ^ 2 * (rms G + rms ζ) ^ 4 := by
      rw [mul_pow, show 4 = 2 * 2 from rfl, pow_mul, Real.sq_sqrt hn'.le]
    have e3 : ∑ j, ζ j ^ 4 = n * ((∑ j, ζ j ^ 4) / n) := by field_simp
    have e4 : n ^ 2 * (rms G + rms ζ) ^ 4 * ∑ j, u j ^ 4 ≤ n * ((rms G + rms ζ) ^ 4 * κ) := by
      have h1 := mul_le_mul_of_nonneg_left hκ (show 0 ≤ n ^ 2 * (rms G + rms ζ) ^ 4 by positivity)
      refine h1.trans (le_of_eq ?_)
      field_simp
    rw [e1, e2]
    have h5 : ∑ j, ζ j ^ 4 + n ^ 2 * (rms G + rms ζ) ^ 4 * ∑ j, u j ^ 4 ≤ M * n := by
      rw [hM]
      nlinarith [e3, e4]
    have h6 : 0 ≤ 8 * L ^ 4 * Y2 ^ 2 := by positivity
    calc 8 * L ^ 4 * Y2 ^ 2 * (∑ j, ζ j ^ 4 + n ^ 2 * (rms G + rms ζ) ^ 4 * ∑ j, u j ^ 4)
        ≤ 8 * L ^ 4 * Y2 ^ 2 * (M * n) := mul_le_mul_of_nonneg_left h5 h6
      _ = 8 * L ^ 4 * Y2 ^ 2 * M * n := by ring
  have hrms := rms_lawVec_ge hn hD G y ζ hΛ
  set R := (∑ j, w j ^ 2) / n with hR
  have hR2 : rms w ^ 4 = R ^ 2 := by
    rw [hR, show rms w ^ 4 = (rms w ^ 2) ^ 2 by ring, rms_sq]
  have hRge : Y2 * Λ ≤ R := by
    have h1 : (rms y * Real.sqrt n * Real.sqrt Λ) ^ 2 ≤ rms w ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg (mul_nonneg (rms_nonneg y) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)) hrms 2
    rw [rms_sq] at h1
    have hY : Y2 = n * rms y ^ 2 := by
      rw [hY2, rms_sq, mul_div_cancel₀ _ hn'.ne']
    calc Y2 * Λ = (rms y * Real.sqrt n * Real.sqrt Λ) ^ 2 := by
          rw [hY, mul_pow, mul_pow, Real.sq_sqrt hn'.le, Real.sq_sqrt hΛ0.le]
          ring
      _ ≤ R := h1
  rw [kurt, hR2]
  rcases hY0.eq_or_lt with hY | hY
  · have hA : (∑ j, w j ^ 4) / n ≤ 0 := by
      refine h4.trans (le_of_eq ?_)
      rw [← hY]
      simp
    have hA0 : 0 ≤ (∑ j, w j ^ 4) / n := by
      have : 0 ≤ ∑ j, w j ^ 4 := sum_nonneg fun j _ => by positivity
      positivity
    rw [le_antisymm hA hA0, zero_div]
    positivity
  · have hRpos : 0 < Y2 * Λ := mul_pos hY hΛ0
    calc (∑ j, w j ^ 4) / n / R ^ 2 ≤ 8 * L ^ 4 * Y2 ^ 2 * M / R ^ 2 :=
          div_le_div_of_nonneg_right h4 (by positivity)
      _ ≤ 8 * L ^ 4 * Y2 ^ 2 * M / (Y2 * Λ) ^ 2 := by
          refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
          exact pow_le_pow_left₀ hRpos.le hRge 2
      _ = 8 * L ^ 4 * M / Λ ^ 2 := by
          field_simp

/-! ### Transport and measurability -/

section Transport

open Programs (Tight CvP stdG)

variable {Ω Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ω' n)]
  {μ : ∀ n, Measure (Ω n)} {μ' : ∀ n, Measure (Ω' n)}

/-- Tightness of `X ∘ f` under the source law is tightness of `X` under the image law. -/
lemma tight_of_mp {f : ∀ n, Ω' n → Ω n} (hf : ∀ n, MeasurePreserving (f n) (μ' n) (μ n)) {X : ∀ n, Ω n → ℝ}
    (hX : ∀ n, Measurable (X n)) (h : Tight μ' fun n ω => X n (f n ω)) : Tight μ X := by
  intro δ hδ
  obtain ⟨B, hB⟩ := h δ hδ
  refine ⟨B, hB.mono fun n hn => ?_⟩
  rw [← (hf n).measure_preimage (measurableSet_lt measurable_const (hX n)).nullMeasurableSet]
  exact hn

/-- Tightness of `X` under the image law is tightness of `X ∘ f` under the source law. -/
lemma tight_transport {f : ∀ n, Ω' n → Ω n} (hf : ∀ n, Measurable (f n)) (hmap : ∀ n, (μ' n).map (f n) = μ n)
    {X : ∀ n, Ω n → ℝ} (h : Tight μ X) : Tight μ' fun n ω => X n (f n ω) := by
  intro δ hδ
  obtain ⟨B, hB⟩ := h δ hδ
  refine ⟨B, hB.mono fun n hn => ?_⟩
  have := Measure.le_map_apply (μ := μ' n) (hf n).aemeasurable {ω | B < X n ω}
  rw [hmap n] at this
  exact this.trans hn

lemma measurable_rms {Ω₀ : Type*} [MeasurableSpace Ω₀] {w : ℕ} {v : Ω₀ → Fin w → ℝ}
    (hv : ∀ i, Measurable fun ω => v ω i) : Measurable fun ω => rms (v ω) :=
  ((Finset.measurable_sum _ fun i _ => (hv i).pow_const 2).div_const _).sqrt

lemma measurable_kurt {Ω₀ : Type*} [MeasurableSpace Ω₀] {w : ℕ} {v : Ω₀ → Fin w → ℝ}
    (hv : ∀ i, Measurable fun ω => v ω i) : Measurable fun ω => kurt (v ω) :=
  ((Finset.measurable_sum _ fun i _ => (hv i).pow_const 4).div_const _).div ((measurable_rms hv).pow_const 4)

end Transport

/-! ### Conditioning on a past: the fresh Gaussian `ζ` -/

section Prod

open Programs (Tight CvP stdG)

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]

/-- `(1/n) Σ D² ζ² → P` when `(1/n) Σ D² → P` for bounded weights `D` of the past. -/
lemma cvP_chi2 {L P : ℝ} (D : ∀ n, Ω n → Fin n → ℝ) (hD : ∀ n, Measurable (D n))
    (hDb : ∀ n ω j, |D n ω j| ≤ L) (h : CvP μ (fun n ω => (∑ j, D n ω j ^ 2) / n) P) :
    CvP (fun n => (μ n).prod (stdG (Fin n))) (fun n q => (∑ j, D n q.1 j ^ 2 * q.2 j ^ 2) / n) P := by
  have h4 : Tight μ fun n ω => (∑ i, D n ω i ^ 4) / n := by
    refine Tight.mono ?_ (Programs.tight_const (L ^ 4))
    filter_upwards [eventually_gt_atTop 0] with n hn ω
    rw [div_le_iff₀ (Nat.cast_pos.2 hn)]
    calc ∑ i, D n ω i ^ 4 ≤ ∑ _i : Fin n, L ^ 4 := sum_le_sum fun i _ => by
          rw [← Even.pow_abs (n := 4) (by decide) (D n ω i)]
          exact pow_le_pow_left₀ (abs_nonneg _) (hDb n ω i) 4
      _ = L ^ 4 * n := by simp [mul_comm]
  have h1 := cvP_chi2_weighted μ D hD h4
  have h2 : CvP (fun n => (μ n).prod (stdG (Fin n))) (fun n q => (∑ j, D n q.1 j ^ 2) / n) P :=
    h.transport (fun _ => measurable_fst) fun n => by rw [Measure.map_fst_prod, measure_univ, one_smul]
  refine CvP.congr (fun n q => ?_) ((h1.add h2).congr_lim (zero_add P))
  ring

/-- Tail of the normalised dot `theta c ζ` for fresh `ζ ~ N(0, I)`: `P(θ > t) ≤ 1/t²`. -/
lemma theta_tail {Ω₀ : Type*} [MeasurableSpace Ω₀] (μ₀ : Measure Ω₀) [IsProbabilityMeasure μ₀] {n : ℕ}
    (c : Ω₀ → Fin n → ℝ) (hc : Measurable c) {t : ℝ} (ht : 0 < t) :
    (μ₀.prod (stdG (Fin n))) {q | t < theta (c q.1) q.2} ≤ ENNReal.ofReal (1 / t ^ 2) := by
  refine le_trans (measure_mono fun q hq => ?_) (gauss_dot_tail μ₀ c hc ht)
  have hq' : t < |∑ j, c q.1 j * q.2 j| / Real.sqrt (∑ j, c q.1 j ^ 2) := hq
  rcases (Real.sqrt_nonneg (∑ j, c q.1 j ^ 2)).eq_or_lt with h0 | h0
  · rw [← h0, div_zero] at hq'
    linarith
  · exact (lt_div_iff₀ h0).1 hq'

/-- The event that the sample average `Λ` of the step vector's orthogonal part falls below `P/2` has probability
    tending to 0. -/
theorem tendsto_lam_bad {L P : ℝ} (hL : 0 < L) (hP : 0 < P) (D u : ∀ n, Ω n → Fin n → ℝ)
    (hD : ∀ n, Measurable (D n)) (hu : ∀ n, Measurable (u n)) (hDb : ∀ n ω j, |D n ω j| ≤ L)
    (h : CvP μ (fun n ω => (∑ j, D n ω j ^ 2) / n) P) :
    Tendsto (fun n => ((μ n).prod (stdG (Fin n))) {q | (∑ j, D n q.1 j ^ 2 * q.2 j ^ 2
      - L ^ 2 * theta (fun j => D n q.1 j ^ 2 * u n q.1 j) q.2 ^ 2) / n < P / 2}) atTop (𝓝 0) := by
  have hA := cvP_chi2 μ D hD hDb h (P / 4) (by positivity)
  have hrate : Tendsto (fun n : ℕ => ENNReal.ofReal (4 * L ^ 2 / P / (n : ℝ))) atTop (𝓝 0) := by
    rw [← ENNReal.ofReal_zero]
    exact ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat _)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using hA.add hrate)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set t : ℝ := Real.sqrt n * (Real.sqrt P / (2 * L)) with ht
  have ht0 : 0 < t := by positivity
  have ht2 : t ^ 2 = n * P / (4 * L ^ 2) := by
    rw [ht, mul_pow, Real.sq_sqrt hn'.le, div_pow, Real.sq_sqrt hP.le]
    field_simp
    ring
  have hcm : ∀ n, Measurable fun ω : Ω n => fun j => D n ω j ^ 2 * u n ω j := fun n =>
    measurable_pi_iff.2 fun j => (((measurable_pi_apply j).comp (hD n)).pow_const 2).mul
      ((measurable_pi_apply j).comp (hu n))
  have htail := theta_tail (μ n) _ (hcm n) ht0
  have h1 : 1 / t ^ 2 = 4 * L ^ 2 / P / n := by
    rw [ht2]
    field_simp
  refine le_trans (measure_mono (t := {q : Ω n × (Fin n → ℝ) | P / 4 ≤ |(∑ j, D n q.1 j ^ 2 * q.2 j ^ 2) / n - P|}
    ∪ {q | t < theta (fun j => D n q.1 j ^ 2 * u n q.1 j) q.2}) fun q hq => ?_)
    ((measure_union_le _ _).trans (add_le_add le_rfl (htail.trans (by rw [h1]))))
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, not_lt] at hc hq
  obtain ⟨hc1, hc2⟩ := hc
  have hθ0 : 0 ≤ theta (fun j => D n q.1 j ^ 2 * u n q.1 j) q.2 :=
    div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)
  have hθ2 : theta (fun j => D n q.1 j ^ 2 * u n q.1 j) q.2 ^ 2 ≤ t ^ 2 := pow_le_pow_left₀ hθ0 hc2 2
  rw [ht2] at hθ2
  have h2 : L ^ 2 * theta (fun j => D n q.1 j ^ 2 * u n q.1 j) q.2 ^ 2 / n ≤ P / 4 := by
    rw [div_le_iff₀ hn']
    have := mul_le_mul_of_nonneg_left hθ2 (sq_nonneg L)
    have e : L ^ 2 * (n * P / (4 * L ^ 2)) = n * P / 4 := by
      field_simp
    nlinarith [this, e]
  have h3 := (abs_lt.1 hc1).1
  rw [sub_div] at hq
  linarith

end Prod

/-- The normalised fourth moment of `D ⊙ o` for bounded `D` and `Σ D² o² ≥ n Λ`. -/
lemma kurt_mul_le (hn : 0 < n) {D o : Fin n → ℝ} {L Λ : ℝ} (hD : ∀ j, |D j| ≤ L) (hΛ0 : 0 < Λ)
    (hΛ : Λ ≤ (∑ j, D j ^ 2 * o j ^ 2) / n) :
    kurt (fun j => D j * o j) ≤ L ^ 4 * ((∑ j, o j ^ 4) / n) / Λ ^ 2 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h4 : (∑ j, (D j * o j) ^ 4) / n ≤ L ^ 4 * ((∑ j, o j ^ 4) / n) := by
    rw [← mul_div_assoc, mul_sum]
    refine div_le_div_of_nonneg_right (sum_le_sum fun j _ => ?_) hn'.le
    have : D j ^ 4 ≤ L ^ 4 := by
      rw [← Even.pow_abs (n := 4) (by decide) (D j)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hD j) 4
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_right this (by positivity)
  have hR : (∑ j, (D j * o j) ^ 2) / n = (∑ j, D j ^ 2 * o j ^ 2) / n := by
    simp only [mul_pow]
  rw [kurt, show rms (fun j => D j * o j) ^ 4 = ((∑ j, (D j * o j) ^ 2) / n) ^ 2 by
    rw [show rms (fun j => D j * o j) ^ 4 = (rms (fun j => D j * o j) ^ 2) ^ 2 by ring, rms_sq], hR]
  calc (∑ j, (D j * o j) ^ 4) / n / ((∑ j, D j ^ 2 * o j ^ 2) / n) ^ 2
      ≤ L ^ 4 * ((∑ j, o j ^ 4) / n) / ((∑ j, D j ^ 2 * o j ^ 2) / n) ^ 2 :=
        div_le_div_of_nonneg_right h4 (by positivity)
    _ ≤ L ^ 4 * ((∑ j, o j ^ 4) / n) / Λ ^ 2 := by
        refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
        exact pow_le_pow_left₀ hΛ0.le hΛ 2

section Zeta

open Programs (Tight CvP stdG)

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]

/-- `(1/n) Σ ζ⁴` is tight for fresh `ζ ~ N(0, I)`. -/
lemma tight_zeta4 :
    Tight (fun n => (μ n).prod (stdG (Fin n))) fun n (q : Ω n × (Fin n → ℝ)) => (∑ j, q.2 j ^ 4) / n := by
  have hψ : MemLp (fun x : ℝ => x ^ 4) 2 (gaussianReal 0 1) :=
    memLp_gauss_of_growth (by fun_prop) (C := 1) (q := 4) (fun t => by
      rw [one_mul, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg t) (by linarith [abs_nonneg t]) 4) 1
  have h := CvP.pi_mean (gaussianReal 0 1) hψ
  exact tight_of_cvP (h.transport (f := fun n (q : Ω n × (Fin n → ℝ)) => q.2) (fun _ => measurable_snd) fun n => by
    rw [Measure.map_snd_prod, measure_univ, one_smul]
    rfl)

/-- `rms ζ → 1` for fresh `ζ ~ N(0, I)`. -/
lemma cvP_rms_zeta :
    CvP (fun n => (μ n).prod (stdG (Fin n))) (fun n (q : Ω n × (Fin n → ℝ)) => rms q.2) 1 :=
  cvP_rms_gauss.transport (f := fun n (q : Ω n × (Fin n → ℝ)) => q.2) (fun _ => measurable_snd) fun n => by
    rw [Measure.map_snd_prod, measure_univ, one_smul]

end Zeta

end TensorEngine.Soundness
