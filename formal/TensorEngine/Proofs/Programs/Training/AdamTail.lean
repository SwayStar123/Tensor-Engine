/- The readout and hidden momentum of the Adam row (batch 1, one repeated input) at large pre-activation: the readout
   takes the Adam direction `tailA ε' L` of the loss derivatives θ read through a readout limit `L` (ε' = 0, L = 1 for
   a linear tail, ε' = ε, L = lim φ for a bounded one), the hidden first moment of coordinate `j` tends to `mLim` at
   `x = c_j` (used by `adam_moving_event_iff`, `adam_moving_event_iff_slow`). -/
import Mathlib.Analysis.Real.Sqrt

open Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Unnormalised first-moment EMA of θ after q + 1 steps. -/
def tailP (β₁ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ := ∑ j ∈ range (q + 1), β₁ ^ (q - j) * θ j

/-- Second-moment EMA of θ after q + 1 steps. -/
def tailD (β₂ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ := ∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * θ j ^ 2

/-- The bias-corrected Adam direction at step q + 1 of the readout gradients `θ_j L` with ε = ε'. -/
def tailA (β₁ β₂ ε L : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ :=
  ((1 - β₁) * (L * tailP β₁ θ q) / (1 - β₁ ^ (q + 1))) /
    (|L| * Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)) + ε)

/-- The limit readout after s steps. -/
def vLim (η β₁ β₂ ε L : ℝ) (θ : ℕ → ℝ) (v₀ : ℝ) (s : ℕ) : ℝ := v₀ - η * ∑ q ∈ range s, tailA β₁ β₂ ε L θ q

/-- The limit hidden first moment after t steps. -/
def mLim (η β₁ β₂ ε L : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) : ℝ :=
  ∑ s ∈ range t, (1 - β₁) * β₁ ^ (t - 1 - s) * (θ s * vLim η β₁ β₂ ε L θ v₀ s * x)

private lemma tailP_succ (β₁ : ℝ) (θ : ℕ → ℝ) (t : ℕ) :
    tailP β₁ θ (t + 1) = β₁ * tailP β₁ θ t + θ (t + 1) := by
  unfold tailP
  rw [sum_range_succ _ (t + 1), Finset.mul_sum]
  simp only [Nat.sub_self, pow_zero, one_mul]
  congr 1
  refine sum_congr rfl fun j hj => ?_
  have : t + 1 - j = (t - j) + 1 := by have := mem_range.1 hj; omega
  rw [this, pow_succ]
  ring

private lemma swap_sum (β₁ : ℝ) (θ a : ℕ → ℝ) (t : ℕ) :
    ∑ s ∈ range (t + 1), β₁ ^ (t - s) * θ s * ∑ q ∈ range s, a q =
      ∑ q ∈ range t, a q * (tailP β₁ θ t - β₁ ^ (t - q) * tailP β₁ θ q) := by
  induction t with
  | zero => simp [tailP]
  | succ t ih =>
    rw [sum_range_succ _ (t + 1)]
    have h1 : ∑ s ∈ range (t + 1), β₁ ^ (t + 1 - s) * θ s * ∑ q ∈ range s, a q =
        β₁ * ∑ s ∈ range (t + 1), β₁ ^ (t - s) * θ s * ∑ q ∈ range s, a q := by
      rw [Finset.mul_sum]
      refine sum_congr rfl fun j hj => ?_
      have : t + 1 - j = (t - j) + 1 := by have := mem_range.1 hj; omega
      rw [this, pow_succ]
      ring
    have h2 : ∀ q ∈ range t, a q * (tailP β₁ θ (t + 1) - β₁ ^ (t + 1 - q) * tailP β₁ θ q) =
        β₁ * (a q * (tailP β₁ θ t - β₁ ^ (t - q) * tailP β₁ θ q)) + θ (t + 1) * a q := by
      intro q hq
      have : t + 1 - q = (t - q) + 1 := by have := mem_range.1 hq; omega
      rw [this, tailP_succ, pow_succ]
      ring
    rw [h1, ih, sum_range_succ (fun q => a q * (tailP β₁ θ (t + 1) - β₁ ^ (t + 1 - q) * tailP β₁ θ q)) t,
      sum_congr rfl h2, sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, tailP_succ]
    simp only [Nat.sub_self, pow_zero, one_mul, Nat.add_sub_cancel_left, pow_one]
    rw [sum_range_succ]
    ring

/-- The limit first moment is linear in the input weight `x`. -/
lemma mLim_mul (η β₁ β₂ ε L : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) :
    mLim η β₁ β₂ ε L θ x v₀ t = x * mLim η β₁ β₂ ε L θ 1 v₀ t := by
  simp only [mLim, Finset.mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/-- The limit first moment as a closed form in the tail EMAs. -/
theorem mLim_eq (η β₁ β₂ ε L : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) :
    mLim η β₁ β₂ ε L θ x v₀ (t + 1) =
      (1 - β₁) * x * (tailP β₁ θ t * (v₀ - η * ∑ q ∈ range t, tailA β₁ β₂ ε L θ q) +
        η * ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q)) := by
  unfold mLim vLim
  have h1 : ∀ s ∈ range (t + 1), (1 - β₁) * β₁ ^ (t + 1 - 1 - s) *
      (θ s * (v₀ - η * ∑ q ∈ range s, tailA β₁ β₂ ε L θ q) * x) =
      (1 - β₁) * x * (β₁ ^ (t - s) * θ s * v₀ -
        η * (β₁ ^ (t - s) * θ s * ∑ q ∈ range s, tailA β₁ β₂ ε L θ q)) := by
    intro s _
    simp only [Nat.add_sub_cancel]
    ring
  rw [sum_congr rfl h1, ← Finset.mul_sum, sum_sub_distrib, ← sum_mul, ← Finset.mul_sum,
    swap_sum]
  have hP : ∑ s ∈ range (t + 1), β₁ ^ (t - s) * θ s = tailP β₁ θ t := rfl
  rw [hP]
  have : ∑ q ∈ range t, tailA β₁ β₂ ε L θ q * (tailP β₁ θ t - β₁ ^ (t - q) * tailP β₁ θ q) =
      tailP β₁ θ t * ∑ q ∈ range t, tailA β₁ β₂ ε L θ q -
        ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) := by
    rw [Finset.mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun q _ => by ring
  rw [this]
  ring

/-- Every term `L tailA tailP` is nonnegative. -/
private lemma tailA_mul_tailP_nonneg {β₁ β₂ ε L : ℝ} (θ : ℕ → ℝ) (q : ℕ) (h₁ : 0 ≤ β₁)
    (h₁' : β₁ < 1) (hε : 0 ≤ ε) : 0 ≤ L * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) := by
  have hb : 0 < 1 - β₁ ^ (q + 1) := sub_pos.2 (pow_lt_one₀ h₁ h₁' q.succ_ne_zero)
  have : L * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) =
      ((1 - β₁) * (L * tailP β₁ θ q * (L * tailP β₁ θ q)) / (1 - β₁ ^ (q + 1))) /
        (|L| * Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)) + ε) := by
    unfold tailA
    ring
  rw [this]
  exact div_nonneg (div_nonneg (mul_nonneg (sub_nonneg.2 h₁'.le) (mul_self_nonneg _)) hb.le)
    (add_nonneg (div_nonneg (mul_nonneg (abs_nonneg L) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)) hε)

/-- With θ zero before q, the first-moment EMA at q is θ q. -/
lemma tailP_of_prefix_zero (β₁ : ℝ) (θ : ℕ → ℝ) {q : ℕ} (h : ∀ j < q, θ j = 0) :
    tailP β₁ θ q = θ q := by
  rw [tailP, sum_range_succ, sum_eq_zero fun j hj => by simp [h j (mem_range.1 hj)]]
  simp

/-- With θ zero before q, the second-moment EMA at q is (1 - β₂) θ q². -/
lemma tailD_of_prefix_zero (β₂ : ℝ) (θ : ℕ → ℝ) {q : ℕ} (h : ∀ j < q, θ j = 0) :
    tailD β₂ θ q = (1 - β₂) * θ q ^ 2 := by
  rw [tailD, sum_range_succ, sum_eq_zero fun j hj => by simp [h j (mem_range.1 hj)]]
  simp

/-- At the first nonzero `θ q`, the term `L tailA tailP` is positive. -/
lemma tailA_mul_tailP_pos {β₁ β₂ ε L : ℝ} (θ : ℕ → ℝ) {q : ℕ} (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1) (h₂ : 0 ≤ β₂)
    (h₂' : β₂ < 1) (hε : 0 ≤ ε) (hL : L ≠ 0) (hq : θ q ≠ 0) (h : ∀ j < q, θ j = 0) :
    0 < L * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) := by
  have hb : 0 < 1 - β₁ ^ (q + 1) := sub_pos.2 (pow_lt_one₀ h₁ h₁' q.succ_ne_zero)
  have hs : 0 < Real.sqrt (1 - β₂ ^ (q + 1)) :=
    Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ h₂ h₂' q.succ_ne_zero))
  have hD : 0 < Real.sqrt (tailD β₂ θ q) := by
    rw [tailD_of_prefix_zero β₂ θ h]
    exact Real.sqrt_pos.2 (mul_pos (sub_pos.2 h₂') (by positivity))
  rw [tailA, tailP_of_prefix_zero β₁ θ h]
  calc (0 : ℝ) < ((1 - β₁) * (L * θ q * (L * θ q)) / (1 - β₁ ^ (q + 1))) /
        (|L| * Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)) + ε) :=
      div_pos (div_pos (mul_pos (sub_pos.2 h₁') (mul_self_pos.2 (mul_ne_zero hL hq))) hb)
        (add_pos_of_pos_of_nonneg (div_pos (mul_pos (abs_pos.2 hL) hD) hs) hε)
    _ = _ := by ring

/-- The first term `tailA * tailP` at `q = 0` (ε' = 0, L = 1) is `|θ 0|`. -/
private lemma tailA_mul_tailP_zero {β₁ β₂ : ℝ} (θ : ℕ → ℝ) (h₁' : β₁ < 1) (h₂' : β₂ < 1) :
    tailA β₁ β₂ 0 1 θ 0 * tailP β₁ θ 0 = |θ 0| := by
  by_cases h : θ 0 = 0
  · simp [tailA, tailP, tailD, h]
  have hc : 1 - β₁ ≠ 0 := (sub_pos.2 h₁').ne'
  have hs : Real.sqrt (1 - β₂) ≠ 0 := (Real.sqrt_pos.2 (sub_pos.2 h₂')).ne'
  have hD : Real.sqrt (tailD β₂ θ 0) = Real.sqrt (1 - β₂) * |θ 0| := by
    rw [tailD, sum_range_one, ← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sub_pos.2 h₂').le]
    simp
  have ha : |θ 0| ≠ 0 := abs_ne_zero.2 h
  rw [tailA, hD]
  simp only [tailP, sum_range_one, zero_add, pow_one, Nat.sub_self, pow_zero, one_mul, abs_one, add_zero]
  field_simp
  rw [sq_abs]

/-- With `β₁ > 0` and a nonzero gradient before `t`, the sum of the terms `β₁^(t-q) L tailA tailP` is positive. -/
private lemma tail_sum_pos {β₁ β₂ ε L : ℝ} (θ : ℕ → ℝ) (t : ℕ) (h₁ : 0 < β₁) (h₁' : β₁ < 1) (h₂ : 0 ≤ β₂)
    (h₂' : β₂ < 1) (hε : 0 ≤ ε) (hL : L ≠ 0) (hq : ∃ q < t, θ q ≠ 0) :
    0 < L * ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) := by
  have hex : ∃ q, θ q ≠ 0 := by
    obtain ⟨q, -, hq⟩ := hq
    exact ⟨q, hq⟩
  classical
  have hlt : Nat.find hex < t := by
    obtain ⟨q, hq, hne⟩ := hq
    exact lt_of_le_of_lt (Nat.find_min' hex hne) hq
  have hpos := tailA_mul_tailP_pos (β₂ := β₂) θ h₁.le h₁' h₂ h₂' hε hL (Nat.find_spec hex)
    fun j hj => not_not.1 (Nat.find_min hex hj)
  rw [Finset.mul_sum, sum_congr rfl fun q _ => mul_left_comm L _ _]
  refine lt_of_lt_of_le (mul_pos (pow_pos h₁ (t - Nat.find hex)) hpos) ?_
  exact single_le_sum (f := fun q => β₁ ^ (t - q) * (L * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q)))
    (fun q _ => mul_nonneg (pow_nonneg h₁.le _) (tailA_mul_tailP_nonneg θ q h₁.le h₁' hε)) (mem_range.2 hlt)

/-- L3: the readout-learning term of the limit hidden first moment is at least `η β₁^t |θ 0|`. The quantitative form
of L3 (task 13): `t` indexes `mLim … (t + 1)`, so this is η β₁^(t'−1)|θ 0| at step t' = t + 1.
`adam_moving_event_iff` needs only positivity (`tail_sum_pos`). -/
theorem tail_sum_ge {β₁ β₂ : ℝ} (η : ℝ) (θ : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) (hη : 0 ≤ η) (h₁ : 0 ≤ β₁)
    (h₁' : β₁ < 1) (h₂' : β₂ < 1) :
    η * (β₁ ^ t * |θ 0|) ≤ η * ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ 0 1 θ q * tailP β₁ θ q) := by
  refine mul_le_mul_of_nonneg_left ?_ hη
  have := single_le_sum (f := fun q => β₁ ^ (t - q) * (tailA β₁ β₂ 0 1 θ q * tailP β₁ θ q))
    (fun q _ => mul_nonneg (pow_nonneg h₁ _) (one_mul (tailA β₁ β₂ 0 1 θ q * tailP β₁ θ q) ▸
      tailA_mul_tailP_nonneg θ q h₁ h₁' le_rfl)) (mem_range.2 ht)
  simpa [tailA_mul_tailP_zero θ h₁' h₂'] using this

/-- Without momentum the tail direction is the current loss derivative. -/
lemma tailP_zero_beta (θ : ℕ → ℝ) (t : ℕ) : tailP 0 θ t = θ t := by
  unfold tailP
  rw [sum_eq_single t]
  · simp
  · intro j hj hne
    have : t - j ≠ 0 := by have := mem_range.1 hj; omega
    simp [this]
  · simp

/-- Whenever the history of θ can matter, some initial readout makes the limit first moment nonzero (any readout
    limit `L ≠ 0`, any `ε' ≥ 0`). -/
theorem exists_mLim_ne {β₁ β₂ ε L : ℝ} (η : ℝ) (θ : ℕ → ℝ) {x : ℝ} (t : ℕ) (hx : x ≠ 0) (hη : 0 < η)
    (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1) (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1) (hε : 0 ≤ ε) (hL : L ≠ 0)
    (ht : θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :
    ∃ v₀, mLim η β₁ β₂ ε L θ x v₀ (t + 1) ≠ 0 := by
  set Sa := ∑ q ∈ range t, tailA β₁ β₂ ε L θ q
  set Q := ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q)
  have hc : (1 - β₁) ≠ 0 := (sub_pos.2 h₁').ne'
  by_cases hQ : Q = 0
  · -- `Q = 0` forces every earlier θ to vanish (when `β₁ > 0`), so the moment tail is just `θ t`
    have hprefix : ∀ q < t, 0 < β₁ → θ q = 0 := fun q hq hpos => by
      by_contra hne
      have := tail_sum_pos θ t hpos h₁' h₂ h₂' hε hL ⟨q, hq, hne⟩
      rw [show ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) = Q from rfl, hQ,
        mul_zero] at this
      exact lt_irrefl _ this
    have hP : tailP β₁ θ t = θ t := by
      rcases h₁.eq_or_lt with rfl | hpos
      · exact tailP_zero_beta θ t
      · exact tailP_of_prefix_zero β₁ θ fun q hq => hprefix q hq hpos
    have hθ : θ t ≠ 0 := ht.resolve_right fun ⟨hpos, q, hq, hne⟩ => hne (hprefix q hq hpos)
    refine ⟨η * Sa + 1, ?_⟩
    have hQ0 : ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ ε L θ q * tailP β₁ θ q) = 0 := hQ
    rw [mLim_eq, show η * Sa + 1 - η * Sa = 1 by ring, hQ0, hP]
    simp [hc, hx, hθ]
  · refine ⟨η * Sa, ?_⟩
    rw [mLim_eq, sub_self]
    simpa [hc, hx, hη.ne', hQ]

end TensorEngine.Programs.Training
