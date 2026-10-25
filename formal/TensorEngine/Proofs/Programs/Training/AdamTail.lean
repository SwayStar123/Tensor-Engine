/- The width-limit readout and hidden momentum of the scalar Adam row at large pre-activation (area Programs).

   Verifies the engine's Adam hidden-layer lr assumption that hidden features keep moving at every step: `rsA` is the
   width limit of the executed μP Adam run `trajA`.

   As Z₀ → ∞ the readout gradient is θ_s φ(Z_s) ≈ θ_s Z₀, so the readout takes the ε-free Adam direction `tailA` of
   the loss-derivative sequence θ; the hidden first moment tends to `mLim`. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt

open Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Unnormalised first-moment EMA of θ after q + 1 steps. -/
def tailP (β₁ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ := ∑ j ∈ range (q + 1), β₁ ^ (q - j) * θ j

/-- Second-moment EMA of θ after q + 1 steps. -/
def tailD (β₂ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ := ∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * θ j ^ 2

/-- The ε-free bias-corrected Adam direction of θ at step q + 1. -/
def tailA (β₁ β₂ : ℝ) (θ : ℕ → ℝ) (q : ℕ) : ℝ :=
  ((1 - β₁) * tailP β₁ θ q / (1 - β₁ ^ (q + 1))) / (Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)))

/-- The limit readout after s steps. -/
def vLim (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (v₀ : ℝ) (s : ℕ) : ℝ := v₀ - η * ∑ q ∈ range s, tailA β₁ β₂ θ q

/-- The limit hidden first moment after t steps. -/
def mLim (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) : ℝ :=
  ∑ s ∈ range t, (1 - β₁) * β₁ ^ (t - 1 - s) * (θ s * vLim η β₁ β₂ θ v₀ s * x)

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

/-- The limit first moment as a closed form in the tail EMAs. -/
theorem mLim_eq (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) :
    mLim η β₁ β₂ θ x v₀ (t + 1) =
      (1 - β₁) * x * (tailP β₁ θ t * (v₀ - η * ∑ q ∈ range t, tailA β₁ β₂ θ q) +
        η * ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ θ q * tailP β₁ θ q)) := by
  unfold mLim vLim
  have h1 : ∀ s ∈ range (t + 1), (1 - β₁) * β₁ ^ (t + 1 - 1 - s) *
      (θ s * (v₀ - η * ∑ q ∈ range s, tailA β₁ β₂ θ q) * x) =
      (1 - β₁) * x * (β₁ ^ (t - s) * θ s * v₀ -
        η * (β₁ ^ (t - s) * θ s * ∑ q ∈ range s, tailA β₁ β₂ θ q)) := by
    intro s _
    simp only [Nat.add_sub_cancel]
    ring
  rw [sum_congr rfl h1, ← Finset.mul_sum, sum_sub_distrib, ← sum_mul, ← Finset.mul_sum,
    swap_sum]
  have hP : ∑ s ∈ range (t + 1), β₁ ^ (t - s) * θ s = tailP β₁ θ t := rfl
  rw [hP]
  have : ∑ q ∈ range t, tailA β₁ β₂ θ q * (tailP β₁ θ t - β₁ ^ (t - q) * tailP β₁ θ q) =
      tailP β₁ θ t * ∑ q ∈ range t, tailA β₁ β₂ θ q -
        ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ θ q * tailP β₁ θ q) := by
    rw [Finset.mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun q _ => by ring
  rw [this]
  ring

/-- Every term `tailA * tailP` is nonnegative. -/
theorem tailA_mul_tailP_nonneg {β₁ β₂ : ℝ} (θ : ℕ → ℝ) (q : ℕ) (h₁ : 0 ≤ β₁)
    (h₁' : β₁ < 1) : 0 ≤ tailA β₁ β₂ θ q * tailP β₁ θ q := by
  have hb : 0 < 1 - β₁ ^ (q + 1) := sub_pos.2 (pow_lt_one₀ h₁ h₁' q.succ_ne_zero)
  have : tailA β₁ β₂ θ q * tailP β₁ θ q =
      ((1 - β₁) * (tailP β₁ θ q * tailP β₁ θ q) / (1 - β₁ ^ (q + 1))) /
        (Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1))) := by
    unfold tailA
    ring
  rw [this]
  exact div_nonneg (div_nonneg (mul_nonneg (sub_nonneg.2 h₁'.le) (mul_self_nonneg _)) hb.le)
    (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

private lemma tailA_zero_mul (β₁ β₂ : ℝ) (θ : ℕ → ℝ) (h₀ : θ 0 ≠ 0) (h₁ : β₁ < 1) (h₂' : β₂ < 1) :
    tailA β₁ β₂ θ 0 * tailP β₁ θ 0 = |θ 0| := by
  have hs : 0 < Real.sqrt (1 - β₂) := Real.sqrt_pos.2 (sub_pos.2 h₂')
  have ha : 0 < |θ 0| := abs_pos.2 h₀
  have hb : 1 - β₁ ≠ 0 := (sub_pos.2 h₁).ne'
  have hD : Real.sqrt (tailD β₂ θ 0) = Real.sqrt (1 - β₂) * |θ 0| := by
    simp only [tailD, zero_add, sum_range_one, Nat.sub_self, pow_zero, mul_one]
    rw [Real.sqrt_mul (sub_nonneg.2 h₂'.le), Real.sqrt_sq_eq_abs]
  simp only [tailA, tailP, zero_add, sum_range_one, Nat.sub_self, pow_zero, one_mul, pow_one, hD]
  field_simp
  exact (sq_abs _).symm

/-- The terms with `q = 0` already give `β₁^t |θ 0|`, the rest are nonnegative. -/
theorem tail_sum_ge {β₁ β₂ : ℝ} (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0) (h₁ : 0 < β₁) (h₁' : β₁ < 1)
    (h₂' : β₂ < 1) (ht : 1 ≤ t) :
    β₁ ^ t * |θ 0| ≤ ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ θ q * tailP β₁ θ q) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le' ht
  rw [sum_range_succ', Nat.sub_zero, tailA_zero_mul β₁ β₂ θ h₀ h₁' h₂']
  have : 0 ≤ ∑ q ∈ range n, β₁ ^ (n + 1 - (q + 1)) * (tailA β₁ β₂ θ (q + 1) * tailP β₁ θ (q + 1)) :=
    sum_nonneg fun q _ => mul_nonneg (pow_nonneg h₁.le _)
      (tailA_mul_tailP_nonneg θ _ h₁.le h₁')
  linarith

private lemma tailP_zero_beta (θ : ℕ → ℝ) (t : ℕ) : tailP 0 θ t = θ t := by
  unfold tailP
  rw [sum_eq_single t]
  · simp
  · intro j hj hne
    have : t - j ≠ 0 := by have := mem_range.1 hj; omega
    simp [this]
  · simp

/-- With `β₁ = 0` the limit first moment is the last gradient times the readout. -/
theorem mLim_zero_beta (η β₂ : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) :
    mLim η 0 β₂ θ x v₀ (t + 1) = θ t * vLim η 0 β₂ θ v₀ t * x := by
  unfold mLim
  rw [sum_eq_single t]
  · simp
  · intro s hs hne
    have : t - s ≠ 0 := by have := mem_range.1 hs; omega
    simp [this]
  · simp

/-- Whenever the last gradient can matter, some initial readout makes the limit first moment nonzero. -/
theorem exists_mLim_ne {β₁ β₂ : ℝ} (η : ℝ) (θ : ℕ → ℝ) {x : ℝ} (t : ℕ) (hx : x ≠ 0) (hη : 0 < η)
    (h₀ : θ 0 ≠ 0) (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1) (h₂' : β₂ < 1)
    (ht : 0 < β₁ ∨ θ t ≠ 0) : ∃ v₀, mLim η β₁ β₂ θ x v₀ (t + 1) ≠ 0 := by
  set Sa := ∑ q ∈ range t, tailA β₁ β₂ θ q
  set Q := ∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ θ q * tailP β₁ θ q)
  have hc : (1 - β₁) ≠ 0 := (sub_pos.2 h₁').ne'
  by_cases hQ : Q = 0
  · have hP : tailP β₁ θ t ≠ 0 := by
      rcases h₁.eq_or_lt with rfl | hpos
      · rw [tailP_zero_beta]
        exact ht.resolve_left (lt_irrefl 0)
      · obtain rfl | ht1 := Nat.eq_zero_or_pos t
        · simpa [tailP] using h₀
        · intro h0
          have h := tail_sum_ge θ t h₀ hpos h₁' h₂' ht1
          have : 0 < β₁ ^ t * |θ 0| := mul_pos (pow_pos hpos _) (abs_pos.2 h₀)
          linarith
    refine ⟨η * Sa + 1, ?_⟩
    rw [mLim_eq]
    rw [show η * Sa + 1 - η * Sa = 1 by ring, show (∑ q ∈ range t, β₁ ^ (t - q) * (tailA β₁ β₂ θ q * tailP β₁ θ q)) = 0 from hQ]
    simp [hc, hx, hP]
  · refine ⟨η * Sa, ?_⟩
    rw [mLim_eq, sub_self]
    simpa [hc, hx, hη.ne', hQ]

end TensorEngine.Programs.Training
