/- Numerics of the rate theorem: powers of the size against powers of the width, and the Markov and floor rates. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.Floor.Semiring

open Real

noncomputable section

namespace TensorEngine.DyckTracking

section Numerics

variable {ρ ν C₀ : ℝ} {c₀ : ℕ}

/-- The size hypothesis of the rate theorem gives `ρ^(2 c₀) ≤ ν` and `C₀² ≤ ν`. -/
lemma rho_sq_le (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) : ρ ^ (2 * c₀) ≤ ν ∧ C₀ ^ 2 ≤ ν := by
  have hρ0 : 0 < ρ := by linarith
  have hC0 : 0 < C₀ := by linarith
  have h2 : C₀ ≤ √ν := by
    have := (one_le_pow₀ hρ).trans h
    rwa [le_div_iff₀ hC0, one_mul] at this
  have hν : 0 ≤ ν := by
    by_contra hneg
    rw [Real.sqrt_eq_zero_of_nonpos (not_le.mp hneg).le] at h2
    linarith
  refine ⟨?_, (pow_le_pow_left₀ hC0.le h2 2).trans_eq (Real.sq_sqrt hν)⟩
  have h4 : ρ ^ c₀ * C₀ ≤ √ν := by rwa [le_div_iff₀ hC0] at h
  calc ρ ^ (2 * c₀) = (ρ ^ c₀) ^ 2 := by ring
    _ ≤ (ρ ^ c₀ * C₀) ^ 2 := pow_le_pow_left₀ (by positivity) (le_mul_of_one_le_right (by positivity) hC) 2
    _ ≤ √ν ^ 2 := pow_le_pow_left₀ (by positivity) h4 2
    _ = ν := Real.sq_sqrt hν

/-- Under the size hypothesis, a power of the size is a fractional power of `ν`. -/
lemma rho_pow_le (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) (e : ℕ) :
    ρ ^ e ≤ ν ^ ((e : ℝ) / (2 * c₀)) := by
  obtain ⟨h2, h3⟩ := rho_sq_le hρ hC h
  have hρ0 : 0 ≤ ρ := by linarith
  have hc' : (0 : ℝ) < 2 * c₀ := by positivity
  calc ρ ^ e = ρ ^ (e : ℝ) := (Real.rpow_natCast ρ e).symm
    _ = (ρ ^ ((2 * c₀ : ℕ) : ℝ)) ^ ((e : ℝ) / (2 * c₀)) := by
        rw [← Real.rpow_mul hρ0]
        congr 1
        push_cast
        field_simp
    _ ≤ ν ^ ((e : ℝ) / (2 * c₀)) := by
        rw [Real.rpow_natCast]
        exact Real.rpow_le_rpow (by positivity) h2 (by positivity)

lemma one_le_of_size (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) : 1 ≤ ν :=
  hC.trans (by nlinarith [(rho_sq_le hρ hC h).2])

/-- A constant times a power of the size is at most `ν^(1/16)`, when the exponent and the constant are small. -/
lemma poly_le (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) {Z : ℝ} {e : ℕ} (hZ0 : 0 ≤ Z)
    (hZ : Z ^ 32 ≤ C₀) (he : 32 * e ≤ c₀) : Z * ρ ^ e ≤ ν ^ (1 / 16 : ℝ) := by
  have hν := one_le_of_size hρ hC h
  have h1 : ρ ^ e ≤ ν ^ (1 / 64 : ℝ) := by
    refine (rho_pow_le hc hρ hC h e).trans (Real.rpow_le_rpow_of_exponent_le hν ?_)
    rw [div_le_iff₀ (by positivity)]
    have : (32 * e : ℝ) ≤ c₀ := by exact_mod_cast he
    linarith
  have h2 : Z ≤ ν ^ (1 / 64 : ℝ) := by
    have h64 : Z ^ 64 ≤ ν := by
      calc Z ^ 64 = (Z ^ 32) ^ 2 := by ring
        _ ≤ C₀ ^ 2 := pow_le_pow_left₀ (by positivity) hZ 2
        _ ≤ ν := (rho_sq_le hρ hC h).2
    have := Real.rpow_le_rpow (by positivity) h64 (by norm_num : (0 : ℝ) ≤ 1 / 64)
    rw [one_div, ← Nat.cast_ofNat (R := ℝ) (n := 64), Real.pow_rpow_inv_natCast hZ0 (by norm_num)] at this
    simpa [one_div] using this
  calc Z * ρ ^ e ≤ ν ^ (1 / 64 : ℝ) * ν ^ (1 / 64 : ℝ) := mul_le_mul h2 h1 (by positivity) (by positivity)
    _ = ν ^ (1 / 32 : ℝ) := by
        rw [← Real.rpow_add (by linarith)]
        norm_num
    _ ≤ ν ^ (1 / 16 : ℝ) := Real.rpow_le_rpow_of_exponent_le hν (by norm_num)

/-- A power of the size with exponent `E N` is at most `ν^(N/1024)`, when `E` is small. -/
lemma slope_le (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) {E : ℕ} (hE : 512 * E ≤ c₀)
    (N : ℕ) : ρ ^ (E * N) ≤ ν ^ ((N : ℝ) / 1024) := by
  refine (rho_pow_le hc hρ hC h _).trans (Real.rpow_le_rpow_of_exponent_le (one_le_of_size hρ hC h) ?_)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have : (512 * E : ℝ) ≤ c₀ := by exact_mod_cast hE
  push_cast
  nlinarith [Nat.cast_nonneg (α := ℝ) N]

/-- A power of the size with exponent `E (64 s₁ + 4)` is at most `ν^s₁`. -/
lemma slope_le_pow (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) {E : ℕ} (hE : 512 * E ≤ c₀) {s₁ : ℕ}
    (hs : 1 ≤ s₁) : ρ ^ (E * (64 * s₁ + 4)) ≤ ν ^ s₁ := by
  refine (slope_le hc hρ hC h hE _).trans ?_
  rw [← Real.rpow_natCast]
  refine Real.rpow_le_rpow_of_exponent_le (one_le_of_size hρ hC h) ?_
  have : (1 : ℝ) ≤ s₁ := by exact_mod_cast hs
  push_cast
  linarith

/-- The floor of `ν^(1/4)` is a positive integer within a factor two of it. -/
lemma exists_mL (hν : 1 ≤ ν) : ∃ mL : ℕ, 0 < mL ∧ (mL : ℝ) ≤ ν ^ (1 / 4 : ℝ) ∧ ν ^ (1 / 4 : ℝ) ≤ 2 * mL := by
  have h1 : 1 ≤ ν ^ (1 / 4 : ℝ) := Real.one_le_rpow hν (by norm_num)
  refine ⟨⌊ν ^ (1 / 4 : ℝ)⌋₊, Nat.floor_pos.mpr h1, Nat.floor_le (by linarith), ?_⟩
  have h2 : (1 : ℝ) ≤ ⌊ν ^ (1 / 4 : ℝ)⌋₊ := by exact_mod_cast Nat.floor_pos.mpr h1
  linarith [Nat.lt_floor_add_one (ν ^ (1 / 4 : ℝ))]

/-- `ν^(1/8) / √ν = ν^(-3/8)`. -/
lemma eight_div_sqrt (hν : 0 < ν) : ν ^ (1 / 8 : ℝ) / √ν = ν ^ (-(3 / 8) : ℝ) := by
  rw [Real.sqrt_eq_rpow, ← Real.rpow_sub hν]
  norm_num

/-- The floor coefficient plus the gap coefficient at `T = ν^(1/16)` is at most `ν^(1/8) / K`. -/
lemma coef_bound {K : ℕ} (hK : 0 < K) {ν η mL X : ℝ} (hν : 0 < ν) (hη : η ≤ 1 / (2 * K))
    (hmL : mL ≤ ν ^ (1 / 4 : ℝ)) (hX : 2 * K * X ≤ ν ^ (1 / 16 : ℝ)) :
    η * √mL + X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 8 : ℝ) / K := by
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hs : √mL ≤ ν ^ (1 / 8 : ℝ) := by
    refine (Real.sqrt_le_sqrt hmL).trans ?_
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hν.le]
    norm_num
  have h1 : η * √mL ≤ ν ^ (1 / 8 : ℝ) / (2 * K) := by
    calc η * √mL ≤ 1 / (2 * K) * ν ^ (1 / 8 : ℝ) := mul_le_mul hη hs (Real.sqrt_nonneg _) (by positivity)
      _ = _ := by ring
  have hX' : X ≤ ν ^ (1 / 16 : ℝ) / (2 * K) := by
    rw [le_div_iff₀ (by positivity)]
    linarith
  have h2 : X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 8 : ℝ) / (2 * K) := by
    calc X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 16 : ℝ) / (2 * K) * ν ^ (1 / 16 : ℝ) :=
          mul_le_mul_of_nonneg_right hX' (Real.rpow_nonneg hν.le _)
      _ = (ν ^ (1 / 16 : ℝ) * ν ^ (1 / 16 : ℝ)) / (2 * K) := by ring
      _ = _ := by
        rw [← Real.rpow_add hν]
        norm_num
  calc η * √mL + X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 8 : ℝ) / (2 * K) + ν ^ (1 / 8 : ℝ) / (2 * K) := add_le_add h1 h2
    _ = _ := by ring

/-- A coefficient `c ≤ ν^(1/8) / K` over `√w ≥ √ν` is at most `ν^(-3/8) / K`. -/
lemma coef_div_le {K : ℕ} (hK : 0 < K) {ν w c : ℝ} (hν : 0 < ν) (hw : ν ≤ w) (hc0 : 0 ≤ c)
    (hc : c ≤ ν ^ (1 / 8 : ℝ) / K) : c / √w ≤ ν ^ (-(3 / 8) : ℝ) / K := by
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hl : 0 < √ν := Real.sqrt_pos.mpr hν
  calc c / √w ≤ c / √ν := div_le_div_of_nonneg_left hc0 hl (Real.sqrt_le_sqrt hw)
    _ ≤ ν ^ (1 / 8 : ℝ) / K / √ν := div_le_div_of_nonneg_right hc hl.le
    _ = ν ^ (1 / 8 : ℝ) / √ν / K := by ring
    _ = _ := by rw [eight_div_sqrt hν]

/-- The Markov rate: a quantity at most `Cm y` with `y ≤ ν^s₁`, over `ν^(2 s₁)`. -/
lemma markov_arith {ν x Cm y : ℝ} {s₁ : ℕ} (hν : 1 ≤ ν) (hCm : 0 ≤ Cm) (hx : x ≤ Cm * y) (hy : y ≤ ν ^ s₁) :
    x / ν ^ (2 * s₁) ≤ Cm / ν ^ s₁ := by
  have hp : 0 < ν ^ s₁ := by positivity
  rw [div_le_div_iff₀ (by positivity) hp]
  calc x * ν ^ s₁ ≤ Cm * ν ^ s₁ * ν ^ s₁ := mul_le_mul_of_nonneg_right (hx.trans (mul_le_mul_of_nonneg_left hy hCm))
        hp.le
    _ = Cm * ν ^ (2 * s₁) := by
        rw [two_mul, pow_add]
        ring

/-- The floor-bound rate: the bounded cost and the tail cost over `mL^(16 s₁)`, with `mL ≥ ν^(1/4) / 2`. -/
lemma floor_arith {ν D₁ D₂ y : ℝ} {s₁ mL : ℕ} (hν : 1 ≤ ν) (hmL : ν ^ (1 / 4 : ℝ) ≤ 2 * mL) (hD₁ : 0 ≤ D₁)
    (hD₂ : 0 ≤ D₂) (hy : y ≤ ν ^ s₁) :
    (D₁ + D₂ * y * ν ^ (2 * s₁)) / (mL : ℝ) ^ (16 * s₁) ≤ 2 ^ (16 * s₁) * (D₁ + D₂) / ν ^ s₁ := by
  have hν0 : 0 < ν := by linarith
  have hm : ν ^ (4 * s₁) ≤ 2 ^ (16 * s₁) * (mL : ℝ) ^ (16 * s₁) := by
    have h1 := pow_le_pow_left₀ (Real.rpow_nonneg hν0.le _) hmL (16 * s₁)
    have e : (ν ^ (1 / 4 : ℝ)) ^ (16 * s₁) = ν ^ (4 * s₁) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hν0.le, ← Real.rpow_natCast ν (4 * s₁)]
      congr 1
      push_cast
      ring
    rw [e, mul_pow] at h1
    exact h1
  have hmL1 : 1 ≤ mL := by
    have h1 : (1 : ℝ) ≤ ν ^ (1 / 4 : ℝ) := Real.one_le_rpow hν (by norm_num)
    have : (1 : ℝ) ≤ 2 * mL := h1.trans hmL
    by_contra hc
    have : mL = 0 := by omega
    simp [this] at *
    linarith
  have hmp : 0 < (mL : ℝ) ^ (16 * s₁) := by positivity
  rw [div_le_div_iff₀ hmp (by positivity)]
  have h4 : ν ^ s₁ ≤ ν ^ (4 * s₁) := pow_le_pow_right₀ hν (by omega)
  have e4 : ν ^ s₁ * ν ^ (2 * s₁) * ν ^ s₁ = ν ^ (4 * s₁) := by
    rw [← pow_add, ← pow_add]
    ring_nf
  calc (D₁ + D₂ * y * ν ^ (2 * s₁)) * ν ^ s₁ = D₁ * ν ^ s₁ + D₂ * y * ν ^ (2 * s₁) * ν ^ s₁ := by ring
    _ ≤ D₁ * ν ^ (4 * s₁) + D₂ * ν ^ (4 * s₁) := by
        refine add_le_add (mul_le_mul_of_nonneg_left h4 hD₁) ?_
        rw [← e4]
        calc D₂ * y * ν ^ (2 * s₁) * ν ^ s₁ ≤ D₂ * ν ^ s₁ * ν ^ (2 * s₁) * ν ^ s₁ := by gcongr
          _ = _ := by ring
    _ = (D₁ + D₂) * ν ^ (4 * s₁) := by ring
    _ ≤ (D₁ + D₂) * (2 ^ (16 * s₁) * (mL : ℝ) ^ (16 * s₁)) := mul_le_mul_of_nonneg_left hm (by linarith)
    _ = _ := by ring

end Numerics

end TensorEngine.DyckTracking
