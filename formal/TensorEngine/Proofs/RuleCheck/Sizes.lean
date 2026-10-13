/- Sizes (counts) along a ray: the Θ convention.

   A count n : ℝ → ℕ (a width, a fan-in, a number of keys, ...) is an integer for every N, so it cannot equal the
   continuous c N^v exactly (for v ≠ 0 there is no integer-valued function equal to c N^v on [1, ∞): the values would
   have to jump). The honest convention, used by every rule-level theorem, is the two-sided bound `SizeTheta`:
   c1 N^v ≤ n(N) ≤ c2 N^v for all N ≥ 1, with constants 0 < c1, c2. It is satisfiable on every growing ray
   (`sizeTheta_ceil`) and implied by the exact law with a constant prefactor (`sizeTheta_of_exact`), so a fixed size
   (v = 0, n = c) is still covered.

   The per-op theorems read sizes through `n_exact`-style real counts `N^v`; a Θ count enters a claim's hypothesis
   (a bound ms ≤ g² / n, a lower bound c n qx ≤ ...) and is converted by the bound that points the right way
   (`SizeTheta.lower_le`, `SizeTheta.le_upper`), the constants absorbed into the claim's constant. -/
import TensorEngine.Proofs.RuleCheck.Scale
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- A count of order N^(val e): c1 N^v ≤ n(N) ≤ c2 N^v for all N ≥ 1 (two-sided; sizes are integers, so they are
    never exact powers). -/
def SizeTheta (A : Finset String) (r : String → ℝ) (n : ℝ → ℕ) (e : Exp) : Prop :=
  ∃ c1 c2 : ℝ, 0 < c1 ∧ 0 < c2 ∧ ∀ N : ℝ, 1 ≤ N →
    c1 * N ^ val A r e ≤ (n N : ℝ) ∧ (n N : ℝ) ≤ c2 * N ^ val A r e

/-- A count of at most order N^(val e). -/
def SizeUpper (A : Finset String) (r : String → ℝ) (n : ℝ → ℕ) (e : Exp) : Prop :=
  ∃ c2 : ℝ, 0 < c2 ∧ ∀ N : ℝ, 1 ≤ N → (n N : ℝ) ≤ c2 * N ^ val A r e

/-- A count of at least order N^(val e). -/
def SizeLower (A : Finset String) (r : String → ℝ) (n : ℝ → ℕ) (e : Exp) : Prop :=
  ∃ c1 : ℝ, 0 < c1 ∧ ∀ N : ℝ, 1 ≤ N → c1 * N ^ val A r e ≤ (n N : ℝ)

theorem SizeTheta.upper' {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : SizeUpper A r n e :=
  let ⟨_, c2, _, hc2, h⟩ := h
  ⟨c2, hc2, fun N hN => (h N hN).2⟩

theorem SizeTheta.lower' {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : SizeLower A r n e :=
  let ⟨c1, _, hc1, _, h⟩ := h
  ⟨c1, hc1, fun N hN => (h N hN).1⟩

/-- The exact law with a constant prefactor implies the two-sided bound. -/
theorem sizeTheta_of_exact {n : ℝ → ℕ} {e : Exp} {c : ℝ} (hc : 0 < c)
    (hn : ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = c * N ^ val A r e) : SizeTheta A r n e :=
  ⟨c, c, hc, hc, fun N hN => by rw [hn N hN]; exact ⟨le_rfl, le_rfl⟩⟩

/-- A count with a lower bound is positive. -/
theorem SizeLower.pos {n : ℝ → ℕ} {e : Exp} (h : SizeLower A r n e) : ∀ N : ℝ, 1 ≤ N → (0 : ℝ) < n N := by
  obtain ⟨c1, hc1, h⟩ := h
  intro N hN
  exact lt_of_lt_of_le (mul_pos hc1 (Real.rpow_pos_of_pos (by linarith) _)) (h N hN)

theorem SizeTheta.pos {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : ∀ N : ℝ, 1 ≤ N → (0 : ℝ) < n N :=
  h.lower'.pos

/-- A count of order N^(val e) as a quantity (the convention of `Upper`: a square) of scale e/2 (its square root's
    exponent): n(N) ≤ C N^(2 val(e/2)). -/
theorem SizeUpper.upper {n : ℝ → ℕ} {e : Exp} (h : SizeUpper A r n e) :
    Upper A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) := by
  obtain ⟨c2, _, h⟩ := h
  refine ⟨c2, fun N hN => ?_⟩
  show (n N : ℝ) ≤ _
  rw [val_smul]; push_cast
  rw [show 2 * (1 / 2 * val A r e) = val A r e by ring]
  exact h N hN

theorem SizeLower.lower {n : ℝ → ℕ} {e : Exp} (h : SizeLower A r n e) :
    Lower A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) := by
  obtain ⟨c1, hc1, h⟩ := h
  refine ⟨c1, hc1, fun N hN => ?_⟩
  show _ ≤ (n N : ℝ)
  rw [val_smul]; push_cast
  rw [show 2 * (1 / 2 * val A r e) = val A r e by ring]
  exact h N hN

theorem SizeTheta.upper {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) :
    Upper A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) := h.upper'.upper

theorem SizeTheta.lower {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) :
    Lower A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) := h.lower'.lower

/-- The real count N^(val e) (the exact power the abstract per-op theorems read) is within constants of n. -/
theorem SizeTheta.rpow_le {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) :
    ∃ c : ℝ, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → N ^ val A r e ≤ c * (n N : ℝ) := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  refine ⟨1 / c1, by positivity, fun N hN => ?_⟩
  have := (h N hN).1
  rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ hc1]
  linarith

theorem SizeTheta.le_rpow {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) :
    ∃ c : ℝ, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → (n N : ℝ) ≤ c * N ^ val A r e :=
  let ⟨_, c2, _, hc2, h⟩ := h
  ⟨c2, hc2, fun N hN => (h N hN).2⟩

/-- Positive real constant multiple of a count. -/
theorem SizeTheta.cmul_real {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) {c : ℝ} (hc : 0 < c) :
    ∃ c1 c2 : ℝ, 0 < c1 ∧ 0 < c2 ∧ ∀ N : ℝ, 1 ≤ N →
      c1 * N ^ val A r e ≤ c * (n N : ℝ) ∧ c * (n N : ℝ) ≤ c2 * N ^ val A r e := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  refine ⟨c * c1, c * c2, by positivity, by positivity, fun N hN => ?_⟩
  obtain ⟨h1, h2⟩ := h N hN
  exact ⟨by nlinarith, by nlinarith⟩

/-- Two counts of orders e1, e2 multiply to a count of order e1 + e2. -/
theorem SizeTheta.mul {n m : ℝ → ℕ} {e1 e2 : Exp} (h1 : SizeTheta A r n e1) (h2 : SizeTheta A r m e2) :
    SizeTheta A r (fun N => n N * m N) (e1.add e2) := by
  obtain ⟨a1, a2, ha1, ha2, ha⟩ := h1
  obtain ⟨b1, b2, hb1, hb2, hb⟩ := h2
  refine ⟨a1 * b1, a2 * b2, by positivity, by positivity, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  obtain ⟨h1, h2⟩ := ha N hN
  obtain ⟨k1, k2⟩ := hb N hN
  have hp1 : 0 < N ^ val A r e1 := Real.rpow_pos_of_pos hN0 _
  have hp2 : 0 < N ^ val A r e2 := Real.rpow_pos_of_pos hN0 _
  rw [val_add, Real.rpow_add hN0]
  push_cast
  constructor
  · calc a1 * b1 * (N ^ val A r e1 * N ^ val A r e2) = (a1 * N ^ val A r e1) * (b1 * N ^ val A r e2) := by ring
      _ ≤ (n N : ℝ) * (m N : ℝ) := mul_le_mul h1 k1 (by positivity) (le_trans (by positivity) h1)
  · calc (n N : ℝ) * (m N : ℝ) ≤ (a2 * N ^ val A r e1) * (b2 * N ^ val A r e2) :=
          mul_le_mul h2 k2 (Nat.cast_nonneg _) (by positivity)
      _ = a2 * b2 * (N ^ val A r e1 * N ^ val A r e2) := by ring

/-- The exponent can be replaced by one with the same value along the ray. -/
theorem SizeTheta.congr_val {n : ℝ → ℕ} {e e' : Exp} (h : SizeTheta A r n e) (hv : val A r e = val A r e') :
    SizeTheta A r n e' := by
  unfold SizeTheta at *
  rwa [← hv]

/-- A constant size (a fixed dimension) is of order N^0. -/
theorem sizeTheta_const (c : ℕ) (hc : 0 < c) : SizeTheta A r (fun _ => c) Exp.one := by
  refine ⟨c, c, by exact_mod_cast hc, by exact_mod_cast hc, fun N hN => ?_⟩
  simp

/-- The ceiling of N^v has order N^v whenever v ≥ 0: satisfiable on every growing ray. -/
theorem sizeTheta_ceil {e : Exp} (hv : 0 ≤ val A r e) : SizeTheta A r (fun N => ⌈N ^ val A r e⌉₊) e := by
  refine ⟨1, 2, one_pos, two_pos, fun N hN => ?_⟩
  have h1 : (1 : ℝ) ≤ N ^ val A r e := Real.one_le_rpow hN hv
  have hc1 := Nat.le_ceil (N ^ val A r e)
  have hc2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N ^ val A r e)
  constructor <;> linarith

/-- The ceiling of c N^v (c > 0, v ≥ 0) has order N^v. -/
theorem sizeTheta_ceil_mul {e : Exp} (hv : 0 ≤ val A r e) {c : ℝ} (hc : 0 < c) :
    SizeTheta A r (fun N => ⌈c * N ^ val A r e⌉₊) e := by
  refine ⟨c, c + 1, hc, by linarith, fun N hN => ?_⟩
  have h1 : (1 : ℝ) ≤ N ^ val A r e := Real.one_le_rpow hN hv
  have hc1 := Nat.le_ceil (c * N ^ val A r e)
  have hc2 := Nat.ceil_lt_add_one (by positivity : (0 : ℝ) ≤ c * N ^ val A r e)
  constructor
  · linarith
  · nlinarith

/-! ### Scaling a quantity by a constant or by a ratio -/

theorem upper_cmul {q : ℝ → ℝ} {e : Exp} {c : ℝ} (hc : 0 ≤ c) (h : Upper A r q e) :
    Upper A r (fun N => c * q N) e := by
  obtain ⟨C, hC⟩ := h
  exact ⟨c * C, fun N hN => by
    calc c * q N ≤ c * (C * N ^ (2 * val A r e)) := mul_le_mul_of_nonneg_left (hC N hN) hc
      _ = c * C * N ^ (2 * val A r e) := by ring⟩

theorem lower_cmul {q : ℝ → ℝ} {e : Exp} {c : ℝ} (hc : 0 < c) (h : Lower A r q e) :
    Lower A r (fun N => c * q N) e := by
  obtain ⟨c0, hc0, hq⟩ := h
  exact ⟨c * c0, mul_pos hc hc0, fun N hN => by
    calc c * c0 * N ^ (2 * val A r e) = c * (c0 * N ^ (2 * val A r e)) := by ring
      _ ≤ c * q N := mul_le_mul_of_nonneg_left (hq N hN) hc.le⟩

/-- A quantity of scale e times a ratio ρ(N) ≤ c (ρ ≥ 0) has scale e (the quantity nonnegative). -/
theorem upper_fmul {q ρ : ℝ → ℝ} {e : Exp} {c : ℝ} (hρ : ∀ N : ℝ, 1 ≤ N → 0 ≤ ρ N ∧ ρ N ≤ c) (h0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ q N)
    (h : Upper A r q e) : Upper A r (fun N => ρ N * q N) e := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max c 0 * C, fun N hN => ?_⟩
  have hq := h0 N hN
  obtain ⟨hρ0, hρc⟩ := hρ N hN
  have hCN : 0 ≤ C * N ^ (2 * val A r e) := hq.trans (hC N hN)
  calc ρ N * q N ≤ max c 0 * q N :=
        mul_le_mul_of_nonneg_right (hρc.trans (le_max_left _ _)) hq
    _ ≤ max c 0 * (C * N ^ (2 * val A r e)) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
    _ = max c 0 * C * N ^ (2 * val A r e) := by ring

/-- A quantity of scale e from below times a ratio ρ(N) ≥ c > 0 has scale e from below. -/
theorem lower_fmul {q ρ : ℝ → ℝ} {e : Exp} {c : ℝ} (hc : 0 < c) (hρ : ∀ N : ℝ, 1 ≤ N → c ≤ ρ N)
    (h : Lower A r q e) : Lower A r (fun N => ρ N * q N) e := by
  obtain ⟨c0, hc0, hq⟩ := h
  refine ⟨c * c0, mul_pos hc hc0, fun N hN => ?_⟩
  have hp : 0 ≤ c0 * N ^ (2 * val A r e) := (mul_pos hc0 (Real.rpow_pos_of_pos (by linarith) _)).le
  calc c * c0 * N ^ (2 * val A r e) = c * (c0 * N ^ (2 * val A r e)) := by ring
    _ ≤ c * q N := mul_le_mul_of_nonneg_left (hq N hN) hc.le
    _ ≤ ρ N * q N := mul_le_mul_of_nonneg_right (hρ N hN) (hp.trans (hq N hN))

/-- A count of order N^e is positive. -/
theorem count_pos_c {n : ℝ → ℕ} {e : Exp} (hn : SizeTheta A r n e) : ∀ N : ℝ, 1 ≤ N → (0 : ℝ) < n N :=
  hn.pos

/-- A count of order N^e as a quantity of scale e/2 (its square root's exponent). -/
theorem upper_count_c {n : ℝ → ℕ} {e : Exp} (hn : SizeTheta A r n e) :
    Upper A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) := hn.upper

/-! ### The ratio n / N^v

    An abstract per-op theorem reads a count as the exact real power N^v. A Θ count is the exact power times a ratio
    ρ(N) = n(N) / N^v that stays between two positive constants; the links absorb ρ into the quantity that multiplies
    the count (a multiplier's square, a mean square), where only a bound is needed. -/

/-- The ratio n(N) / N^(val e) of a count to its order. -/
noncomputable def sizeRatio (A : Finset String) (r : String → ℝ) (n : ℝ → ℕ) (e : Exp) (N : ℝ) : ℝ :=
  (n N : ℝ) / N ^ val A r e

theorem sizeRatio_mul (n : ℝ → ℕ) (e : Exp) {N : ℝ} (hN : 1 ≤ N) :
    (n N : ℝ) = sizeRatio A r n e N * N ^ val A r e := by
  have : N ^ val A r e ≠ 0 := (Real.rpow_pos_of_pos (by linarith) _).ne'
  unfold sizeRatio
  field_simp

theorem SizeTheta.ratio_bounds {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) :
    ∃ c1 c2 : ℝ, 0 < c1 ∧ 0 < c2 ∧ ∀ N : ℝ, 1 ≤ N →
      c1 ≤ sizeRatio A r n e N ∧ sizeRatio A r n e N ≤ c2 := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  refine ⟨c1, c2, hc1, hc2, fun N hN => ?_⟩
  have hp : 0 < N ^ val A r e := Real.rpow_pos_of_pos (by linarith) _
  obtain ⟨h1, h2⟩ := h N hN
  unfold sizeRatio
  exact ⟨by rw [le_div_iff₀ hp]; exact h1, by rw [div_le_iff₀ hp]; exact h2⟩

theorem SizeTheta.ratio_pos {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) {N : ℝ} (hN : 1 ≤ N) :
    0 < sizeRatio A r n e N := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := h.ratio_bounds
  exact lt_of_lt_of_le hc1 (hb N hN).1


/-! ### Why the exact law cannot be used

    An integer-valued function equal to c N^v on [1, ∞) does not exist for v > 0: c N^v is continuous and strictly
    increasing, so it takes a value strictly between two consecutive integers. Every statement that asked for such a
    size (before this file) was vacuous on the rays on which the size grows. -/

/-- No count n : ℝ → ℕ equals c N^v on [1, ∞) for c > 0, v > 0. -/
theorem exact_size_law_unsat (c v : ℝ) (hc : 0 < c) (hv : 0 < v) :
    ¬ ∃ n : ℝ → ℕ, ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = c * N ^ v := by
  rintro ⟨n, hn⟩
  -- f(N) = c N^v is continuous and strictly increasing on [1, 2]; by the intermediate value theorem it takes the
  -- value c + δ (0 < δ < 1) at some N, so n N - n 1 = δ would be an integer strictly between 0 and 1
  have hcont : ContinuousOn (fun N : ℝ => c * N ^ v) (Set.Icc 1 (2 : ℝ)) :=
    (continuousOn_const.mul ((continuousOn_id.rpow_const fun x hx => Or.inl (by simp only [id]; linarith [hx.1]))))
  have h1 : c * (1:ℝ) ^ v = c := by simp
  have h2 : c < c * (2:ℝ) ^ v := by
    have : (1:ℝ) < 2 ^ v := Real.one_lt_rpow (by norm_num) hv
    nlinarith
  -- the value y = c + δ, δ = min(c 2^v − c, 1)/2, lies in (c, c 2^v] and differs from c by less than 1
  obtain ⟨N, hN, hy⟩ : ∃ N ∈ Set.Icc (1:ℝ) 2, c * N ^ v = c + (min (c * 2 ^ v - c) 1) / 2 := by
    have := intermediate_value_Icc (by norm_num : (1:ℝ) ≤ 2) hcont
    have hm : c + (min (c * 2 ^ v - c) 1) / 2 ∈ Set.Icc (c * (1:ℝ) ^ v) (c * (2:ℝ) ^ v) := by
      rw [h1]
      have hm1 := min_le_left (c * 2 ^ v - c) 1
      have hm2 := lt_min (sub_pos.2 h2) one_pos
      constructor <;> linarith
    obtain ⟨N, hN, hNy⟩ := this hm
    exact ⟨N, hN, by simpa using hNy⟩
  have e1 := hn 1 le_rfl
  have e2 := hn N hN.1
  simp at e1
  -- n 1 = c, n N = c + δ with 0 < δ < 1 : naturals differing by less than 1 and more than 0, impossible
  have hδ0 : 0 < min (c * 2 ^ v - c) 1 / 2 := by
    have := lt_min (sub_pos.2 h2) one_pos; linarith
  have hδ1 : min (c * 2 ^ v - c) 1 / 2 < 1 := by
    have := min_le_right (c * 2 ^ v - c) 1; linarith
  have : (n 1 : ℝ) < n N := by rw [e1, e2, hy]; linarith
  have h3 : n 1 < n N := by exact_mod_cast this
  have h4 : (n 1 : ℝ) + 1 ≤ n N := by exact_mod_cast h3
  rw [e1, e2, hy] at h4
  linarith

end TensorEngine.Rules
