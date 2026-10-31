/- Deterministic consequences of `StableLipAt`: pseudo-Lipschitz at m0, polynomial growth, and the two mean-square
   estimates against a frozen row array B (executed rows A, moments m): `ms_stableLip_le` for degree 0 (inputs) and
   `avg_stableLip_le` for degree 1 (moments). Every probabilistic input is then an average of the frozen rows. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.ProgramsAS.StableDefs

open Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open TensorEngine.Programs

variable {q : ℕ} {a k : ℕ} {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {m0 : Fin a → ℝ}

/-- h(m0; ·) is pseudo-Lipschitz of degree q + p. -/
theorem StableLipAt.pl (hh : StableLipAt q h m0) : ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (h m0) L p := by
  obtain ⟨r, L, p, hr, hb⟩ := hh
  refine ⟨2 * |L|, q + p, fun u u' => ?_⟩
  have h1 := hb m0 u u' (by simp [hr.le])
  simp only [sub_self, norm_zero, zero_add] at h1
  have hX : 1 ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u, norm_nonneg u']
  have hw : (1 + ‖u'‖) ^ p ≤ (1 + ‖u‖ + ‖u'‖) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg u]) p
  have hw1 : 1 ≤ (1 + ‖u‖ + ‖u'‖) ^ p := one_le_pow₀ hX
  have hδ := norm_nonneg (u - u')
  have hmin : min 1 ‖u - u'‖ ≤ ‖u - u'‖ := min_le_right _ _
  have hin : ‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 ‖u - u'‖ ≤ 2 * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by
    have : (1 + ‖u'‖) ^ p * min 1 ‖u - u'‖ ≤ (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ :=
      mul_le_mul hw hmin (le_min zero_le_one hδ) (by positivity)
    nlinarith
  have hQ : 0 ≤ (1 + ‖u‖ + ‖u'‖) ^ q := by positivity
  calc |h m0 u - h m0 u'| ≤ L * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 ‖u - u'‖) := h1
    _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 ‖u - u'‖) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) hQ)
          (by positivity)
    _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ q * (2 * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖) :=
        mul_le_mul_of_nonneg_left hin (by positivity)
    _ = 2 * |L| * (1 + ‖u‖ + ‖u'‖) ^ (q + p) * ‖u - u'‖ := by ring

/-- Growth of degree q + 1 near m0. -/
theorem StableLipAt.growth (hh : StableLipAt q h m0) :
    ∃ (r G : ℝ), 0 < r ∧ ∀ (m : Fin a → ℝ) (u : Fin k → ℝ), ‖m - m0‖ ≤ r →
      |h m u| ≤ G * (1 + ‖u‖) ^ (q + 1) := by
  obtain ⟨r, L, p, hr, hb⟩ := hh
  refine ⟨r, |L| + |h m0 0|, hr, fun m u hm => ?_⟩
  have h1 := hb m u 0 hm
  simp only [add_zero, norm_zero, sub_zero, one_pow, one_mul] at h1
  have hu := norm_nonneg u
  have hmin : min 1 (‖m - m0‖ + ‖u‖) ≤ 1 := min_le_left _ _
  have hmin0 : 0 ≤ min 1 (‖m - m0‖ + ‖u‖) := le_min zero_le_one (by positivity)
  have hP : 1 ≤ (1 + ‖u‖) ^ (q + 1) := one_le_pow₀ (by linarith)
  have hQ : 0 ≤ (1 + ‖u‖) ^ q := by positivity
  have h2 : |h m u - h m0 0| ≤ |L| * (1 + ‖u‖) ^ (q + 1) := by
    calc |h m u - h m0 0| ≤ L * (1 + ‖u‖) ^ q * (‖u‖ + min 1 (‖m - m0‖ + ‖u‖)) := h1
      _ ≤ |L| * (1 + ‖u‖) ^ q * (1 + ‖u‖) :=
          mul_le_mul (mul_le_mul_of_nonneg_right (le_abs_self L) hQ) (by linarith) (by positivity)
            (by positivity)
      _ = |L| * (1 + ‖u‖) ^ (q + 1) := by ring
  have h3 := abs_sub_abs_le_abs_sub (h m u) (h m0 0)
  nlinarith [abs_nonneg (h m0 0)]

/-! ### Mean-square estimates -/

/-- (δ + w min(1, Δ + δ))² ≤ 2δ² + 2w²(Δ + δ). -/
private lemma err_sq_le {δ w Δ : ℝ} (hδ : 0 ≤ δ) (hΔ : 0 ≤ Δ) :
    (δ + w * min 1 (Δ + δ)) ^ 2 ≤ 2 * δ ^ 2 + 2 * w ^ 2 * (Δ + δ) := by
  have h0 : 0 ≤ min 1 (Δ + δ) := le_min zero_le_one (by linarith)
  have h1 : min 1 (Δ + δ) ≤ 1 := min_le_left _ _
  have h2 : min 1 (Δ + δ) ≤ Δ + δ := min_le_right _ _
  have h3 : min 1 (Δ + δ) ^ 2 ≤ Δ + δ := by nlinarith
  have h4 : w ^ 2 * min 1 (Δ + δ) ^ 2 ≤ w ^ 2 * (Δ + δ) := mul_le_mul_of_nonneg_left h3 (sq_nonneg w)
  nlinarith [sq_nonneg (δ - w * min 1 (Δ + δ))]

/-- The averaged squared error profile is controlled by the frozen rows' weight averages. -/
private lemma avg_err_sq_le {n : ℕ} (p : ℕ) (Δ : ℝ) (hΔ : 0 ≤ Δ) (A B : Fin n → Fin k → ℝ) :
    (∑ i, (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (Δ + ‖A i - B i‖)) ^ 2) / n
      ≤ 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n + Δ * ((∑ i, (1 + ‖B i‖) ^ (2 * p)) / n)
        + √((∑ i, (1 + ‖B i‖) ^ (4 * p)) / n) * √((∑ i, ‖A i - B i‖ ^ 2) / n)) := by
  have hcs := Stab.avg_mul_sq_le (fun i => (1 + ‖B i‖) ^ (2 * p)) (fun i => ‖A i - B i‖)
  have e4 : ∀ i, ((1 + ‖B i‖) ^ (2 * p)) ^ 2 = (1 + ‖B i‖) ^ (4 * p) := fun i => by
    rw [← pow_mul]
    ring_nf
  simp only [Stab.ms, e4] at hcs
  have hW4 : 0 ≤ (∑ i, (1 + ‖B i‖) ^ (4 * p)) / n := by positivity
  have hcross : (∑ i, (1 + ‖B i‖) ^ (2 * p) * ‖A i - B i‖) / n
      ≤ √((∑ i, (1 + ‖B i‖) ^ (4 * p)) / n) * √((∑ i, ‖A i - B i‖ ^ 2) / n) := by
    rw [← Real.sqrt_mul hW4]
    exact (le_abs_self _).trans (Real.abs_le_sqrt hcs)
  have hpt : ∀ i, (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (Δ + ‖A i - B i‖)) ^ 2
      ≤ 2 * ‖A i - B i‖ ^ 2 + 2 * Δ * (1 + ‖B i‖) ^ (2 * p) + 2 * ((1 + ‖B i‖) ^ (2 * p) * ‖A i - B i‖) := by
    intro i
    have := err_sq_le (w := (1 + ‖B i‖) ^ p) (norm_nonneg (A i - B i)) hΔ
    have e2 : ((1 + ‖B i‖) ^ p) ^ 2 = (1 + ‖B i‖) ^ (2 * p) := by
      rw [← pow_mul]
      ring_nf
    rw [e2] at this
    linarith
  calc (∑ i, (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (Δ + ‖A i - B i‖)) ^ 2) / (n : ℝ)
      ≤ (∑ i, (2 * ‖A i - B i‖ ^ 2 + 2 * Δ * (1 + ‖B i‖) ^ (2 * p)
          + 2 * ((1 + ‖B i‖) ^ (2 * p) * ‖A i - B i‖))) / (n : ℝ) :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)
    _ = 2 * ((∑ i, ‖A i - B i‖ ^ 2) / (n : ℝ)) + 2 * Δ * ((∑ i, (1 + ‖B i‖) ^ (2 * p)) / (n : ℝ))
          + 2 * ((∑ i, (1 + ‖B i‖) ^ (2 * p) * ‖A i - B i‖) / (n : ℝ)) := by
        simp only [sum_add_distrib, ← mul_sum, add_div, mul_div_assoc]
    _ ≤ _ := by nlinarith

/-- Degree 0 (inputs): ms(h(m; A) − h(m0; B)) ≤ 2L²(D + ‖m − m0‖ W₂ + √W₄ √D), with D the mean squared row distance
    and W_j the frozen rows' averages of (1 + ‖B_i‖)^(jp). -/
theorem ms_stableLip_le {r L : ℝ} {p : ℕ} (hh : StableLipBnd 0 h m0 r L p) {n : ℕ} (A B : Fin n → Fin k → ℝ)
    {m : Fin a → ℝ} (hm : ‖m - m0‖ ≤ r) :
    Stab.ms (fun i => h m (A i) - h m0 (B i))
      ≤ 2 * L ^ 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n + ‖m - m0‖ * ((∑ i, (1 + ‖B i‖) ^ (2 * p)) / n)
        + √((∑ i, (1 + ‖B i‖) ^ (4 * p)) / n) * √((∑ i, ‖A i - B i‖ ^ 2) / n)) := by
  have hE := avg_err_sq_le p ‖m - m0‖ (norm_nonneg _) A B
  have hpt : ∀ i, (h m (A i) - h m0 (B i)) ^ 2
      ≤ L ^ 2 * (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (‖m - m0‖ + ‖A i - B i‖)) ^ 2 := by
    intro i
    have := hh m (A i) (B i) hm
    simp only [pow_zero, mul_one] at this
    calc (h m (A i) - h m0 (B i)) ^ 2 = |h m (A i) - h m0 (B i)| ^ 2 := (sq_abs _).symm
      _ ≤ (L * (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (‖m - m0‖ + ‖A i - B i‖))) ^ 2 :=
          pow_le_pow_left₀ (abs_nonneg _) this 2
      _ = _ := by ring
  calc Stab.ms (fun i => h m (A i) - h m0 (B i))
      ≤ (∑ i, L ^ 2 * (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (‖m - m0‖ + ‖A i - B i‖)) ^ 2) / (n : ℝ) :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)
    _ = L ^ 2 * ((∑ i, (‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (‖m - m0‖ + ‖A i - B i‖)) ^ 2) / (n : ℝ)) := by
        rw [← mul_sum, mul_div_assoc]
    _ ≤ L ^ 2 * (2 * _) := mul_le_mul_of_nonneg_left hE (sq_nonneg L)
    _ = _ := by ring

/-- Degree 1 (moments): the averages of h(m; A) and h(m0; B) differ by at most
    L²·3(1 + 2D + 3S)·2(D + ‖m − m0‖ W₂ + √W₄ √D), S the mean squared norm of B. -/
theorem avg_stableLip_le {r L : ℝ} {p : ℕ} (hh : StableLipBnd 1 h m0 r L p) {n : ℕ} (A B : Fin n → Fin k → ℝ)
    {m : Fin a → ℝ} (hm : ‖m - m0‖ ≤ r) :
    ((∑ i, h m (A i)) / n - (∑ i, h m0 (B i)) / n) ^ 2
      ≤ L ^ 2 * (3 * (1 + 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n) + 3 * ((∑ i, ‖B i‖ ^ 2) / n)))
        * (2 * ((∑ i, ‖A i - B i‖ ^ 2) / n + ‖m - m0‖ * ((∑ i, (1 + ‖B i‖) ^ (2 * p)) / n)
          + √((∑ i, (1 + ‖B i‖) ^ (4 * p)) / n) * √((∑ i, ‖A i - B i‖ ^ 2) / n))) := by
  have hΔ := norm_nonneg (m - m0)
  have hE := avg_err_sq_le p ‖m - m0‖ hΔ A B
  have hA0 : ∀ i, 0 ≤ ‖A i‖ := fun i => norm_nonneg _
  have hB0 : ∀ i, 0 ≤ ‖B i‖ := fun i => norm_nonneg _
  have hd0 : ∀ i, 0 ≤ ‖A i - B i‖ := fun i => norm_nonneg _
  set a : Fin n → ℝ := fun i => 1 + ‖A i‖ + ‖B i‖ with ha
  set e : Fin n → ℝ := fun i => ‖A i - B i‖ + (1 + ‖B i‖) ^ p * min 1 (‖m - m0‖ + ‖A i - B i‖) with he
  have ha0 : ∀ i, 0 ≤ a i := fun i => by simp only [ha]; linarith [hA0 i, hB0 i]
  have he0 : ∀ i, 0 ≤ e i := fun i => by
    have := le_min zero_le_one (add_nonneg hΔ (hd0 i))
    simp only [he]
    have : 0 ≤ (1 + ‖B i‖) ^ p * min 1 (‖m - m0‖ + ‖A i - B i‖) := by positivity
    linarith [hd0 i]
  have hpt : ∀ i, |h m (A i) - h m0 (B i)| ≤ |L| * (a i * e i) := fun i => by
    have h1 := hh m (A i) (B i) hm
    rw [pow_one] at h1
    calc |h m (A i) - h m0 (B i)| ≤ L * a i * e i := h1
      _ ≤ |L| * a i * e i := mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_right (le_abs_self L) (ha0 i)) (he0 i)
      _ = |L| * (a i * e i) := by ring
  have hma : (∑ i, a i ^ 2) / (n : ℝ)
      ≤ 3 * (1 + 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n) + 3 * ((∑ i, ‖B i‖ ^ 2) / n)) := by
    have hpa : ∀ i, a i ^ 2 ≤ 3 * (1 + 2 * ‖A i - B i‖ ^ 2 + 3 * ‖B i‖ ^ 2) := fun i => by
      have h1 : ‖A i‖ ≤ ‖B i‖ + ‖A i - B i‖ := by linarith [norm_sub_norm_le (A i) (B i)]
      have h2 : ‖A i‖ ^ 2 ≤ (‖B i‖ + ‖A i - B i‖) ^ 2 := pow_le_pow_left₀ (hA0 i) h1 2
      simp only [ha]
      nlinarith [sq_nonneg (1 - ‖A i‖), sq_nonneg (1 - ‖B i‖), sq_nonneg (‖A i‖ - ‖B i‖),
        sq_nonneg (‖B i‖ - ‖A i - B i‖)]
    calc (∑ i, a i ^ 2) / (n : ℝ) ≤ (∑ i, 3 * (1 + 2 * ‖A i - B i‖ ^ 2 + 3 * ‖B i‖ ^ 2)) / (n : ℝ) :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpa i) (Nat.cast_nonneg n)
      _ = 3 * ((n : ℝ) / n + 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n) + 3 * ((∑ i, ‖B i‖ ^ 2) / n)) := by
          simp only [sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
            add_div, mul_div_assoc]
      _ ≤ _ := by linarith [div_self_le_one (n : ℝ)]
  have hsum : |(∑ i, h m (A i)) / n - (∑ i, h m0 (B i)) / n| ≤ |L| * ((∑ i, a i * e i) / n) := by
    rw [← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast, mul_div_assoc', mul_sum]
    exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => hpt i))
      (Nat.cast_nonneg n)
  have hcs := Stab.avg_mul_sq_le a e
  have hms : Stab.ms e ≤ 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n + ‖m - m0‖ * ((∑ i, (1 + ‖B i‖) ^ (2 * p)) / n)
      + √((∑ i, (1 + ‖B i‖) ^ (4 * p)) / n) * √((∑ i, ‖A i - B i‖ ^ 2) / n)) := hE
  calc ((∑ i, h m (A i)) / n - (∑ i, h m0 (B i)) / n) ^ 2
      = |(∑ i, h m (A i)) / n - (∑ i, h m0 (B i)) / n| ^ 2 := (sq_abs _).symm
    _ ≤ (|L| * ((∑ i, a i * e i) / n)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hsum 2
    _ = L ^ 2 * ((∑ i, a i * e i) / n) ^ 2 := by rw [mul_pow, sq_abs]
    _ ≤ L ^ 2 * (Stab.ms a * Stab.ms e) := mul_le_mul_of_nonneg_left hcs (sq_nonneg L)
    _ ≤ L ^ 2 * (3 * (1 + 2 * ((∑ i, ‖A i - B i‖ ^ 2) / n) + 3 * ((∑ i, ‖B i‖ ^ 2) / n))
          * (2 * ((∑ i, ‖A i - B i‖ ^ 2) / n + ‖m - m0‖ * ((∑ i, (1 + ‖B i‖) ^ (2 * p)) / n)
            + √((∑ i, (1 + ‖B i‖) ^ (4 * p)) / n) * √((∑ i, ‖A i - B i‖ ^ 2) / n)))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul hma hms (Stab.ms_nonneg e)
          (by positivity)) (sq_nonneg L)
    _ = _ := by ring

/-- The mean squared row distance is at most the sum of the columns' mean squares. -/
theorem avgNormSq_le_sum_ms {n : ℕ} (A B : Fin n → Fin k → ℝ) :
    (∑ i, ‖A i - B i‖ ^ 2) / n ≤ ∑ s, Stab.ms (fun i => A i s - B i s) := by
  have : ∑ i, ‖A i - B i‖ ^ 2 ≤ ∑ i, ∑ s, (A i s - B i s) ^ 2 :=
    sum_le_sum fun i _ => Stab.norm_sq_le_sum_sq (A i - B i)
  simp only [Stab.ms]
  rw [← sum_div, sum_comm]
  exact div_le_div_of_nonneg_right this (Nat.cast_nonneg n)

end TensorEngine.ProgramsAS
