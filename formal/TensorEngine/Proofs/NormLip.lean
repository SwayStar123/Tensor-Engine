/- The change of the executed RMS norm (`Ops.rmsnorm`, ε ≥ 0 inside the square root) under an input change d:
   ms(N(x + d) - N(x)) ≤ 4 ms(d) / (ms(x) + ε) (the relative change, through the norm's Lipschitz bound on the
   sphere), and ≤ 2 (ms N(x+d) + ms N(x)) ≤ 4 (saturated). Elementary (Cauchy–Schwarz and the triangle inequality for
   √(ms + ε)); no claim of another area states it, so it is proved here. These are the two readings the model's norm
   delta takes (`delta`, kind norm: relative unless above the saturated bound). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Norm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Finset

/-- Cauchy–Schwarz for mean squares: (Σ x y / n)² ≤ ms x ms y. -/
theorem dot_div_sq_le (n : ℕ) (x y : Fin n → ℝ) :
    ((∑ i, x i * y i) / n) ^ 2 ≤ Ops.meanSquare n x * Ops.meanSquare n y := by
  rw [Ops.meanSquare_eq, Ops.meanSquare_eq, div_pow, div_mul_div_comm, ← pow_two]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-- ms(x + y) = ms x + ms y + 2 Σ x y / n. -/
theorem ms_add_eq (n : ℕ) (x y : Fin n → ℝ) :
    Ops.meanSquare n (fun i => x i + y i)
      = Ops.meanSquare n x + Ops.meanSquare n y + 2 * ((∑ i, x i * y i) / n) := by
  simp only [Ops.meanSquare_eq]
  rw [← add_div, mul_div_assoc', ← add_div]
  congr 1
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The triangle inequality for √(ms + ε): √(ms(x + y) + ε) ≤ √(ms x) + √(ms y + ε). -/
theorem sqrt_ms_add_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x y : Fin n → ℝ) :
    Real.sqrt (Ops.meanSquare n (fun i => x i + y i) + eps)
      ≤ Real.sqrt (Ops.meanSquare n x) + Real.sqrt (Ops.meanSquare n y + eps) := by
  have hx := Ops.meanSquare_nonneg n x
  have hy := Ops.meanSquare_nonneg n y
  set C := (∑ i, x i * y i) / n
  have hC : C ≤ Real.sqrt (Ops.meanSquare n x) * Real.sqrt (Ops.meanSquare n y + eps) := by
    have h1 : C ≤ Real.sqrt (C ^ 2) := by rw [Real.sqrt_sq_eq_abs]; exact le_abs_self C
    have h2 : Real.sqrt (C ^ 2) ≤ Real.sqrt (Ops.meanSquare n x * Ops.meanSquare n y) :=
      Real.sqrt_le_sqrt (dot_div_sq_le n x y)
    rw [Real.sqrt_mul hx] at h2
    exact h1.trans (h2.trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (by linarith)) (Real.sqrt_nonneg _)))
  rw [Real.sqrt_le_iff]
  refine ⟨by positivity, ?_⟩
  rw [ms_add_eq, add_sq, Real.sq_sqrt hx, Real.sq_sqrt (by linarith)]
  linarith

theorem ms_sub_comm (n : ℕ) (u v : Fin n → ℝ) :
    Ops.meanSquare n (fun i => u i - v i) = Ops.meanSquare n (fun i => v i - u i) := by
  simp only [Ops.meanSquare_eq]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- |√(ms u + ε) - √(ms v + ε)|² ≤ ms(u - v). -/
theorem sqrt_ms_diff_sq_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ) :
    (Real.sqrt (Ops.meanSquare n u + eps) - Real.sqrt (Ops.meanSquare n v + eps)) ^ 2
      ≤ Ops.meanSquare n (fun i => u i - v i) := by
  have h1 := sqrt_ms_add_le n eps heps (fun i => u i - v i) v
  have h2 := sqrt_ms_add_le n eps heps (fun i => v i - u i) u
  simp only [sub_add_cancel] at h1 h2
  rw [← ms_sub_comm] at h2
  have hD := Real.sqrt_nonneg (Ops.meanSquare n (fun i => u i - v i))
  have habs : |Real.sqrt (Ops.meanSquare n u + eps) - Real.sqrt (Ops.meanSquare n v + eps)|
      ≤ Real.sqrt (Ops.meanSquare n (fun i => u i - v i)) := abs_sub_le_iff.2 ⟨by linarith, by linarith⟩
  calc _ = |Real.sqrt (Ops.meanSquare n u + eps) - Real.sqrt (Ops.meanSquare n v + eps)| ^ 2 := (sq_abs _).symm
    _ ≤ Real.sqrt (Ops.meanSquare n (fun i => u i - v i)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) habs 2
    _ = _ := Real.sq_sqrt (Ops.meanSquare_nonneg _ _)

/-- Relative change in the totalised real model, with only the base divisor positive. -/
theorem rmsnorm_change_le_total (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ)
    (hv : 0 < Ops.meanSquare n v + eps) :
    Ops.meanSquare n (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i)
      ≤ 4 * Ops.meanSquare n (fun i => u i - v i) / (Ops.meanSquare n v + eps) := by
  set a := Real.sqrt (Ops.meanSquare n u + eps)
  set b := Real.sqrt (Ops.meanSquare n v + eps)
  have hb : 0 < b := Real.sqrt_pos.2 hv
  have hb2 : b ^ 2 = Ops.meanSquare n v + eps := Real.sq_sqrt hv.le
  have hu0 := Ops.meanSquare_nonneg n u
  have hD0 := Ops.meanSquare_nonneg n (fun i => u i - v i)
  have hdiff := sqrt_ms_diff_sq_le n eps heps u v
  rcases (Real.sqrt_nonneg (Ops.meanSquare n u + eps)).lt_or_eq with ha | ha
  · -- a > 0: split the entry as (u - v)/b + u (b - a)/(a b)
    have ha2 : a ^ 2 = Ops.meanSquare n u + eps := Real.sq_sqrt (by positivity)
    have ha0 : a ≠ 0 := ha.ne'
    have hb0 : b ≠ 0 := hb.ne'
    have hent : ∀ i, (Ops.rmsnorm eps u i - Ops.rmsnorm eps v i) ^ 2
        ≤ 2 * ((u i - v i) / b) ^ 2 + 2 * (u i ^ 2 * ((b - a) / (a * b)) ^ 2) := by
      intro i
      rw [Ops.rmsnorm_apply, Ops.rmsnorm_apply]
      have e : u i / a - v i / b = (u i - v i) / b + u i * ((b - a) / (a * b)) := by
        field_simp [ha0, hb0] <;> ring
      rw [e]
      nlinarith [sq_nonneg ((u i - v i) / b - u i * ((b - a) / (a * b)))]
    have hsum : Ops.meanSquare n (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i)
        ≤ 2 * (Ops.meanSquare n (fun i => u i - v i) / b ^ 2)
          + 2 * (Ops.meanSquare n u * ((b - a) / (a * b)) ^ 2) := by
      simp only [Ops.meanSquare_eq]
      have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
      calc (∑ i, (Ops.rmsnorm eps u i - Ops.rmsnorm eps v i) ^ 2) / n
          ≤ (∑ i, (2 * ((u i - v i) / b) ^ 2 + 2 * (u i ^ 2 * ((b - a) / (a * b)) ^ 2))) / n :=
            div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hent i) hn
        _ = _ := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_mul]
            simp only [div_pow, ← Finset.sum_div]
            ring
    have hfac : Ops.meanSquare n u * ((b - a) / (a * b)) ^ 2 ≤ Ops.meanSquare n (fun i => u i - v i) / b ^ 2 := by
      rw [div_pow, mul_pow, ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
      have h1 : Ops.meanSquare n u ≤ a ^ 2 := by rw [ha2]; linarith
      have hba := hdiff
      rw [show (a - b) ^ 2 = (b - a) ^ 2 by ring] at hba
      calc Ops.meanSquare n u * (b - a) ^ 2 * b ^ 2 ≤ a ^ 2 * (b - a) ^ 2 * b ^ 2 := by
            apply mul_le_mul_of_nonneg_right _ (by positivity)
            exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
        _ ≤ a ^ 2 * Ops.meanSquare n (fun i => u i - v i) * b ^ 2 := by
            apply mul_le_mul_of_nonneg_right _ (by positivity)
            exact mul_le_mul_of_nonneg_left hba (sq_nonneg _)
        _ = Ops.meanSquare n (fun i => u i - v i) * (a ^ 2 * b ^ 2) := by ring
    rw [← hb2]
    calc _ ≤ _ := hsum
      _ ≤ 2 * (Ops.meanSquare n (fun i => u i - v i) / b ^ 2)
          + 2 * (Ops.meanSquare n (fun i => u i - v i) / b ^ 2) := by linarith
      _ = _ := by ring
  · -- a = 0: then ms u + ε = 0, so u = 0 (ms u = 0, ε = 0) and N(u) = 0
    have hz : Ops.meanSquare n u + eps = 0 := by
      have := Real.sqrt_eq_zero'.1 ha.symm
      linarith
    have hmu : Ops.meanSquare n u = 0 := by linarith
    have heps0 : eps = 0 := by linarith
    have hu : ∀ i, u i = 0 := by
      intro i
      rcases Nat.eq_zero_or_pos n with h0 | h0
      · exact absurd i.2 (by omega)
      · rw [Ops.meanSquare_eq, div_eq_zero_iff] at hmu
        rcases hmu with hmu | hmu
        · exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1
            ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (u j)).1 hmu i (Finset.mem_univ i))
        · exact absurd hmu (by exact_mod_cast h0.ne')
    have hNu : ∀ i, Ops.rmsnorm eps u i = 0 := by
      intro i; rw [Ops.rmsnorm_apply, hu i, zero_div]
    have e1 : (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i) = fun i => -Ops.rmsnorm eps v i := by
      funext i; rw [hNu i, zero_sub]
    have e2 : (fun i => u i - v i) = fun i => -v i := by funext i; rw [hu i, zero_sub]
    rw [e1, e2]
    have hN := (rms_norm_output_identity_holds n eps 1 v heps hv).1
    have hgn : Ops.rmsnormGain eps (fun _ => (1 : ℝ)) v = Ops.rmsnorm eps v := by
      funext i; simp [Ops.rmsnormGain]
    rw [hgn, one_pow, one_mul] at hN
    have en : ∀ w : Fin n → ℝ, Ops.meanSquare n (fun i => -w i) = Ops.meanSquare n w := by
      intro w; simp [Ops.meanSquare_eq]
    rw [en, en, hN]
    have hv0 := Ops.meanSquare_nonneg n v
    rw [div_le_div_iff_of_pos_right hv]
    linarith

/-- For ε ≥ 0 and positive endpoint divisors, the executed RMS change has ms ≤ 4 ms(u - v) / (ms v + ε).
    At zero ε either endpoint can become singular. Nonzero orthogonal endpoints give a nonzero change. -/
theorem rmsnorm_change_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ)
    (_hu : 0 < Ops.meanSquare n u + eps) (hv : 0 < Ops.meanSquare n v + eps) :
    Ops.meanSquare n (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i)
      ≤ 4 * Ops.meanSquare n (fun i => u i - v i) / (Ops.meanSquare n v + eps) :=
  rmsnorm_change_le_total n eps heps u v hv

/-- The squared RMS change of one real RMS-normalised group is at most the squared input change divided by the
    product of its endpoint divisors. Epsilon is nonnegative and both divisors must be positive, which can fail
    for a zero group at init or after a step when epsilon is zero. Nonzero orthogonal endpoints of equal RMS attain
    the bound even with positive epsilon. -/
theorem rmsnorm_change_le_endpoint_product (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ)
    (hu : 0 < Ops.meanSquare n u + eps) (hv : 0 < Ops.meanSquare n v + eps) :
    Ops.meanSquare n (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i)
      ≤ Ops.meanSquare n (fun i => u i - v i)
        / (Real.sqrt (Ops.meanSquare n u + eps) * Real.sqrt (Ops.meanSquare n v + eps)) := by
  set a := Real.sqrt (Ops.meanSquare n u + eps) with ha
  set b := Real.sqrt (Ops.meanSquare n v + eps) with hb
  have ha0 : 0 < a := Real.sqrt_pos.2 hu
  have hb0 : 0 < b := Real.sqrt_pos.2 hv
  have ha2 : a ^ 2 = Ops.meanSquare n u + eps := Real.sq_sqrt hu.le
  have hb2 : b ^ 2 = Ops.meanSquare n v + eps := Real.sq_sqrt hv.le
  have hu' : Ops.meanSquare n u = a ^ 2 - eps := by linarith only [ha2]
  have hv' : Ops.meanSquare n v = b ^ 2 - eps := by linarith only [hb2]
  have ms_sub (x y : Fin n → ℝ) :
      Ops.meanSquare n (fun i => x i - y i) =
        Ops.meanSquare n x + Ops.meanSquare n y - 2 * ((∑ i, x i * y i) / n) := by
    simpa [sub_eq_add_neg, Ops.meanSquare_eq, neg_sq, mul_neg, Finset.sum_neg_distrib, neg_div]
      using ms_add_eq n x (fun i => -y i)
  have ms_div (x : Fin n → ℝ) (d : ℝ) :
      Ops.meanSquare n (fun i => x i / d) = Ops.meanSquare n x / d ^ 2 := by
    simp only [Ops.meanSquare_eq, div_pow, ← Finset.sum_div]
    ring
  set c : ℝ := (∑ i, u i * v i) / n
  have hdot : (∑ i, u i / a * (v i / b)) / n = c / (a * b) := by
    dsimp [c]
    simp only [div_mul_div_comm, ← Finset.sum_div]
    ring
  simp only [Ops.rmsnorm_apply, ← ha, ← hb]
  simp only [ms_sub, ms_div, hdot, hu', hv']
  change _ ≤ (a ^ 2 - eps + (b ^ 2 - eps) - 2 * c) / (a * b)
  apply (le_div_iff₀ (mul_pos ha0 hb0)).2
  calc
    ((a ^ 2 - eps) / a ^ 2 + (b ^ 2 - eps) / b ^ 2 - 2 * (c / (a * b))) * (a * b) =
        a ^ 2 - eps + (b ^ 2 - eps) - 2 * c - (a - b) ^ 2 - eps * ((a - b) ^ 2 / (a * b)) := by
      field_simp [ha0.ne', hb0.ne'] <;> ring
    _ ≤ _ := by
      have h : 0 ≤ eps * ((a - b) ^ 2 / (a * b)) := by positivity
      linarith only [h, sq_nonneg (a - b)]

/-- The normalized residual's squared RMS change per group is bounded by the three executed mix-change terms
    together, divided by the product of the endpoint divisors. The divisors can vanish at init or after a step
    at zero epsilon. Moving the step from zero to one at unit factor between fixed orthogonal inputs of equal,
    nonzero RMS attains the bound. -/
theorem normResidual_change_le (n : ℕ) (eps factor : ℝ) (heps : 0 ≤ eps)
    (s₀ s₁ x₀ x₁ b₀ b₁ : Fin n → ℝ)
    (h₀ : 0 < Ops.meanSquare n (Ops.normResidualMix factor s₀ x₀ b₀) + eps)
    (h₁ : 0 < Ops.meanSquare n (Ops.normResidualMix factor s₁ x₁ b₁) + eps) :
    Ops.meanSquare n (fun i => Ops.normResidual eps factor s₁ x₁ b₁ i - Ops.normResidual eps factor s₀ x₀ b₀ i)
      ≤ Ops.meanSquare n (fun i => (1 - factor * s₀ i) * (x₁ i - x₀ i)
          + factor * s₀ i * (b₁ i - b₀ i) + factor * (s₁ i - s₀ i) * (b₁ i - x₁ i))
        / (Real.sqrt (Ops.meanSquare n (Ops.normResidualMix factor s₁ x₁ b₁) + eps)
          * Real.sqrt (Ops.meanSquare n (Ops.normResidualMix factor s₀ x₀ b₀) + eps)) := by
  have hmix : (fun i => Ops.normResidualMix factor s₁ x₁ b₁ i - Ops.normResidualMix factor s₀ x₀ b₀ i)
      = fun i => (1 - factor * s₀ i) * (x₁ i - x₀ i)
          + factor * s₀ i * (b₁ i - b₀ i) + factor * (s₁ i - s₀ i) * (b₁ i - x₁ i) := by
    funext i
    simp only [Ops.normResidualMix]
    ring
  simpa only [Ops.normResidual, hmix] using
    rmsnorm_change_le_endpoint_product n eps heps
      (Ops.normResidualMix factor s₁ x₁ b₁) (Ops.normResidualMix factor s₀ x₀ b₀) h₁ h₀

end TensorEngine.Rules
