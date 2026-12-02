/- The RMS norm with a per-coordinate gain, deterministically (one realisation): its output's mean square is at most the
   gain bound squared, and its change when the input moves by dh and the gain by dG is at most
   2 γ² min(4 ms(dh) / xl, 4) + 2 a² (relative and saturated readings of the model's norm delta) whenever the input's
   mean square is at least xl > 0 (the base-point lower bound the trained theorems put on their event).

   The norm's Lipschitz lemmas (`dot_div_sq_le` … `rmsnorm_change_le`) are those of `Proofs/RuleCheck/NormLip.lean`,
   restated here so that the deterministic core of the trained attention theorems does not import the rule model (only
   `TensorEngine.Proofs.Norm`). -/
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.TrainedAttention.Det
import TensorEngine.Proofs.TrainedDeep.Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

theorem dot_div_sq_le (n : ℕ) (x y : Fin n → ℝ) :
    ((∑ i, x i * y i) / n) ^ 2 ≤ meanSquare n x * meanSquare n y := by
  rw [meanSquare_eq, meanSquare_eq, div_pow, div_mul_div_comm, ← pow_two]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

theorem ms_add_eq (n : ℕ) (x y : Fin n → ℝ) :
    meanSquare n (fun i => x i + y i) = meanSquare n x + meanSquare n y + 2 * ((∑ i, x i * y i) / n) := by
  simp only [meanSquare_eq]
  rw [← add_div, mul_div_assoc', ← add_div]
  congr 1
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem sqrt_ms_add_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x y : Fin n → ℝ) :
    Real.sqrt (meanSquare n (fun i => x i + y i) + eps)
      ≤ Real.sqrt (meanSquare n x) + Real.sqrt (meanSquare n y + eps) := by
  have hx := meanSquare_nonneg n x
  have hy := meanSquare_nonneg n y
  set C := (∑ i, x i * y i) / n
  have hC : C ≤ Real.sqrt (meanSquare n x) * Real.sqrt (meanSquare n y + eps) := by
    have h1 : C ≤ Real.sqrt (C ^ 2) := by rw [Real.sqrt_sq_eq_abs]; exact le_abs_self C
    have h2 : Real.sqrt (C ^ 2) ≤ Real.sqrt (meanSquare n x * meanSquare n y) :=
      Real.sqrt_le_sqrt (dot_div_sq_le n x y)
    rw [Real.sqrt_mul hx] at h2
    exact h1.trans (h2.trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (by linarith)) (Real.sqrt_nonneg _)))
  rw [Real.sqrt_le_iff]
  refine ⟨by positivity, ?_⟩
  rw [ms_add_eq, add_sq, Real.sq_sqrt hx, Real.sq_sqrt (by linarith)]
  linarith

theorem ms_sub_comm (n : ℕ) (u v : Fin n → ℝ) :
    meanSquare n (fun i => u i - v i) = meanSquare n (fun i => v i - u i) := by
  simp only [meanSquare_eq]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

theorem sqrt_ms_diff_sq_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ) :
    (Real.sqrt (meanSquare n u + eps) - Real.sqrt (meanSquare n v + eps)) ^ 2
      ≤ meanSquare n (fun i => u i - v i) := by
  have h1 := sqrt_ms_add_le n eps heps (fun i => u i - v i) v
  have h2 := sqrt_ms_add_le n eps heps (fun i => v i - u i) u
  simp only [sub_add_cancel] at h1 h2
  rw [← ms_sub_comm] at h2
  have hD := Real.sqrt_nonneg (meanSquare n (fun i => u i - v i))
  have habs : |Real.sqrt (meanSquare n u + eps) - Real.sqrt (meanSquare n v + eps)|
      ≤ Real.sqrt (meanSquare n (fun i => u i - v i)) := abs_sub_le_iff.2 ⟨by linarith, by linarith⟩
  calc _ = |Real.sqrt (meanSquare n u + eps) - Real.sqrt (meanSquare n v + eps)| ^ 2 := (sq_abs _).symm
    _ ≤ Real.sqrt (meanSquare n (fun i => u i - v i)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) habs 2
    _ = _ := Real.sq_sqrt (meanSquare_nonneg _ _)

/-- Relative change in the totalised real model, with only the base divisor positive. -/
theorem rmsnorm_change_le_total (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ)
    (hv : 0 < meanSquare n v + eps) :
    meanSquare n (fun i => rmsnorm eps u i - rmsnorm eps v i)
      ≤ 4 * meanSquare n (fun i => u i - v i) / (meanSquare n v + eps) := by
  set a := Real.sqrt (meanSquare n u + eps)
  set b := Real.sqrt (meanSquare n v + eps)
  have hb : 0 < b := Real.sqrt_pos.2 hv
  have hb2 : b ^ 2 = meanSquare n v + eps := Real.sq_sqrt hv.le
  have hu0 := meanSquare_nonneg n u
  have hD0 := meanSquare_nonneg n (fun i => u i - v i)
  have hdiff := sqrt_ms_diff_sq_le n eps heps u v
  rcases (Real.sqrt_nonneg (meanSquare n u + eps)).lt_or_eq with ha | ha
  · have ha2 : a ^ 2 = meanSquare n u + eps := Real.sq_sqrt (by positivity)
    have ha0 : a ≠ 0 := ha.ne'
    have hb0 : b ≠ 0 := hb.ne'
    have hent : ∀ i, (rmsnorm eps u i - rmsnorm eps v i) ^ 2
        ≤ 2 * ((u i - v i) / b) ^ 2 + 2 * (u i ^ 2 * ((b - a) / (a * b)) ^ 2) := by
      intro i
      rw [rmsnorm_apply, rmsnorm_apply]
      have e : u i / a - v i / b = (u i - v i) / b + u i * ((b - a) / (a * b)) := by field_simp; ring
      rw [e]
      nlinarith [sq_nonneg ((u i - v i) / b - u i * ((b - a) / (a * b)))]
    have hsum : meanSquare n (fun i => rmsnorm eps u i - rmsnorm eps v i)
        ≤ 2 * (meanSquare n (fun i => u i - v i) / b ^ 2) + 2 * (meanSquare n u * ((b - a) / (a * b)) ^ 2) := by
      simp only [meanSquare_eq]
      have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
      calc (∑ i, (rmsnorm eps u i - rmsnorm eps v i) ^ 2) / n
          ≤ (∑ i, (2 * ((u i - v i) / b) ^ 2 + 2 * (u i ^ 2 * ((b - a) / (a * b)) ^ 2))) / n :=
            div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hent i) hn
        _ = _ := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_mul]
            simp only [div_pow, ← Finset.sum_div]
            ring
    have hfac : meanSquare n u * ((b - a) / (a * b)) ^ 2 ≤ meanSquare n (fun i => u i - v i) / b ^ 2 := by
      rw [div_pow, mul_pow, ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
      have h1 : meanSquare n u ≤ a ^ 2 := by rw [ha2]; linarith
      have hba := hdiff
      rw [show (a - b) ^ 2 = (b - a) ^ 2 by ring] at hba
      calc meanSquare n u * (b - a) ^ 2 * b ^ 2 ≤ a ^ 2 * (b - a) ^ 2 * b ^ 2 := by
            apply mul_le_mul_of_nonneg_right _ (by positivity)
            exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
        _ ≤ a ^ 2 * meanSquare n (fun i => u i - v i) * b ^ 2 := by
            apply mul_le_mul_of_nonneg_right _ (by positivity)
            exact mul_le_mul_of_nonneg_left hba (sq_nonneg _)
        _ = meanSquare n (fun i => u i - v i) * (a ^ 2 * b ^ 2) := by ring
    rw [← hb2]
    calc _ ≤ _ := hsum
      _ ≤ 2 * (meanSquare n (fun i => u i - v i) / b ^ 2) + 2 * (meanSquare n (fun i => u i - v i) / b ^ 2) := by
          linarith
      _ = _ := by ring
  · have hz : meanSquare n u + eps = 0 := by
      have := Real.sqrt_eq_zero'.1 ha.symm
      linarith
    have hmu : meanSquare n u = 0 := by linarith
    have heps0 : eps = 0 := by linarith
    have hu : ∀ i, u i = 0 := by
      intro i
      rcases Nat.eq_zero_or_pos n with h0 | h0
      · exact absurd i.2 (by omega)
      · rw [meanSquare_eq, div_eq_zero_iff] at hmu
        rcases hmu with hmu | hmu
        · exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1
            ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (u j)).1 hmu i (Finset.mem_univ i))
        · exact absurd hmu (by exact_mod_cast h0.ne')
    have hNu : ∀ i, rmsnorm eps u i = 0 := by
      intro i; rw [rmsnorm_apply, hu i, zero_div]
    have e1 : (fun i => rmsnorm eps u i - rmsnorm eps v i) = fun i => -rmsnorm eps v i := by
      funext i; rw [hNu i, zero_sub]
    have e2 : (fun i => u i - v i) = fun i => -v i := by funext i; rw [hu i, zero_sub]
    rw [e1, e2]
    have hN := (rms_norm_output_identity_holds n eps 1 v heps hv).1
    have hgn : rmsnormGain eps (fun _ => (1 : ℝ)) v = rmsnorm eps v := by
      funext i; simp [rmsnormGain]
    rw [hgn, one_pow, one_mul] at hN
    rw [ms_neg, ms_neg, hN]
    have hv0 := meanSquare_nonneg n v
    rw [div_le_div_iff_of_pos_right hv]
    linarith

/-- With positive endpoint divisors, the relative RMS change has ms ≤ 4 ms(u − v) / (ms v + ε). -/
theorem rmsnorm_change_le' (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (u v : Fin n → ℝ)
    (_hu : 0 < meanSquare n u + eps) (hv : 0 < meanSquare n v + eps) :
    meanSquare n (fun i => rmsnorm eps u i - rmsnorm eps v i)
      ≤ 4 * meanSquare n (fun i => u i - v i) / (meanSquare n v + eps) :=
  rmsnorm_change_le_total n eps heps u v hv

/-- The norm's output with a gain bounded by γ has mean square at most γ². -/
theorem ms_rmsnormGain_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (G x : Fin n → ℝ) (γ : ℝ) (hG : ∀ i, |G i| ≤ γ) :
    meanSquare n (rmsnormGain eps G x) ≤ γ ^ 2 := by
  have e : rmsnormGain eps G x = fun i => rmsnorm eps x i * G i := rfl
  rw [e]
  calc meanSquare n (fun i => rmsnorm eps x i * G i) ≤ γ ^ 2 * meanSquare n (rmsnorm eps x) :=
        ms_mul_le n _ G γ hG
    _ ≤ γ ^ 2 * 1 := mul_le_mul_of_nonneg_left (TrainedDeep.ms_rmsnorm_le n eps heps x) (sq_nonneg γ)
    _ = γ ^ 2 := mul_one _

/-- The norm change is bounded by the relative and saturated input changes and a separate entrywise gain-step cap.
    The base moment is at least xl > 0 and the changed divisor must be positive, which can fail at zero epsilon. -/
theorem norm_change_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (G dG h dh : Fin n → ℝ) (γ a xl : ℝ)
    (hG : ∀ i, |G i| ≤ γ) (hdG : ∀ i, |dG i| ≤ a) (hxl : 0 < xl) (hh : xl ≤ meanSquare n h)
    (hpost : 0 < meanSquare n (fun i => h i + dh i) + eps) :
    meanSquare n (fun i => rmsnormGain eps (fun j => G j + dG j) (fun j => h j + dh j) i - rmsnormGain eps G h i)
      ≤ 2 * γ ^ 2 * min (4 * meanSquare n dh / xl) 4 + 2 * a ^ 2 := by
  set r' := rmsnorm eps (fun j => h j + dh j)
  set r := rmsnorm eps h
  have e : (fun i => rmsnormGain eps (fun j => G j + dG j) (fun j => h j + dh j) i - rmsnormGain eps G h i)
      = fun i => (r' i - r i) * G i + r' i * dG i := by
    funext i; simp only [rmsnormGain, r', r]; ring
  rw [e]
  have h1 := ms_add2 n (fun i => (r' i - r i) * G i) (fun i => r' i * dG i)
  have h2 : meanSquare n (fun i => (r' i - r i) * G i) ≤ γ ^ 2 * meanSquare n (fun i => r' i - r i) :=
    ms_mul_le n _ G γ hG
  have h3 : meanSquare n (fun i => r' i * dG i) ≤ a ^ 2 * meanSquare n r' := ms_mul_le n _ dG a hdG
  have h4 : meanSquare n r' ≤ 1 := TrainedDeep.ms_rmsnorm_le n eps heps _
  have hrel : meanSquare n (fun i => r' i - r i) ≤ 4 * meanSquare n dh / xl := by
    have hv : 0 < meanSquare n h + eps := by linarith
    have := rmsnorm_change_le' n eps heps (fun j => h j + dh j) h hpost hv
    have ed : (fun i => (h i + dh i) - h i) = dh := by funext i; ring
    simp only [ed] at this
    refine this.trans ?_
    apply div_le_div_of_nonneg_left (by positivity [meanSquare_nonneg n dh]) hxl (by linarith)
  have hsat : meanSquare n (fun i => r' i - r i) ≤ 4 := by
    have := ms_sub n r' r
    have h5 : meanSquare n r ≤ 1 := TrainedDeep.ms_rmsnorm_le n eps heps _
    linarith
  have hmin : meanSquare n (fun i => r' i - r i) ≤ min (4 * meanSquare n dh / xl) 4 := le_min hrel hsat
  have ha2 : 0 ≤ a ^ 2 := sq_nonneg a
  have hg2 : 0 ≤ γ ^ 2 := sq_nonneg γ
  calc meanSquare n (fun i => (r' i - r i) * G i + r' i * dG i)
      ≤ 2 * (meanSquare n (fun i => (r' i - r i) * G i) + meanSquare n (fun i => r' i * dG i)) := h1
    _ ≤ 2 * (γ ^ 2 * min (4 * meanSquare n dh / xl) 4 + a ^ 2 * 1) := by
        have := mul_le_mul_of_nonneg_left hmin hg2
        have := mul_le_mul_of_nonneg_left h4 ha2
        linarith
    _ = 2 * γ ^ 2 * min (4 * meanSquare n dh / xl) 4 + 2 * a ^ 2 := by ring

end TensorEngine.Rules.TrainedAttn
