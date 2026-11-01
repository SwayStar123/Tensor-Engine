/- The shipped Adam update of a gradient history (`adS`) is bounded and globally Lipschitz in the history
   (sup norm), for every fixed number of steps t, when 0 < β₂ < 1 and ε > 0 (no condition on β₁; β₁² < β₂ only
   matters for constants uniform in t).

   Write the update as c₁ M / (N + ε) with M = Σ_r a_r g_r (a_r = (1 − β₁) β₁^(t−1−r)), c₁ = 1/(1 − β₁^t) and
   N = √(Σ_r d_r g_r²) (d_r = (1 − β₂) β₂^(t−1−r)/(1 − β₂^t) > 0). Then |M| ≤ (Σ_r |a_r|/√d_r) N
   (`ratio_num_le`), so |update| ≤ |c₁| Σ_r |a_r|/√d_r; and |N − N'| ≤ (Σ_r √d_r) ‖g − g'‖ (`ratio_den_lip`), so
   the update is Lipschitz with constant |c₁| (Σ|a_r| + (Σ|a_r|/√d_r)(Σ√d_r))/ε. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

/-! ### A generic ratio M/(N + ε) -/

section Ratio

variable {t : ℕ} (a d : Fin t → ℝ) (ε : ℝ)

/-- (Σ a_r g_r) / (√(Σ d_r g_r²) + ε). -/
def ratio (g : Fin t → ℝ) : ℝ := (∑ r, a r * g r) / (Real.sqrt (∑ r, d r * g r ^ 2) + ε)

variable {a d}

lemma abs_le_div_sqrt (hd : ∀ r, 0 < d r) (g : Fin t → ℝ) (r : Fin t) :
    |g r| ≤ Real.sqrt (∑ s, d s * g s ^ 2) / Real.sqrt (d r) := by
  have hdr := Real.sqrt_pos.2 (hd r)
  rw [le_div_iff₀ hdr, ← Real.sqrt_sq (abs_nonneg (g r)), ← Real.sqrt_mul (sq_nonneg _), sq_abs]
  refine Real.sqrt_le_sqrt ?_
  rw [mul_comm]
  exact single_le_sum (f := fun s => d s * g s ^ 2) (fun s _ => mul_nonneg (hd s).le (sq_nonneg _)) (mem_univ r)

lemma ratio_num_le (hd : ∀ r, 0 < d r) (g : Fin t → ℝ) :
    |∑ r, a r * g r| ≤ (∑ r, |a r| / Real.sqrt (d r)) * Real.sqrt (∑ s, d s * g s ^ 2) := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [sum_mul]
  refine sum_le_sum fun r _ => ?_
  rw [abs_mul, div_mul_eq_mul_div, mul_div_assoc]
  exact mul_le_mul_of_nonneg_left (abs_le_div_sqrt hd g r) (abs_nonneg _)

lemma ratio_abs_le (hd : ∀ r, 0 < d r) (hε : 0 < ε) (g : Fin t → ℝ) :
    |ratio a d ε g| ≤ ∑ r, |a r| / Real.sqrt (d r) := by
  have hN := Real.sqrt_nonneg (∑ s, d s * g s ^ 2)
  have hK : 0 ≤ ∑ r, |a r| / Real.sqrt (d r) := sum_nonneg fun r _ => div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)
  have hp : 0 < Real.sqrt (∑ s, d s * g s ^ 2) + ε := by linarith
  unfold ratio
  rw [abs_div, abs_of_pos hp, div_le_iff₀ hp]
  calc |∑ r, a r * g r| ≤ (∑ r, |a r| / Real.sqrt (d r)) * Real.sqrt (∑ s, d s * g s ^ 2) := ratio_num_le hd g
    _ ≤ _ := by nlinarith

lemma sum_sqrt_nonneg (d : Fin t → ℝ) : 0 ≤ ∑ r, Real.sqrt (d r) := sum_nonneg fun r _ => Real.sqrt_nonneg _

/-- |N − N'| ≤ (Σ √d_r) ‖g − g'‖. -/
lemma ratio_den_lip (hd : ∀ r, 0 < d r) (g g' : Fin t → ℝ) :
    |Real.sqrt (∑ s, d s * g s ^ 2) - Real.sqrt (∑ s, d s * g' s ^ 2)| ≤ (∑ r, Real.sqrt (d r)) * ‖g - g'‖ := by
  set N := Real.sqrt (∑ s, d s * g s ^ 2)
  set N' := Real.sqrt (∑ s, d s * g' s ^ 2)
  have hN : 0 ≤ N := Real.sqrt_nonneg _
  have hN' : 0 ≤ N' := Real.sqrt_nonneg _
  have hD : 0 ≤ (∑ r, Real.sqrt (d r)) * ‖g - g'‖ := mul_nonneg (sum_sqrt_nonneg d) (norm_nonneg _)
  rcases eq_or_lt_of_le (add_nonneg hN hN') with h0 | hpos
  · have h1 : N = 0 := by linarith
    have h2 : N' = 0 := by linarith
    rw [h1, h2, sub_self, abs_zero]
    exact hD
  have hsq : N ^ 2 = ∑ s, d s * g s ^ 2 := Real.sq_sqrt (sum_nonneg fun s _ => mul_nonneg (hd s).le (sq_nonneg _))
  have hsq' : N' ^ 2 = ∑ s, d s * g' s ^ 2 :=
    Real.sq_sqrt (sum_nonneg fun s _ => mul_nonneg (hd s).le (sq_nonneg _))
  -- |N² − N'²| ≤ ‖g − g'‖ Σ d (|g| + |g'|) ≤ ‖g − g'‖ (Σ √d) (N + N')
  have hkey : |N ^ 2 - N' ^ 2| ≤ (∑ r, Real.sqrt (d r)) * ‖g - g'‖ * (N + N') := by
    rw [hsq, hsq', ← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have hterm : ∀ r, |d r * g r ^ 2 - d r * g' r ^ 2|
        ≤ Real.sqrt (d r) * ‖g - g'‖ * (N + N') := by
      intro r
      have hdr := Real.sqrt_pos.2 (hd r)
      have hg : |g r| ≤ N / Real.sqrt (d r) := abs_le_div_sqrt hd g r
      have hg' : |g' r| ≤ N' / Real.sqrt (d r) := abs_le_div_sqrt hd g' r
      have hgr : |g r - g' r| ≤ ‖g - g'‖ := by
        rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (g - g') r
      have hsd : d r = Real.sqrt (d r) * Real.sqrt (d r) := (Real.mul_self_sqrt (hd r).le).symm
      have e1 : d r * g r ^ 2 - d r * g' r ^ 2 = d r * (g r - g' r) * (g r + g' r) := by ring
      rw [e1, abs_mul, abs_mul, abs_of_pos (hd r)]
      have hsum : |g r + g' r| ≤ (N + N') / Real.sqrt (d r) := by
        rw [add_div]; exact (abs_add_le _ _).trans (add_le_add hg hg')
      have hd0 := (hd r).le
      have hD0 := norm_nonneg (g - g')
      calc d r * |g r - g' r| * |g r + g' r| ≤ d r * ‖g - g'‖ * ((N + N') / Real.sqrt (d r)) := by
            gcongr
        _ = Real.sqrt (d r) * ‖g - g'‖ * (N + N') := by
            rw [show d r * ‖g - g'‖ * ((N + N') / Real.sqrt (d r))
              = (d r / Real.sqrt (d r)) * ‖g - g'‖ * (N + N') by ring, Real.div_sqrt]
    calc ∑ r, |d r * g r ^ 2 - d r * g' r ^ 2| ≤ ∑ r, Real.sqrt (d r) * ‖g - g'‖ * (N + N') :=
          sum_le_sum fun r _ => hterm r
      _ = _ := by rw [← sum_mul, ← sum_mul]
  have hfac : N ^ 2 - N' ^ 2 = (N - N') * (N + N') := by ring
  rw [hfac, abs_mul, abs_of_pos hpos] at hkey
  exact le_of_mul_le_mul_right hkey hpos

lemma ratio_lip (hd : ∀ r, 0 < d r) (hε : 0 < ε) (g g' : Fin t → ℝ) :
    |ratio a d ε g - ratio a d ε g'|
      ≤ ((∑ r, |a r|) + (∑ r, |a r| / Real.sqrt (d r)) * (∑ r, Real.sqrt (d r))) / ε * ‖g - g'‖ := by
  set N := Real.sqrt (∑ s, d s * g s ^ 2)
  set N' := Real.sqrt (∑ s, d s * g' s ^ 2)
  set Mg := ∑ r, a r * g r
  set Mg' := ∑ r, a r * g' r
  set Ka := ∑ r, |a r| / Real.sqrt (d r)
  set Sd := ∑ r, Real.sqrt (d r)
  have hN : 0 ≤ N := Real.sqrt_nonneg _
  have hN' : 0 ≤ N' := Real.sqrt_nonneg _
  have hKa : 0 ≤ Ka := sum_nonneg fun r _ => div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)
  have hSd : 0 ≤ Sd := sum_sqrt_nonneg d
  have hD := norm_nonneg (g - g')
  have hM : |Mg - Mg'| ≤ (∑ r, |a r|) * ‖g - g'‖ := by
    rw [← sum_sub_distrib, sum_mul]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun r _ => ?_)
    rw [← mul_sub, abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (g - g') r
  have hM' : |Mg'| ≤ Ka * N' := ratio_num_le hd g'
  have hND := ratio_den_lip hd g g'
  have h1 : 0 < N + ε := by linarith
  have h2 : 0 < N' + ε := by linarith
  have heq : ratio a d ε g - ratio a d ε g'
      = (Mg - Mg') / (N + ε) + Mg' * (N' - N) / ((N + ε) * (N' + ε)) := by
    unfold ratio
    field_simp
    ring
  rw [heq]
  refine (abs_add_le _ _).trans ?_
  have hA : |(Mg - Mg') / (N + ε)| ≤ (∑ r, |a r|) * ‖g - g'‖ / ε := by
    rw [abs_div, abs_of_pos h1]
    exact div_le_div₀ (by positivity) hM hε (by linarith)
  have hB : |Mg' * (N' - N) / ((N + ε) * (N' + ε))| ≤ Ka * (Sd * ‖g - g'‖) / ε := by
    rw [abs_div, abs_mul, abs_of_pos (mul_pos h1 h2), abs_sub_comm]
    rw [div_le_div_iff₀ (mul_pos h1 h2) hε]
    have hMN : |Mg'| ≤ Ka * (N' + ε) := hM'.trans (by nlinarith)
    have hεN : ε ≤ N + ε := le_add_of_nonneg_left hN
    calc |Mg'| * |N - N'| * ε ≤ (Ka * (N' + ε)) * (Sd * ‖g - g'‖) * (N + ε) := by
          have h0 : 0 ≤ Ka * (N' + ε) := by positivity
          gcongr
      _ = Ka * (Sd * ‖g - g'‖) * ((N + ε) * (N' + ε)) := by ring
  calc _ ≤ (∑ r, |a r|) * ‖g - g'‖ / ε + Ka * (Sd * ‖g - g'‖) / ε := add_le_add hA hB
    _ = _ := by ring

end Ratio

/-! ### The shipped Adam update -/

section Adam

variable (c : Cfg)

/-- The EMA weights of the first moment, a_r = (1 − β₁) β₁^(t−1−r). -/
def wa (t : ℕ) (r : Fin t) : ℝ := (1 - c.β₁) * c.β₁ ^ (t - 1 - (r : ℕ))

/-- The bias-corrected EMA weights of the second moment, d_r = (1 − β₂) β₂^(t−1−r) / (1 − β₂^t). -/
def wd (t : ℕ) (r : Fin t) : ℝ := (1 - c.β₂) * c.β₂ ^ (t - 1 - (r : ℕ)) / (1 - c.β₂ ^ t)

lemma adS_eq_ratio {t : ℕ} (g : Fin t → ℝ) : adS c g = (1 / (1 - c.β₁ ^ t)) * ratio (wa c t) (wd c t) c.ε g := by
  have hM : ema c.β₁ g = ∑ r, wa c t r * g r := rfl
  have hV : ema c.β₂ (fun r => g r * g r) / (1 - c.β₂ ^ t) = ∑ r, wd c t r * g r ^ 2 := by
    unfold ema wd
    rw [sum_div]
    exact sum_congr rfl fun r _ => by ring
  unfold adS Training.adamUpd ratio
  rw [hV, ← hM]
  ring

/-- Adam's update is odd in the gradient history. -/
lemma adS_neg {t : ℕ} (g : Fin t → ℝ) : adS c (fun r => -g r) = -adS c g := by
  simp only [adS, Training.adamUpd, ema, neg_mul_neg]
  simp only [mul_neg, sum_neg_distrib, neg_div]

variable {c}

lemma wd_pos (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) {t : ℕ} (r : Fin t) : 0 < wd c t r := by
  have ht : 0 < t := lt_of_le_of_lt (Nat.zero_le _) r.isLt
  have h1 : c.β₂ ^ t < 1 := pow_lt_one₀ hβ₂.le hβ₂' ht.ne'
  unfold wd
  have : 0 < 1 - c.β₂ := by linarith
  have : 0 < 1 - c.β₂ ^ t := by linarith
  positivity

/-- **Adam's update of a t-step history is bounded.** -/
theorem adS_bound (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.ε) (t : ℕ) :
    ∃ B, 0 ≤ B ∧ ∀ g : Fin t → ℝ, |adS c g| ≤ B := by
  refine ⟨|1 / (1 - c.β₁ ^ t)| * ∑ r, |wa c t r| / Real.sqrt (wd c t r),
    mul_nonneg (abs_nonneg _) (sum_nonneg fun r _ => div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)), fun g => ?_⟩
  rw [adS_eq_ratio, abs_mul]
  exact mul_le_mul_of_nonneg_left (ratio_abs_le _ (wd_pos hβ₂ hβ₂') hε g) (abs_nonneg _)

/-- **Adam's update of a t-step history is Lipschitz** (sup norm). -/
theorem adS_lip (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.ε) (t : ℕ) :
    ∃ L, 0 ≤ L ∧ ∀ g g' : Fin t → ℝ, |adS c g - adS c g'| ≤ L * ‖g - g'‖ := by
  refine ⟨|1 / (1 - c.β₁ ^ t)| * (((∑ r, |wa c t r|) + (∑ r, |wa c t r| / Real.sqrt (wd c t r))
      * (∑ r, Real.sqrt (wd c t r))) / c.ε), by positivity, fun g g' => ?_⟩
  rw [adS_eq_ratio, adS_eq_ratio, ← mul_sub, abs_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left (ratio_lip _ (wd_pos hβ₂ hβ₂') hε g g') (abs_nonneg _)

end Adam

end TensorEngine.Programs.AdamMlp
