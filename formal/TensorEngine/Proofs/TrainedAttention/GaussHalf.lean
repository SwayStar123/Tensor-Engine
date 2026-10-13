/- The Gaussian attention witness, part 10: where the probability bound crosses 1/2, as a theorem. For every
   N ≥ (5/2) T H (22 + (5/4) H²) the failure probability bound `probBound N` is at most 1/2 (T tokens, H heads), so the event
   E_N has probability at least 1/2: for T = H = 2 this is N ≥ 270, for T = 4, H = 2 it is N ≥ 540, for T = 8, H = 2 it is
   N ≥ 1080, for T = H = 4 it is N ≥ 1680 (all within the widths of real models). The proof bounds the four terms of
   `probBound`: the operator-norm term and the chi-square term are exponentially small (≤ 1/100 and ≤ 1/25, the latter from
   d_model ≥ 250 T by Bernoulli), and the two Markov terms are at most T H (22 + (5/4) H²) / N ≤ 2/5. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedAttention.GaussProb

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

theorem nine_exp_le : 9 * Real.exp (-8) ≤ 1 / 100 := by
  have h1 : (2.7 : ℝ) < Real.exp 1 := by have := Real.exp_one_gt_d9; linarith
  have h8 : Real.exp 8 = Real.exp 1 ^ 8 := by rw [← Real.exp_nat_mul]; norm_num
  have h2 : (2.7 : ℝ) ^ 8 ≤ Real.exp 8 := by
    rw [h8]; exact pow_le_pow_left₀ (by norm_num) h1.le 8
  rw [Real.exp_neg]
  have : (900 : ℝ) ≤ Real.exp 8 := by nlinarith [h2]
  have hp := Real.exp_pos 8
  rw [show 9 * (Real.exp 8)⁻¹ = 9 / Real.exp 8 by ring, div_le_iff₀ hp]
  nlinarith

theorem chi_base_le : Real.exp (1 / 4) / Real.sqrt 2 ≤ 10 / 11 := by
  have h1 : Real.exp (1 / 4) ^ 2 = Real.exp (1 / 2) := by rw [← Real.exp_nat_mul]; norm_num
  have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
  have h3 : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have h4 : Real.exp (1 / 2) < 1.65 := by
    have := Real.exp_pos (1 / 2)
    nlinarith
  have h5 : Real.exp (1 / 4) ≤ 10 / 11 * Real.sqrt 2 := by
    have hs : (0 : ℝ) ≤ 10 / 11 * Real.sqrt 2 := by positivity
    rw [← abs_of_nonneg (Real.exp_pos (1 / 4)).le, ← abs_of_nonneg hs]
    apply sq_le_sq.1
    rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), h1]
    linarith
  rw [div_le_iff₀ (by positivity)]
  linarith

theorem D_le_add2 (N : ℝ) (hN : 0 ≤ N) : (D N : ℝ) ≤ N + 2 := by
  have := Nat.ceil_lt_add_one hN
  simp only [D, Nat.cast_add, Nat.cast_one]
  linarith

theorem big_ge : 135 * (Cfg.Tn : ℝ) ≤ 5 / 2 * (Cfg.Tn : ℝ) * Cfg.Hn * (22 + 5 / 4 * (Cfg.Hn : ℝ) ^ 2) := by
  have hT : (0 : ℝ) < Cfg.Tn := hT_pos
  have hH2 : (2 : ℝ) ≤ Cfg.Hn := by have := Cfg.hH; exact_mod_cast this
  have h1 : (2 : ℝ) * 27 ≤ Cfg.Hn * (22 + 5 / 4 * (Cfg.Hn : ℝ) ^ 2) := by nlinarith
  have h3 : (0 : ℝ) ≤ 5 / 2 * Cfg.Tn := by positivity
  calc 135 * (Cfg.Tn : ℝ) = 5 / 2 * Cfg.Tn * (2 * 27) := by ring
    _ ≤ 5 / 2 * Cfg.Tn * (Cfg.Hn * (22 + 5 / 4 * (Cfg.Hn : ℝ) ^ 2)) := mul_le_mul_of_nonneg_left h1 h3
    _ = _ := by ring

/-- **The probability bound crosses 1/2 at N = (5/2) T H (22 + (5/4) H²)**: for every N at least this, `probBound N ≤ 1/2`. -/
theorem probBound_le_half (N : ℝ) (hN : 5 / 2 * (Cfg.Tn : ℝ) * Cfg.Hn * (22 + 5 / 4 * (Cfg.Hn : ℝ) ^ 2) ≤ N) :
    probBound N ≤ 1 / 2 := by
  have hT := hT_pos
  have hH := hH_pos
  have hT2 : (2 : ℝ) ≤ Cfg.Tn := by have := Cfg.hT; exact_mod_cast this
  have hH2 : (2 : ℝ) ≤ Cfg.Hn := by have := Cfg.hH; exact_mod_cast this
  have hK := big_ge 
  have hN2 : (2 : ℝ) ≤ N := by nlinarith
  have hN40 : (40 : ℝ) ≤ N := by nlinarith
  have hN1 : 1 ≤ N := by linarith
  have hN0 : 0 < N := by linarith
  have hTe : (T N : ℝ) = Cfg.Tn := rfl
  have hHe : (H N : ℝ) = Cfg.Hn := rfl
  have hn_le : (nn N : ℝ) ≤ 21 / 20 * Cfg.Hn * N := by
    have h1 := D_le_add2 N hN0.le
    have : (nn N : ℝ) = Cfg.Hn * (D N : ℝ) := by simp [nn, H]
    rw [this]
    have : (D N : ℝ) ≤ 21 / 20 * N := by linarith
    nlinarith
  have hn_ge := nn_ge N hN1
  have hn0 : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  have hnN : (2 : ℝ) ≤ nn N := by linarith
  have hD0 : (0 : ℝ) < D N := by exact_mod_cast D_pos N
  have hDN := D_ge N
  -- the operator-norm term
  have t1 : 6 * (9 * Real.exp (-8)) ^ (nn N) ≤ 1 / 100 := by
    have ha := nine_exp_le
    have ha0 : 0 ≤ 9 * Real.exp (-8) := by positivity
    have hn2 : 2 ≤ nn N := by exact_mod_cast hnN
    have : (9 * Real.exp (-8)) ^ (nn N) ≤ (9 * Real.exp (-8)) ^ 2 :=
      pow_le_pow_of_le_one ha0 (by linarith) hn2
    nlinarith
  -- the chi-square term
  have t2 : (T N : ℝ) * (Real.exp (1 / 4) / Real.sqrt 2) ^ (nn N) ≤ 1 / 25 := by
    have hχ := chi_base_le
    have hχ0 : 0 ≤ Real.exp (1 / 4) / Real.sqrt 2 := by positivity
    have h1 : (Real.exp (1 / 4) / Real.sqrt 2) ^ (nn N) ≤ (10 / 11 : ℝ) ^ (nn N) := pow_le_pow_left₀ hχ0 hχ _
    have h2 : 1 + (nn N : ℝ) * (1 / 10) ≤ (11 / 10 : ℝ) ^ (nn N) := by
      have := one_add_mul_le_pow (a := (1 / 10 : ℝ)) (by norm_num) (nn N)
      norm_num at this ⊢
      linarith
    have h3 : (10 / 11 : ℝ) ^ (nn N) = 1 / (11 / 10 : ℝ) ^ (nn N) := by
      rw [one_div, ← inv_pow]; norm_num
    have h4 : (10 / 11 : ℝ) ^ (nn N) ≤ 1 / (1 + (nn N : ℝ) * (1 / 10)) := by
      rw [h3]
      exact one_div_le_one_div_of_le (by positivity) h2
    have hnT : 250 * (T N : ℝ) ≤ nn N := by
      rw [hTe]
      nlinarith [big_ge]
    rw [hTe]
    calc (Cfg.Tn : ℝ) * (Real.exp (1 / 4) / Real.sqrt 2) ^ (nn N)
        ≤ (Cfg.Tn : ℝ) * (1 / (1 + (nn N : ℝ) * (1 / 10))) := mul_le_mul_of_nonneg_left (h1.trans h4) hT.le
      _ ≤ 1 / 25 := by
          rw [mul_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]
          rw [hTe] at hnT
          nlinarith
  -- the two Markov terms
  have t3 : 1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2) ≤ 22 * Cfg.Tn * Cfg.Hn * N⁻¹ := by
    rw [hTe, div_le_iff₀ (by positivity)]
    have : 22 * (Cfg.Tn : ℝ) * Cfg.Hn * N⁻¹ * (49 * N ^ 2) = 1078 * (Cfg.Tn : ℝ) * Cfg.Hn * N := by
      field_simp
      norm_num
    rw [this]
    nlinarith [mul_pos hT hH]
  have t4 : (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))
      ≤ 5 / 4 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn * N⁻¹ := by
    have hB : (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) ≤ 5 / 4 * (Cfg.Hn : ℝ) ^ 2 * N⁻¹ := by
      have e : (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) = (nn N : ℝ) ^ 2 / ((D N : ℝ) * N ^ 2) := by
        field_simp
      rw [e, div_le_iff₀ (by positivity)]
      have h9 : (nn N : ℝ) ^ 2 ≤ (21 / 20 * Cfg.Hn * N) ^ 2 := pow_le_pow_left₀ hn0.le hn_le 2
      have e2 : 5 / 4 * (Cfg.Hn : ℝ) ^ 2 * N⁻¹ * ((D N : ℝ) * N ^ 2) = 5 / 4 * (Cfg.Hn : ℝ) ^ 2 * (D N : ℝ) * N := by
        field_simp
      rw [e2]
      have : (21 / 20 * (Cfg.Hn : ℝ) * N) ^ 2 = 441 / 400 * (Cfg.Hn : ℝ) ^ 2 * N * N := by ring
      rw [this] at h9
      have : 441 / 400 * (Cfg.Hn : ℝ) ^ 2 * N * N ≤ 5 / 4 * (Cfg.Hn : ℝ) ^ 2 * (D N : ℝ) * N := by
        have h0 : 0 ≤ (Cfg.Hn : ℝ) ^ 2 * N := by positivity
        nlinarith
      linarith
    rw [hTe, hHe]
    calc (Cfg.Hn : ℝ) * Cfg.Tn * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))
        ≤ (Cfg.Hn : ℝ) * Cfg.Tn * (5 / 4 * (Cfg.Hn : ℝ) ^ 2 * N⁻¹) := mul_le_mul_of_nonneg_left hB (by positivity)
      _ = 5 / 4 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn * N⁻¹ := by ring
  have t34 : 22 * (Cfg.Tn : ℝ) * Cfg.Hn * N⁻¹ + 5 / 4 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn * N⁻¹ ≤ 2 / 5 := by
    have e : 22 * (Cfg.Tn : ℝ) * Cfg.Hn * N⁻¹ + 5 / 4 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn * N⁻¹
        = (Cfg.Tn : ℝ) * Cfg.Hn * (22 + 5 / 4 * (Cfg.Hn : ℝ) ^ 2) / N := by field_simp
    rw [e, div_le_iff₀ hN0]
    nlinarith
  unfold probBound
  linarith

/-- **The event has probability at least 1/2 for N ≥ (5/2) T H (22 + (5/4) H²)** (T = 2 = H: N ≥ 270). -/
theorem ev_prob_half (N : ℝ) (hN : 5 / 2 * (Cfg.Tn : ℝ) * Cfg.Hn * (22 + 5 / 4 * (Cfg.Hn : ℝ) ^ 2) ≤ N) :
    (Cfg.Tn : ℝ) ≤ N ∧ (1 : ENNReal) / 2 ≤ volume (Ev N) := by
  have hT2 : (2 : ℝ) ≤ Cfg.Tn := by have := Cfg.hT; exact_mod_cast this
  have hH2 : (2 : ℝ) ≤ Cfg.Hn := by have := Cfg.hH; exact_mod_cast this
  have hNT : (Cfg.Tn : ℝ) ≤ N := by
    have := big_ge 
    nlinarith
  refine ⟨hNT, ?_⟩
  have hb := probBound_le_half N hN
  have hc := ev_compl_le N hNT
  have hmeas := measurableSet_Ev N
  have hsum : volume (Ev N) + volume (Ev N)ᶜ = 1 := by
    rw [measure_add_measure_compl hmeas]; exact measure_univ
  have hcl : volume (Ev N)ᶜ ≤ ENNReal.ofReal (1 / 2) := hc.trans (ENNReal.ofReal_le_ofReal hb)
  have hhalf : ENNReal.ofReal (1 / 2) = (1 : ENNReal) / 2 := by
    rw [ENNReal.ofReal_div_of_pos (by norm_num)]; simp
  rw [hhalf] at hcl
  have hne : volume (Ev N)ᶜ ≠ ⊤ := measure_ne_top _ _
  have : volume (Ev N) = 1 - volume (Ev N)ᶜ := by
    rw [← hsum]; exact (ENNReal.add_sub_cancel_right hne).symm
  rw [this]
  calc (1 : ENNReal) / 2 = 1 - 1 / 2 := by
        rw [one_div, ENNReal.one_sub_inv_two]
    _ ≤ 1 - volume (Ev N)ᶜ := tsub_le_tsub_left hcl _

end TensorEngine.Rules.TrainedAttn.Gw
