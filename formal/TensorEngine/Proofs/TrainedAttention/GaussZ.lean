/- The Gaussian attention witness, part 6b: the attention output has mean square O(1/T) on the event (the value-independence
   claim `fZ` at its true size, for ANY number T ≥ 2 of distinct tokens, with constants that do not depend on T).

   On the event the scores are at most 1 in modulus (`ScEv`), so every attention weight is at most e²/T and Σ_s P_s² ≤ e²/T.
   The attention output of head hd is Z_i = sV Σ_j Zv_ij W_j with W = Σ_s P_s xh_s, and xh_s = g_s h_s with g_s = 1/√(ms(h_s)+1) ≤ 1
   and h_s the column of the embedding of token s. The T tokens are distinct, so W = Ze u with u_s = P_s g_s: the embedding's
   operator-norm bound (64 (V + d_model) |u|²) turns the T embedding columns into near-orthogonal vectors, |W|² ≤ 64 (V + d_model) e²/T,
   which is the 1/T averaging (Jensen would give a factor T, i.e. K_Z of order T²). Then W_v's operator-norm bound gives
   |Z|² ≤ H · 128 (d_model / N) · |W|². -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussBase

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-- Every position is at most the query position (the query row attends all keys). -/
theorem le_qpos (N : ℝ) (j : Fin (T N)) : j ≤ qpos N := by
  show j.val ≤ Cfg.Tn - 1
  have := j.2
  simp only [T] at this
  omega

/-- With all scores at most 1 in modulus, every attention weight is at most e² / T. -/
theorem P_le_exp2 (N : ℝ) (ω : Om N) (hd : Fin (H N)) (h : ∀ j, |(net N ω).S hd j| ≤ 1) (s : Fin (T N)) :
    (net N ω).P hd s ≤ Real.exp 2 / (T N : ℝ) := by
  have hT : (0 : ℝ) < T N := by exact_mod_cast T_pos N
  unfold Inst.P
  rw [causalSoftmaxRow_eq]
  simp only [net_qr, le_qpos, if_true]
  have hnum : Real.exp ((net N ω).S hd s) ≤ Real.exp 1 := Real.exp_le_exp.2 (le_trans (le_abs_self _) (h s))
  have hden : (T N : ℝ) * Real.exp (-1) ≤ ∑ j, Real.exp ((net N ω).S hd j) := by
    calc (T N : ℝ) * Real.exp (-1) = ∑ _j : Fin (T N), Real.exp (-1) := by simp
      _ ≤ ∑ j, Real.exp ((net N ω).S hd j) :=
          Finset.sum_le_sum fun j _ => Real.exp_le_exp.2 (by linarith [neg_abs_le ((net N ω).S hd j), h j])
  have hden0 : 0 < (T N : ℝ) * Real.exp (-1) := by positivity
  refine (div_le_div₀ (Real.exp_pos 1).le hnum hden0 hden).trans (le_of_eq ?_)
  rw [Real.exp_neg]
  field_simp
  rw [← Real.exp_nat_mul]
  norm_num

/-- Σ_s P_s² ≤ e² / T on the score event. -/
theorem P_sq_sum_le (N : ℝ) (ω : Om N) (hd : Fin (H N)) (h : ∀ j, |(net N ω).S hd j| ≤ 1) :
    ∑ s, ((net N ω).P hd s) ^ 2 ≤ Real.exp 2 / (T N : ℝ) := by
  calc ∑ s, ((net N ω).P hd s) ^ 2 ≤ ∑ s, (Real.exp 2 / (T N : ℝ)) * (net N ω).P hd s :=
        Finset.sum_le_sum fun s _ => by
          rw [sq]
          exact mul_le_mul_of_nonneg_right (P_le_exp2 N ω hd h s) (P_nonneg N ω hd s)
    _ = Real.exp 2 / (T N : ℝ) := by rw [← Finset.mul_sum, P_sum N ω hd, mul_one]

/-- The normalised embedding of position s is g_s times the embedding column, g_s = 1/√(ms + 1) ≤ 1. -/
noncomputable def gs (N : ℝ) (ω : Om N) (s : Fin (T N)) : ℝ :=
  1 / Real.sqrt (meanSquare (nn N) ((net N ω).h s) + 1)

theorem gs_le_one (N : ℝ) (ω : Om N) (s : Fin (T N)) : gs N ω s ≤ 1 := by
  unfold gs
  have h0 := meanSquare_nonneg (nn N) ((net N ω).h s)
  have : 1 ≤ Real.sqrt (meanSquare (nn N) ((net N ω).h s) + 1) := by
    rw [Real.le_sqrt' one_pos]; linarith
  rw [div_le_one (by linarith)]
  exact this

theorem gs_nonneg (N : ℝ) (ω : Om N) (s : Fin (T N)) : 0 ≤ gs N ω s := by
  unfold gs; positivity

theorem xh_eq (N : ℝ) (ω : Om N) (s : Fin (T N)) (j : Fin (nn N)) :
    (net N ω).xh s j = Ze N j ⟨s.1, s.2⟩ ω * gs N ω s := by
  simp only [Inst.xh, rmsnormGain_apply, net_eps, net_Γ, h_eq, gs]
  ring

/-- The attention output is `sV` times W_v applied to the head's weighted sum of normalised embeddings. -/
theorem Z_eq (N : ℝ) (ω : Om N) (i : Fin (nn N)) :
    (net N ω).Z i = (Real.sqrt N)⁻¹ * ∑ j, Zv N i j ω * ∑ s, (net N ω).P (headOf i) s * (net N ω).xh s j := by
  simp only [Inst.Z, Inst.v, linear_apply, net_Wv, net_kv, mul_one]
  rw [Finset.mul_sum]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun s _ => ?_
  ring

/-- The weighted sum of the normalised embeddings, as the embedding applied to the vector `P_s g_s`: its squared norm is at most
    64 (V + d_model) Σ P_s² on the operator-norm event of the embedding. -/
theorem W_sq_le (N : ℝ) (ω : Om N) (hE : ω ∈ Trained.GaussEv Ze N) (hd : Fin (H N)) :
    ∑ j, (∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2
      ≤ 64 * ((V N : ℝ) + nn N) * ∑ s, ((net N ω).P hd s) ^ 2 := by
  let e : Fin (V N) ≃ Fin (T N) := finCongr (rfl : V N = T N)
  let u : Fin (V N) → ℝ := fun t => (net N ω).P hd (e t) * gs N ω (e t)
  have h := hE u
  have e1 : ∀ j, ∑ t, Ze N j t ω * u t = ∑ s, (net N ω).P hd s * (net N ω).xh s j := by
    intro j
    refine Fintype.sum_equiv e _ _ fun t => ?_
    simp only [u, xh_eq]
    have : (⟨(e t).1, (e t).2⟩ : Fin (V N)) = t := Fin.ext rfl
    rw [this]
    ring
  have e2 : ∑ t, u t ^ 2 ≤ ∑ s, ((net N ω).P hd s) ^ 2 := by
    calc ∑ t, u t ^ 2 = ∑ s, ((net N ω).P hd s * gs N ω s) ^ 2 :=
          Fintype.sum_equiv e (fun t => u t ^ 2) (fun s => ((net N ω).P hd s * gs N ω s) ^ 2) (fun t => rfl)
      _ ≤ ∑ s, ((net N ω).P hd s) ^ 2 := Finset.sum_le_sum fun s _ => by
          rw [mul_pow]
          exact mul_le_of_le_one_right (sq_nonneg _) (by
            have := gs_nonneg N ω s
            have := gs_le_one N ω s
            nlinarith)
  have e3 : ∑ i, (∑ j, Ze N i j ω * u j) ^ 2 = ∑ j, (∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2 :=
    Finset.sum_congr rfl fun i _ => by rw [e1 i]
  rw [e3] at h
  refine h.trans ?_
  have hc : (0 : ℝ) ≤ 64 * ((V N : ℝ) + nn N) := by positivity
  exact mul_le_mul_of_nonneg_left e2 hc

/-- **The attention output on the event**: Σ_i Z_i² ≤ H · (128 d_model / N) · 64 (V + d_model) · e² / T. -/
theorem Z_sumsq_le_T (N : ℝ) (hN : 0 < N) (ω : Om N) (hω : ω ∈ GaussAll Ze Zq Zk Zv Zo Zu N)
    (hS : ∀ hd s, |(net N ω).S hd s| ≤ 1) :
    ∑ i, ((net N ω).Z i) ^ 2
      ≤ (H N : ℝ) * (N⁻¹ * (128 * (nn N : ℝ))) * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
  have gE : ω ∈ Trained.GaussEv Ze N := hω.1.1.1.1.1
  have gV : ω ∈ Trained.GaussEv Zv N := hω.1.1.2
  have hrow : ∀ hd : Fin (H N), ∑ i, (∑ j, Zv N i j ω * ∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2
      ≤ 128 * (nn N : ℝ) * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
    intro hd
    have h1 := gV (fun j => ∑ s, (net N ω).P hd s * (net N ω).xh s j)
    have h2 := W_sq_le N ω gE hd
    have h3 := P_sq_sum_le N ω hd (hS hd)
    have hc : (0 : ℝ) ≤ 64 * ((V N : ℝ) + nn N) := by positivity
    have h4 : ∑ j, (∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2
        ≤ 64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ)) := h2.trans (mul_le_mul_of_nonneg_left h3 hc)
    refine h1.trans ?_
    have e : (64 * (((nn N : ℕ) : ℝ) + ((fun N => H N * D N) N : ℕ)) : ℝ) = 128 * (nn N : ℝ) := by
      simp only [nn]; ring
    rw [e]
    exact mul_le_mul_of_nonneg_left h4 (by positivity)
  have hsq : ∀ i, ((net N ω).Z i) ^ 2 ≤ ∑ hd : Fin (H N), N⁻¹ * (∑ j, Zv N i j ω * ∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2 := by
    intro i
    have hi := Z_eq N ω i
    rw [hi, mul_pow, inv_pow, Real.sq_sqrt hN.le]
    exact Finset.single_le_sum (f := fun hd : Fin (H N) => N⁻¹ * (∑ j, Zv N i j ω * ∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2)
      (fun hd _ => by positivity) (Finset.mem_univ (headOf i))
  calc ∑ i, ((net N ω).Z i) ^ 2 ≤ ∑ i, ∑ hd : Fin (H N), N⁻¹ * (∑ j, Zv N i j ω * ∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2 :=
        Finset.sum_le_sum fun i _ => hsq i
    _ = ∑ hd : Fin (H N), N⁻¹ * ∑ i, (∑ j, Zv N i j ω * ∑ s, (net N ω).P hd s * (net N ω).xh s j) ^ 2 := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun hd _ => by rw [Finset.mul_sum]
    _ ≤ ∑ _hd : Fin (H N), N⁻¹ * (128 * (nn N : ℝ) * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ)))) :=
        Finset.sum_le_sum fun hd _ => mul_le_mul_of_nonneg_left (hrow hd) (inv_nonneg.2 hN.le)
    _ = (H N : ℝ) * (N⁻¹ * (128 * (nn N : ℝ))) * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

end TensorEngine.Rules.TrainedAttn.Gw
