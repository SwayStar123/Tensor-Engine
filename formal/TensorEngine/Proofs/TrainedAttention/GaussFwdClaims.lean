/- The part of `Proofs/TrainedAttention/GaussFwd.lean` with the results that use proven claims. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussFwd

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-! ### the base point's forward claims -/

/-- **The scores' CLT bound** (`fS`, with K_S = 1: the engine's quantity q_q q_k is at least (128 d_model / N)²). -/
theorem fS_ok (N : ℝ) (hN : 1 ≤ N) :
    tE Ev (fun N ω => msHT (net N ω).S) N
      ≤ 1 * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) := by
  have hN0 : 0 < N := by linarith
  set B : ℝ := (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) with hB
  have hHT : (0 : ℝ) < (H N : ℝ) * (T N : ℝ) := by
    have := H_pos N
    have := T_pos N
    positivity
  have hint : Integrable (fun ω : Om N => msHT (net N ω).S) (gaussPi (Idx N)) := by
    unfold msHT
    exact (integrable_finset_sum _ fun hd _ => integrable_finset_sum _ fun s _ => (S_sq N hN0 hd s).1).div_const _
  have h1 := tE_le_integral (fun N ω => msHT (net N ω).S) N (fun ω => by
    unfold msHT; positivity) hint
  refine h1.trans ?_
  have h2 : ∫ ω : Om N, msHT (net N ω).S ∂(gaussPi (Idx N)) ≤ B := by
    unfold msHT
    rw [integral_div, integral_finset_sum _ fun hd _ => integrable_finset_sum _ fun s _ => (S_sq N hN0 hd s).1]
    simp_rw [integral_finset_sum _ fun s _ => (S_sq N hN0 _ s).1]
    rw [div_le_iff₀ hHT]
    calc ∑ hd : Fin (H N), ∑ s : Fin (T N), ∫ ω : Om N, ((net N ω).S hd s) ^ 2 ∂(gaussPi (Idx N))
        ≤ ∑ _hd : Fin (H N), ∑ _s : Fin (T N), B :=
          Finset.sum_le_sum fun hd _ => Finset.sum_le_sum fun s _ => (S_sq N hN0 hd s).2
      _ = B * ((H N : ℝ) * (T N : ℝ)) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  refine h2.trans ?_
  have hD0 : (0 : ℝ) < D N := by exact_mod_cast D_pos N
  have hκD : 0 ≤ p.κ N ^ 2 * (D N : ℝ) := by positivity
  have hn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  have hq : ((nn N : ℝ) / N) ^ 2 ≤ (q3 A r p V H D).1 N * (q4 A r p V H D).1 N := by
    have a := q3_ge N hN
    have b := q4_ge N hN
    have c : (nn N : ℝ) / N ≤ 128 * (nn N : ℝ) / N := by
      rw [div_le_div_iff_of_pos_right hN0]; nlinarith
    have c0 : 0 ≤ (nn N : ℝ) / N := by positivity
    rw [sq]
    exact mul_le_mul (c.trans a) (c.trans b) c0 ((c0.trans (c.trans a)))
  have hκ : p.κ N = 1 / (D N : ℝ) := rfl
  calc B = p.κ N ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) := by rw [hB, hκ]
    _ = p.κ N ^ 2 * (D N : ℝ) * ((nn N : ℝ) / N) ^ 2 := by rw [div_pow]
    _ ≤ p.κ N ^ 2 * (D N : ℝ) * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) :=
        mul_le_mul_of_nonneg_left hq hκD
    _ = 1 * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) := by ring

/-- **The logits' CLT bound** (`fU`, with K_U = 1). -/
theorem fU_ok (N : ℝ) (hN : 1 ≤ N) :
    tE Ev (fun N ω => meanSquare (V N) (net N ω).lg) N
      ≤ 1 * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2 := by
  have hN0 : 0 < N := by linarith
  have hV : (0 : ℝ) < V N := by exact_mod_cast V_pos N
  have hint : Integrable (fun ω : Om N => meanSquare (V N) (net N ω).lg) (gaussPi (Idx N)) := by
    simp only [meanSquare_eq]
    exact (integrable_finset_sum _ fun v _ => (lg_sq N hN0 v).1).div_const _
  have h1 := tE_le_integral (fun N ω => meanSquare (V N) (net N ω).lg) N (fun ω => meanSquare_nonneg _ _) hint
  refine h1.trans ?_
  simp only [meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun v _ => (lg_sq N hN0 v).1, div_le_iff₀ hV]
  calc ∑ v : Fin (V N), ∫ ω : Om N, ((net N ω).lg v) ^ 2 ∂(gaussPi (Idx N))
      ≤ ∑ _v : Fin (V N), (N ^ 2)⁻¹ * (nn N : ℝ) := Finset.sum_le_sum fun v _ => (lg_sq N hN0 v).2
    _ = 1 * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2 * (V N : ℝ) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, p, nd, inv_pow]
        simp only [one_pow, mul_one, one_mul]
        ring

end TensorEngine.Rules.TrainedAttn.Gw
