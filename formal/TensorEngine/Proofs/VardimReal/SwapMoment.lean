import TensorEngine.Proofs.VardimReal.SwapMean
import Mathlib.Algebra.Order.Chebyshev

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

omit [DecidableEq C] in
/-- The mean of the absolute coordinates is at most the normalised Euclidean norm. -/
theorem mean_abs_le_rowSize (c : C) (hn : 0 < N c) (x : ℕ → ℝ) :
    (∑ j : Fin (N c), |x j|) / N c ≤ rowSize N c x := by
  have hn' : (0 : ℝ) < N c := by exact_mod_cast hn
  have hsq : (∑ j : Fin (N c), |x j|) ^ 2 ≤ (N c : ℝ) * ‖rowVec N c x‖ ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin (N c)))) (f := fun j => |x j|)
    simpa [rowVec, EuclideanSpace.real_norm_sq_eq] using this
  have hle : ∑ j : Fin (N c), |x j| ≤ Real.sqrt (N c) * ‖rowVec N c x‖ := by
    apply abs_le_of_sq_le_sq' _ (by positivity) |>.2
    rw [mul_pow, Real.sq_sqrt hn'.le]
    exact hsq
  rw [rowSize, rowNorm, div_le_div_iff₀ hn' (Real.sqrt_pos.2 hn')]
  calc (∑ j : Fin (N c), |x j|) * Real.sqrt (N c)
      ≤ (Real.sqrt (N c) * ‖rowVec N c x‖) * Real.sqrt (N c) :=
        mul_le_mul_of_nonneg_right hle (Real.sqrt_nonneg _)
    _ = ‖rowVec N c x‖ * N c := by
        rw [mul_comm (Real.sqrt _), mul_assoc, Real.mul_self_sqrt hn'.le]

omit [DecidableEq C] in
private theorem integrableOn_abs_of_bounded {f : (WIdx S N → ℝ) → ℝ} (hf : Measurable f) (K : ℝ)
    {B : ℝ} (hB : ∀ W ∈ operatorEvent S N K, |f W| ≤ B) :
    IntegrableOn (fun W => |f W|) (operatorEvent S N K) (law S N) :=
  Measure.integrableOn_of_bounded (measure_ne_top _ _) (continuous_abs.measurable.comp hf).aestronglyMeasurable
    ((ae_restrict_iff' (measurableSet_operatorEvent S N K)).2
      (Filter.Eventually.of_forall fun W hW => by simpa using hB W hW))

/-- The deterministic part of (3.14): the event mean at `i` is bounded by the average mean (3.7) plus
the averaged swap bound (3.13). It is the pointwise step of round C of the VarDim moment theorem. -/
theorem eventMean_abs_le {a : ℕ} (cls : Fin a → C) (c : C)
    (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) {K H E : ℝ} (hH : 0 ≤ H) (hn : 0 < N c)
    (hE : Equivariant S cls c h) (hL : XiLipschitz S cls c K H h)
    (hM : ∀ ξ i, Measurable fun W => h W ξ i)
    (hB : ∀ ξ i, ∃ B, ∀ W ∈ operatorEvent S N K, |h W ξ i| ≤ B)
    (hP : 0 < law S N (operatorEvent S N K))
    (hB7 : ∀ W ∈ operatorEvent S N K, ∀ ξ,
      (∑ j : Fin (N c), |h W ξ j|) / N c ≤ E * (1 + ∑ r, rowSize N (cls r) (ξ r)))
    (ξ : Fin a → ℕ → ℝ) (i : Fin (N c)) :
    |eventMean S N K (fun W => h W ξ i)| ≤
      E * (1 + ∑ r, rowSize N (cls r) (ξ r)) +
        Real.sqrt 2 * H * ∑ r ∈ univ.filter (fun r => cls r = c),
          (|ξ r i| + rowSize N (cls r) (ξ r)) := by
  have hn' : (0 : ℝ) < N c := by exact_mod_cast hn
  have hpos : 0 < (law S N (operatorEvent S N K)).toReal :=
    ENNReal.toReal_pos hP.ne' (measure_ne_top _ _)
  let μ : Fin (N c) → ℝ := fun j => eventMean S N K (fun W => h W ξ j)
  let R := univ.filter (fun r => cls r = c)
  -- the average of the absolute event means is controlled by (3.7)
  have hmean : (∑ j, |μ j|) / N c ≤ E * (1 + ∑ r, rowSize N (cls r) (ξ r)) := by
    have hint : ∀ j : Fin (N c), IntegrableOn (fun W => |h W ξ j|) (operatorEvent S N K) (law S N) := by
      intro j
      obtain ⟨B, hB⟩ := hB ξ j
      exact integrableOn_abs_of_bounded S (hM ξ j) K hB
    have habs : ∀ j, |μ j| ≤ (∫ W in operatorEvent S N K, |h W ξ (j : ℕ)| ∂law S N) /
        (law S N (operatorEvent S N K)).toReal := by
      intro j
      have hμ : μ j = (∫ W in operatorEvent S N K, h W ξ j ∂law S N) /
          (law S N (operatorEvent S N K)).toReal := rfl
      rw [hμ, abs_div, abs_of_pos hpos]
      exact div_le_div_of_nonneg_right (by simpa using norm_integral_le_integral_norm (μ := (law S N).restrict (operatorEvent S N K)) (fun W => h W ξ j)) hpos.le
    have hsum : ∑ j : Fin (N c), ∫ W in operatorEvent S N K, |h W ξ (j : ℕ)| ∂law S N =
        ∫ W in operatorEvent S N K, ∑ j : Fin (N c), |h W ξ j| ∂law S N :=
      (integral_finsetSum _ fun j _ => hint j).symm
    have hbound := norm_setIntegral_le_of_norm_le_const (μ := law S N) (s := operatorEvent S N K)
      (f := fun W => ∑ j : Fin (N c), |h W ξ j|) (C := N c * (E * (1 + ∑ r, rowSize N (cls r) (ξ r))))
      (measure_lt_top _ _) (fun W hW => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sum_nonneg fun j _ => abs_nonneg _)]
        exact (div_le_iff₀ hn').1 (hB7 W hW ξ) |>.trans_eq (mul_comm _ _))
    have h1 : (∑ j, |μ j|) ≤ (∑ j : Fin (N c), ∫ W in operatorEvent S N K, |h W ξ (j : ℕ)| ∂law S N) /
        (law S N (operatorEvent S N K)).toReal := by
      rw [Finset.sum_div]
      exact sum_le_sum fun j _ => habs j
    rw [div_le_iff₀ hn']
    refine h1.trans ?_
    rw [hsum, div_le_iff₀ hpos]
    refine (le_abs_self _).trans (hbound.trans_eq ?_)
    simp only [Measure.real]
    ring
  -- every coordinate is within the swap bound of every other
  have hswap : ∀ j, |μ i| ≤ |μ j| +
      Real.sqrt 2 * H * ∑ r ∈ R, (|ξ r i| + |ξ r j|) := by
    intro j
    have h13 := eventMean_swap_bound S cls c h hE hL hM hB hP ξ i j
    have hr : ∑ r ∈ R, |ξ r i - ξ r j| ≤ ∑ r ∈ R, (|ξ r i| + |ξ r j|) :=
      sum_le_sum fun r _ => abs_sub _ _
    have hc : 0 ≤ Real.sqrt 2 * H := mul_nonneg (Real.sqrt_nonneg _) hH
    have := (abs_sub_abs_le_abs_sub (μ i) (μ j)).trans (h13.trans (mul_le_mul_of_nonneg_left hr hc))
    linarith
  have hrow : ∀ r ∈ R, (∑ j : Fin (N c), |ξ r j|) / N c ≤ rowSize N (cls r) (ξ r) := by
    intro r hr
    have hcr : cls r = c := (mem_filter.1 hr).2
    rw [hcr]
    exact mean_abs_le_rowSize c hn (ξ r)
  have havg := sum_le_sum fun j (_ : j ∈ univ) => hswap j
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_add_distrib, ← mul_sum,
    sum_comm] at havg
  have hc : 0 ≤ Real.sqrt 2 * H := mul_nonneg (Real.sqrt_nonneg _) hH
  have hR : (∑ r ∈ R, ∑ j : Fin (N c), (|ξ r i| + |ξ r j|)) / N c ≤
      ∑ r ∈ R, (|ξ r i| + rowSize N (cls r) (ξ r)) := by
    rw [sum_div]
    refine sum_le_sum fun r hr => ?_
    rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, add_div,
      mul_div_cancel_left₀ _ hn'.ne']
    exact add_le_add_right (hrow r hr) _
  have hfin : |μ i| ≤ (∑ j, |μ j|) / N c + Real.sqrt 2 * H *
      ((∑ r ∈ R, ∑ j : Fin (N c), (|ξ r i| + |ξ r j|)) / N c) := by
    rw [← mul_div_assoc, ← add_div, le_div_iff₀ hn']
    linarith
  refine hfin.trans (add_le_add hmean (mul_le_mul_of_nonneg_left hR hc))

#print axioms mean_abs_le_rowSize
#print axioms eventMean_abs_le

end TensorEngine.VardimReal
