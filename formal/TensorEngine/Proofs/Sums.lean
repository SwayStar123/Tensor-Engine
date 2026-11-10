/- Proofs of the generated claim statements of area Sums (`TensorEngine/Generated/Sums.lean`, generated
   from `tensor_engine/claims/sums.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Sums.lean` checks they use no
   `sorry`.

   Also here: the general second-moment lemmas for sums of PAIRWISE UNCORRELATED terms (only
   E[ξ_i ξ_j] = 0 for i ≠ j, means and second moments are used, never independence), which the Linear and
   Attention proofs import:
   * `integral_sq_sum`: E[(Σ Y_j)²] = Σ_ij E[Y_i Y_j];
   * `second_moment_random_weights`: E[(Σ W_j x_j)²] = s² Σ E[x_j²] for W_j orthogonal in L² and each
     product W_i W_j independent of x_i x_j (x random, e.g. independent of W);
   * `second_moment_weighted_uncorr`: the same for fixed x;
   * `weighted_mean_plus_noise_uncorr`: E[(Σ w_j (μ_j + ξ_j))²] = (Σ w μ)² + (Σ w²) s²;
   * `uncorrelated_of_iIndepFun`: independent, mean-zero terms are pairwise uncorrelated (so the
     round-1 independent statements are corollaries). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Sums
import TensorEngine.OpsReal
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.SumsBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

section General

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

end General

/-! ### Claims -/

theorem sum_of_mean_plus_noise_scaling_holds : sum_of_mean_plus_noise_scaling := by
  intro N k μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem sum_of_mean_plus_noise_identity_holds : sum_of_mean_plus_noise_identity := by
  intro Ω _ _ K m s ξ hL2 horth hmean hvar
  have h := weighted_mean_plus_noise_uncorr (fun _ => 1) (fun _ => m) s ξ hL2 horth hmean hvar
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one] at h
  simp only [sumFin_eq_sum, h]
  ring

/-- The round-1 statement (independent terms) as a corollary of the uncorrelated one. -/
theorem sum_of_mean_plus_noise_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (K : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ)
    (hL2 : ∀ j, MemLp (ξ j) 2) (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0)
    (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.sumFin K fun j => m + ξ j ω) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2 :=
  sum_of_mean_plus_noise_identity_holds K m s ξ hL2 (uncorrelated_of_iIndepFun ξ hL2 hind hmean) hmean hvar

theorem equicorrelated_sum_scaling_holds : equicorrelated_sum_scaling := by
  intro N k e hN
  rw [rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_neg hN.le, ← Real.rpow_add hN]
  congr 1 <;> congr 1 <;> ring

theorem equicorrelated_sum_identity_holds : equicorrelated_sum_identity := by
  refine ⟨?_, fun K x y => ?_⟩
  swap
  · -- the aligned bound and Cauchy-Schwarz, for every x, y
    simp only [sumFin_eq_sum]
    refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x fun _ => (1 : ℝ)
    simp only [mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    exact h.trans_eq (mul_comm _ _)
  intro Ω _ _ K v c X hL2 hvar hcorr
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have hdiag : ∀ i, ∫ ω, X i ω * X i ω = ∫ ω, (X i ω) ^ 2 := fun i => by simp only [sq]
  -- E[X_i X_j] ≤ (E[X_i²] + E[X_j²]) / 2, from E[(X_i - X_j)²] ≥ 0
  have hpair : ∀ i j, ∫ ω, X i ω * X j ω ≤ ((∫ ω, (X i ω) ^ 2) + ∫ ω, (X j ω) ^ 2) / 2 := by
    intro i j
    have h0 : 0 ≤ ∫ ω, (X i ω - X j ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
    have i1 : Integrable (fun ω => X i ω ^ 2) := (hL2 i).integrable_sq
    have i2 : Integrable (fun ω => X j ω ^ 2) := (hL2 j).integrable_sq
    have i3 : Integrable (fun ω => 2 * (X i ω * X j ω)) := ((hL2 i).integrable_mul (hL2 j)).const_mul 2
    have hexp : ∫ ω, (X i ω - X j ω) ^ 2
        = (∫ ω, X i ω ^ 2) + (∫ ω, X j ω ^ 2) - 2 * ∫ ω, X i ω * X j ω :=
      calc ∫ ω, (X i ω - X j ω) ^ 2 = ∫ ω, (X i ω ^ 2 + X j ω ^ 2) - 2 * (X i ω * X j ω) := by
            congr 1; ext ω; ring
        _ = (∫ ω, (X i ω ^ 2 + X j ω ^ 2)) - ∫ ω, 2 * (X i ω * X j ω) := integral_sub (i1.add i2) i3
        _ = (∫ ω, X i ω ^ 2) + (∫ ω, X j ω ^ 2) - 2 * ∫ ω, X i ω * X j ω := by
            rw [integral_add i1 i2, integral_const_mul]
    linarith
  have htot : ∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2 = (K : ℝ) * v + (K : ℝ) * ((K : ℝ) - 1) * c := by
    simp only [sumFin_eq_sum]
    rw [integral_sq_sum X fun i j => (hL2 i).integrable_mul (hL2 j)]
    have h := sum_offdiag (fun i j => ∫ ω, X i ω * X j ω)
    simp only [hdiag] at h
    linarith
  refine ⟨htot, ?_, fun hc0 hcv => ⟨?_, ?_⟩, ?_, fun hK1 => ⟨?_, ?_⟩⟩
  · -- K(K-1)c = Σ_{i≠j} E[X_i X_j] ≤ Σ_{i≠j} (E X_i² + E X_j²)/2 = (K - 1) Σ_j E X_j² = K(K-1)v
    rw [← hcorr]
    have hle : ∑ i, ∑ j, (if i = j then 0 else ∫ ω, X i ω * X j ω)
        ≤ ∑ i, ∑ j, (if i = j then 0 else ((∫ ω, (X i ω) ^ 2) + ∫ ω, (X j ω) ^ 2) / 2) := by
      refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
      split_ifs
      · exact le_rfl
      · exact hpair i j
    have hrhs : ∑ i, ∑ j, (if i = j then 0 else ((∫ ω, (X i ω) ^ 2) + ∫ ω, (X j ω) ^ 2) / 2)
        = (K : ℝ) * ((K : ℝ) - 1) * v := by
      rw [sum_offdiag (fun i j => ((∫ ω, (X i ω) ^ 2) + ∫ ω, (X j ω) ^ 2) / 2)]
      simp only [add_div, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← Finset.sum_div, ← Finset.mul_sum, hvar]
      ring
    linarith
  · rcases Nat.eq_zero_or_pos K with h0 | hpos
    · subst h0; simp
    · have h1 : (1 : ℝ) ≤ K := by exact_mod_cast hpos
      nlinarith [mul_nonneg hK (sub_nonneg.mpr hcv), mul_nonneg (mul_nonneg hK hc0) (sub_nonneg.mpr h1)]
  · nlinarith [mul_nonneg hK hc0]
  · rw [neg_zero, Real.rpow_zero]
    ring
  · have hKpos : (0 : ℝ) < K := by exact_mod_cast hK1
    rw [Real.rpow_neg_one, sq, mul_assoc, mul_inv_cancel₀ hKpos.ne', mul_one]
    linarith
  · have hKpos : (0 : ℝ) < K := by exact_mod_cast hK1
    have : (0 : ℝ) ≤ (K : ℝ) ^ 2 * (K : ℝ) ^ (-(1 : ℝ)) :=
      mul_nonneg (sq_nonneg _) (Real.rpow_nonneg hK _)
    linarith

/-- The equicorrelated case (unit second moments, one common pairwise correlation c) as a corollary:
    E[(Σ X_j)²] = K + K(K-1)c. -/
theorem equicorrelated_sum_uniform {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K : ℕ) (c : ℝ) (X : Fin K → Ω → ℝ) (hL2 : ∀ j, MemLp (X j) 2) (hvar : ∀ j, ∫ ω, (X j ω) ^ 2 = 1)
    (hcorr : ∀ i j, i ≠ j → ∫ ω, X i ω * X j ω = c) :
    ∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2 = (K : ℝ) + (K : ℝ) * ((K : ℝ) - 1) * c := by
  have hv : ∑ j, ∫ ω, (X j ω) ^ 2 = (K : ℝ) * 1 := by simp [hvar]
  have hc : ∑ i, ∑ j, (if i = j then 0 else ∫ ω, X i ω * X j ω) = (K : ℝ) * ((K : ℝ) - 1) * c := by
    have hpt : ∀ i j, (if i = j then 0 else ∫ ω, X i ω * X j ω) = (if i = j then 0 else c) := by
      intro i j
      split_ifs with h
      · rfl
      · exact hcorr i j h
    simp only [hpt]
    rw [sum_offdiag (fun _ _ => c)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  rw [(equicorrelated_sum_identity_holds.1 K 1 c X hL2 hv hc).1]
  ring

/-- LayerNorm's centring: the corollary of `equicorrelated_sum` at c = 0. -/
theorem centred_mean_square_identity_holds : centred_mean_square_identity := by
  intro Ω _ _ n X hL2 hoff
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · subst h0
    simp
  have hn : (0 : ℝ) < n := by exact_mod_cast hpos
  -- E[(Σ X_j)²] = Σ E[X_j²]: `equicorrelated_sum` at c = 0, v the average second moment
  have hS := (equicorrelated_sum_identity_holds.1 n ((∑ i, ∫ ω, (X i ω) ^ 2) / n) 0 X hL2
    (by field_simp) (by rw [hoff]; ring)).1
  simp only [sumFin_eq_sum, mul_zero, add_zero] at hS
  have hpt : ∀ ω, (∑ i, (X i ω - (∑ j, X j ω) / n) ^ 2) / n
      = (∑ i, X i ω ^ 2) / n - (∑ j, X j ω) ^ 2 / n ^ 2 := by
    intro ω
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  simp_rw [hpt]
  have hsq : Integrable (fun ω => (∑ j, X j ω) ^ 2) :=
    (memLp_finsetSum' (Finset.univ : Finset (Fin n)) fun j _ => hL2 j).integrable_sq.congr
      (Filter.Eventually.of_forall fun ω => by simp [Finset.sum_apply])
  rw [integral_sub ((integrable_finsetSum _ fun i _ => (hL2 i).integrable_sq).div_const _) (hsq.div_const _),
    integral_div, integral_div, integral_finsetSum _ fun i _ => (hL2 i).integrable_sq, hS]
  field_simp

end TensorEngine
