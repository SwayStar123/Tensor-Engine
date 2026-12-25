/- Proofs of the generated claim statements of area Sums (`TensorEngine/Generated/Sums.lean`, generated
   from `tensor_engine/claims/sums.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Sums.lean` checks they use no
   `sorry`.

   Also here: `second_moment_weighted_uncorr` and `uncorrelated_of_iIndepFun`, the pairwise-uncorrelated second
   moment (via `Gram.expand_orth`) and its independent-term corollary, which the Linear and Attention proofs import. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.QuadraticDiscriminant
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

/-- Cauchy-Schwarz for integrals, squared: the discriminant of t ↦ E[(t f - g)^2] ≥ 0. -/
theorem integral_mul_sq_le {Ω : Type*} [MeasureSpace Ω] {f g : Ω → ℝ}
    (hf : Integrable (fun ω => f ω ^ 2)) (hg : Integrable (fun ω => g ω ^ 2))
    (hfg : Integrable (fun ω => f ω * g ω)) :
    (∫ ω, f ω * g ω) ^ 2 ≤ (∫ ω, f ω ^ 2) * ∫ ω, g ω ^ 2 := by
  have key : ∀ t : ℝ, 0 ≤ (∫ ω, f ω ^ 2) * (t * t) + (-2 * ∫ ω, f ω * g ω) * t + ∫ ω, g ω ^ 2 := by
    intro t
    have e : ∀ ω, (t * f ω - g ω) ^ 2 = (t * t) * f ω ^ 2 + (-2 * t) * (f ω * g ω) + g ω ^ 2 := fun ω => by
      ring
    have h := integral_nonneg (μ := volume) (f := fun ω => (t * f ω - g ω) ^ 2) fun ω => sq_nonneg _
    have expand : ∫ ω, (t * f ω - g ω) ^ 2
        = (t * t) * (∫ ω, f ω ^ 2) + (-2 * t) * (∫ ω, f ω * g ω) + ∫ ω, g ω ^ 2 := by
      simp_rw [e]
      rw [integral_add, integral_add, integral_const_mul, integral_const_mul]
      · exact hf.const_mul _
      · exact hfg.const_mul _
      · exact (hf.const_mul _).add (hfg.const_mul _)
      · exact hg
    linarith
  have := discrim_le_zero key
  rw [discrim] at this
  nlinarith [this]

/-! ### Claims -/

theorem sum_of_mean_plus_noise_scaling_holds : sum_of_mean_plus_noise_scaling := by
  intro N k μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem sum_of_mean_plus_noise_identity_holds : sum_of_mean_plus_noise_identity := by
  intro Ω _ _ K m s ξ hξ horth hmean hvar
  have e : ∀ ω, Ops.sumFin K (fun j => m + ξ j ω) = ∑ j, 1 * (m + ξ j ω) := fun ω => by
    simp [Ops.sumFin_eq_sum]
  simp_rw [e]
  rw [Gram.expand_mean_noise (fun _ => 1) (fun _ => m) ξ hξ horth hmean]
  simp [hvar]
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
    rw [Gram.expand_sum X (Gram.pairInt_of_memLp hL2)]
    have h := sum_offdiag (fun i j => ∫ ω, X i ω * X j ω)
    simp only [hdiag] at h
    linarith
  refine ⟨htot, ?_, ?_, fun hc0 hcv => ?_, ?_, fun hK1 => ⟨?_, ?_⟩⟩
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
  · -- K(K-1)c ≤ K(K-1) max c 0 ≤ K² max c 0, for every c
    unfold Serves.upper
    rw [htot]
    rcases Nat.eq_zero_or_pos K with h0 | hpos
    · subst h0; simp
    · have h1 : (1 : ℝ) ≤ K := by exact_mod_cast hpos
      nlinarith [mul_nonneg (mul_nonneg hK (sub_nonneg.mpr h1)) (sub_nonneg.mpr (le_max_left c 0)),
        mul_nonneg hK (le_max_right c 0)]
  · rw [htot]
    rcases Nat.eq_zero_or_pos K with h0 | hpos
    · subst h0; simp
    · have h1 : (1 : ℝ) ≤ K := by exact_mod_cast hpos
      nlinarith [mul_nonneg hK (sub_nonneg.mpr hcv), mul_nonneg (mul_nonneg hK hc0) (sub_nonneg.mpr h1)]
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
  rw [(equicorrelated_sum_identity_holds K 1 c X hL2 hv hc).1]
  ring

/-- LayerNorm's centring: the corollary of `equicorrelated_sum` at c = 0. -/
theorem centred_mean_square_identity_holds : centred_mean_square_identity := by
  intro Ω _ _ n X hL2 hoff
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · subst h0
    simp
  have hn : (0 : ℝ) < n := by exact_mod_cast hpos
  -- E[(Σ X_j)²] = Σ E[X_j²]: `equicorrelated_sum` at c = 0, v the average second moment
  have hS := (equicorrelated_sum_identity_holds n ((∑ i, ∫ ω, (X i ω) ^ 2) / n) 0 X hL2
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

/-- A sum of squares: nonnegative, its mean the sum of second moments, its second moment within k^2 of the mean
    squared (`integral_mul_sq_le` on each pair of squares). -/
theorem sum_of_squares_identity_holds : sum_of_squares_identity := by
  intro Ω _ _ n k Y h4 hk
  have hm : ∀ j, AEStronglyMeasurable (Y j) := fun j => (h4 j).aestronglyMeasurable
  have hq : ∀ j, Integrable (fun ω => (Y j ω) ^ 4) := fun j => by
    have h : MemLp (Y j) ((4 : ℕ) : ENNReal) := by simpa using h4 j
    exact (h.integrable_norm_pow (by norm_num)).congr
      (Filter.Eventually.of_forall fun ω => by simp [Real.norm_eq_abs, (show Even 4 by decide).pow_abs])
  have hs : ∀ j, Integrable (fun ω => (Y j ω) ^ 2) := fun j =>
    ((h4 j).mono_exponent (by norm_num : (2 : ENNReal) ≤ 4)).integrable_sq
  have hp : ∀ i j, Integrable (fun ω => (Y i ω) ^ 2 * (Y j ω) ^ 2) := fun i j =>
    (((hq i).add (hq j)).div_const 2).mono' (((hm i).pow 2).mul ((hm j).pow 2))
      (Filter.Eventually.of_forall fun ω => by
        show |(Y i ω) ^ 2 * (Y j ω) ^ 2| ≤ ((Y i ω) ^ 4 + (Y j ω) ^ 4) / 2
        rw [abs_of_nonneg (by positivity)]
        nlinarith [sq_nonneg ((Y i ω) ^ 2 - (Y j ω) ^ 2)])
  have hsq : ∀ ω, (∑ j, (Y j ω) ^ 2) ^ 2 = ∑ i, ∑ j, (Y i ω) ^ 2 * (Y j ω) ^ 2 := fun ω => by
    rw [sq, Finset.sum_mul_sum]
  have hS2 : Integrable (fun ω => (∑ j, (Y j ω) ^ 2) ^ 2) := by
    simp_rw [hsq]
    exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hp i j
  have hS : ∫ ω, ∑ j, (Y j ω) ^ 2 = ∑ j, ∫ ω, (Y j ω) ^ 2 := integral_finsetSum _ fun j _ => hs j
  refine ⟨fun ω => Finset.sum_nonneg fun j _ => sq_nonneg _, hS, ?_, ?_⟩
  · -- Jensen: Cauchy-Schwarz against the constant 1
    have h := integral_mul_sq_le (f := fun ω => ∑ j, (Y j ω) ^ 2) (g := fun _ => (1 : ℝ)) hS2
      (by simp) (by simpa using integrable_finsetSum _ fun j _ => hs j)
    simpa using h
  · have hpair : ∀ i j, ∫ ω, (Y i ω) ^ 2 * (Y j ω) ^ 2
        ≤ k ^ 2 * (∫ ω, (Y i ω) ^ 2) * ∫ ω, (Y j ω) ^ 2 := fun i j => by
      have cs := integral_mul_sq_le (f := fun ω => (Y i ω) ^ 2) (g := fun ω => (Y j ω) ^ 2)
        (by simpa [← pow_mul] using hq i) (by simpa [← pow_mul] using hq j) (hp i j)
      simp only [← pow_mul] at cs
      have a0 : 0 ≤ ∫ ω, (Y i ω) ^ 4 := integral_nonneg fun ω => by positivity
      have b0 : 0 ≤ ∫ ω, (Y j ω) ^ 4 := integral_nonneg fun ω => by positivity
      have mi : 0 ≤ ∫ ω, (Y i ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
      have mj : 0 ≤ ∫ ω, (Y j ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
      have hb : (∫ ω, (Y i ω) ^ 2 * (Y j ω) ^ 2) ^ 2 ≤ (k ^ 2 * (∫ ω, (Y i ω) ^ 2) * ∫ ω, (Y j ω) ^ 2) ^ 2 :=
        cs.trans (by nlinarith [mul_le_mul (hk i) (hk j) b0 (a0.trans (hk i))])
      exact (abs_le_of_sq_le_sq hb (by positivity)).trans' (le_abs_self _)
    calc ∫ ω, (∑ j, (Y j ω) ^ 2) ^ 2 = ∑ i, ∑ j, ∫ ω, (Y i ω) ^ 2 * (Y j ω) ^ 2 := by
          simp_rw [hsq]
          rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hp i j]
          exact Finset.sum_congr rfl fun i _ => integral_finsetSum _ fun j _ => hp i j
      _ ≤ ∑ i, ∑ j, k ^ 2 * (∫ ω, (Y i ω) ^ 2) * ∫ ω, (Y j ω) ^ 2 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpair i j
      _ = k ^ 2 * (∑ j, ∫ ω, (Y j ω) ^ 2) ^ 2 := by
          rw [sq (∑ j, _), Finset.sum_mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring

end TensorEngine
