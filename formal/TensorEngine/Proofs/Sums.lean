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
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### General lemmas: sums of pairwise uncorrelated terms -/

section General

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- E[(Σ_j Y_j)²] = Σ_i Σ_j E[Y_i Y_j] when every product Y_i Y_j is integrable. -/
theorem integral_sq_sum {n : ℕ} (Y : Fin n → Ω → ℝ) (hint : ∀ i j, Integrable (fun ω => Y i ω * Y j ω)) :
    ∫ ω, (∑ j, Y j ω) ^ 2 = ∑ i, ∑ j, ∫ ω, Y i ω * Y j ω := by
  calc ∫ ω, (∑ j, Y j ω) ^ 2 = ∫ ω, ∑ i, ∑ j, Y i ω * Y j ω := by
        congr 1; ext ω
        rw [sq, Finset.sum_mul_sum]
    _ = ∑ i, ∑ j, ∫ ω, Y i ω * Y j ω := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
        exact Finset.sum_congr rfl fun i _ => integral_finsetSum _ fun j _ => hint i j

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Independent, mean-zero terms in L² are pairwise uncorrelated: E[ξ_i ξ_j] = E ξ_i E ξ_j = 0. -/
theorem uncorrelated_of_iIndepFun {n : ℕ} (ξ : Fin n → Ω → ℝ) (hL2 : ∀ j, MemLp (ξ j) 2)
    (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0) :
    ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0 := by
  intro i j h
  rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
    (hL2 j).aestronglyMeasurable, hmean i, zero_mul]

/-- E[(Σ_j W_j x_j)²] = s² Σ_j E[x_j²] for random weights W_j in L² with E[W_i W_j] = 0 (i ≠ j),
    E[W_j²] = s², and random inputs x_j in L² such that each product W_i W_j is independent of x_i x_j
    (e.g. the vector W independent of the vector x). Neither mean zero nor independence among the W_j or
    among the x_j is used. -/
theorem second_moment_random_weights {n : ℕ} (s : ℝ) (W x : Fin n → Ω → ℝ)
    (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0) (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2)
    (hind : ∀ i j, IndepFun (fun ω => W i ω * W j ω) (fun ω => x i ω * x j ω)) :
    ∫ ω, (∑ j, W j ω * x j ω) ^ 2 = s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2 := by
  have hprod : ∀ i j, ∫ ω, (W i ω * x i ω) * (W j ω * x j ω)
      = (∫ ω, W i ω * W j ω) * ∫ ω, x i ω * x j ω := by
    intro i j
    rw [← (hind i j).integral_fun_mul_eq_mul_integral ((hW i).integrable_mul (hW j)).aestronglyMeasurable
      ((hx i).integrable_mul (hx j)).aestronglyMeasurable]
    congr 1; ext ω; ring
  have hint : ∀ i j, Integrable (fun ω => (W i ω * x i ω) * (W j ω * x j ω)) := by
    intro i j
    have h := (hind i j).integrable_mul ((hW i).integrable_mul (hW j)) ((hx i).integrable_mul (hx j))
    refine h.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Pi.mul_apply]
    ring
  rw [integral_sq_sum (fun j ω => W j ω * x j ω) hint]
  simp only [hprod]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hji => by rw [horth i j (Ne.symm hji), zero_mul])
    (fun h => absurd (Finset.mem_univ i) h)]
  rw [show (∫ ω, W i ω * W i ω) = s ^ 2 by simpa [sq] using hvar i]
  simp [sq]

/-- E[(Σ_j W_j x_j)²] = s² Σ_j x_j² for fixed x and weights W_j in L² with E[W_i W_j] = 0 (i ≠ j) and
    E[W_j²] = s² (pairwise uncorrelated with mean zero, or more generally orthogonal in L²). -/
theorem second_moment_weighted_uncorr {n : ℕ} (s : ℝ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hL2 : ∀ j, MemLp (W j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0)
    (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2 := by
  have h := second_moment_random_weights s W (fun j _ => x j) hL2 (fun j => memLp_const (x j)) horth hvar
    (fun i j => indepFun_const_right _ (x i * x j))
  simpa using h

/-- E[(Σ_j w_j (μ_j + ξ_j))²] = (Σ_j w_j μ_j)² + (Σ_j w_j²) s² for pairwise uncorrelated, mean-zero ξ_j
    in L² of second moment s², fixed weights w and means μ. -/
theorem weighted_mean_plus_noise_uncorr {n : ℕ} (w μ : Fin n → ℝ) (s : ℝ) (ξ : Fin n → Ω → ℝ)
    (hL2 : ∀ j, MemLp (ξ j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0)
    (hmean : ∀ j, ∫ ω, ξ j ω = 0) (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, w j * (μ j + ξ j ω)) ^ 2 = (∑ j, w j * μ j) ^ 2 + (∑ j, w j ^ 2) * s ^ 2 := by
  set X : Ω → ℝ := fun ω => ∑ j, ξ j ω * w j with hX
  set A : ℝ := ∑ j, w j * μ j with hA
  have hnoise : ∫ ω, X ω ^ 2 = s ^ 2 * ∑ j, w j ^ 2 :=
    second_moment_weighted_uncorr s ξ w hL2 horth hvar
  have hXL2 : MemLp X 2 := memLp_finsetSum _ fun j _ => (hL2 j).mul_const (w j)
  have hXint : Integrable X := hXL2.integrable one_le_two
  have hXmean : ∫ ω, X ω = 0 := by
    rw [hX, integral_finsetSum _ fun j _ => ((hL2 j).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hexpand : ∀ ω, (∑ j, w j * (μ j + ξ j ω)) ^ 2 = A ^ 2 + (2 * A) * X ω + X ω ^ 2 := by
    intro ω
    have : ∑ j, w j * (μ j + ξ j ω) = A + X ω := by
      rw [hX, hA, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]
    ring
  simp_rw [hexpand]
  have hlin : Integrable (fun ω => A ^ 2 + (2 * A) * X ω) :=
    (integrable_const _).add (hXint.const_mul _)
  rw [integral_add hlin hXL2.integrable_sq, integral_add (integrable_const _) (hXint.const_mul _),
    integral_const, integral_const_mul, hXmean, hnoise]
  simp
  ring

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

/-- Σ_i Σ_j (if i = j then 0 else f i j) = Σ_i Σ_j f i j - Σ_i f i i (the off-diagonal part of a double sum). -/
theorem sum_offdiag {n : ℕ} (f : Fin n → Fin n → ℝ) :
    ∑ i, ∑ j, (if i = j then 0 else f i j) = ∑ i, ∑ j, f i j - ∑ i, f i i := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpt : ∀ j, (if i = j then 0 else f i j) = f i j - (if i = j then f i j else 0) := fun j => by
    split_ifs with h
    · subst h; ring
    · ring
  simp only [hpt, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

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
  rw [(equicorrelated_sum_identity_holds K 1 c X hL2 hv hc).1]
  ring

end TensorEngine
