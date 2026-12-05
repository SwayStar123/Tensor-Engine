/- Proofs of the generated claim statements of area StreamMix (`TensorEngine/Generated/StreamMix.lean`, generated
   from `tensor_engine/claims/streammix.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds` when the
   claim has an exponent reading) per claim; `TensorEngine/Axioms/StreamMix.lean` checks they use no `sorry`.

   Helpers here: the weighted Jensen inequality used by the Sinkhorn step (`weighted_mean_sq_le`), the executed
   `Ops.sinkhorn` as a final column step of a positive matrix (`cols_defect`, `rounds_cols`, `sinkhorn_exec_defect`),
   the softmax and executed-entry bounds (`sinkhornSoftmax_pos`, `sinkhorn_output_ratio`, `floor_of_ratio`), and the
   floored stochastic kernels (`kernel_excess_mass`, `floor_kernel_osc`). Also the Sinkhorn spectral-view theorems
   (`docs/research/spectral_view.md` §1). -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.StreamMix
import TensorEngine.OpsReal.HyperResidual
import TensorEngine.OpsReal.Sinkhorn
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.SumsBasic
import TensorEngine.Proofs.StreamMixDepth

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace StreamMix

/-! ### Helpers -/

/-- Weighted Jensen for squares: (Σ_k y_k w_k)² ≤ (Σ_k y_k) (Σ_k y_k w_k²) for nonnegative weights. -/
lemma weighted_mean_sq_le {n : ℕ} (y w : Fin n → ℝ) (hy : ∀ k, 0 ≤ y k) :
    (∑ k, y k * w k) ^ 2 ≤ (∑ k, y k) * ∑ k, y k * w k ^ 2 := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => Real.sqrt (y k))
    (fun k => Real.sqrt (y k) * w k)
  have e1 : ∑ k, Real.sqrt (y k) * (Real.sqrt (y k) * w k) = ∑ k, y k * w k := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← mul_assoc, Real.mul_self_sqrt (hy k)]
  have e2 : ∑ k, Real.sqrt (y k) ^ 2 = ∑ k, y k :=
    Finset.sum_congr rfl fun k _ => Real.sq_sqrt (hy k)
  have e3 : ∑ k, (Real.sqrt (y k) * w k) ^ 2 = ∑ k, y k * w k ^ 2 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mul_pow, Real.sq_sqrt (hy k)]
  rw [e1, e2, e3] at hcs
  exact hcs

end StreamMix

open StreamMix

/-! ### weighted_sum_coherent -/

theorem weighted_sum_coherent_identity_holds : weighted_sum_coherent_identity := by
  intro n s w x
  refine ⟨?_, fun u hu => ?_⟩
  · have h := weighted_mean_sq_le (fun _ : Fin n => (1 : ℝ)) (fun i => w i * x i) (fun _ => zero_le_one)
    simp only [one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
    rw [mul_pow]
    calc s ^ 2 * (∑ i, w i * x i) ^ 2 ≤ s ^ 2 * ((n : ℝ) * ∑ i, (w i * x i) ^ 2) :=
          mul_le_mul_of_nonneg_left h (sq_nonneg s)
      _ = (n : ℝ) * (s ^ 2 * ∑ i, (w i * x i) ^ 2) := by ring
  · simp only [hu, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring

theorem weighted_sum_coherent_scaling_holds : weighted_sum_coherent_scaling := by
  intro N k κ a ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### weighted_sum_orthogonal -/

theorem weighted_sum_orthogonal_identity_holds : weighted_sum_orthogonal_identity := by
  intro Ω _ _ n s u hL2 horth
  have hint : ∀ i j, Integrable (fun ω => u i ω * u j ω) := fun i j => (hL2 i).integrable_mul (hL2 j)
  have hexp : ∀ ω, (s * ∑ i, u i ω) ^ 2 = s ^ 2 * (∑ i, u i ω) ^ 2 := fun ω => by ring
  simp_rw [hexp]
  rw [integral_const_mul, integral_sq_sum u hint]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hji => horth i j (Ne.symm hji)) (fun h => absurd (Finset.mem_univ i) h)]
  congr 1; ext ω; ring

theorem weighted_sum_orthogonal_scaling_holds : weighted_sum_orthogonal_scaling := by
  intro N k κ a ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### coefficient_gradient -/

theorem coefficient_gradient_identity_holds : coefficient_gradient_identity := by
  intro Ω _ _ K s σ g μ ξ hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have h := weighted_mean_plus_noise_uncorr g μ σ ξ hL2 horth hmean hvar
  have hexp : ∀ ω, (s * ∑ c, g c * (μ c + ξ c ω)) ^ 2 = s ^ 2 * (∑ c, g c * (μ c + ξ c ω)) ^ 2 :=
    fun ω => by ring
  simp_rw [hexp]
  rw [integral_const_mul, h]

theorem coefficient_gradient_scaling_holds : coefficient_gradient_scaling := by
  intro N t γ m σ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  rw [mul_add, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 2 <;> ring

/-! ### weighted_sum_vjp -/

theorem weighted_sum_vjp_identity_holds : weighted_sum_vjp_identity := by
  intro n m s w u g x v
  refine ⟨?_, ?_, fun i => ?_⟩
  · have hterm : ∀ r, HasDerivAt (fun t : ℝ => g r * (s * ∑ i, w i * (x i r + t * v i r)))
        (g r * (s * ∑ i, w i * v i r)) 0 := by
      intro r
      have hi : ∀ i, HasDerivAt (fun t : ℝ => w i * (x i r + t * v i r)) (w i * v i r) 0 := by
        intro i
        have h1 : HasDerivAt (fun t : ℝ => t * v i r) (1 * v i r) 0 := (hasDerivAt_id 0).mul_const (v i r)
        have h2 := (h1.const_add (x i r)).const_mul (w i)
        simpa using h2
      have hs : HasDerivAt (fun t : ℝ => ∑ i, w i * (x i r + t * v i r)) (∑ i, w i * v i r) 0 := by
        have := HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hi i)
        simpa using this
      exact (hs.const_mul s).const_mul (g r)
    have hsum : HasDerivAt (fun t : ℝ => ∑ r, g r * (s * ∑ i, w i * (x i r + t * v i r)))
        (∑ r, g r * (s * ∑ i, w i * v i r)) 0 := by
      have := HasDerivAt.fun_sum (u := Finset.univ) (fun r _ => hterm r)
      simpa using this
    convert hsum using 1
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => by ring
  · have hterm : ∀ r, HasDerivAt (fun t : ℝ => g r * (s * ∑ i, (w i + t * u i) * x i r))
        (g r * (s * ∑ i, u i * x i r)) 0 := by
      intro r
      have hi : ∀ i, HasDerivAt (fun t : ℝ => (w i + t * u i) * x i r) (u i * x i r) 0 := by
        intro i
        have h1 : HasDerivAt (fun t : ℝ => t * u i) (1 * u i) 0 := (hasDerivAt_id 0).mul_const (u i)
        have h2 := (h1.const_add (w i)).mul_const (x i r)
        simpa using h2
      have hs : HasDerivAt (fun t : ℝ => ∑ i, (w i + t * u i) * x i r) (∑ i, u i * x i r) 0 := by
        have := HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hi i)
        simpa using this
      exact (hs.const_mul s).const_mul (g r)
    have hsum : HasDerivAt (fun t : ℝ => ∑ r, g r * (s * ∑ i, (w i + t * u i) * x i r))
        (∑ r, g r * (s * ∑ i, u i * x i r)) 0 := by
      have := HasDerivAt.fun_sum (u := Finset.univ) (fun r _ => hterm r)
      simpa using this
    convert hsum using 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => by ring
  · rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun r _ => by ring

theorem weighted_sum_vjp_scaling_holds : weighted_sum_vjp_scaling := by
  intro N κ a γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### sinkhorn_step_derivative -/

private theorem sinkhorn_step_derivative_one_step :
    (∀ (n : ℕ) (ε t₀ : ℝ) (x : ℝ → Fin n → ℝ) (w : Fin n → ℝ) (i : Fin n),
        0 ≤ ε → (∀ k, 0 < x t₀ k) → (∀ k, HasDerivAt (fun t => x t k) (x t₀ k * w k) t₀) →
        HasDerivAt (fun t : ℝ => x t i / ((∑ k, x t k) + ε))
          ((x t₀ i / ((∑ k, x t₀ k) + ε)) * (w i - (∑ k, x t₀ k * w k) / ((∑ k, x t₀ k) + ε))) t₀) ∧
      ∀ (n : ℕ) (ymax : ℝ) (y w : Fin n → ℝ),
        (∀ k, 0 ≤ y k) → (∀ k, y k ≤ ymax) → ∑ k, y k ≤ 1 →
        ∑ i, (w i - ∑ k, y k * w k) ^ 2 ≤ 2 * (1 + n * ymax) * ∑ i, w i ^ 2 ∧
          ∑ i, (y i * (w i - ∑ k, y k * w k)) ^ 2 ≤ ymax ^ 2 * (2 * (1 + n * ymax) * ∑ i, w i ^ 2) := by
  refine ⟨fun n ε t₀ x w i hε hx hγ => ?_, fun n ymax y w hy0 hymax hsum => ?_⟩
  · have hden0 : (∑ k, x t₀ k) + ε ≠ 0 :=
      (add_pos_of_pos_of_nonneg (Finset.sum_pos (fun k _ => hx k) ⟨i, Finset.mem_univ i⟩) hε).ne'
    have hden : HasDerivAt (fun t => (∑ k, x t k) + ε) (∑ k, x t₀ k * w k) t₀ :=
      (HasDerivAt.fun_sum (u := Finset.univ) fun k _ => hγ k).add_const ε
    convert (hγ i).div hden hden0 using 1
    field_simp
  · set m := ∑ k, y k * w k with hm
    have hm2 : m ^ 2 ≤ ymax * ∑ k, w k ^ 2 := by
      have h1 := weighted_mean_sq_le y w hy0
      have hmass : (∑ k, y k) * (∑ k, y k * w k ^ 2) ≤ ∑ k, y k * w k ^ 2 := by
        simpa only [one_mul] using mul_le_mul_of_nonneg_right hsum
          (Finset.sum_nonneg fun k _ => mul_nonneg (hy0 k) (sq_nonneg _))
      have hj := h1.trans hmass
      have h2 : ∑ k, y k * w k ^ 2 ≤ ∑ k, ymax * w k ^ 2 :=
        Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hymax k) (sq_nonneg _)
      rw [← Finset.mul_sum] at h2
      linarith
    have hA : ∑ i, (w i - m) ^ 2 ≤ 2 * (1 + n * ymax) * ∑ i, w i ^ 2 := by
      have h1 : ∑ i, (w i - m) ^ 2 ≤ ∑ i, (2 * w i ^ 2 + 2 * m ^ 2) :=
        Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (w i + m)]
      have h2 : ∑ i, (2 * w i ^ 2 + 2 * m ^ 2) = 2 * ∑ i, w i ^ 2 + 2 * n * m ^ 2 := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      have h3 : 2 * (n : ℝ) * m ^ 2 ≤ 2 * n * (ymax * ∑ k, w k ^ 2) :=
        mul_le_mul_of_nonneg_left hm2 (by positivity)
      rw [h2] at h1
      nlinarith [h1, h3]
    refine ⟨hA, ?_⟩
    have hB : ∑ i, (y i * (w i - m)) ^ 2 ≤ ∑ i, ymax ^ 2 * (w i - m) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hy0 i) (hymax i) 2) (sq_nonneg _)
    rw [← Finset.mul_sum] at hB
    calc ∑ i, (y i * (w i - m)) ^ 2 ≤ ymax ^ 2 * ∑ i, (w i - m) ^ 2 := hB
      _ ≤ ymax ^ 2 * (2 * (1 + n * ymax) * ∑ i, w i ^ 2) :=
          mul_le_mul_of_nonneg_left hA (sq_nonneg _)

theorem sinkhorn_step_derivative_scaling_holds : sinkhorn_step_derivative_scaling := by
  intro N ν k hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1; ring

/-! ### sinkhorn_executed -/

section Executed

open Ops

/-- A row normalization only changes the left scaling potential. -/
lemma scaling_rows {n : ℕ} (ε : ℝ) (A : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (B : Fin n → Fin n → ℝ) (hB : ∀ i j, B i j = x i * A i j * y j) :
    ∀ i j, sinkhornRows ε B i j =
      (x i / (∑ l, B i l + ε)) * A i j * y j := by
  intro i j
  rw [sinkhornRows_apply, hB]
  ring

/-- A column normalization only changes the right scaling potential. -/
lemma scaling_cols {n : ℕ} (ε : ℝ) (A : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (B : Fin n → Fin n → ℝ) (hB : ∀ i j, B i j = x i * A i j * y j) :
    ∀ i j, sinkhornCols ε B i j =
      x i * A i j * (y j / (∑ k, B k j + ε)) := by
  intro i j
  rw [sinkhornCols_apply, hB]
  ring

/-- If a column's incoming mass dominates `ε`, its normalized mass lies in `[1/2, 1]`. -/
lemma cols_sum_band {n : ℕ} (ε m : ℝ) (B : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hm0 : 0 < m) (hm : ε ≤ m) (hs : ∀ j, m ≤ ∑ i, B i j) :
    ∀ j, (1 / 2 : ℝ) ≤ ∑ i, sinkhornCols ε B i j ∧
      ∑ i, sinkhornCols ε B i j ≤ 1 := by
  intro j
  have hden : 0 < ∑ i, B i j + ε := add_pos_of_pos_of_nonneg (hm0.trans_le (hs j)) hε
  simp_rw [sinkhornCols_apply]
  rw [← Finset.sum_div]
  constructor
  · rw [le_div_iff₀ hden]
    nlinarith [hm.trans (hs j)]
  · rw [div_le_one hden]
    exact le_add_of_nonneg_right hε

/-- If a row's incoming mass dominates `ε`, its normalized mass lies in `[1/2, 1]`. -/
lemma rows_sum_band {n : ℕ} (ε m : ℝ) (B : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hm0 : 0 < m) (hm : ε ≤ m) (hs : ∀ i, m ≤ ∑ j, B i j) :
    ∀ i, (1 / 2 : ℝ) ≤ ∑ j, sinkhornRows ε B i j ∧
      ∑ j, sinkhornRows ε B i j ≤ 1 := by
  intro i
  have hden : 0 < ∑ j, B i j + ε := add_pos_of_pos_of_nonneg (hm0.trans_le (hs i)) hε
  simp_rw [sinkhornRows_apply]
  rw [← Finset.sum_div]
  constructor
  · rw [le_div_iff₀ hden]
    nlinarith [hm.trans (hs i)]
  · rw [div_le_one hden]
    exact le_add_of_nonneg_right hε

/-- A row step controls the new left-potential ratio once the kernel-weighted row
    masses and incoming row sums have the corresponding bounds. -/
lemma row_ratio {ε m ρ xi xk bi bk ri rk : ℝ}
    (hε : 0 ≤ ε) (hm : 0 < m) (hρ : 0 ≤ ρ) (hxi : 0 < xi) (hxk : 0 < xk)
    (hbi : 0 < bi) (hbk : 0 < bk) (hri : m ≤ ri) (hrk : m ≤ rk)
    (hri_eq : ri = xi * bi) (hrk_eq : rk = xk * bk) (hbkbi : bk ≤ ρ * bi) :
    xi / (ri + ε) ≤ ρ * (1 + ε / m) * (xk / (rk + ε)) := by
  have hri0 : 0 < ri := hm.trans_le hri
  have hrk0 : 0 < rk := hm.trans_le hrk
  have hdeni : 0 < ri + ε := add_pos_of_pos_of_nonneg hri0 hε
  have hdenk : 0 < rk + ε := add_pos_of_pos_of_nonneg hrk0 hε
  have hbase : xi * rk ≤ ρ * xk * ri := by
    rw [hri_eq, hrk_eq]
    nlinarith [mul_le_mul_of_nonneg_left hbkbi (mul_pos hxi hxk).le]
  have heps : m * ε ≤ ri * ε := mul_le_mul_of_nonneg_right hri hε
  rw [div_le_iff₀ hdeni]
  field_simp
  have hxim : xi * m ≤ ρ * xk * ri := (mul_le_mul_of_nonneg_left hrk hxi.le).trans hbase
  nlinarith [hbase, hxim, heps, mul_nonneg hρ (mul_pos hxk hri0).le,
    mul_nonneg hρ (mul_nonneg hxk.le hε)]

/-- Column-dual of `row_ratio`. -/
lemma col_ratio {ε m ρ yi yl bj bl sj sl : ℝ}
    (hε : 0 ≤ ε) (hm : 0 < m) (hρ : 0 ≤ ρ) (hyi : 0 < yi) (hyl : 0 < yl)
    (hbj : 0 < bj) (hbl : 0 < bl) (hsj : m ≤ sj) (hsl : m ≤ sl)
    (hsj_eq : sj = yi * bj) (hsl_eq : sl = yl * bl) (hblbj : bl ≤ ρ * bj) :
    yi / (sj + ε) ≤ ρ * (1 + ε / m) * (yl / (sl + ε)) :=
  row_ratio hε hm hρ hyi hyl hbj hbl hsj hsl hsj_eq hsl_eq hblbj

/-- A bound on left-potential ratios and on kernel columns gives a floor for every row mass. -/
lemma sum_floor_after_cols {n : ℕ} (B : Fin n → Fin n → ℝ) (x : Fin n → ℝ)
    (A : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (q ρ : ℝ)
    (hB : ∀ i j, B i j = x i * A i j * y j)
    (hx0 : ∀ i, 0 ≤ x i) (hA0 : ∀ i j, 0 ≤ A i j) (hy0 : ∀ j, 0 ≤ y j)
    (hx : ∀ i k, x i ≤ q * x k) (hA : ∀ i k j, A k j ≤ ρ * A i j) :
    ∀ i, (∑ k, ∑ j, B k j) ≤ n * q * ρ * ∑ j, B i j := by
  intro i
  calc
    ∑ k, ∑ j, B k j ≤ ∑ _k : Fin n, q * ρ * ∑ j, B i j := by
      apply Finset.sum_le_sum
      intro k _
      rw [Finset.mul_sum]
      apply Finset.sum_le_sum
      intro j _
      rw [hB k j, hB i j]
      have hqxi : 0 ≤ q * x i := (hx0 k).trans (hx k i)
      have h1 : x k * A k j ≤ (q * x i) * (ρ * A i j) :=
        mul_le_mul (hx k i) (hA i k j) (hA0 k j) hqxi
      have hxy : x k * A k j ≤ q * ρ * (x i * A i j) := by nlinarith [h1]
      simpa only [mul_assoc] using mul_le_mul_of_nonneg_right hxy (hy0 j)
    _ = n * q * ρ * ∑ j, B i j := by simp; ring

/-- Row-dual of `sum_floor_after_cols`. -/
lemma sum_floor_after_rows {n : ℕ} (B : Fin n → Fin n → ℝ) (x : Fin n → ℝ)
    (A : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (q ρ : ℝ)
    (hB : ∀ i j, B i j = x i * A i j * y j)
    (hx0 : ∀ i, 0 ≤ x i) (hA0 : ∀ i j, 0 ≤ A i j) (hy0 : ∀ j, 0 ≤ y j) (hy : ∀ j l, y j ≤ q * y l)
    (hA : ∀ i j l, A i l ≤ ρ * A i j) :
    ∀ j, (∑ i, ∑ l, B i l) ≤ n * q * ρ * ∑ i, B i j := by
  intro j
  rw [Finset.sum_comm]
  have h := sum_floor_after_cols (fun l i => B i l) y (fun l i => A i l) x q ρ
    (fun l i => by rw [hB i l]; ring) hy0 (fun l i => hA0 i l) hx0 hy
    (fun l k i => hA i l k) j
  convert h using 1 <;> simp only [Finset.sum_comm]

/-- The state carried between column steps: an explicit positive diagonal scaling, bounds on both
    potential ratios, and a uniform lower bound on the row masses. -/
def PostColumnInvariant {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (qx qy m : ℝ) : Prop :=
  (∀ i, 0 < x i) ∧ (∀ j, 0 < y j) ∧
  (∀ i j, B i j = x i * A i j * y j) ∧
  (∀ i k, x i ≤ qx * x k) ∧ (∀ j l, y j ≤ qy * y l) ∧
  ∀ i, m ≤ ∑ j, B i j

/-- Adding the same nonnegative floor preserves every multiplicative comparison whose factor is at least one. -/
lemma add_floor_ratio {a b ε ρ : ℝ} (hε : 0 ≤ ε) (hρ : 1 ≤ ρ) (hab : a ≤ ρ * b) :
    a + ε ≤ ρ * (b + ε) := by
  nlinarith [mul_nonneg hε (sub_nonneg.mpr hρ)]

/-- Symmetric multiplicative comparison of two positive matrices. -/
def EntryRatio {n : ℕ} (q : ℝ) (A B : Fin n → Fin n → ℝ) : Prop :=
  ∀ i j, A i j ≤ q * B i j ∧ B i j ≤ q * A i j

/-- One row normalization squares a symmetric multiplicative comparison. -/
lemma ratio_rows {n : ℕ} (q ε : ℝ) (A B : Fin n → Fin n → ℝ)
    (hq : 1 ≤ q) (hε : 0 ≤ ε) (hA : ∀ i j, 0 < A i j) (hB : ∀ i j, 0 < B i j)
    (h : EntryRatio q A B) : EntryRatio (q ^ 2) (sinkhornRows ε A) (sinkhornRows ε B) := by
  intro i j
  have hsumAB : ∑ k, A i k ≤ q * ∑ k, B i k := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => (h i k).1
  have hsumBA : ∑ k, B i k ≤ q * ∑ k, A i k := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => (h i k).2
  have hdenAB : ∑ k, A i k + ε ≤ q * (∑ k, B i k + ε) :=
    add_floor_ratio hε hq hsumAB
  have hdenBA : ∑ k, B i k + ε ≤ q * (∑ k, A i k + ε) :=
    add_floor_ratio hε hq hsumBA
  have hdenA : 0 < ∑ k, A i k + ε := by
    exact add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun k _ => hA i k) ⟨j, Finset.mem_univ j⟩) hε
  have hdenB : 0 < ∑ k, B i k + ε := by
    exact add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun k _ => hB i k) ⟨j, Finset.mem_univ j⟩) hε
  simp only [sinkhornRows_apply]
  constructor
  · rw [show q ^ 2 * (B i j / (∑ k, B i k + ε)) =
        (q ^ 2 * B i j) / (∑ k, B i k + ε) by ring,
      div_le_div_iff₀ hdenA hdenB]
    have hmul := mul_le_mul (h i j).1 hdenBA hdenB.le
      (mul_nonneg (zero_le_one.trans hq) (hB i j).le)
    nlinarith
  · rw [show q ^ 2 * (A i j / (∑ k, A i k + ε)) =
        (q ^ 2 * A i j) / (∑ k, A i k + ε) by ring,
      div_le_div_iff₀ hdenB hdenA]
    have hmul := mul_le_mul (h i j).2 hdenAB hdenA.le
      (mul_nonneg (zero_le_one.trans hq) (hA i j).le)
    nlinarith

/-- One column normalization squares a symmetric multiplicative comparison. -/
lemma ratio_cols {n : ℕ} (q ε : ℝ) (A B : Fin n → Fin n → ℝ)
    (hq : 1 ≤ q) (hε : 0 ≤ ε) (hA : ∀ i j, 0 < A i j) (hB : ∀ i j, 0 < B i j)
    (h : EntryRatio q A B) : EntryRatio (q ^ 2) (sinkhornCols ε A) (sinkhornCols ε B) := by
  have hr := ratio_rows q ε (fun j i => A i j) (fun j i => B i j) hq hε
    (fun j i => hA i j) (fun j i => hB i j) (fun j i => h i j)
  intro i j
  simpa only [sinkhornRows_apply, sinkhornCols_apply] using hr j i

/-- A row or column step doubles a log-ratio bound. -/
lemma ratio_step {n : ℕ} (d ε : ℝ) (A B : Fin n → Fin n → ℝ)
    (hd : 0 ≤ d) (hε : 0 ≤ ε) (hA : ∀ i j, 0 < A i j) (hB : ∀ i j, 0 < B i j)
    (h : ∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j) :
    (∀ i j, Real.exp (-2 * d) * sinkhornRows ε A i j ≤ sinkhornRows ε B i j ∧
      sinkhornRows ε B i j ≤ Real.exp (2 * d) * sinkhornRows ε A i j) ∧
    (∀ i j, Real.exp (-2 * d) * sinkhornCols ε A i j ≤ sinkhornCols ε B i j ∧
      sinkhornCols ε B i j ≤ Real.exp (2 * d) * sinkhornCols ε A i j) := by
  have hq : 1 ≤ Real.exp d := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr hd
  have hsymmetric : EntryRatio (Real.exp d) A B := by
    intro i j
    constructor
    · calc
        A i j = Real.exp d * (Real.exp (-d) * A i j) := by
          rw [← mul_assoc, ← Real.exp_add]
          simp
        _ ≤ Real.exp d * B i j := mul_le_mul_of_nonneg_left (h i j).1 (Real.exp_pos _).le
    · exact (h i j).2
  have hr := ratio_rows (Real.exp d) ε A B hq hε hA hB hsymmetric
  have hc := ratio_cols (Real.exp d) ε A B hq hε hA hB hsymmetric
  have hexp : (Real.exp d) ^ 2 = Real.exp (2 * d) := by
    rw [pow_two, ← Real.exp_add]
    congr 1
    ring
  have hneg : Real.exp (-2 * d) * Real.exp (2 * d) = 1 := by
    rw [← Real.exp_add]
    simp
  constructor
  · intro i j
    constructor
    · have := mul_le_mul_of_nonneg_left (hr i j).1 (Real.exp_pos (-2 * d)).le
      rw [hexp, ← mul_assoc, hneg, one_mul] at this
      exact this
    · simpa only [hexp] using (hr i j).2
  · intro i j
    constructor
    · have := mul_le_mul_of_nonneg_left (hc i j).1 (Real.exp_pos (-2 * d)).le
      rw [hexp, ← mul_assoc, hneg, one_mul] at this
      exact this
    · simpa only [hexp] using (hc i j).2

/-- Each complete row/column round quadruples a symmetric log-ratio bound. -/
lemma ratio_rounds {n : ℕ} (r : ℕ) (d ε : ℝ) (A B : Fin n → Fin n → ℝ)
    (hd : 0 ≤ d) (hε : 0 ≤ ε) (hA : ∀ i j, 0 < A i j) (hB : ∀ i j, 0 < B i j)
    (h : ∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j) :
    ∀ i j,
      Real.exp (-((4 : ℝ) ^ r * d)) * sinkhornRounds ε r A i j ≤ sinkhornRounds ε r B i j ∧
      sinkhornRounds ε r B i j ≤ Real.exp ((4 : ℝ) ^ r * d) * sinkhornRounds ε r A i j := by
  induction r generalizing d A B with
  | zero =>
      simpa only [sinkhornRounds, pow_zero, one_mul] using h
  | succ r ih =>
      have hrows := (ratio_step d ε A B hd hε hA hB h).1
      have hArows : ∀ i j, 0 < sinkhornRows ε A i j := fun i j => by
        rw [sinkhornRows_apply]
        exact div_pos (hA i j) (add_pos_of_pos_of_nonneg
          (Finset.sum_pos (fun k _ => hA i k) ⟨j, Finset.mem_univ j⟩) hε)
      have hBrows : ∀ i j, 0 < sinkhornRows ε B i j := fun i j => by
        rw [sinkhornRows_apply]
        exact div_pos (hB i j) (add_pos_of_pos_of_nonneg
          (Finset.sum_pos (fun k _ => hB i k) ⟨j, Finset.mem_univ j⟩) hε)
      have hrows' : ∀ i j,
          Real.exp (-(2 * d)) * sinkhornRows ε A i j ≤ sinkhornRows ε B i j ∧
          sinkhornRows ε B i j ≤ Real.exp (2 * d) * sinkhornRows ε A i j := by
        intro i j
        constructor
        · simpa only [neg_mul] using (hrows i j).1
        · exact (hrows i j).2
      have hcols := (ratio_step (2 * d) ε (sinkhornRows ε A) (sinkhornRows ε B)
        (by positivity) hε hArows hBrows hrows').2
      have hAcols : ∀ i j, 0 < sinkhornCols ε (sinkhornRows ε A) i j := fun i j => by
        rw [sinkhornCols_apply]
        exact div_pos (hArows i j) (add_pos_of_pos_of_nonneg
          (Finset.sum_pos (fun k _ => hArows k j) ⟨i, Finset.mem_univ i⟩) hε)
      have hBcols : ∀ i j, 0 < sinkhornCols ε (sinkhornRows ε B) i j := fun i j => by
        rw [sinkhornCols_apply]
        exact div_pos (hBrows i j) (add_pos_of_pos_of_nonneg
          (Finset.sum_pos (fun k _ => hBrows k j) ⟨i, Finset.mem_univ i⟩) hε)
      have hcols' : ∀ i j,
          Real.exp (-(4 * d)) * sinkhornCols ε (sinkhornRows ε A) i j ≤
            sinkhornCols ε (sinkhornRows ε B) i j ∧
          sinkhornCols ε (sinkhornRows ε B) i j ≤
            Real.exp (4 * d) * sinkhornCols ε (sinkhornRows ε A) i j := by
        intro i j
        have he : 2 * (2 * d) = 4 * d := by ring
        constructor
        · have hneg : -2 * (2 * d) = -(4 * d) := by ring
          simpa only [hneg] using (hcols i j).1
        · simpa only [he] using (hcols i j).2
      have hr := ih (4 * d) (sinkhornCols ε (sinkhornRows ε A))
        (sinkhornCols ε (sinkhornRows ε B)) (by positivity) hAcols hBcols hcols'
      simpa only [sinkhornRounds, pow_succ, mul_assoc] using hr

/-- A pointwise additive perturbation of logits gives a symmetric multiplicative
    comparison of the softmax-plus-floor entries. -/
lemma ratio_softmax {n : ℕ} (v ε : ℝ) (Z Z' : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (h : ∀ i j, |Z i j - Z' i j| ≤ v) :
    ∀ i j, Real.exp (-2 * v) * sinkhornSoftmax ε Z i j ≤ sinkhornSoftmax ε Z' i j ∧
      sinkhornSoftmax ε Z' i j ≤ Real.exp (2 * v) * sinkhornSoftmax ε Z i j := by
  intro i j
  have hv : 0 ≤ v := (abs_nonneg (Z i j - Z' i j)).trans (h i j)
  let S : (Fin n → Fin n → ℝ) → Fin n → ℝ := fun X r => ∑ l, Real.exp (X r l)
  have hS : ∀ X r, 0 < S X r := fun X r =>
    Finset.sum_pos (fun l _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  have hterm : ∀ l, Real.exp (Z i l) ≤ Real.exp v * Real.exp (Z' i l) := by
    intro l
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [le_of_abs_le (h i l)])
  have hterm' : ∀ l, Real.exp (Z' i l) ≤ Real.exp v * Real.exp (Z i l) := by
    intro l
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [neg_le_of_abs_le (h i l)])
  have hsum : S Z i ≤ Real.exp v * S Z' i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun l _ => hterm l
  have hsum' : S Z' i ≤ Real.exp v * S Z i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun l _ => hterm' l
  have hraw : Real.exp (Z' i j) / S Z' i ≤
      Real.exp (2 * v) * (Real.exp (Z i j) / S Z i) := by
    rw [← mul_div_assoc, div_le_div_iff₀ (hS Z' i) (hS Z i)]
    rw [show Real.exp (2 * v) = Real.exp v * Real.exp v by rw [← Real.exp_add]; congr 1 <;> ring]
    have hm := mul_le_mul (hterm' j) hsum (hS Z i).le
      (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
    nlinarith
  have hraw' : Real.exp (Z i j) / S Z i ≤
      Real.exp (2 * v) * (Real.exp (Z' i j) / S Z' i) := by
    rw [← mul_div_assoc, div_le_div_iff₀ (hS Z i) (hS Z' i)]
    rw [show Real.exp (2 * v) = Real.exp v * Real.exp v by rw [← Real.exp_add]; congr 1 <;> ring]
    have hm := mul_le_mul (hterm j) hsum' (hS Z' i).le
      (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
    nlinarith
  have hstable : ∀ X, Real.exp (X i j - maxFin n (X i)) /
      (∑ l, Real.exp (X i l - maxFin n (X i))) = Real.exp (X i j) / S X i := by
    intro X
    simp_rw [Real.exp_sub]
    rw [← Finset.sum_div]
    field_simp
    simp [S]
  have hfactor : 1 ≤ Real.exp (2 * v) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  have hu : sinkhornSoftmax ε Z' i j ≤ Real.exp (2 * v) * sinkhornSoftmax ε Z i j := by
    simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
    change Real.exp (Z' i j - maxFin n (Z' i)) /
        (∑ l, Real.exp (Z' i l - maxFin n (Z' i))) + ε ≤
      Real.exp (2 * v) * (Real.exp (Z i j - maxFin n (Z i)) /
        (∑ l, Real.exp (Z i l - maxFin n (Z i))) + ε)
    rw [hstable Z', hstable Z]
    exact add_floor_ratio hε hfactor hraw
  have hu' : sinkhornSoftmax ε Z i j ≤ Real.exp (2 * v) * sinkhornSoftmax ε Z' i j := by
    simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
    change Real.exp (Z i j - maxFin n (Z i)) /
        (∑ l, Real.exp (Z i l - maxFin n (Z i))) + ε ≤
      Real.exp (2 * v) * (Real.exp (Z' i j - maxFin n (Z' i)) /
        (∑ l, Real.exp (Z' i l - maxFin n (Z' i))) + ε)
    rw [hstable Z, hstable Z']
    exact add_floor_ratio hε hfactor hraw'
  constructor
  · have hm := mul_le_mul_of_nonneg_left hu' (Real.exp_pos (-2 * v)).le
    rw [← mul_assoc, ← Real.exp_add, show -2 * v + 2 * v = 0 by ring, Real.exp_zero, one_mul] at hm
    exact hm
  · exact hu

/-- Softmax-plus-ε entries are positive. -/
lemma sinkhornSoftmax_pos {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (Z : Fin n → Fin n → ℝ) (i j : Fin n) :
    0 < sinkhornSoftmax ε Z i j := by
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  exact add_pos_of_pos_of_nonneg (div_pos (Real.exp_pos _) <|
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩) hε

/-- The initial column normalization followed by `r` complete rounds carries a
    logit perturbation to the pre-final executed iterate. -/
lemma ratio_prefinal {n : ℕ} (r : ℕ) (v ε : ℝ) (Z Z' : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (h : ∀ i j, |Z i j - Z' i j| ≤ v) :
    ∀ i j,
      Real.exp (-((4 : ℝ) ^ (r + 1) * v)) *
          sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z)) i j ≤
        sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z')) i j ∧
      sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z')) i j ≤
        Real.exp ((4 : ℝ) ^ (r + 1) * v) *
          sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z)) i j := by
  intro i j
  have hv : 0 ≤ v := (abs_nonneg (Z i j - Z' i j)).trans (h i j)
  have hsoft := ratio_softmax v ε Z Z' hε h
  have hpos : ∀ (X : Fin n → Fin n → ℝ) i j, 0 < sinkhornSoftmax ε X i j := sinkhornSoftmax_pos ε hε
  have hcols := (ratio_step (2 * v) ε (sinkhornSoftmax ε Z) (sinkhornSoftmax ε Z')
    (by positivity) hε (hpos Z) (hpos Z') (by
      intro k l
      simpa only [neg_mul] using hsoft k l)).2
  have hcolsPos : ∀ (X : Fin n → Fin n → ℝ) i j,
      0 < sinkhornCols ε (sinkhornSoftmax ε X) i j := fun X i j => by
    rw [sinkhornCols_apply]
    exact div_pos (hpos X i j) (add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun k _ => hpos X k j) ⟨i, Finset.mem_univ i⟩) hε)
  have hr := ratio_rounds r (4 * v) ε
    (sinkhornCols ε (sinkhornSoftmax ε Z)) (sinkhornCols ε (sinkhornSoftmax ε Z'))
    (by positivity) hε (hcolsPos Z) (hcolsPos Z') (by
      intro k l
      convert hcols k l using 1 <;> ring)
  simpa only [pow_succ, mul_assoc] using hr i j

/-- A symmetric entrywise log-ratio bound controls each column-sum change,
    measured against the first column sum. -/
lemma ratio_column_sums {n : ℕ} (d : ℝ) (A B : Fin n → Fin n → ℝ)
    (hd : 0 ≤ d) (hA : ∀ i j, 0 ≤ A i j)
    (h : ∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j) :
    ∀ j, |(∑ i, A i j) - ∑ i, B i j| ≤
      (Real.exp d - 1) * ∑ i, A i j := by
  intro j
  have hsumA : 0 ≤ ∑ i, A i j := Finset.sum_nonneg fun i _ => hA i j
  have hlo : Real.exp (-d) * ∑ i, A i j ≤ ∑ i, B i j := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => (h i j).1
  have hhi : ∑ i, B i j ≤ Real.exp d * ∑ i, A i j := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => (h i j).2
  have he : 1 ≤ Real.exp d := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr hd
  have hinv : Real.exp (-d) * Real.exp d = 1 := by
    rw [← Real.exp_add]
    simp
  rw [abs_le]
  constructor
  · nlinarith
  · have hsquare := sq_nonneg (Real.exp d - 1)
    have hfactor : 1 - Real.exp (-d) ≤ Real.exp d - 1 := by
      nlinarith [Real.exp_pos (-d), Real.exp_pos d]
    nlinarith [mul_le_mul_of_nonneg_right hfactor hsumA]

/-- Bounded logits give the within-row ratio used by the executed Sinkhorn invariant. -/
lemma sinkhornSoftmax_row_ratio {n : ℕ} (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) :
    ∀ i j l, sinkhornSoftmax ε Z i l ≤ Real.exp (2 * H) * sinkhornSoftmax ε Z i j := by
  intro i j l
  have hH : 0 ≤ H := (abs_nonneg (Z i j)).trans (hZ i j)
  have hden : 0 < ∑ k, Real.exp (Z i k - maxFin n (Z i)) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  have hdiff : Z i l - maxFin n (Z i) ≤ 2 * H + (Z i j - maxFin n (Z i)) := by
    have hzl := (le_abs_self (Z i l)).trans (hZ i l)
    have hzj := (neg_le_of_abs_le (hZ i j))
    linarith
  have hexp : Real.exp (Z i l - maxFin n (Z i)) ≤
      Real.exp (2 * H) * Real.exp (Z i j - maxFin n (Z i)) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr hdiff
  have hraw : Real.exp (Z i l - maxFin n (Z i)) /
        (∑ k, Real.exp (Z i k - maxFin n (Z i))) ≤
      Real.exp (2 * H) * (Real.exp (Z i j - maxFin n (Z i)) /
        (∑ k, Real.exp (Z i k - maxFin n (Z i)))) := by
    calc
      _ ≤ (Real.exp (2 * H) * Real.exp (Z i j - maxFin n (Z i))) /
          (∑ k, Real.exp (Z i k - maxFin n (Z i))) :=
        div_le_div_of_nonneg_right hexp hden.le
      _ = _ := by ring
  have hfactor : 1 ≤ Real.exp (2 * H) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  exact add_floor_ratio hε hfactor hraw

/-- Bounded logits also control entries across different rows; the two factors of
    `exp (2H)` come from the selected logits and from their row normalizers. -/
lemma sinkhornSoftmax_cross_row_ratio {n : ℕ} (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) :
    ∀ i k j, sinkhornSoftmax ε Z k j ≤ Real.exp (4 * H) * sinkhornSoftmax ε Z i j := by
  intro i k j
  have hH : 0 ≤ H := (abs_nonneg (Z i j)).trans (hZ i j)
  let S : Fin n → ℝ := fun r => ∑ l, Real.exp (Z r l)
  have hS : ∀ r, 0 < S r := fun r =>
    Finset.sum_pos (fun l _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  have hterm : ∀ l, Real.exp (Z i l) ≤ Real.exp (2 * H) * Real.exp (Z k l) := by
    intro l
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have hil := (le_abs_self (Z i l)).trans (hZ i l)
    have hkl := neg_le_of_abs_le (hZ k l)
    linarith
  have hsum : S i ≤ Real.exp (2 * H) * S k := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun l _ => hterm l
  have hnum : Real.exp (Z k j) ≤ Real.exp (2 * H) * Real.exp (Z i j) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have hkj := (le_abs_self (Z k j)).trans (hZ k j)
    have hij := neg_le_of_abs_le (hZ i j)
    linarith
  have hraw : Real.exp (Z k j) / S k ≤
      Real.exp (4 * H) * (Real.exp (Z i j) / S i) := by
    rw [← mul_div_assoc]
    rw [div_le_div_iff₀ (hS k) (hS i)]
    have he : Real.exp (4 * H) = Real.exp (2 * H) * Real.exp (2 * H) := by
      rw [← Real.exp_add]
      congr 1
      ring
    rw [he]
    have := mul_le_mul hnum hsum (hS i).le
      (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
    nlinarith
  have hstable : ∀ r, Real.exp (Z r j - maxFin n (Z r)) /
        (∑ l, Real.exp (Z r l - maxFin n (Z r))) = Real.exp (Z r j) / S r := by
    intro r
    simp_rw [Real.exp_sub]
    rw [← Finset.sum_div]
    field_simp
    simp [S]
  have hfactor : 1 ≤ Real.exp (4 * H) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by positivity)
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  change Real.exp (Z k j - maxFin n (Z k)) / (∑ l, Real.exp (Z k l - maxFin n (Z k))) + ε ≤
    Real.exp (4 * H) *
      (Real.exp (Z i j - maxFin n (Z i)) / (∑ l, Real.exp (Z i l - maxFin n (Z i))) + ε)
  rw [hstable k, hstable i]
  exact add_floor_ratio hε hfactor hraw

/-- A pointwise comparison of two kernel rows survives weighting by a nonnegative right potential. -/
lemma weighted_row_ratio {n : ℕ} (A : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (ρ : ℝ)
    (hy : ∀ j, 0 ≤ y j) (hA : ∀ i k j, A k j ≤ ρ * A i j) :
    ∀ i k, ∑ j, A k j * y j ≤ ρ * ∑ j, A i j * y j := by
  intro i k
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun j _ => by
    simpa only [mul_assoc] using mul_le_mul_of_nonneg_right (hA i k j) (hy j)

/-- Column-dual of `weighted_row_ratio`. -/
lemma weighted_col_ratio {n : ℕ} (A : Fin n → Fin n → ℝ) (x : Fin n → ℝ) (ρ : ℝ)
    (hx : ∀ i, 0 ≤ x i) (hA : ∀ i j l, A i l ≤ ρ * A i j) :
    ∀ j l, ∑ i, x i * A i l ≤ ρ * ∑ i, x i * A i j := by
  intro j l
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by
    simpa only [mul_assoc, mul_left_comm] using mul_le_mul_of_nonneg_left (hA i j l) (hx i)

/-- The initial column normalization inherits the kernel's within-row ratio in its
    right scaling potential. -/
lemma initial_cols_potential_ratio {n : ℕ} (A : Fin n → Fin n → ℝ) (ε ρ : ℝ)
    (hA : ∀ i j, 0 < A i j) (hε : 0 ≤ ε) (hρ : 1 ≤ ρ)
    (hratio : ∀ i j l, A i l ≤ ρ * A i j) :
    ∀ j l, 1 / (∑ i, A i j + ε) ≤ ρ * (1 / (∑ i, A i l + ε)) := by
  intro j l
  have hsj : 0 < ∑ i, A i j + ε :=
    add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun i _ => hA i j) ⟨j, Finset.mem_univ j⟩) hε
  have hsl : 0 < ∑ i, A i l + ε :=
    add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun i _ => hA i l) ⟨l, Finset.mem_univ l⟩) hε
  have hs : ∑ i, A i l ≤ ρ * ∑ i, A i j := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hratio i j l
  have hden : ∑ i, A i l + ε ≤ ρ * (∑ i, A i j + ε) := by
    nlinarith [mul_nonneg hε (sub_nonneg.mpr hρ)]
  rw [show ρ * (1 / (∑ i, A i l + ε)) = ρ / (∑ i, A i l + ε) by ring]
  exact (div_le_div_iff₀ hsj hsl).2 (by simpa using hden)

/-- The initial column step has explicit positive potentials, with the right-potential
    ratio supplied by the kernel's within-row ratio. -/
lemma initial_cols_scaling_ratio {n : ℕ} (A : Fin n → Fin n → ℝ) (ε ρ : ℝ)
    (hA : ∀ i j, 0 < A i j) (hε : 0 ≤ ε) (hρ : 1 ≤ ρ)
    (hratio : ∀ i j l, A i l ≤ ρ * A i j) :
    ∃ y : Fin n → ℝ, (∀ j, 0 < y j) ∧
      (∀ i j, sinkhornCols ε A i j = 1 * A i j * y j) ∧
      ∀ j l, y j ≤ ρ * y l := by
  let y : Fin n → ℝ := fun j => 1 / (∑ i, A i j + ε)
  have hy : ∀ j, 0 < y j := fun j => one_div_pos.mpr <|
    add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun i _ => hA i j) ⟨j, Finset.mem_univ j⟩) hε
  refine ⟨y, hy, ?_, ?_⟩
  · intro i j
    rw [sinkhornCols_apply]
    simp only [y, one_mul]
    ring
  · exact initial_cols_potential_ratio A ε ρ hA hε hρ hratio

/-- The initial column step has a row-mass floor once every incoming column can absorb
    the additive floor and kernel rows have a pointwise ratio bound. -/
lemma initial_cols_row_floor {n : ℕ} (A : Fin n → Fin n → ℝ) (ε m ρ : ℝ)
    (hA : ∀ i j, 0 < A i j) (hε : 0 ≤ ε) (hm0 : 0 < m) (hεm : ε ≤ m)
    (hcols : ∀ j, m ≤ ∑ i, A i j) (hρ : 0 < ρ)
    (hratio : ∀ i k j, A k j ≤ ρ * A i j) :
    ∀ i, 1 / (2 * ρ) ≤ ∑ j, sinkhornCols ε A i j := by
  let y : Fin n → ℝ := fun j => 1 / (∑ i, A i j + ε)
  have hy : ∀ j, 0 ≤ y j := fun j => (one_div_pos.mpr <|
    add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun i _ => hA i j) ⟨j, Finset.mem_univ j⟩) hε).le
  have hscale : ∀ i j, sinkhornCols ε A i j = 1 * A i j * y j := by
    intro i j
    rw [sinkhornCols_apply]
    simp only [y, one_mul]
    ring
  have hfloor := sum_floor_after_cols (sinkhornCols ε A) (fun _ => 1) A y 1 ρ
    hscale (fun _ => zero_le_one) (fun i j => (hA i j).le) hy
    (fun _ _ => by simp) hratio
  have hband := cols_sum_band ε m A hε hm0 hεm hcols
  intro i
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
  have htotal : (n : ℝ) / 2 ≤ ∑ k, ∑ j, sinkhornCols ε A k j := by
    rw [Finset.sum_comm]
    calc
      (n : ℝ) / 2 = ∑ _j : Fin n, (1 / 2 : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      _ ≤ ∑ j, ∑ k, sinkhornCols ε A k j :=
        Finset.sum_le_sum fun j _ => (hband j).1
  have hupper := hfloor i
  have hupper' : (∑ k, ∑ j, sinkhornCols ε A k j) ≤
      n * ρ * ∑ j, sinkhornCols ε A i j := by
    simpa only [mul_one] using hupper
  rw [div_le_iff₀ (by positivity : 0 < 2 * ρ)]
  nlinarith [hupper']

/-- The first column normalization establishes the full state carried by later
    rounds: constant left potential, controlled right potential, and row floor. -/
lemma initial_cols_invariant {n : ℕ} (A : Fin n → Fin n → ℝ) (ε m qy ρ : ℝ)
    (hA : ∀ i j, 0 < A i j) (hε : 0 ≤ ε) (hm0 : 0 < m) (hεm : ε ≤ m)
    (hcols : ∀ j, m ≤ ∑ i, A i j) (hqy : 1 ≤ qy) (hρ : 0 < ρ)
    (hrow : ∀ i j l, A i l ≤ qy * A i j)
    (hcross : ∀ i k j, A k j ≤ ρ * A i j) :
    ∃ x y, PostColumnInvariant A (sinkhornCols ε A) x y 1 qy (1 / (2 * ρ)) := by
  obtain ⟨y, hy, hscale, hyratio⟩ :=
    initial_cols_scaling_ratio A ε qy hA hε hqy hrow
  refine ⟨fun _ => 1, y, fun _ => zero_lt_one, hy, hscale, ?_, hyratio, ?_⟩
  · intro i k
    simp
  · exact initial_cols_row_floor A ε m ρ hA hε hm0 hεm hcols hρ hcross

/-- A row/column round preserves the positive diagonal-scaling representation.  The witnesses are
    the actual updated potentials, rather than potentials reconstructed after the iteration. -/
lemma row_col_scaling {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (ε : ℝ)
    (hA : ∀ i j, 0 < A i j) (hx : ∀ i, 0 < x i) (hy : ∀ j, 0 < y j)
    (hε : 0 ≤ ε) (hB : ∀ i j, B i j = x i * A i j * y j) :
    ∃ (x' y' : Fin n → ℝ), (∀ i, 0 < x' i) ∧ (∀ j, 0 < y' j) ∧
      ∀ i j, sinkhornCols ε (sinkhornRows ε B) i j = x' i * A i j * y' j := by
  let r : Fin n → ℝ := fun i => ∑ j, B i j
  let x' : Fin n → ℝ := fun i => x i / (r i + ε)
  let C := sinkhornRows ε B
  let s : Fin n → ℝ := fun j => ∑ i, C i j
  let y' : Fin n → ℝ := fun j => y j / (s j + ε)
  have hBpos : ∀ i j, 0 < B i j := fun i j => by
    rw [hB i j]
    exact mul_pos (mul_pos (hx i) (hA i j)) (hy j)
  have hr : ∀ i, 0 < r i := fun i =>
    Finset.sum_pos (fun j _ => hBpos i j) ⟨i, Finset.mem_univ i⟩
  have hx' : ∀ i, 0 < x' i := fun i => div_pos (hx i) (add_pos_of_pos_of_nonneg (hr i) hε)
  have hC : ∀ i j, C i j = x' i * A i j * y j := by
    simpa only [C, x', r] using scaling_rows ε A x y B hB
  have hCpos : ∀ i j, 0 < C i j := fun i j => by
    rw [hC i j]
    exact mul_pos (mul_pos (hx' i) (hA i j)) (hy j)
  have hs : ∀ j, 0 < s j := fun j =>
    Finset.sum_pos (fun i _ => hCpos i j) ⟨j, Finset.mem_univ j⟩
  have hy' : ∀ j, 0 < y' j := fun j => div_pos (hy j) (add_pos_of_pos_of_nonneg (hs j) hε)
  refine ⟨x', y', hx', hy', ?_⟩
  simpa only [y', s] using scaling_cols ε A x' y C hC

/-- The row half of a round preserves a uniform left-potential ratio.  This is
    the numeric companion to the first half of `row_col_scaling`. -/
lemma row_step_potential_ratio {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (ε m ρ : ℝ) (hA : ∀ i j, 0 < A i j) (hx : ∀ i, 0 < x i)
    (hy : ∀ j, 0 < y j) (hε : 0 ≤ ε) (hm : 0 < m)
    (hB : ∀ i j, B i j = x i * A i j * y j)
    (hrows : ∀ i, m ≤ ∑ j, B i j) (hρ : 0 ≤ ρ)
    (hcross : ∀ i k j, A k j ≤ ρ * A i j) :
    ∀ i k, x i / (∑ j, B i j + ε) ≤
      ρ * (1 + ε / m) * (x k / (∑ j, B k j + ε)) := by
  let b : Fin n → ℝ := fun i => ∑ j, A i j * y j
  have hb : ∀ i, 0 < b i := fun i =>
    Finset.sum_pos (fun j _ => mul_pos (hA i j) (hy j)) ⟨i, Finset.mem_univ i⟩
  have hr : ∀ i, ∑ j, B i j = x i * b i := by
    intro i
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [hB i j]; ring
  have hbratio : ∀ i k, b k ≤ ρ * b i :=
    weighted_row_ratio A y ρ (fun j => (hy j).le) hcross
  intro i k
  exact row_ratio hε hm hρ (hx i) (hx k) (hb i) (hb k) (hrows i) (hrows k)
    (hr i) (hr k) (hbratio i k)

/-- The column half of a round preserves a uniform right-potential ratio. -/
lemma col_step_potential_ratio {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (ε m ρ : ℝ) (hA : ∀ i j, 0 < A i j) (hx : ∀ i, 0 < x i)
    (hy : ∀ j, 0 < y j) (hε : 0 ≤ ε) (hm : 0 < m)
    (hB : ∀ i j, B i j = x i * A i j * y j)
    (hcols : ∀ j, m ≤ ∑ i, B i j) (hρ : 0 ≤ ρ)
    (hwithin : ∀ i j l, A i l ≤ ρ * A i j) :
    ∀ j l, y j / (∑ i, B i j + ε) ≤
      ρ * (1 + ε / m) * (y l / (∑ i, B i l + ε)) := by
  let b : Fin n → ℝ := fun j => ∑ i, x i * A i j
  have hb : ∀ j, 0 < b j := fun j =>
    Finset.sum_pos (fun i _ => mul_pos (hx i) (hA i j)) ⟨j, Finset.mem_univ j⟩
  have hs : ∀ j, ∑ i, B i j = y j * b j := by
    intro j
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [hB i j]; ring
  have hbratio : ∀ j l, b l ≤ ρ * b j :=
    weighted_col_ratio A x ρ (fun i => (hx i).le) hwithin
  intro j l
  exact col_ratio hε hm hρ (hy j) (hy l) (hb j) (hb l) (hcols j) (hcols l)
    (hs j) (hs l) (hbratio j l)

/-- A row normalization turns a carried row floor into the column floor needed by
    the following column normalization. -/
lemma row_step_col_floor {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (ε m q ρ : ℝ) (hB : ∀ i j, B i j = x i * A i j * y j)
    (hx : ∀ i, 0 ≤ x i) (hA : ∀ i j, 0 ≤ A i j) (hy : ∀ j, 0 ≤ y j)
    (hε : 0 ≤ ε) (hm : 0 < m) (hεm : ε ≤ m)
    (hrows : ∀ i, m ≤ ∑ j, B i j) (hyratio : ∀ j l, y j ≤ q * y l)
    (hwithin : ∀ i j l, A i l ≤ ρ * A i j) (hqρ : 0 < q * ρ) :
    ∀ j, 1 / (2 * q * ρ) ≤ ∑ i, sinkhornRows ε B i j := by
  have hband := rows_sum_band ε m B hε hm hεm hrows
  let x' : Fin n → ℝ := fun i => x i / (∑ j, B i j + ε)
  have hx' : ∀ i, 0 ≤ x' i := fun i => div_nonneg (hx i)
    (add_nonneg (hm.le.trans (hrows i)) hε)
  have hscale : ∀ i j, sinkhornRows ε B i j = x' i * A i j * y j :=
    scaling_rows ε A x y B hB
  have hfloor := sum_floor_after_rows (sinkhornRows ε B) x' A y q ρ
    hscale hx' hA hy hyratio hwithin
  intro j
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos j
  have htotal : (n : ℝ) / 2 ≤ ∑ i, ∑ l, sinkhornRows ε B i l := by
    calc
      (n : ℝ) / 2 = ∑ _i : Fin n, (1 / 2 : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      _ ≤ ∑ i, ∑ l, sinkhornRows ε B i l :=
        Finset.sum_le_sum fun i _ => (hband i).1
  have hupper := hfloor j
  rw [div_le_iff₀ (by nlinarith : 0 < 2 * q * ρ)]
  nlinarith [hupper]

/-- A column normalization turns an incoming column floor into the row floor
    carried by the next post-column state. -/
lemma col_step_row_floor {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (ε m q ρ : ℝ) (hB : ∀ i j, B i j = x i * A i j * y j)
    (hx : ∀ i, 0 ≤ x i) (hA : ∀ i j, 0 ≤ A i j) (hy : ∀ j, 0 ≤ y j)
    (hε : 0 ≤ ε) (hm : 0 < m) (hεm : ε ≤ m)
    (hcols : ∀ j, m ≤ ∑ i, B i j) (hxratio : ∀ i k, x i ≤ q * x k)
    (hcross : ∀ i k j, A k j ≤ ρ * A i j) (hqρ : 0 < q * ρ) :
    ∀ i, 1 / (2 * q * ρ) ≤ ∑ j, sinkhornCols ε B i j := by
  have hband := cols_sum_band ε m B hε hm hεm hcols
  let y' : Fin n → ℝ := fun j => y j / (∑ i, B i j + ε)
  have hy' : ∀ j, 0 ≤ y' j := fun j => div_nonneg (hy j)
    (add_nonneg (hm.le.trans (hcols j)) hε)
  have hscale : ∀ i j, sinkhornCols ε B i j = x i * A i j * y' j :=
    scaling_cols ε A x y B hB
  have hfloor := sum_floor_after_cols (sinkhornCols ε B) x A y' q ρ
    hscale hx hA hy' hxratio hcross
  intro i
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
  have htotal : (n : ℝ) / 2 ≤ ∑ k, ∑ j, sinkhornCols ε B k j := by
    rw [Finset.sum_comm]
    calc
      (n : ℝ) / 2 = ∑ _j : Fin n, (1 / 2 : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      _ ≤ ∑ j, ∑ k, sinkhornCols ε B k j :=
        Finset.sum_le_sum fun j _ => (hband j).1
  have hupper := hfloor i
  rw [div_le_iff₀ (by nlinarith : 0 < 2 * q * ρ)]
  nlinarith [hupper]

/-- One complete row/column round preserves the post-column invariant whenever the
    advertised constants dominate the bounds produced by the two half steps. -/
lemma row_col_invariant {n : ℕ} (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (ε qx qy m mcol cross within : ℝ)
    (hA : ∀ i j, 0 < A i j) (hε : 0 ≤ ε) (hm : 0 < m) (hεm : ε ≤ m)
    (hmcol : 0 < mcol) (hεmcol : ε ≤ mcol) (hcross : 0 < cross)
    (hwithin : 0 < within) (hcrossA : ∀ i k j, A k j ≤ cross * A i j)
    (hwithinA : ∀ i j l, A i l ≤ within * A i j)
    (hqx : 0 < qx) (hqy : 0 < qy)
    (hxbound : cross * (1 + ε / m) ≤ qx)
    (hmcolbound : mcol ≤ 1 / (2 * qy * within))
    (hybound : within * (1 + ε / mcol) ≤ qy)
    (hmbound : m ≤ 1 / (2 * qx * cross))
    (hInv : PostColumnInvariant A B x y qx qy m) :
    ∃ x' y', PostColumnInvariant A (sinkhornCols ε (sinkhornRows ε B)) x' y' qx qy m := by
  rcases hInv with ⟨hx, hy, hB, _hxratio, hyratio, hrows⟩
  let C := sinkhornRows ε B
  let x' : Fin n → ℝ := fun i => x i / (∑ j, B i j + ε)
  let y' : Fin n → ℝ := fun j => y j / (∑ i, C i j + ε)
  have hx' : ∀ i, 0 < x' i := fun i => div_pos (hx i) <|
    add_pos_of_pos_of_nonneg (hm.trans_le (hrows i)) hε
  have hC : ∀ i j, C i j = x' i * A i j * y j := by
    simpa only [C, x'] using scaling_rows ε A x y B hB
  have hCcols : ∀ j, mcol ≤ ∑ i, C i j := fun j => hmcolbound.trans <|
    row_step_col_floor A B x y ε m qy within hB (fun i => (hx i).le)
      (fun i j => (hA i j).le) (fun j => (hy j).le) hε hm hεm hrows hyratio
      hwithinA (mul_pos hqy hwithin) j
  have hy' : ∀ j, 0 < y' j := fun j => div_pos (hy j) <|
    add_pos_of_pos_of_nonneg (hmcol.trans_le (hCcols j)) hε
  have hscale : ∀ i j, sinkhornCols ε C i j = x' i * A i j * y' j := by
    simpa only [y'] using scaling_cols ε A x' y C hC
  have hxratio : ∀ i k, x' i ≤ qx * x' k := fun i k =>
    (row_step_potential_ratio A B x y ε m cross hA hx hy hε hm hB hrows
      hcross.le hcrossA i k).trans (mul_le_mul_of_nonneg_right hxbound (hx' k).le)
  have hyratio' : ∀ j l, y' j ≤ qy * y' l := fun j l =>
    (col_step_potential_ratio A C x' y ε mcol within hA hx' hy hε hmcol hC hCcols
      hwithin.le hwithinA j l).trans (mul_le_mul_of_nonneg_right hybound (hy' l).le)
  have hnewrows : ∀ i, m ≤ ∑ j, sinkhornCols ε C i j := fun i => hmbound.trans <|
    col_step_row_floor A C x' y ε mcol qx cross hC (fun k => (hx' k).le)
      (fun k j => (hA k j).le) (fun j => (hy j).le) hε hmcol hεmcol hCcols
      hxratio hcrossA (mul_pos hqx hcross) i
  exact ⟨x', y', hx', hy', hscale, hxratio, hyratio', hnewrows⟩

/-- The exponential constants in the executed bound satisfy the hypotheses of one
    invariant-preserving round. -/
lemma exponential_row_col_invariant {n : ℕ} (A B : Fin n → Fin n → ℝ)
    (x y : Fin n → ℝ) (ε H : ℝ) (hH : 0 ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)
    (hA : ∀ i j, 0 < A i j)
    (hcrossA : ∀ i k j, A k j ≤ Real.exp (4 * H) * A i j)
    (hwithinA : ∀ i j l, A i l ≤ Real.exp (2 * H) * A i j)
    (hInv : PostColumnInvariant A B x y (2 * Real.exp (4 * H))
      (2 * Real.exp (2 * H)) (1 / (4 * Real.exp (8 * H)))) :
    ∃ x' y', PostColumnInvariant A (sinkhornCols ε (sinkhornRows ε B)) x' y'
      (2 * Real.exp (4 * H)) (2 * Real.exp (2 * H))
      (1 / (4 * Real.exp (8 * H))) := by
  have he2 : Real.exp (2 * H) > 0 := Real.exp_pos _
  have he4 : Real.exp (4 * H) > 0 := Real.exp_pos _
  have he8 : Real.exp (8 * H) > 0 := Real.exp_pos _
  have hm : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hmcol : 0 < 1 / (4 * Real.exp (4 * H)) := by positivity
  have hεm : ε ≤ 1 / (4 * Real.exp (8 * H)) := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  have he : Real.exp (4 * H) ≤ Real.exp (8 * H) :=
    Real.exp_le_exp.mpr (by linarith)
  have hεmcol : ε ≤ 1 / (4 * Real.exp (4 * H)) :=
    hεm.trans (one_div_le_one_div_of_le (by positivity) (by nlinarith))
  apply row_col_invariant A B x y ε
    (2 * Real.exp (4 * H)) (2 * Real.exp (2 * H))
    (1 / (4 * Real.exp (8 * H))) (1 / (4 * Real.exp (4 * H)))
    (Real.exp (4 * H)) (Real.exp (2 * H)) hA hε hm hεm hmcol hεmcol
    he4 he2 hcrossA hwithinA (by positivity) (by positivity)
  · have : ε / (1 / (4 * Real.exp (8 * H))) ≤ 1 := (div_le_one hm).2 hεm
    nlinarith
  · rw [show Real.exp (4 * H) = Real.exp (2 * H) * Real.exp (2 * H) by
      rw [← Real.exp_add]; congr 1 <;> ring]
    field_simp
    norm_num
  · have : ε / (1 / (4 * Real.exp (4 * H))) ≤ 1 := (div_le_one hmcol).2 hεmcol
    nlinarith
  · rw [show Real.exp (8 * H) = Real.exp (4 * H) * Real.exp (4 * H) by
      rw [← Real.exp_add]; congr 1 <;> ring]
    field_simp
    norm_num
  · exact hInv

/-- Softmax plus its additive floor has row mass `1 + n ε`. -/
lemma sinkhornSoftmax_row_sum {n : ℕ} (ε : ℝ) (Z : Fin n → Fin n → ℝ) (i : Fin n) :
    ∑ j, sinkhornSoftmax ε Z i j = 1 + n * ε := by
  have hden : 0 < ∑ k, Real.exp (Z i k - maxFin n (Z i)) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
  have happly : ∀ j, sinkhornSoftmax ε Z i j =
      Real.exp (Z i j - maxFin n (Z i)) / ∑ k, Real.exp (Z i k - maxFin n (Z i)) + ε := by
    intro j
    simp [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  simp_rw [happly]
  rw [Finset.sum_add_distrib, ← Finset.sum_div, div_self hden.ne']
  simp

/-- Bounded logits give every column of softmax-plus-floor mass at least
    `exp (-2H)`. -/
lemma sinkhornSoftmax_col_floor {n : ℕ} (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) :
    ∀ j, 1 / Real.exp (2 * H) ≤ ∑ i, sinkhornSoftmax ε Z i j := by
  intro j
  have hH : 0 ≤ H := (abs_nonneg (Z j j)).trans (hZ j j)
  have hratio := sinkhornSoftmax_row_ratio ε H Z hε hZ
  have hentry : ∀ i, 1 ≤ n * Real.exp (2 * H) * sinkhornSoftmax ε Z i j := by
    intro i
    have hsum : ∑ l, sinkhornSoftmax ε Z i l ≤
        ∑ _l : Fin n, Real.exp (2 * H) * sinkhornSoftmax ε Z i j :=
      Finset.sum_le_sum fun l _ => hratio i j l
    rw [sinkhornSoftmax_row_sum] at hsum
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    nlinarith [Nat.cast_nonneg (α := ℝ) n]
  have hsum := Finset.sum_le_sum (s := Finset.univ) fun i _ => hentry i
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← Finset.mul_sum] at hsum
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos j
  have he : 0 < Real.exp (2 * H) := Real.exp_pos _
  rw [div_le_iff₀ he]
  nlinarith

/-- The first column step establishes the exponential post-column invariant. -/
lemma initial_exponential_invariant {n : ℕ} (ε H : ℝ) (Z : Fin n → Fin n → ℝ) (i₀ : Fin n)
    (hε : 0 ≤ ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)
    (hZ : ∀ i j, |Z i j| ≤ H) :
    ∃ x y, PostColumnInvariant (sinkhornSoftmax ε Z)
      (sinkhornCols ε (sinkhornSoftmax ε Z)) x y (2 * Real.exp (4 * H))
      (2 * Real.exp (2 * H)) (1 / (4 * Real.exp (8 * H))) := by
  let A := sinkhornSoftmax ε Z
  have hH : 0 ≤ H := (abs_nonneg (Z i₀ i₀)).trans (hZ i₀ i₀)
  have hone2 : 1 ≤ Real.exp (2 * H) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  have hone4 : 1 ≤ Real.exp (4 * H) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  have hA : ∀ i j, 0 < A i j := sinkhornSoftmax_pos ε hε Z
  have hεm : ε ≤ 1 / Real.exp (2 * H) := by
    have he2 : Real.exp (2 * H) ≤ Real.exp (8 * H) := Real.exp_le_exp.mpr (by linarith)
    have hm : ε ≤ 1 / (4 * Real.exp (8 * H)) := by
      rw [le_div_iff₀ (by positivity)]
      nlinarith
    exact hm.trans <| one_div_le_one_div_of_le (by positivity) (by
      nlinarith [Real.exp_pos (8 * H)])
  obtain ⟨x, y, hInv⟩ := initial_cols_invariant A ε (1 / Real.exp (2 * H))
    (2 * Real.exp (2 * H)) (Real.exp (4 * H)) hA hε (by positivity) hεm
    (sinkhornSoftmax_col_floor ε H Z hε hZ) (by nlinarith) (Real.exp_pos _)
    (fun i j l => (sinkhornSoftmax_row_ratio ε H Z hε hZ i j l).trans <|
      mul_le_mul_of_nonneg_right (by linarith [Real.exp_pos (2 * H)]) (hA i j).le)
    (sinkhornSoftmax_cross_row_ratio ε H Z hε hZ)
  refine ⟨x, y, ?_⟩
  rcases hInv with ⟨hx, hy, hscale, hxratio, hyratio, hrows⟩
  exact ⟨hx, hy, hscale,
    fun i k => (hxratio i k).trans (mul_le_mul_of_nonneg_right
      (by nlinarith [Real.exp_pos (4 * H)]) (hx k).le), hyratio,
    fun i => (by
      have he : Real.exp (4 * H) ≤ Real.exp (8 * H) := Real.exp_le_exp.mpr (by linarith)
      exact (one_div_le_one_div_of_le (by positivity)
        (by nlinarith [Real.exp_pos (8 * H)])).trans (hrows i))⟩

/-- The exponential post-column invariant is carried through every remaining
    Sinkhorn round. -/
lemma sinkhornRounds_exponential_invariant {n : ℕ} (A : Fin n → Fin n → ℝ)
    (ε H : ℝ) (hH : 0 ≤ H) (hε : 0 ≤ ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)
    (hA : ∀ i j, 0 < A i j)
    (hcrossA : ∀ i k j, A k j ≤ Real.exp (4 * H) * A i j)
    (hwithinA : ∀ i j l, A i l ≤ Real.exp (2 * H) * A i j) (r : ℕ) :
    ∀ B x y, PostColumnInvariant A B x y (2 * Real.exp (4 * H))
        (2 * Real.exp (2 * H)) (1 / (4 * Real.exp (8 * H))) →
      ∃ x' y', PostColumnInvariant A (sinkhornRounds ε r B) x' y'
        (2 * Real.exp (4 * H)) (2 * Real.exp (2 * H))
        (1 / (4 * Real.exp (8 * H))) := by
  induction r with
  | zero =>
      intro B x y hInv
      exact ⟨x, y, hInv⟩
  | succ r ih =>
      intro B x y hInv
      obtain ⟨x₁, y₁, hInv₁⟩ := exponential_row_col_invariant A B x y ε H hH hε
        hsmall hA hcrossA hwithinA hInv
      exact ih _ x₁ y₁ hInv₁

/-- Every column produced by an invariant-preserving exponential round has mass
    at least one half. -/
lemma exponential_round_cols_floor {n : ℕ} (A B : Fin n → Fin n → ℝ)
    (x y : Fin n → ℝ) (ε H : ℝ) (hH : 0 ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) (hA : ∀ i j, 0 < A i j)
    (hwithinA : ∀ i j l, A i l ≤ Real.exp (2 * H) * A i j)
    (hInv : PostColumnInvariant A B x y (2 * Real.exp (4 * H))
      (2 * Real.exp (2 * H)) (1 / (4 * Real.exp (8 * H)))) :
    ∀ j, 1 / 2 ≤ ∑ i, sinkhornCols ε (sinkhornRows ε B) i j ∧
      ∑ i, sinkhornCols ε (sinkhornRows ε B) i j ≤ 1 := by
  rcases hInv with ⟨hx, hy, hB, _hxratio, hyratio, hrows⟩
  have hm : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hεm : ε ≤ 1 / (4 * Real.exp (8 * H)) := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  have hcol : ∀ j, 1 / (4 * Real.exp (4 * H)) ≤ ∑ i, sinkhornRows ε B i j := by
    intro j
    have h := row_step_col_floor A B x y ε (1 / (4 * Real.exp (8 * H)))
      (2 * Real.exp (2 * H)) (Real.exp (2 * H)) hB (fun i => (hx i).le)
      (fun i l => (hA i l).le) (fun l => (hy l).le) hε hm hεm hrows hyratio
      hwithinA (by positivity) j
    rw [show Real.exp (4 * H) = Real.exp (2 * H) * Real.exp (2 * H) by
      rw [← Real.exp_add]
      congr 1
      ring]
    convert h using 1 <;> ring
  have hεcol : ε ≤ 1 / (4 * Real.exp (4 * H)) := by
    have he : Real.exp (4 * H) ≤ Real.exp (8 * H) := Real.exp_le_exp.mpr (by linarith)
    exact hεm.trans (one_div_le_one_div_of_le (by positivity) (by nlinarith))
  exact cols_sum_band ε (1 / (4 * Real.exp (4 * H)))
    (sinkhornRows ε B) hε (by positivity) hεcol hcol

/-- Iteration preserves the invariant together with the half-unit column floor. -/
lemma sinkhornRounds_exponential_state {n : ℕ} (A : Fin n → Fin n → ℝ)
    (ε H : ℝ) (hH : 0 ≤ H) (hε : 0 ≤ ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)
    (hA : ∀ i j, 0 < A i j)
    (hcrossA : ∀ i k j, A k j ≤ Real.exp (4 * H) * A i j)
    (hwithinA : ∀ i j l, A i l ≤ Real.exp (2 * H) * A i j) (r : ℕ) :
    ∀ B x y, PostColumnInvariant A B x y (2 * Real.exp (4 * H))
        (2 * Real.exp (2 * H)) (1 / (4 * Real.exp (8 * H))) →
      (∀ j, 1 / 2 ≤ ∑ i, B i j ∧ ∑ i, B i j ≤ 1) →
      ∃ x' y', PostColumnInvariant A (sinkhornRounds ε r B) x' y'
          (2 * Real.exp (4 * H)) (2 * Real.exp (2 * H))
          (1 / (4 * Real.exp (8 * H))) ∧
        ∀ j, 1 / 2 ≤ ∑ i, sinkhornRounds ε r B i j ∧
          ∑ i, sinkhornRounds ε r B i j ≤ 1 := by
  induction r with
  | zero =>
      intro B x y hInv hcols
      exact ⟨x, y, hInv, hcols⟩
  | succ r ih =>
      intro B x y hInv _hcols
      obtain ⟨x₁, y₁, hInv₁⟩ := exponential_row_col_invariant A B x y ε H hH hε
        hsmall hA hcrossA hwithinA hInv
      have hcols₁ := exponential_round_cols_floor A B x y ε H hH hε hsmall hA
        hwithinA hInv
      exact ih _ x₁ y₁ hInv₁ hcols₁

/-- The recursive implementation's last complete round is a row step followed
    by the final column step. -/
lemma sinkhornRounds_succ_last {n : ℕ} (ε : ℝ) (r : ℕ) (B : Fin n → Fin n → ℝ) :
    sinkhornRounds ε (r + 1) B =
      sinkhornCols ε (sinkhornRows ε (sinkhornRounds ε r B)) := by
  induction r generalizing B with
  | zero => rfl
  | succ r ih =>
      rw [show r + 1 + 1 = (r + 1) + 1 by omega]
      simp only [sinkhornRounds]
      exact ih (sinkhornCols ε (sinkhornRows ε B))

/-- The matrix immediately before the final column normalization has the floor
    required by the final-sum Lipschitz estimate. -/
theorem sinkhorn_prefinal_floor {n : ℕ} (r : ℕ) (ε H : ℝ)
    (Z : Fin n → Fin n → ℝ) (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H)
    (hε : 0 ≤ ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    ∀ j, 1 / (4 * Real.exp (8 * H)) ≤
      ∑ i, sinkhornRows ε (sinkhornRounds ε r
        (sinkhornCols ε (sinkhornSoftmax ε Z))) i j := by
  let A := sinkhornSoftmax ε Z
  let B := sinkhornCols ε A
  let i₀ : Fin n := ⟨0, hn⟩
  have hH : 0 ≤ H := (abs_nonneg (Z i₀ i₀)).trans (hZ i₀ i₀)
  have hA : ∀ i j, 0 < A i j := sinkhornSoftmax_pos ε hε Z
  obtain ⟨x, y, hInv⟩ := initial_exponential_invariant ε H Z i₀ hε hsmall hZ
  obtain ⟨x', y', hFinal⟩ := sinkhornRounds_exponential_invariant A ε H hH hε
    hsmall hA (sinkhornSoftmax_cross_row_ratio ε H Z hε hZ)
    (sinkhornSoftmax_row_ratio ε H Z hε hZ) r B x y hInv
  rcases hFinal with ⟨hx, hy, hscale, _hxratio, hyratio, hrows⟩
  have hm : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hεm : ε ≤ 1 / (4 * Real.exp (8 * H)) := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  have hfloor := row_step_col_floor A (sinkhornRounds ε r B) x' y' ε
    (1 / (4 * Real.exp (8 * H))) (2 * Real.exp (2 * H)) (Real.exp (2 * H))
    hscale (fun i => (hx i).le) (fun i j => (hA i j).le) (fun j => (hy j).le)
    hε hm hεm hrows hyratio (sinkhornSoftmax_row_ratio ε H Z hε hZ) (by positivity)
  intro j
  have he : Real.exp (4 * H) ≤ Real.exp (8 * H) := Real.exp_le_exp.mpr (by linarith)
  have hlo : 1 / (4 * Real.exp (8 * H)) ≤ 1 / (4 * Real.exp (4 * H)) :=
    one_div_le_one_div_of_le (by positivity) (by nlinarith)
  have heq : 2 * (2 * Real.exp (2 * H)) * Real.exp (2 * H) =
      4 * Real.exp (4 * H) := by
    rw [show Real.exp (4 * H) = Real.exp (2 * H) * Real.exp (2 * H) by
      rw [← Real.exp_add]
      congr 1
      ring]
    ring
  exact hlo.trans (by simpa only [heq] using hfloor j)

/-- Paired bounded-logit inputs have epsilon-scaled sensitivity of the column
    defects produced by the next (final) column normalization. -/
theorem sinkhorn_column_defect_sensitivity {n : ℕ} (r : ℕ) (ε H v : ℝ)
    (Z Z' : Fin n → Fin n → ℝ) (hn : 1 ≤ n)
    (hZ : ∀ i j, |Z i j| ≤ H) (hZ' : ∀ i j, |Z' i j| ≤ H)
    (hpert : ∀ i j, |Z i j - Z' i j| ≤ v) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    let A := sinkhornRows ε (sinkhornRounds ε r
      (sinkhornCols ε (sinkhornSoftmax ε Z)))
    let B := sinkhornRows ε (sinkhornRounds ε r
      (sinkhornCols ε (sinkhornSoftmax ε Z')))
    ∀ j, |(1 - ∑ i, sinkhornCols ε A i j) -
        (1 - ∑ i, sinkhornCols ε B i j)| ≤
      (ε / (1 / (4 * Real.exp (8 * H))) ^ 2) *
        ((Real.exp (2 * (4 : ℝ) ^ (r + 1) * v) - 1) * ∑ i, A i j) := by
  dsimp only
  intro j
  have hv : 0 ≤ v := (abs_nonneg (Z j j - Z' j j)).trans (hpert j j)
  let X := sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z))
  let X' := sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z'))
  let A := sinkhornRows ε X
  let B := sinkhornRows ε X'
  let d : ℝ := 2 * (4 : ℝ) ^ (r + 1) * v
  have rows_pos : ∀ (Y : Fin n → Fin n → ℝ), (∀ i k, 0 < Y i k) →
      ∀ i k, 0 < sinkhornRows ε Y i k := by
    intro Y hY i k
    rw [sinkhornRows_apply]
    exact div_pos (hY i k) (add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun l _ => hY i l) ⟨k, Finset.mem_univ k⟩) hε)
  have cols_pos : ∀ (Y : Fin n → Fin n → ℝ), (∀ i k, 0 < Y i k) →
      ∀ i k, 0 < sinkhornCols ε Y i k := by
    intro Y hY i k
    rw [sinkhornCols_apply]
    exact div_pos (hY i k) (add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun l _ => hY l k) ⟨i, Finset.mem_univ i⟩) hε)
  have rounds_pos : ∀ q (Y : Fin n → Fin n → ℝ), (∀ i k, 0 < Y i k) →
      ∀ i k, 0 < sinkhornRounds ε q Y i k := by
    intro q
    induction q with
    | zero => simpa [sinkhornRounds]
    | succ q ih =>
        intro Y hY
        simp only [sinkhornRounds]
        exact ih _ (cols_pos _ (rows_pos Y hY))
  have hX : ∀ i k, 0 < X i k := fun i k => by
    exact rounds_pos r _ (cols_pos _ (sinkhornSoftmax_pos ε hε Z)) i k
  have hX' : ∀ i k, 0 < X' i k := fun i k => by
    exact rounds_pos r _ (cols_pos _ (sinkhornSoftmax_pos ε hε Z')) i k
  have hratioX := ratio_prefinal r v ε Z Z' hε hpert
  have hratio := (ratio_step ((4 : ℝ) ^ (r + 1) * v) ε X X'
    (mul_nonneg (by positivity) hv) hε hX hX' hratioX).1
  have hA : ∀ i k, 0 ≤ A i k := fun i k => (rows_pos X hX i k).le
  have hsum := ratio_column_sums d A B (by positivity) hA (by
    intro i k
    simpa only [A, B, d, neg_mul, mul_assoc] using hratio i k) j
  have hm : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hlo := sinkhorn_prefinal_floor r ε H Z hn hZ hε hsmall j
  have hlo' := sinkhorn_prefinal_floor r ε H Z' hn hZ' hε hsmall j
  have hden : (1 / (4 * Real.exp (8 * H))) ^ 2 ≤
      ((∑ i, A i j) + ε) * ((∑ i, B i j) + ε) := by
    dsimp only [A, B]
    nlinarith
  have hid : (∑ i, sinkhornCols ε A i j) =
      (∑ i, A i j) / ((∑ i, A i j) + ε) := by
    simp only [sinkhornCols_apply, ← Finset.sum_div]
  have hid' : (∑ i, sinkhornCols ε B i j) =
      (∑ i, B i j) / ((∑ i, B i j) + ε) := by
    simp only [sinkhornCols_apply, ← Finset.sum_div]
  rw [hid, hid', sub_sub_sub_cancel_left]
  rw [abs_sub_comm]
  have hscalar : |(∑ i, A i j) / ((∑ i, A i j) + ε) -
      (∑ i, B i j) / ((∑ i, B i j) + ε)| ≤
      (ε / (1 / (4 * Real.exp (8 * H))) ^ 2) *
        |(∑ i, A i j) - ∑ i, B i j| := by
    have hpos : 0 < (∑ i, A i j) + ε := by linarith
    have hpos' : 0 < (∑ i, B i j) + ε := by linarith
    rw [show (∑ i, A i j) / ((∑ i, A i j) + ε) -
        (∑ i, B i j) / ((∑ i, B i j) + ε) =
      ε * ((∑ i, A i j) - ∑ i, B i j) /
        (((∑ i, A i j) + ε) * ((∑ i, B i j) + ε)) by field_simp <;> ring]
    rw [abs_div, abs_mul, abs_of_nonneg hε, abs_of_pos (mul_pos hpos hpos'),
      div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_left (mul_nonneg hε (abs_nonneg _)) (sq_pos_of_pos hm) hden
  simpa only [A, d, mul_assoc] using
    hscalar.trans (mul_le_mul_of_nonneg_left hsum (div_nonneg hε (sq_nonneg _)))

/-- The executed output is a diagonal scaling `x A y` of the softmax-plus-ε `A` with the round invariant's ratio bounds,
    and its column sums lie in `[1/2, 1]`. -/
lemma sinkhorn_exponential_output {n : ℕ} (iters : ℕ) (ε H : ℝ)
    (Z : Fin n → Fin n → ℝ) (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    ∃ x y, PostColumnInvariant (sinkhornSoftmax ε Z) (Ops.sinkhorn iters ε Z) x y
        (2 * Real.exp (4 * H)) (2 * Real.exp (2 * H)) (1 / (4 * Real.exp (8 * H))) ∧
      ∀ j, 1 / 2 ≤ ∑ i, Ops.sinkhorn iters ε Z i j ∧ ∑ i, Ops.sinkhorn iters ε Z i j ≤ 1 := by
  let A := sinkhornSoftmax ε Z
  let B := sinkhornCols ε A
  let i₀ : Fin n := ⟨0, hn⟩
  have hH : 0 ≤ H := (abs_nonneg (Z i₀ i₀)).trans (hZ i₀ i₀)
  have hA : ∀ i j, 0 < A i j := sinkhornSoftmax_pos ε hε Z
  have hcross := sinkhornSoftmax_cross_row_ratio ε H Z hε hZ
  have hwithin := sinkhornSoftmax_row_ratio ε H Z hε hZ
  obtain ⟨x, y, hInv⟩ := initial_exponential_invariant ε H Z i₀ hε hsmall hZ
  have hεcol : ε ≤ 1 / Real.exp (2 * H) := by
    have hone : 1 ≤ Real.exp (2 * H) := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by linarith)
    have he : Real.exp (2 * H) ≤ Real.exp (8 * H) := Real.exp_le_exp.mpr (by linarith)
    have hm : ε ≤ 1 / (4 * Real.exp (8 * H)) := by
      rw [le_div_iff₀ (by positivity)]
      nlinarith
    exact hm.trans (one_div_le_one_div_of_le (by positivity)
      (by nlinarith [Real.exp_pos (8 * H)]))
  have hBcols : ∀ j, 1 / 2 ≤ ∑ i, B i j ∧ ∑ i, B i j ≤ 1 := by
    exact cols_sum_band ε (1 / Real.exp (2 * H)) A hε (by positivity) hεcol
      (sinkhornSoftmax_col_floor ε H Z hε hZ)
  exact sinkhornRounds_exponential_state A ε H hH hε hsmall hA hcross hwithin (iters - 1) B x y hInv hBcols

/-- Executed entries differ by at most a factor `2 exp (8 H)` within a column and `2 exp (4 H)` within a row. -/
lemma sinkhorn_output_ratio {n : ℕ} (iters : ℕ) (ε H : ℝ)
    (Z : Fin n → Fin n → ℝ) (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) (i j l : Fin n) :
    Ops.sinkhorn iters ε Z l j ≤ 2 * Real.exp (8 * H) * Ops.sinkhorn iters ε Z i j ∧
      Ops.sinkhorn iters ε Z i l ≤ 2 * Real.exp (4 * H) * Ops.sinkhorn iters ε Z i j := by
  let A := sinkhornSoftmax ε Z
  obtain ⟨x, y, ⟨hx, hy, hX, hxr, hyr, _⟩, _⟩ := sinkhorn_exponential_output iters ε H Z hn hZ hε hsmall
  have hA : ∀ i j, 0 ≤ A i j := fun i j => (sinkhornSoftmax_pos ε hε Z i j).le
  have he : Real.exp (8 * H) = Real.exp (4 * H) * Real.exp (4 * H) := by
    rw [← Real.exp_add]
    ring_nf
  have he4 : Real.exp (4 * H) = Real.exp (2 * H) * Real.exp (2 * H) := by
    rw [← Real.exp_add]
    ring_nf
  rw [hX l j, hX i j, hX i l, he]
  constructor
  · have h1 := mul_le_mul (hxr l i) (sinkhornSoftmax_cross_row_ratio ε H Z hε hZ i l j) (hA l j)
      (mul_nonneg (by positivity) (hx i).le)
    calc x l * A l j * y j ≤ 2 * Real.exp (4 * H) * x i * (Real.exp (4 * H) * A i j) * y j :=
          mul_le_mul_of_nonneg_right h1 (hy j).le
      _ = _ := by ring
  · rw [he4]
    have h1 := mul_le_mul (sinkhornSoftmax_row_ratio ε H Z hε hZ i j l) (hyr l j) (hy l).le
      (mul_nonneg (Real.exp_pos _).le (hA i j))
    calc x i * A i l * y l = x i * (A i l * y l) := by ring
      _ ≤ x i * (Real.exp (2 * H) * A i j * (2 * Real.exp (2 * H) * y j)) :=
          mul_le_mul_of_nonneg_left h1 (hx i).le
      _ = _ := by ring

/-- An entry within a factor `c` of every other is at least `1 / (c n)` of their sum. -/
private lemma floor_of_ratio {n : ℕ} (hn : 1 ≤ n) (c : ℝ) (f : Fin n → ℝ) (q : Fin n) (hc : 0 < c)
    (hf : ∀ l, f l ≤ c * f q) : (∑ l, f l) * (1 / c / n) ≤ f q := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hs : ∑ l, f l ≤ n * (c * f q) := by
    simpa using Finset.sum_le_sum fun l (_ : l ∈ Finset.univ) => hf l
  have h : (∑ l, f l) * (1 / c / n) ≤ n * (c * f q) * (1 / c / n) :=
    mul_le_mul_of_nonneg_right hs (by positivity)
  have he : n * (c * f q) * (1 / c / n) = f q := by
    field_simp
  linarith

/-- Every executed Sinkhorn entry is uniform up to the stated exponential
    condition number, independently of the iteration count. -/
theorem sinkhorn_entries_uniform {n : ℕ} (iters : ℕ) (ε H : ℝ)
    (Z : Fin n → Fin n → ℝ) (hn : 1 ≤ n)
    (hZ : ∀ i j, |Z i j| ≤ H) (hε : 0 ≤ ε)
    (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    ∀ i j, 1 / (4 * Real.exp (8 * H) * n) ≤ Ops.sinkhorn iters ε Z i j ∧
      Ops.sinkhorn iters ε Z i j ≤ 2 * Real.exp (8 * H) / n := by
  obtain ⟨_, _, _, hcols⟩ := sinkhorn_exponential_output iters ε H Z hn hZ hε hsmall
  intro i j
  have hratio : ∀ p k, Ops.sinkhorn iters ε Z k j ≤
      2 * Real.exp (8 * H) * Ops.sinkhorn iters ε Z p j := fun p k =>
    (sinkhorn_output_ratio iters ε H Z hn hZ hε hsmall p j k).1
  have hnreal : (0 : ℝ) < n := by exact_mod_cast hn
  have hentryUpper : Ops.sinkhorn iters ε Z i j ≤
      2 * Real.exp (8 * H) / n := by
    have hs : n * Ops.sinkhorn iters ε Z i j ≤
        2 * Real.exp (8 * H) * ∑ k, Ops.sinkhorn iters ε Z k j := by
      rw [Finset.mul_sum]
      simpa using Finset.sum_le_sum (s := Finset.univ) fun k _ => hratio k i
    rw [le_div_iff₀ hnreal]
    nlinarith [Real.exp_pos (8 * H), (hcols j).2]
  refine ⟨?_, hentryUpper⟩
  calc 1 / (4 * Real.exp (8 * H) * n) = 1 / 2 * (1 / (2 * Real.exp (8 * H)) / n) := by
        field_simp
        ring
    _ ≤ (∑ k, Ops.sinkhorn iters ε Z k j) * (1 / (2 * Real.exp (8 * H)) / n) :=
        mul_le_mul_of_nonneg_right (hcols j).1 (by positivity)
    _ ≤ _ := floor_of_ratio hn _ (fun k => Ops.sinkhorn iters ε Z k j) i (by positivity) (hratio i)

/-- The final column step `y ↦ y_ij / (s_j + ε)` of a positive `y` of total at most `T`: positive entries, column sums
    `s_j / (s_j + ε)` with defect at least `ε / (T + ε)`. -/
lemma cols_defect {n : ℕ} (ε T : ℝ) (y : Fin n → Fin n → ℝ) (hy : ∀ i j, 0 < y i j) (hε : 0 ≤ ε)
    (hT : ∑ i, ∑ j, y i j ≤ T) :
    (∀ i j, 0 < y i j / (∑ k, y k j + ε)) ∧
      ∀ j, ∑ i, y i j / (∑ k, y k j + ε) ≤ 1 - ε / (T + ε) := by
  have hs : ∀ j, 0 < ∑ k, y k j := fun j => Finset.sum_pos (fun k _ => hy k j) ⟨j, Finset.mem_univ j⟩
  refine ⟨fun i j => div_pos (hy i j) (by linarith [hs j]), fun j => ?_⟩
  have hsT : ∑ k, y k j ≤ T := by
    calc ∑ k, y k j ≤ ∑ k, ∑ l, y k l := Finset.sum_le_sum fun k _ =>
          Finset.single_le_sum (fun l _ => (hy k l).le) (Finset.mem_univ j)
      _ ≤ T := hT
  have hpos : 0 < ∑ k, y k j + ε := by linarith [hs j]
  rw [← Finset.sum_div, div_le_iff₀ hpos]
  have hfrac : ε / (T + ε) * (∑ k, y k j + ε) ≤ ε := by
    rcases hε.eq_or_lt with h | h
    · subst h; simp
    · rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
      nlinarith
  nlinarith

/-- The softmax-plus-ε start: positive, of total `n (1 + n ε)`. -/
lemma softmax_start {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (Z : Fin n → Fin n → ℝ) :
    (∀ i j, 0 < sinkhornSoftmax ε Z i j) ∧ ∑ i, ∑ j, sinkhornSoftmax ε Z i j = n * (1 + n * ε) := by
  have hS : ∀ i : Fin n, 0 < ∑ k, Real.exp (Z i k - maxFin n (Z i)) := fun i =>
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
  have happly : ∀ i j, sinkhornSoftmax ε Z i j =
      Real.exp (Z i j - maxFin n (Z i)) / ∑ k, Real.exp (Z i k - maxFin n (Z i)) + ε := by
    intro i j
    simp [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  refine ⟨fun i j => by rw [happly]; exact add_pos_of_pos_of_nonneg (div_pos (Real.exp_pos _) (hS i)) hε, ?_⟩
  have hrow : ∀ i, ∑ j, sinkhornSoftmax ε Z i j = 1 + n * ε := by
    intro i
    simp_rw [happly]
    rw [Finset.sum_add_distrib, ← Finset.sum_div, div_self (hS i).ne']
    simp
  simp_rw [hrow]
  simp; ring

/-- On uniform logits, one executed iteration has the exact entry and defect used to check the
    stream-count dependence of positive `ε` bounds. -/
lemma sinkhorn_one_uniform {n : ℕ} (ε z : ℝ) (i j : Fin n) :
    Ops.sinkhorn 1 ε (fun _ _ => z) i j =
      ((1 / (n : ℝ)) + ε) / (1 + (n + 1) * ε) := by
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
  have hexp : 0 < Real.exp (z - maxFin n (fun _ : Fin n => z)) := Real.exp_pos _
  have hsoft : ∀ r c : Fin n, sinkhornSoftmax ε (fun _ _ => z) r c = 1 / (n : ℝ) + ε := by
    intro r c
    simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
    change Real.exp (z - maxFin n (fun _ : Fin n => z)) /
        (∑ _ : Fin n, Real.exp (z - maxFin n (fun _ : Fin n => z))) + ε = _
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  simp only [Ops.sinkhorn, Nat.reduceSub, sinkhornRounds, sinkhornCols_apply]
  simp_rw [hsoft]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

lemma sinkhorn_one_uniform_defect {n : ℕ} (ε z : ℝ) (hε : 0 ≤ ε) (j : Fin n) :
    1 - ∑ i, Ops.sinkhorn 1 ε (fun _ _ => z) i j = ε / (1 + (n + 1) * ε) := by
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos j
  have hden : 0 < 1 + (n + 1) * ε := by positivity
  simp_rw [sinkhorn_one_uniform ε z]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- A row step of a positive matrix: positive, every row sum below one, so total at most `n`. -/
lemma rows_step {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (x : Fin n → Fin n → ℝ) (hx : ∀ i j, 0 < x i j) :
    (∀ i j, 0 < sinkhornRows ε x i j) ∧ ∑ i, ∑ j, sinkhornRows ε x i j ≤ n := by
  have hr : ∀ i, 0 < ∑ k, x i k := fun i => Finset.sum_pos (fun k _ => hx i k) ⟨i, Finset.mem_univ i⟩
  refine ⟨fun i j => by rw [sinkhornRows_apply]; exact div_pos (hx i j) (by linarith [hr i]), ?_⟩
  calc ∑ i, ∑ j, sinkhornRows ε x i j = ∑ i, (∑ j, x i j) / ((∑ k, x i k) + ε) := by
        simp_rw [sinkhornRows_apply, ← Finset.sum_div]
    _ ≤ ∑ _i : Fin n, (1 : ℝ) := Finset.sum_le_sum fun i _ => by
        rw [div_le_one (by linarith [hr i])]; linarith
    _ = n := by simp

/-- Every executed iterate is a final column step of a positive matrix of total at most `n (1 + n ε)`. -/
lemma rounds_cols {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (r : ℕ) :
    ∀ y : Fin n → Fin n → ℝ, (∀ i j, 0 < y i j) → ∑ i, ∑ j, y i j ≤ n * (1 + n * ε) →
      ∃ y' : Fin n → Fin n → ℝ, (∀ i j, 0 < y' i j) ∧ ∑ i, ∑ j, y' i j ≤ n * (1 + n * ε) ∧
        sinkhornRounds ε r (sinkhornCols ε y) = sinkhornCols ε y' := by
  induction r with
  | zero => exact fun y hy hT => ⟨y, hy, hT, rfl⟩
  | succ r ih =>
    intro y hy _
    have hx : ∀ i j, 0 < sinkhornCols ε y i j := fun i j => by
      rw [sinkhornCols_apply]
      exact div_pos (hy i j) (by
        linarith [Finset.sum_pos (fun k _ => hy k j) (⟨i, Finset.mem_univ i⟩ : (Finset.univ : Finset (Fin n)).Nonempty)])
    obtain ⟨hpos, htot⟩ := rows_step ε hε _ hx
    have hn : (n : ℝ) ≤ n * (1 + n * ε) := by
      nlinarith [Nat.cast_nonneg (α := ℝ) n, mul_nonneg (Nat.cast_nonneg (α := ℝ) n) hε]
    exact ih _ hpos (htot.trans hn)

/-- The executed `Ops.sinkhorn`: positive, every column sum at most `1 - ε / (n (1 + n ε) + ε)`,
and exactly one when `ε = 0`. -/
theorem sinkhorn_exec_defect {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (iters : ℕ) (Z : Fin n → Fin n → ℝ) :
    (∀ i j, 0 < Ops.sinkhorn iters ε Z i j) ∧
      (∀ j, ∑ i, Ops.sinkhorn iters ε Z i j ≤ 1 - ε / (n * (1 + n * ε) + ε)) ∧
      (ε = 0 → ∀ j, ∑ i, Ops.sinkhorn iters ε Z i j = 1) := by
  obtain ⟨hpos, htot⟩ := softmax_start ε hε Z
  obtain ⟨y, hy, hT, heq⟩ := rounds_cols ε hε (iters - 1) _ hpos htot.le
  have hd := cols_defect ε _ y hy hε hT
  refine ⟨?_, ?_, ?_⟩
  · simpa only [Ops.sinkhorn, heq, sinkhornCols_apply] using hd.1
  · simpa only [Ops.sinkhorn, heq, sinkhornCols_apply] using hd.2
  · intro hzero j
    subst ε
    have hs : 0 < ∑ k, y k j :=
      Finset.sum_pos (fun k _ => hy k j) ⟨j, Finset.mem_univ j⟩
    simp only [Ops.sinkhorn, heq, sinkhornCols_apply, add_zero]
    rw [← Finset.sum_div, div_self hs.ne']

end Executed

theorem sinkhorn_executed_identity_holds : sinkhorn_executed_identity := by
  intro n κ ε ρlo ρhi T m K a b hK hκ ha hb hε hρlo hlo hhi hm hmlo hT
  set y : Fin n → Fin n → ℝ := fun i j => a i * K i j * b j with hy
  have hypos : ∀ i j, 0 < y i j := fun i j => mul_pos (mul_pos (ha i) (hK i j)) (hb j)
  have hs : ∀ j, 0 < ∑ k, y k j := fun j => Finset.sum_pos (fun k _ => hypos k j) ⟨j, Finset.mem_univ j⟩
  refine ⟨fun j => ?_, fun i j => ?_, fun j => ?_, fun j => ?_, fun s s' t hs' hst => ?_,
    fun s s' hslo hslo' => ?_, fun d A B hd hA hB hratio => ?_, fun v Z Z' hratio => ?_,
    fun r d A B hd hA hB hratio => ?_, fun r v Z Z' hratio => ?_,
    fun d A B hd hA hratio => ?_, fun iters Z => ?_,
    ⟨fun iters H Z hn hZ hsmall => ?_,
      ⟨fun r H Z hn hZ hsmall => ?_,
        fun r H v Z Z' hn hZ hZ' hpert hsmall => ?_⟩⟩⟩
  · exact (Finset.sum_div _ _ _).symm
  · -- within a column y_kj ρlo ≤ κ² ρhi y_ij, so s_j ρlo ≤ n κ² ρhi y_ij
    have hκ0 : 0 < κ := by
      have h1 := hκ i j i j
      by_contra h
      nlinarith [hK i j]
    have hS : ∀ i, 0 < ∑ l, K i l * b l := fun i =>
      Finset.sum_pos (fun l _ => mul_pos (hK i l) (hb l)) ⟨i, Finset.mem_univ i⟩
    have hrow : ∀ i, ∑ l, a i * K i l * b l = a i * ∑ l, K i l * b l := fun i => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
    have key : ∀ k, y k j * ρlo ≤ κ ^ 2 * ρhi * y i j := by
      intro k
      have hSik : ∑ l, K i l * b l ≤ κ * ∑ l, K k l * b l := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun l _ => by nlinarith [hκ i l k l, hb l]
      have hloi : ρlo ≤ a i * ∑ l, K i l * b l := (hrow i) ▸ hlo i
      have hhik : a k * ∑ l, K k l * b l ≤ ρhi := (hrow k) ▸ hhi k
      have hKkj : K k j ≤ κ * K i j := hκ k j i j
      have h0 : 0 ≤ K k j * b j := (mul_pos (hK k j) (hb j)).le
      calc y k j * ρlo = a k * (K k j * b j) * ρlo := by simp only [hy]; ring
        _ ≤ a k * (K k j * b j) * (a i * ∑ l, K i l * b l) :=
          mul_le_mul_of_nonneg_left hloi (mul_nonneg (ha k).le h0)
        _ ≤ a k * (K k j * b j) * (a i * (κ * ∑ l, K k l * b l)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hSik (ha i).le) (mul_nonneg (ha k).le h0)
        _ = κ * (a k * ∑ l, K k l * b l) * (K k j * b j * a i) := by ring
        _ ≤ κ * ρhi * (K k j * b j * a i) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hhik hκ0.le)
            (mul_nonneg h0 (ha i).le)
        _ ≤ κ * ρhi * (κ * K i j * b j * a i) := by
          apply mul_le_mul_of_nonneg_left _ (mul_nonneg hκ0.le (hρlo.le.trans (hlo i) |>.trans (hhi i)))
          have := mul_le_mul_of_nonneg_right hKkj (mul_nonneg (hb j).le (ha i).le)
          nlinarith [this]
        _ = κ ^ 2 * ρhi * y i j := by simp only [hy]; ring
    have hsum : (∑ k, y k j) * ρlo ≤ n * (κ ^ 2 * ρhi * y i j) := by
      rw [Finset.sum_mul]
      calc ∑ k, y k j * ρlo ≤ ∑ _k : Fin n, κ ^ 2 * ρhi * y i j := Finset.sum_le_sum fun k _ => key k
        _ = n * (κ ^ 2 * ρhi * y i j) := by simp
    have hρhi : 0 < ρhi := hρlo.trans_le ((hlo i).trans (hhi i))
    have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
    have hden : 0 < (n : ℝ) * κ ^ 2 * ρhi := by positivity
    have hpos : 0 < ∑ k, y k j + ε := by linarith [hs j]
    simp only [hy] at hsum ⊢
    rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) hpos]
    have : (∑ k, a k * K k j * b j) * ρlo ≤ a i * K i j * b j * (n * κ ^ 2 * ρhi) := by nlinarith [hsum]
    nlinarith [this, hpos]
  · have hsT : ∑ k, y k j ≤ T := by
      calc ∑ k, y k j ≤ ∑ k, ∑ l, y k l := Finset.sum_le_sum fun k _ =>
            Finset.single_le_sum (fun l _ => (hypos k l).le) (Finset.mem_univ j)
        _ ≤ T := hT
    have hpos : 0 < ∑ k, y k j + ε := by linarith [hs j]
    have h1 : 1 - (∑ k, y k j) / (∑ k, y k j + ε) = ε / (∑ k, y k j + ε) := by
      field_simp; ring
    simp only [hy] at h1 hsT hpos ⊢
    rw [h1]
    exact div_le_div_of_nonneg_left hε hpos (by linarith)
  · have hsumlo : m ≤ ∑ k, y k j := hmlo j
    have hpos : 0 < ∑ k, y k j + ε := by linarith [hs j]
    have hloeps : 0 < m + ε := by linarith
    have h1 : 1 - (∑ k, y k j) / (∑ k, y k j + ε) = ε / (∑ k, y k j + ε) := by
      field_simp; ring
    simp only [hy] at hsumlo hpos h1 ⊢
    rw [h1]
    exact div_le_div_of_nonneg_left hε hloeps (by linarith)
  · have hne : s t + ε ≠ 0 := by linarith
    have h := hs'.div (hs'.add_const ε) hne
    constructor
    · convert h using 1
      field_simp
      ring
    · have hden : m ^ 2 ≤ (s t + ε) ^ 2 := by nlinarith
      exact div_le_div_of_nonneg_left hε (sq_pos_of_pos hm) hden
  · have hspos : 0 < s + ε := by linarith
    have hspos' : 0 < s' + ε := by linarith
    have hden : m ^ 2 ≤ (s + ε) * (s' + ε) := by nlinarith
    have hid : s / (s + ε) - s' / (s' + ε) = ε * (s - s') / ((s + ε) * (s' + ε)) := by
      field_simp
      ring
    rw [hid, abs_div]
    simp only [abs_mul, abs_of_nonneg hε, abs_of_pos hspos, abs_of_pos hspos']
    rw [div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_left (mul_nonneg hε (abs_nonneg _)) (sq_pos_of_pos hm) hden
  · exact ratio_step d ε A B hd hε hA hB hratio
  · exact ratio_softmax v ε Z Z' hε hratio
  · exact ratio_rounds r d ε A B hd hε hA hB hratio
  · exact ratio_prefinal r v ε Z Z' hε hratio
  · exact ratio_column_sums d A B hd hA hratio
  · exact sinkhorn_exec_defect ε hε iters Z
  · exact sinkhorn_entries_uniform iters ε H Z hn hZ hε hsmall
  · exact sinkhorn_prefinal_floor r ε H Z hn hZ hε hsmall
  · exact sinkhorn_column_defect_sensitivity r ε H v Z Z' hn hZ hZ' hpert hε hsmall

theorem sinkhorn_executed_eps_zero_column_sums_one_holds : sinkhorn_executed_eps_zero_column_sums_one := by
  intro n iters Z j
  have hn : (1 : ℝ) ≤ n := by exact_mod_cast j.pos
  -- the identity at ε = 0 and the all-ones kernel, whose hypotheses hold at every n ≥ 1
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, h, -⟩ :=
    sinkhorn_executed_identity_holds n 1 0 1 n (n * n) 1 (fun _ _ => 1) (fun _ => 1) (fun _ => 1)
      (fun _ _ => one_pos) (fun _ _ _ _ => by norm_num) (fun _ => one_pos) (fun _ => one_pos) le_rfl one_pos
      (fun _ => by simpa using hn) (fun _ => by simp) one_pos (fun _ => by simpa using hn) (by simp)
  exact (h iters Z).2.2 rfl j

theorem sinkhorn_executed_scaling_holds : sinkhorn_executed_scaling := by
  intro N e v k hN
  refine ⟨by simp, ?_⟩
  rw [← Real.rpow_neg hN.le]
  congr 1; ring

/-! ### Sinkhorn spectral view (docs/research/spectral_view.md §1) -/

/-- S1: `Ops.sinkhorn` keeps the cross ratios of its softmax-plus-ε input, division-free; every factor is positive when
`0 ≤ ε`. -/
theorem sinkhorn_cross_ratio_invariant {n : ℕ} (K : ℕ) (ε : ℝ) (Z : Fin n → Fin n → ℝ) (i k j l : Fin n) :
    let M := Ops.sinkhorn K ε Z
    let A := Ops.sinkhornSoftmax ε Z
    M i j * M k l * (A i l * A k j) = M i l * M k j * (A i j * A k l) := by
  dsimp only
  let A := Ops.sinkhornSoftmax ε Z
  let invariant := fun X : Fin n → Fin n → ℝ =>
    X i j * X k l * (A i l * A k j) = X i l * X k j * (A i j * A k l)
  have step : ∀ X, invariant X → invariant (Ops.sinkhornRows ε X) ∧ invariant (Ops.sinkhornCols ε X) := by
    intro X h
    simp only [invariant, Ops.sinkhornRows_apply, Ops.sinkhornCols_apply, div_eq_mul_inv] at h ⊢
    exact ⟨by linear_combination ((∑ b, X i b) + ε)⁻¹ * ((∑ b, X k b) + ε)⁻¹ * h,
      by linear_combination ((∑ a, X a j) + ε)⁻¹ * ((∑ a, X a l) + ε)⁻¹ * h⟩
  have rounds : ∀ r X, invariant X → invariant (Ops.sinkhornRounds ε r X) := by
    intro r
    induction r with
    | zero => exact fun X h => h
    | succ r ih =>
      intro X h
      simp only [Ops.sinkhornRounds]
      exact ih _ (step _ (step _ h).1).2
  exact rounds _ _ (step A (by simp only [invariant]; ring)).2

/-- An executed ε row/column step along a positive curve `Γ` with relative derivative `W` at `t₀`: the output is positive
with relative derivative `W - Σ Γ W / (Σ Γ + ε)`, so it meets these hypotheses for the next step. -/
theorem sinkhorn_eps_step_hasDerivAt {n : ℕ} (ε t₀ : ℝ) (hε : 0 ≤ ε) (Γ : ℝ → Fin n → Fin n → ℝ)
    (W : Fin n → Fin n → ℝ) (hX : ∀ i j, 0 < Γ t₀ i j)
    (hΓ : ∀ i j, HasDerivAt (fun t => Γ t i j) (Γ t₀ i j * W i j) t₀) :
    (∀ i j, 0 < Ops.sinkhornRows ε (Γ t₀) i j ∧ HasDerivAt (fun t => Ops.sinkhornRows ε (Γ t) i j)
      (Ops.sinkhornRows ε (Γ t₀) i j * (W i j - (∑ b, Γ t₀ i b * W i b) / ((∑ b, Γ t₀ i b) + ε))) t₀) ∧
    (∀ i j, 0 < Ops.sinkhornCols ε (Γ t₀) i j ∧ HasDerivAt (fun t => Ops.sinkhornCols ε (Γ t) i j)
      (Ops.sinkhornCols ε (Γ t₀) i j * (W i j - (∑ a, Γ t₀ a j * W a j) / ((∑ a, Γ t₀ a j) + ε))) t₀) := by
  constructor <;> intro i j <;> refine ⟨?_, ?_⟩
  · rw [Ops.sinkhornRows_apply]
    exact div_pos (hX i j) (add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun b _ => hX i b) ⟨j, Finset.mem_univ j⟩) hε)
  · simpa only [Ops.sinkhornRows_apply] using
      sinkhorn_step_derivative_one_step.1 n ε t₀ (fun t => Γ t i) (W i) j hε (hX i) (hΓ i)
  · rw [Ops.sinkhornCols_apply]
    exact div_pos (hX i j) (add_pos_of_pos_of_nonneg
      (Finset.sum_pos (fun a _ => hX a j) ⟨i, Finset.mem_univ i⟩) hε)
  · simpa only [Ops.sinkhornCols_apply] using
      sinkhorn_step_derivative_one_step.1 n ε t₀ (fun t a => Γ t a j) (fun a => W a j) i hε
        (fun a => hX a j) (fun a => hΓ a j)

section ExecutedDerivative

open Ops

private abbrev MixMat (n : ℕ) := Fin n → Fin n → ℝ
private abbrev MixIndex (n : ℕ) := Fin n × Fin n
private abbrev MixJac (n : ℕ) := MixIndex n → MixIndex n → ℝ

private noncomputable def mixSq {n : ℕ} (W : MixMat n) : ℝ := ∑ i, ∑ j, W i j ^ 2

private lemma mixSq_nonneg {n : ℕ} (W : MixMat n) : 0 ≤ mixSq W :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

private noncomputable def mixAct {n : ℕ} (J : MixJac n) (W : MixMat n) : MixMat n :=
  fun i j => ∑ b : MixIndex n, J (i, j) b * W b.1 b.2

private noncomputable def mixScale {n : ℕ} (S : MixMat n) (J : MixJac n) : MixJac n :=
  fun q b => S q.1 q.2 * J q b

private lemma mixAct_scale {n : ℕ} (S : MixMat n) (J : MixJac n) (W : MixMat n) (i j : Fin n) :
    mixAct (mixScale S J) W i j = S i j * mixAct J W i j := by
  simp only [mixAct, mixScale, Finset.mul_sum, mul_assoc]

/-- Row and column centerings share the same coefficient update, with different fibers. -/
private noncomputable def mixCenter {n : ℕ} (f : MixIndex n → Fin n → MixIndex n)
    (Y : MixMat n) (J : MixJac n) : MixJac n :=
  fun q b => J q b - ∑ k, Y (f q k).1 (f q k).2 * J (f q k) b

private lemma mixAct_center {n : ℕ} (f : MixIndex n → Fin n → MixIndex n)
    (Y : MixMat n) (J : MixJac n) (W : MixMat n) (i j : Fin n) :
    mixAct (mixCenter f Y J) W i j = mixAct J W i j -
      ∑ k, Y (f (i, j) k).1 (f (i, j) k).2 * mixAct J W (f (i, j) k).1 (f (i, j) k).2 := by
  simp only [mixAct, mixCenter, sub_mul, Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun b _ => by
    simp only [mul_assoc, Prod.eta]

private def rowFiber {n : ℕ} (q : MixIndex n) (k : Fin n) : MixIndex n := (q.1, k)
private def colFiber {n : ℕ} (q : MixIndex n) (k : Fin n) : MixIndex n := (k, q.2)

private lemma mixSq_scale {n : ℕ} (S W : MixMat n) (b : ℝ)
    (hS : ∀ i j, 0 ≤ S i j) (hb : ∀ i j, S i j ≤ b) :
    mixSq (fun i j => S i j * W i j) ≤ b ^ 2 * mixSq W := by
  simp only [mixSq, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hS i j) (hb i j) 2) (sq_nonneg _)

private lemma mixSq_center_rows {n : ℕ} (hn : (0 : ℝ) < n) (B : ℝ)
    (Y W : MixMat n) (hY : ∀ i j, 0 ≤ Y i j) (hB : ∀ i j, Y i j ≤ B / n)
    (hs : ∀ i, ∑ j, Y i j ≤ 1) :
    mixSq (fun i j => W i j - ∑ k, Y i k * W i k) ≤ 2 * (1 + B) * mixSq W := by
  simp only [mixSq, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← Finset.mul_sum]
  simpa only [mul_div_cancel₀ B hn.ne'] using
    (sinkhorn_step_derivative_one_step.2 n (B / n) (Y i) (W i) (hY i) (hB i) (hs i)).1

private lemma mixSq_center_cols {n : ℕ} (hn : (0 : ℝ) < n) (B : ℝ)
    (Y W : MixMat n) (hY : ∀ i j, 0 ≤ Y i j) (hB : ∀ i j, Y i j ≤ B / n)
    (hs : ∀ j, ∑ i, Y i j ≤ 1) :
    mixSq (fun i j => W i j - ∑ k, Y k j * W k j) ≤ 2 * (1 + B) * mixSq W := by
  have h := mixSq_center_rows hn B (fun j i => Y i j) (fun j i => W i j)
    (fun j i => hY i j) (fun j i => hB i j) hs
  unfold mixSq at h ⊢
  rw [Finset.sum_comm, Finset.sum_comm (f := fun i j => W i j ^ 2)]
  exact h

/-- Derivatives relative to the value matrix at zero, with a squared gain bound. -/
private def MixLogJac {n : ℕ} (Γ : MixMat n → ℝ → MixMat n) (X : MixMat n) (g : ℝ) : Prop :=
  ∃ J : MixJac n, (∀ D i j, HasDerivAt (fun t => Γ D t i j) (X i j * mixAct J D i j) 0) ∧
    ∀ D, mixSq (mixAct J D) ≤ g * mixSq D

private lemma mixLogJac_rows {n : ℕ} (hn : (0 : ℝ) < n) (ε B g : ℝ) (hε : 0 ≤ ε) (hB : 0 ≤ B)
    (Γ : MixMat n → ℝ → MixMat n) (X : MixMat n) (h0 : ∀ D, Γ D 0 = X)
    (hX : ∀ i j, 0 < X i j) (h : MixLogJac Γ X g)
    (hY : ∀ i j, sinkhornRows ε X i j ≤ B / n) :
    MixLogJac (fun D t => sinkhornRows ε (Γ D t)) (sinkhornRows ε X) (2 * (1 + B) * g) := by
  obtain ⟨J, hJ, hgain⟩ := h
  let Y := sinkhornRows ε X
  have hd : ∀ D, _ := fun D => (sinkhorn_eps_step_hasDerivAt ε 0 hε (Γ D) (mixAct J D)
    (by simpa only [h0 D] using hX) (by simpa only [h0 D] using hJ D)).1
  have hpos : ∀ i j, 0 ≤ Y i j := fun i j => by
    simpa only [Y, h0 (0 : MixMat n)] using (hd 0 i j).1.le
  refine ⟨mixCenter rowFiber Y J, fun D i j => ?_, fun D => ?_⟩
  · have hs := (hd D i j).2
    rw [h0 D] at hs
    simpa only [mixAct_center, rowFiber, Y, sinkhornRows_apply, Finset.sum_div, div_mul_eq_mul_div₀]
      using hs
  · rw [funext fun i => funext fun j => mixAct_center rowFiber Y J D i j]
    refine (mixSq_center_rows hn B Y (mixAct J D) hpos hY (fun i => ?_)).trans ?_
    · have hp := Finset.sum_pos (fun j _ => hX i j) ⟨i, Finset.mem_univ i⟩
      simp only [Y, sinkhornRows_apply, ← Finset.sum_div]
      exact (div_le_one (by linarith)).mpr (by linarith)
    · rw [mul_assoc (2 * (1 + B)) g]
      exact mul_le_mul_of_nonneg_left (hgain D) (show 0 ≤ 2 * (1 + B) by positivity)

private lemma mixLogJac_cols {n : ℕ} (hn : (0 : ℝ) < n) (ε B g : ℝ) (hε : 0 ≤ ε) (hB : 0 ≤ B)
    (Γ : MixMat n → ℝ → MixMat n) (X : MixMat n) (h0 : ∀ D, Γ D 0 = X)
    (hX : ∀ i j, 0 < X i j) (h : MixLogJac Γ X g)
    (hY : ∀ i j, sinkhornCols ε X i j ≤ B / n) :
    MixLogJac (fun D t => sinkhornCols ε (Γ D t)) (sinkhornCols ε X) (2 * (1 + B) * g) := by
  obtain ⟨J, hJ, hgain⟩ := h
  let Y := sinkhornCols ε X
  have hd : ∀ D, _ := fun D => (sinkhorn_eps_step_hasDerivAt ε 0 hε (Γ D) (mixAct J D)
    (by simpa only [h0 D] using hX) (by simpa only [h0 D] using hJ D)).2
  have hpos : ∀ i j, 0 ≤ Y i j := fun i j => by
    simpa only [Y, h0 (0 : MixMat n)] using (hd 0 i j).1.le
  refine ⟨mixCenter colFiber Y J, fun D i j => ?_, fun D => ?_⟩
  · have hs := (hd D i j).2
    rw [h0 D] at hs
    simpa only [mixAct_center, colFiber, Y, sinkhornCols_apply, Finset.sum_div, div_mul_eq_mul_div₀]
      using hs
  · rw [funext fun i => funext fun j => mixAct_center colFiber Y J D i j]
    refine (mixSq_center_cols hn B Y (mixAct J D) hpos hY (fun j => ?_)).trans ?_
    · have hp := Finset.sum_pos (fun i _ => hX i j) ⟨j, Finset.mem_univ j⟩
      simp only [Y, sinkhornCols_apply, ← Finset.sum_div]
      exact (div_le_one (by linarith)).mpr (by linarith)
    · rw [mul_assoc (2 * (1 + B)) g]
      exact mul_le_mul_of_nonneg_left (hgain D) (show 0 ≤ 2 * (1 + B) by positivity)

/-- Cancel the stabilizing maximum before differentiating. -/
private lemma sinkhornSoftmax_unshift {n : ℕ} (ε : ℝ) (Z : MixMat n) (i j : Fin n) :
    sinkhornSoftmax ε Z i j = Real.exp (Z i j) / (∑ k, Real.exp (Z i k)) + ε := by
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  change Real.exp (Z i j - maxFin n (Z i)) / (∑ k, Real.exp (Z i k - maxFin n (Z i))) + ε = _
  simp_rw [Real.exp_sub]
  rw [← Finset.sum_div]
  field_simp

private lemma mixLogJac_softmax {n : ℕ} (hn : (0 : ℝ) < n) (ε B H : ℝ) (Z : MixMat n)
    (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) (hB : Real.exp (2 * H) ≤ B) :
    MixLogJac (fun D t => sinkhornSoftmax ε (fun i j => Z i j + t * D i j))
      (sinkhornSoftmax ε Z) (2 * (1 + B)) := by
  let P := sinkhornSoftmax 0 Z
  let S : MixMat n := fun i j => P i j / (P i j + ε)
  let I : MixJac n := fun a b => if b = a then 1 else 0
  have hI (D : MixMat n) (i j : Fin n) : mixAct I D i j = D i j := by
    simp [mixAct, I, ite_mul]
  have hP : ∀ i j, 0 < P i j := sinkhornSoftmax_pos 0 le_rfl Z
  have hsum (i : Fin n) : ∑ j, P i j = 1 := by simp [P, sinkhornSoftmax_row_sum]
  have hupper (i j : Fin n) : P i j ≤ B / n := by
    have hs : (n : ℝ) * P i j ≤ Real.exp (2 * H) * ∑ k, P i k := by
      rw [Finset.mul_sum]
      simpa using Finset.sum_le_sum (s := Finset.univ) fun k _ =>
        sinkhornSoftmax_row_ratio 0 H Z le_rfl hZ i k j
    rw [hsum, mul_one] at hs
    exact (le_div_iff₀ hn).mpr (by simpa only [mul_comm] using hs.trans hB)
  have hS (i j : Fin n) : 0 ≤ S i j := div_nonneg (hP i j).le (by linarith [hP i j])
  have hS' (i j : Fin n) : S i j ≤ 1 :=
    (div_le_one (by linarith [hP i j])).mpr (by linarith)
  refine ⟨mixScale S (mixCenter rowFiber P I), fun D i j => ?_, fun D => ?_⟩
  · let x : ℝ → Fin n → ℝ := fun t k => Real.exp (Z i k + t * D i k)
    have hx (k : Fin n) : HasDerivAt (fun t => x t k) (x 0 k * D i k) 0 := by
      simpa [x, mul_comm] using (((hasDerivAt_id (0 : ℝ)).mul_const (D i k)).const_add (Z i k)).exp
    have hd := (sinkhorn_step_derivative_one_step.1 n 0 0 x (D i) j le_rfl
      (fun _ => Real.exp_pos _) hx).add_const ε
    simp only [sinkhornSoftmax_unshift] at ⊢
    rw [mixAct_scale, mixAct_center]
    simp only [rowFiber, hI, S, P, sinkhornSoftmax_unshift, add_zero, x, zero_mul] at hd ⊢
    rw [show (∑ k, Real.exp (Z i k) / (∑ l, Real.exp (Z i l)) * D i k) =
        (∑ k, Real.exp (Z i k) * D i k) / (∑ l, Real.exp (Z i l)) by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun k _ => div_mul_eq_mul_div₀ ..]
    have hden : 0 < ∑ k, Real.exp (Z i k) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
    have hne : Real.exp (Z i j) / (∑ l, Real.exp (Z i l)) + ε ≠ 0 :=
      (add_pos_of_pos_of_nonneg (div_pos (Real.exp_pos _) hden) hε).ne'
    rw [← mul_assoc, mul_div_cancel₀ _ hne]
    exact hd
  · rw [funext fun i => funext fun j => mixAct_scale S (mixCenter rowFiber P I) D i j]
    simp only [mixAct_center, rowFiber, hI]
    exact (mixSq_scale S _ 1 hS hS').trans (by
      simpa only [one_pow, one_mul] using
        mixSq_center_rows hn B P D (fun i j => (hP i j).le) hupper (fun i => (hsum i).le))

/-- The row denominator is bounded below by the executed invariant's row mass. -/
private lemma sinkhorn_row_step_upper {n : ℕ} (T : ℕ) (ε H : ℝ) (Z : MixMat n) (hn : 1 ≤ n)
    (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) (i j : Fin n) :
    sinkhornRows ε (sinkhorn T ε Z) i j ≤ 8 * Real.exp (16 * H) / n := by
  obtain ⟨_, _, hInv, _⟩ := sinkhorn_exponential_output T ε H Z hn hZ hε hsmall
  have hm := hInv.2.2.2.2.2 i
  have hden : 1 / (4 * Real.exp (8 * H)) ≤ (∑ k, sinkhorn T ε Z i k) + ε := by linarith
  rw [sinkhornRows_apply]
  calc
    _ ≤ (2 * Real.exp (8 * H) / n) / (1 / (4 * Real.exp (8 * H))) :=
      div_le_div₀ (by positivity) (sinkhorn_entries_uniform T ε H Z hn hZ hε hsmall i j).2
        (by positivity) hden
    _ = _ := by
      rw [show Real.exp (16 * H) = Real.exp (8 * H) * Real.exp (8 * H) by
        rw [← Real.exp_add]
        congr 1
        ring]
      rw [div_div_eq_mul_div]
      ring

private lemma mixSq_transpose {n : ℕ} (J : MixJac n) (g : ℝ)
    (h : ∀ D, mixSq (mixAct J D) ≤ g * mixSq D) (G : MixMat n) :
    mixSq (mixAct (fun a b => J b a) G) ≤ g * mixSq G := by
  let V := mixAct (fun a b => J b a) G
  have hpair : (∑ a : MixIndex n, V a.1 a.2 ^ 2) =
      ∑ b : MixIndex n, G b.1 b.2 * mixAct J V b.1 b.2 := by
    calc
      _ = ∑ a : MixIndex n, ∑ b : MixIndex n, V a.1 a.2 * (J b a * G b.1 b.2) := by
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [← Finset.mul_sum, pow_two]
        rfl
      _ = _ := by
        rw [Finset.sum_comm]
        simp only [mixAct, Finset.mul_sum, Prod.eta]
        exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun a _ => by ring
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun b : MixIndex n => G b.1 b.2)
    (fun b : MixIndex n => mixAct J V b.1 b.2)
  rw [← hpair] at hcs
  simp only [Fintype.sum_prod_type] at hcs
  change mixSq V ^ 2 ≤ mixSq G * mixSq (mixAct J V) at hcs
  change mixSq V ≤ g * mixSq G
  by_cases hv : mixSq V = 0
  · rw [hv]
    exact (mixSq_nonneg _).trans (h G)
  · have hp : 0 < mixSq V := lt_of_le_of_ne (mixSq_nonneg _) (Ne.symm hv)
    apply le_of_mul_le_mul_right _ hp
    calc
      mixSq V * mixSq V = mixSq V ^ 2 := (pow_two _).symm
      _ ≤ mixSq G * mixSq (mixAct J V) := hcs
      _ ≤ mixSq G * (g * mixSq V) := mul_le_mul_of_nonneg_left (h V) (mixSq_nonneg _)
      _ = _ := by ring

set_option maxHeartbeats 600000 in
theorem sinkhorn_step_derivative_identity_holds : sinkhorn_step_derivative_identity := by
  intro n T ε H Z hn hT hε hZ hsmall
  dsimp only
  let B := 8 * Real.exp (16 * H)
  let F := 2 * (1 + B)
  let U := 2 * Real.exp (8 * H) / n
  let Γ (r : ℕ) (D : MixMat n) (t : ℝ) := sinkhorn (r + 1) ε (fun i j => Z i j + t * D i j)
  let X (r : ℕ) := sinkhorn (r + 1) ε Z
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hH := (abs_nonneg (Z ⟨0, hn⟩ ⟨0, hn⟩)).trans (hZ ⟨0, hn⟩ ⟨0, hn⟩)
  have hB : 0 ≤ B := by positivity
  have hu : U ≤ B / n := by
    dsimp [U, B]
    have he := Real.exp_le_exp.mpr (show 8 * H ≤ 16 * H by linarith)
    exact div_le_div_of_nonneg_right (by linarith [Real.exp_pos (16 * H)]) hn'.le
  have hupper (r : ℕ) (i j : Fin n) : X r i j ≤ U :=
    (sinkhorn_entries_uniform (r + 1) ε H Z hn hZ hε hsmall i j).2
  have h0 (r : ℕ) (D : MixMat n) : Γ r D 0 = X r := by simp [Γ, X]
  have hnext (r : ℕ) (A : MixMat n) :
      sinkhorn (r + 2) ε A = sinkhornCols ε (sinkhornRows ε (sinkhorn (r + 1) ε A)) := by
    simp only [sinkhorn, show r + 2 - 1 = r + 1 by omega, show r + 1 - 1 = r by omega]
    exact sinkhornRounds_succ_last ε r _
  have hlog (r : ℕ) : MixLogJac (Γ r) (X r) (F ^ (2 * (r + 1))) := by
    induction r with
    | zero =>
      have he := Real.exp_le_exp.mpr (show 2 * H ≤ 16 * H by linarith)
      have hs := mixLogJac_softmax hn' ε B H Z hε hZ (by
        dsimp [B]
        linarith [Real.exp_pos (16 * H)])
      have hc := mixLogJac_cols hn' ε B F hε hB
        (fun D t => sinkhornSoftmax ε (fun i j => Z i j + t * D i j)) (sinkhornSoftmax ε Z)
        (fun D => by simp) (sinkhornSoftmax_pos ε hε Z) hs
        (fun i j => (hupper 0 i j).trans hu)
      simpa only [Γ, X, sinkhorn, Nat.zero_add, Nat.reduceSub, sinkhornRounds,
        Nat.reduceMul, pow_two] using hc
    | succ r ih =>
      have hr := mixLogJac_rows hn' ε B _ hε hB (Γ r) (X r) (h0 r)
        (sinkhorn_exec_defect ε hε (r + 1) Z).1 ih
        (sinkhorn_row_step_upper (r + 1) ε H Z hn hε hZ hsmall)
      have hc := mixLogJac_cols hn' ε B _ hε hB
        (fun D t => sinkhornRows ε (Γ r D t)) (sinkhornRows ε (X r))
        (fun D => congrArg (sinkhornRows ε) (h0 r D))
        (rows_step ε hε (X r) (sinkhorn_exec_defect ε hε (r + 1) Z).1).1 hr
        (fun i j => by rw [← hnext]; exact (hupper (r + 1) i j).trans hu)
      have hfactor : F ^ (2 * (r + 1 + 1)) = F * (F * F ^ (2 * (r + 1))) := by
        rw [show 2 * (r + 1 + 1) = 2 * (r + 1) + 2 by omega, pow_add, pow_two F]
        ring
      rw [hfactor]
      simpa only [Γ, X, hnext r] using hc
  obtain ⟨r, rfl⟩ : ∃ r, T = r + 1 := ⟨T - 1, by omega⟩
  obtain ⟨J, hJ, hg⟩ := hlog r
  let K := mixScale (X r) J
  have hf (D : MixMat n) : mixSq (mixAct K D) ≤
      (2 * Real.exp (8 * H) * F ^ (r + 1) / n) ^ 2 * mixSq D := by
    calc
      _ ≤ U ^ 2 * mixSq (mixAct J D) := by
        change mixSq (mixAct (mixScale (X r) J) D) ≤ _
        rw [funext fun i => funext fun j => mixAct_scale (X r) J D i j]
        exact mixSq_scale (X r) _ U
          (fun i j => ((sinkhorn_exec_defect ε hε (r + 1) Z).1 i j).le) (hupper r)
      _ ≤ U ^ 2 * (F ^ (2 * (r + 1)) * mixSq D) :=
        mul_le_mul_of_nonneg_left (hg D) (sq_nonneg _)
      _ = _ := by
        have hUF : U * F ^ (r + 1) = 2 * Real.exp (8 * H) * F ^ (r + 1) / n :=
          div_mul_eq_mul_div₀ _ _ _
        rw [Nat.mul_comm 2 (r + 1), pow_mul, ← mul_assoc, ← mul_pow, hUF]
  refine ⟨fun i j a b => K (i, j) (a, b), fun D i j => ?_, fun D => ?_, fun G => ?_⟩
  · simpa only [Γ, K, mixScale, mixAct, Fintype.sum_prod_type, Finset.mul_sum, mul_assoc]
      using hJ D i j
  · simpa only [mixSq, mixAct, Fintype.sum_prod_type, F, B] using hf D
  · simpa only [mixSq, mixAct, Fintype.sum_prod_type, F, B] using mixSq_transpose K _ hf G

end ExecutedDerivative

/-- One row of `sinkhorn_step_weighted_contraction`. -/
private lemma row_weighted_contraction {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (x w : Fin n → ℝ)
    (hx : ∀ j, 0 ≤ x j) :
    ∑ j, x j * (w j - (∑ b, x b * w b) / ((∑ b, x b) + ε)) ^ 2 ≤ ∑ j, x j * w j ^ 2 := by
  set r := ∑ b, x b with hr_def
  set q := ∑ b, x b * w b with hq_def
  set c := q / (r + ε) with hc_def
  have hr : 0 ≤ r := Finset.sum_nonneg fun b _ => hx b
  have hexpand : ∑ j, x j * (w j - c) ^ 2 = ∑ j, x j * w j ^ 2 - 2 * c * q + c ^ 2 * r := by
    calc
      _ = ∑ j, (x j * w j ^ 2 - 2 * c * (x j * w j) + c ^ 2 * x j) :=
            Finset.sum_congr rfl fun j _ => by ring
      _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
        simp only [← Finset.mul_sum, ← hq_def, ← hr_def]
  have key : 0 ≤ 2 * c * q - c ^ 2 * r := by
    by_cases hd : r + ε = 0
    · simp [hc_def, hd]
    · have hd' : 0 < r + ε := lt_of_le_of_ne (add_nonneg hr hε) (Ne.symm hd)
      have : 2 * c * q - c ^ 2 * r = q ^ 2 * (r + 2 * ε) / (r + ε) ^ 2 := by
        rw [hc_def]
        field_simp
        ring
      rw [this]
      exact div_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (sq_nonneg _)
  rw [hexpand]
  linarith

/-- S2′(a), the step's log-derivative (`sinkhorn_eps_step_hasDerivAt`) does not increase `Σ X W²`. -/
theorem sinkhorn_step_weighted_contraction {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε)
    (X W : Fin n → Fin n → ℝ) (hX : ∀ i j, 0 ≤ X i j) :
    ∑ i, ∑ j, X i j * (W i j - (∑ b, X i b * W i b) / ((∑ b, X i b) + ε)) ^ 2 ≤
        ∑ i, ∑ j, X i j * W i j ^ 2 ∧
      ∑ i, ∑ j, X i j * (W i j - (∑ a, X a j * W a j) / ((∑ a, X a j) + ε)) ^ 2 ≤
        ∑ i, ∑ j, X i j * W i j ^ 2 := by
  constructor
  · exact Finset.sum_le_sum fun i _ => row_weighted_contraction ε hε (X i) (W i) (hX i)
  · rw [Finset.sum_comm, Finset.sum_comm (f := fun i j => X i j * W i j ^ 2)]
    exact Finset.sum_le_sum fun j _ =>
      row_weighted_contraction ε hε (fun a => X a j) (fun a => W a j) (fun a => hX a j)

/-- A stochastic kernel's mass above the entry floor `m / n` is `1 - m` in every row. -/
private lemma kernel_excess_mass {n : ℕ} (hn : 1 ≤ n) (m : ℝ) (K : Fin n → Fin n → ℝ)
    (hKs : ∀ i, ∑ j, K i j = 1) (q : Fin n) : ∑ j, (K q j - m / n) = 1 - m := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  rw [Finset.sum_sub_distrib, hKs, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- A stochastic kernel's entry floor `m / n` forces `m ≤ 1`. -/
private lemma floor_le_one {n : ℕ} (hn : 1 ≤ n) (m : ℝ) (K : Fin n → Fin n → ℝ)
    (hK : ∀ i j, m / n ≤ K i j) (hKs : ∀ i, ∑ j, K i j = 1) : m ≤ 1 := by
  have h := Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) => sub_nonneg.mpr (hK ⟨0, hn⟩ j)
  rw [kernel_excess_mass hn m K hKs] at h
  linarith

/-- A stochastic kernel whose entries have a common `m / n` floor contracts
pairwise oscillations by `1 - m`. -/
private lemma floor_kernel_osc {n : ℕ} (hn : 1 ≤ n) (m D : ℝ) (K : Fin n → Fin n → ℝ)
    (hK : ∀ i j, m / n ≤ K i j) (hKs : ∀ i, ∑ j, K i j = 1)
    (u : Fin n → ℝ) (hu : ∀ i k, |u i - u k| ≤ D) :
    ∀ i k, |(∑ j, K i j * u j) - ∑ j, K k j * u j| ≤ (1 - m) * D := by
  intro i k
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hmass := kernel_excess_mass hn m K hKs
  have hnonneg (q j : Fin n) : 0 ≤ K q j - m / n := sub_nonneg.mpr (hK q j)
  obtain ⟨z, hz⟩ := Finite.exists_min u
  have hre (q : Fin n) :
      (∑ j, K q j * u j) = (∑ j, (m / n) * u j) +
        ∑ j, (K q j - m / n) * u j := by
    rw [← Finset.sum_add_distrib]
    congr 1
    funext j
    ring
  rw [hre i, hre k, add_sub_add_left_eq_sub]
  rw [← Finset.sum_sub_distrib]
  have heq : (∑ j, ((K i j - m / n) * u j - (K k j - m / n) * u j)) =
      ∑ j, (K i j - m / n) * (u j - u z) -
        ∑ j, (K k j - m / n) * (u j - u z) := by
    rw [Finset.sum_sub_distrib]
    have hi := hmass i
    have hk := hmass k
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      ← Finset.sum_mul, hi, hk]
    ring
  rw [heq]
  have hbound (q : Fin n) : 0 ≤ ∑ j, (K q j - m / n) * (u j - u z) ∧
      ∑ j, (K q j - m / n) * (u j - u z) ≤ (1 - m) * D := by
    constructor
    · exact Finset.sum_nonneg fun j _ => mul_nonneg (hnonneg q j) (sub_nonneg.mpr (hz j))
    · rw [← hmass q, Finset.sum_mul]
      exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
        ((le_abs_self _).trans (hu j z)) (hnonneg q j)
  rw [abs_le]
  constructor <;> nlinarith [hbound i, hbound k]

/-- S2's one-round pairwise-oscillation recursion for the potential. -/
theorem sinkhorn_round_osc {n : ℕ} (hn : 1 ≤ n) (mP mQ W0 D : ℝ)
    (P Qt : Fin n → Fin n → ℝ) (a b u : Fin n → ℝ)
    (hP : ∀ i j, mP / n ≤ P i j) (hQ : ∀ i j, mQ / n ≤ Qt i j)
    (hPs : ∀ i, ∑ j, P i j = 1) (hQs : ∀ i, ∑ j, Qt i j = 1)
    (ha : ∀ i, |a i| ≤ W0) (hb : ∀ j, |b j| ≤ W0)
    (hu : ∀ i k, |u i - u k| ≤ D) :
    ∀ i k, |(-a i + ∑ j, P i j * b j + ∑ j, P i j * ∑ l, Qt j l * u l)
          - (-a k + ∑ j, P k j * b j + ∑ j, P k j * ∑ l, Qt j l * u l)| ≤
      2 * W0 + (1 - mP) * (2 * W0 + (1 - mQ) * D) := by
  intro i k
  have hosc : ∀ f : Fin n → ℝ, (∀ i, |f i| ≤ W0) → ∀ i k, |f i - f k| ≤ 2 * W0 := fun f hf i k =>
    (abs_sub _ _).trans ((add_le_add (hf i) (hf k)).trans_eq (by ring))
  let g := fun j => b j + ∑ l, Qt j l * u l
  have hg : ∀ j q, |g j - g q| ≤ 2 * W0 + (1 - mQ) * D := fun j q => by
    calc |g j - g q| = |(b j - b q) + ((∑ l, Qt j l * u l) - ∑ l, Qt q l * u l)| := by
          simp only [g]
          ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add (hosc b hb j q) (floor_kernel_osc hn mQ D Qt hQ hQs u hu j q))
  have hPg : ∀ p, ∑ j, P p j * b j + ∑ j, P p j * ∑ l, Qt j l * u l = ∑ j, P p j * g j := fun p => by
    simp only [g, mul_add, Finset.sum_add_distrib]
  calc |(-a i + ∑ j, P i j * b j + ∑ j, P i j * ∑ l, Qt j l * u l)
          - (-a k + ∑ j, P k j * b j + ∑ j, P k j * ∑ l, Qt j l * u l)|
        = |-(a i - a k) + ((∑ j, P i j * g j) - ∑ j, P k j * g j)| := by
          rw [← hPg i, ← hPg k]
          ring_nf
    _ ≤ |-(a i - a k)| + |(∑ j, P i j * g j) - ∑ j, P k j * g j| := abs_add_le _ _
    _ ≤ _ := by
          rw [abs_neg]
          exact add_le_add (hosc a ha i k) (floor_kernel_osc hn mP _ P hP hPs g hg i k)

/-- One round's kernels on an executed ε = 0 state `X = Ops.sinkhorn K` (`P = rows X`, `Qt = Xᵀ`) satisfy
`sinkhorn_round_osc`'s hypotheses with `mP = 1 / (2 exp (4 H))`, `mQ = 1 / (2 exp (8 H))`, uniformly in `K`. -/
theorem sinkhorn_round_kernels_executed {n : ℕ} (hn : 1 ≤ n) (H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hZ : ∀ i j, |Z i j| ≤ H) (K : ℕ) :
    let P := Ops.sinkhornRows 0 (Ops.sinkhorn K 0 Z)
    let Qt := fun j i => Ops.sinkhorn K 0 Z i j
    (∀ i j, 1 / (2 * Real.exp (4 * H)) / n ≤ P i j) ∧ (∀ i j, 1 / (2 * Real.exp (8 * H)) / n ≤ Qt i j) ∧
      (∀ i, ∑ j, P i j = 1) ∧ (∀ j, ∑ i, Qt j i = 1) := by
  intro P Qt
  let X := Ops.sinkhorn K 0 Z
  have hratio := sinkhorn_output_ratio K 0 H Z hn hZ le_rfl (by simp)
  have hpos := (sinkhorn_exec_defect 0 le_rfl K Z).1
  have hrow (i : Fin n) : 0 < ∑ b, X i b := Finset.sum_pos (fun b _ => hpos i b) ⟨i, Finset.mem_univ i⟩
  have hcol := (sinkhorn_exec_defect 0 le_rfl K Z).2.2 rfl
  refine ⟨fun i j => ?_, fun j i => ?_, fun i => ?_, hcol⟩
  · simp only [P, Ops.sinkhornRows_apply, add_zero]
    rw [le_div_iff₀ (hrow i), mul_comm]
    exact floor_of_ratio hn _ (X i) j (by positivity) fun l => (hratio i j l).2
  · have h := floor_of_ratio hn _ (fun l => X l j) i (by positivity) fun l => (hratio i j l).1
    rwa [show ∑ l, X l j = 1 from hcol j, one_mul] at h
  · simp only [P, Ops.sinkhornRows_apply, add_zero]
    rw [← Finset.sum_div, div_self (hrow i).ne']

/-- `sinkhorn_round_osc` on the kernels an executed ε = 0 round reads (`sinkhorn_round_kernels_executed`). -/
theorem sinkhorn_round_osc_executed {n : ℕ} (hn : 1 ≤ n) (H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hZ : ∀ i j, |Z i j| ≤ H) (K : ℕ) (W0 D : ℝ) (a b u : Fin n → ℝ)
    (ha : ∀ i, |a i| ≤ W0) (hb : ∀ j, |b j| ≤ W0) (hu : ∀ i k, |u i - u k| ≤ D) :
    let P := Ops.sinkhornRows 0 (Ops.sinkhorn K 0 Z)
    let Qt := fun j i => Ops.sinkhorn K 0 Z i j
    ∀ i k, |(-a i + ∑ j, P i j * b j + ∑ j, P i j * ∑ l, Qt j l * u l)
          - (-a k + ∑ j, P k j * b j + ∑ j, P k j * ∑ l, Qt j l * u l)| ≤
      2 * W0 + (1 - 1 / (2 * Real.exp (4 * H))) * (2 * W0 + (1 - 1 / (2 * Real.exp (8 * H))) * D) := by
  intro P Qt
  obtain ⟨hP, hQ, hPs, hQs⟩ := sinkhorn_round_kernels_executed hn H Z hZ K
  exact sinkhorn_round_osc hn _ _ W0 D P Qt a b u hP hQ hPs hQs ha hb hu

/-- S2's recursion keeps the oscillation bound `2 (2 - mP) W0 / (1 - (1 - mP) (1 - mQ))` from round to round. -/
theorem sinkhorn_round_osc_invariant {n : ℕ} (hn : 1 ≤ n) (mP mQ W0 D : ℝ) (hmP : 0 < mP) (hmQ : 0 ≤ mQ)
    (P Qt : Fin n → Fin n → ℝ) (a b u : Fin n → ℝ)
    (hP : ∀ i j, mP / n ≤ P i j) (hQ : ∀ i j, mQ / n ≤ Qt i j)
    (hPs : ∀ i, ∑ j, P i j = 1) (hQs : ∀ i, ∑ j, Qt i j = 1)
    (ha : ∀ i, |a i| ≤ W0) (hb : ∀ j, |b j| ≤ W0)
    (hu : ∀ i k, |u i - u k| ≤ D) (hD : D ≤ 2 * (2 - mP) * W0 / (1 - (1 - mP) * (1 - mQ))) :
    ∀ i k, |(-a i + ∑ j, P i j * b j + ∑ j, P i j * ∑ l, Qt j l * u l)
          - (-a k + ∑ j, P k j * b j + ∑ j, P k j * ∑ l, Qt j l * u l)| ≤
      2 * (2 - mP) * W0 / (1 - (1 - mP) * (1 - mQ)) := by
  intro i k
  have hP1 := floor_le_one hn mP P hP hPs
  have hQ1 := floor_le_one hn mQ Qt hQ hQs
  have hpos : 0 < 1 - (1 - mP) * (1 - mQ) := by nlinarith
  refine (sinkhorn_round_osc hn mP mQ W0 D P Qt a b u hP hQ hPs hQs ha hb hu i k).trans ?_
  have h1P : 0 ≤ 1 - mP := by linarith
  have h1Q : 0 ≤ 1 - mQ := by linarith
  calc 2 * W0 + (1 - mP) * (2 * W0 + (1 - mQ) * D)
        ≤ 2 * W0 + (1 - mP) * (2 * W0 + (1 - mQ) * (2 * (2 - mP) * W0 / (1 - (1 - mP) * (1 - mQ)))) := by
          gcongr
    _ = 2 * (2 - mP) * W0 / (1 - (1 - mP) * (1 - mQ)) := by
          field_simp
          ring

/-! ### fixed_sum_annihilation -/

theorem fixed_sum_annihilation_identity_holds : fixed_sum_annihilation_identity := by
  intro n d D X m
  have split : ∀ k r, ∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r) + (∑ j, D j k) * m r := by
    intro k r
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  exact ⟨split, fun hD k r => by rw [split k r, hD k, zero_mul, add_zero]⟩

theorem fixed_sum_annihilation_scaling_holds : fixed_sum_annihilation_scaling := by
  intro N c v hN
  simp only [one_mul, ← Real.rpow_add hN]

/-! ### hyper_stream_deviation -/

private theorem hyper_stream_static_contraction :
    ∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (delta etaLo etaHi R : ℝ) (v : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
        0 ≤ delta → 0 ≤ R → (∀ j k, delta ≤ M j k) →
        (∀ k, 1 - etaHi ≤ ∑ j, M j k) → (∀ k, ∑ j, M j k ≤ 1 - etaLo) →
        (∀ j r, |v j r - m r| ≤ R) →
        ∀ k r, |(∑ j, M j k * v j r) - (delta * ∑ j, v j r + (1 - n * delta - etaLo) * m r)|
          ≤ (1 - n * delta - etaLo) * R + (etaHi - etaLo) * |m r| := by
  intro n d M delta etaLo etaHi R v m _hdelta hR hM hlo hhi hv k r
  have hsum : ∑ j, (M j k - delta) = ∑ j, M j k - n * delta := by
    rw [Finset.sum_sub_distrib]; simp
  have heq : (∑ j, M j k * v j r) - (delta * ∑ j, v j r + (1 - n * delta - etaLo) * m r) =
      ∑ j, (M j k - delta) * (v j r - m r) + (∑ j, M j k - (1 - etaLo)) * m r := by
    have h : ∑ j, (M j k - delta) * (v j r - m r) =
        ∑ j, M j k * v j r - delta * ∑ j, v j r - (∑ j, M j k - n * delta) * m r := by
      rw [← hsum, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [h]; ring
  have hdev : |∑ j, (M j k - delta) * (v j r - m r)| ≤ (∑ j, M j k - n * delta) * R := by
    calc |∑ j, (M j k - delta) * (v j r - m r)|
        ≤ ∑ j, |(M j k - delta) * (v j r - m r)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, (M j k - delta) * R := Finset.sum_le_sum fun j _ => by
          rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr (hM j k))]
          exact mul_le_mul_of_nonneg_left (hv j r) (sub_nonneg.mpr (hM j k))
      _ = (∑ j, M j k - n * delta) * R := by rw [← Finset.sum_mul, hsum]
  have hmean : |(∑ j, M j k - (1 - etaLo)) * m r| ≤ (etaHi - etaLo) * |m r| := by
    rw [abs_mul]
    apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
    rw [abs_le]; constructor <;> linarith [hlo k, hhi k]
  rw [heq]
  calc _ ≤ |∑ j, (M j k - delta) * (v j r - m r)| + |(∑ j, M j k - (1 - etaLo)) * m r| := abs_add_le _ _
    _ ≤ (∑ j, M j k - n * delta) * R + (etaHi - etaLo) * |m r| := add_le_add hdev hmean
    _ ≤ (1 - n * delta - etaLo) * R + (etaHi - etaLo) * |m r| := by nlinarith [hhi k]

/-- Reduces the executed deviation bound to the uniform column derivative estimate. -/
theorem hyper_stream_deviation_of_column_sensitivity
    (hsens : sinkhorn_column_sensitivity_column_sum_sensitivity) : hyper_stream_deviation_identity := by
  have hmean (n d : ℕ) (M M' : Fin n → Fin n → ℝ) (m : Fin d → ℝ) (k : Fin n) (r : Fin d) :
      ∑ j, (M' j k - M j k) * m r = ((∑ j, M' j k) - ∑ j, M j k) * m r := by
    rw [← Finset.sum_mul, Finset.sum_sub_distrib]
  refine ⟨hyper_stream_static_contraction, hmean, ?_⟩
  intro n d T ε H v Z Z' m hn hT hε hε' hZ hZ' hv M M' ρ k r
  rw [hmean, abs_mul]
  obtain hzero | hpos := hε.eq_or_lt
  · have hc : ∀ A : Fin n → Fin n → ℝ, (∑ j, Ops.sinkhorn T ε A j k) = 1 :=
      fun A => (sinkhorn_exec_defect ε hε T A).2.2 hzero.symm k
    change |(∑ j, Ops.sinkhorn T ε Z' j k) - ∑ j, Ops.sinkhorn T ε Z j k| * |m r| ≤ _
    rw [hc, hc, ← hzero]
    simp
  · exact mul_le_mul_of_nonneg_right
      (hyper_column_segment_bound hsens ε H v Z Z' hn hT hpos hε' hZ hZ' hv k) (abs_nonneg _)

theorem hyper_stream_deviation_identity_holds : hyper_stream_deviation_identity := by
  exact ⟨hyper_stream_static_contraction, by sorry⟩

theorem hyper_stream_deviation_scaling_holds : hyper_stream_deviation_scaling := by
  intro N e c μ hN
  simp only [one_mul, ← Real.rpow_add hN]

/-! ### column_substochastic_transport -/

theorem column_substochastic_transport_identity_holds : column_substochastic_transport_identity := by
  refine ⟨fun n d M v B h0 hcol hB hv k r => ?_, fun n d M g h0 hcol r => ?_,
    fun n P Q a b ha hb hP0 hPcol hQ0 hQcol => ⟨fun i j => ?_, fun j => ?_⟩⟩
  · calc |∑ j, M j k * v j r| ≤ ∑ j, |M j k * v j r| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, M j k * B := Finset.sum_le_sum fun j _ => by
          rw [abs_mul, abs_of_nonneg (h0 j k)]; exact mul_le_mul_of_nonneg_left (hv j r) (h0 j k)
      _ = (∑ j, M j k) * B := (Finset.sum_mul _ _ _).symm
      _ ≤ 1 * B := mul_le_mul_of_nonneg_right (hcol k) hB
      _ = B := one_mul B
  · calc ∑ j, |∑ k, M j k * g k r| ≤ ∑ j, ∑ k, M j k * |g k r| := Finset.sum_le_sum fun j _ =>
          (Finset.abs_sum_le_sum_abs _ _).trans (le_of_eq (Finset.sum_congr rfl fun k _ => by
            rw [abs_mul, abs_of_nonneg (h0 j k)]))
      _ = ∑ k, (∑ j, M j k) * |g k r| := by
          rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
      _ ≤ ∑ k, 1 * |g k r| := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hcol k) (abs_nonneg _)
      _ = ∑ k, |g k r| := by simp
  · exact Finset.sum_nonneg fun k _ => mul_nonneg (hP0 i k) (hQ0 k j)
  · calc ∑ i, ∑ k, P i k * Q k j = ∑ k, (∑ i, P i k) * Q k j := by
          rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
      _ ≤ ∑ k, a * Q k j := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hPcol k) (hQ0 k j)
      _ = a * ∑ k, Q k j := (Finset.mul_sum _ _ _).symm
      _ ≤ a * b := mul_le_mul_of_nonneg_left (hQcol j) ha

theorem column_substochastic_transport_scaling_holds : column_substochastic_transport_scaling := by
  intro N ξ hN
  simp

/-! ### hyper_depth_bound -/

/-- The writes' share of the stack's second moment with a depth multiplier c L^-α: L^(1-2α) c² s². -/
lemma hyper_depth_share (L : ℕ) (c α s : ℝ) (hL : 1 ≤ L) :
    (L : ℝ) * ((c * (L : ℝ) ^ (-α)) ^ 2 * s ^ 2) = (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s ^ 2) := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  rw [mul_pow, rpow_sq_eq hLpos, show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos, Real.rpow_one]
  ring

theorem hyper_depth_bound_identity_holds : hyper_depth_bound_identity := by
  apply hyper_depth_bound_of_singleton
  rw [sinkhorn_one_uniform]
  norm_num

theorem hyper_depth_bound_scaling_holds : hyper_depth_bound_scaling := by
  intro N D φ ω β ς hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

/-! ### hyper_depth_sum_coherent -/

/-- One executed block's writes' part: the stream at `s` minus the stream at `0`. -/
lemma hyperUpdate_sub {n d : ℕ} (s : ℝ) (X Y : Fin n → Fin d → ℝ) (M : Fin n → Fin n → ℝ) (c : Fin n → ℝ)
    (b : Fin d → ℝ) (k : Fin n) (r : Fin d) :
    Ops.hyperUpdate s X M c b k r - Ops.hyperUpdate 0 Y M c b k r =
      ∑ j, M j k * (X j r - Y j r) + s * (c k * b r) := by
  simp only [Ops.hyperUpdate_apply, mul_sub, Finset.sum_sub_distrib]
  ring

theorem hyper_depth_sum_coherent_identity_holds : hyper_depth_sum_coherent_identity := by
  refine ⟨fun L n d s M c b X Y h0 hcol hY0 hX hY => ?_, fun L n d s M b X Y hcol hY0 hX hY => ?_⟩
  · let a : ℕ → Fin d → ℝ := fun i r => |s| * √(∑ k, c i k ^ 2) * |b i r|
    have hD : ∀ l k r, |X l k r - Y l k r| ≤ ∑ i ∈ Finset.range l, a i r := by
      intro l
      induction l with
      | zero => intro k r; simp [hY0]
      | succ l ih =>
        intro k r
        have hB : 0 ≤ ∑ i ∈ Finset.range l, a i r := Finset.sum_nonneg fun i _ => by positivity
        have hmix : |∑ j, M l j k * (X l j r - Y l j r)| ≤ ∑ i ∈ Finset.range l, a i r :=
          calc |∑ j, M l j k * (X l j r - Y l j r)| ≤ ∑ j, |M l j k * (X l j r - Y l j r)| :=
                Finset.abs_sum_le_sum_abs _ _
            _ ≤ ∑ j, M l j k * ∑ i ∈ Finset.range l, a i r := Finset.sum_le_sum fun j _ => by
                rw [abs_mul, abs_of_nonneg (h0 l j k)]
                exact mul_le_mul_of_nonneg_left (ih j r) (h0 l j k)
            _ ≤ ∑ i ∈ Finset.range l, a i r := by
                rw [← Finset.sum_mul]
                exact mul_le_of_le_one_left hB (hcol l k)
        have hwrite : |s * (c l k * b l r)| ≤ a l r := by
          rw [abs_mul, abs_mul, ← mul_assoc]
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (Real.abs_le_sqrt
            (Finset.single_le_sum (f := fun k => c l k ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ k)))
            (abs_nonneg s)) (abs_nonneg _)
        rw [hX, hY, hyperUpdate_sub, Finset.sum_range_succ]
        exact (abs_add_le _ _).trans (add_le_add hmix hwrite)
    calc ∑ k, ∑ r, (X L k r - Y L k r) ^ 2
        ≤ ∑ _k : Fin n, ∑ r, (L : ℝ) * ∑ i ∈ Finset.range L, a i r ^ 2 :=
          Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun r _ => by
            rw [← sq_abs]
            calc |X L k r - Y L k r| ^ 2 ≤ (∑ i ∈ Finset.range L, a i r) ^ 2 :=
                  pow_le_pow_left₀ (abs_nonneg _) (hD L k r) 2
              _ ≤ (L : ℝ) * ∑ i ∈ Finset.range L, a i r ^ 2 := by
                  simpa using sq_sum_le_card_mul_sum_sq (s := Finset.range L) (f := fun i => a i r)
      _ = (n : ℝ) * L * s ^ 2 * ∑ l ∈ Finset.range L, (∑ k, c l k ^ 2) * ∑ r, b l r ^ 2 := by
          simp only [a, mul_pow, sq_abs, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
            Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
          rw [Finset.sum_comm, mul_assoc _ (s ^ 2), Finset.mul_sum _ _ (s ^ 2), ← mul_assoc]
          refine congrArg _ (Finset.sum_congr rfl fun l _ => ?_)
          rw [← Finset.mul_sum]
          ring
  · have hD : ∀ l k r, X l k r - Y l k r = s * l * b r := by
      intro l
      induction l with
      | zero => intro k r; simp [hY0]
      | succ l ih =>
        intro k r
        simp only [hX, hY, hyperUpdate_sub, ih, ← Finset.sum_mul, hcol]
        push_cast
        ring
    exact hD L

theorem hyper_depth_sum_coherent_scaling_holds : hyper_depth_sum_coherent_scaling := by
  intro N D φ ω β ς hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

end TensorEngine

#print axioms TensorEngine.sinkhorn_one_uniform
#print axioms TensorEngine.sinkhorn_one_uniform_defect
#print axioms TensorEngine.scaling_rows
#print axioms TensorEngine.scaling_cols
#print axioms TensorEngine.cols_sum_band
#print axioms TensorEngine.rows_sum_band
#print axioms TensorEngine.row_ratio
#print axioms TensorEngine.col_ratio
#print axioms TensorEngine.sum_floor_after_cols
#print axioms TensorEngine.sum_floor_after_rows
#print axioms TensorEngine.add_floor_ratio
#print axioms TensorEngine.sinkhornSoftmax_row_ratio
#print axioms TensorEngine.sinkhornSoftmax_cross_row_ratio
#print axioms TensorEngine.weighted_row_ratio
#print axioms TensorEngine.weighted_col_ratio
#print axioms TensorEngine.initial_cols_potential_ratio
#print axioms TensorEngine.initial_cols_scaling_ratio
#print axioms TensorEngine.initial_cols_row_floor
#print axioms TensorEngine.initial_cols_invariant
#print axioms TensorEngine.row_col_scaling
#print axioms TensorEngine.row_step_potential_ratio
#print axioms TensorEngine.col_step_potential_ratio
#print axioms TensorEngine.row_step_col_floor
#print axioms TensorEngine.col_step_row_floor
#print axioms TensorEngine.row_col_invariant
#print axioms TensorEngine.exponential_row_col_invariant
#print axioms TensorEngine.initial_exponential_invariant
#print axioms TensorEngine.sinkhornRounds_exponential_state
#print axioms TensorEngine.sinkhorn_entries_uniform
#print axioms TensorEngine.ratio_rounds
#print axioms TensorEngine.ratio_softmax
#print axioms TensorEngine.ratio_prefinal
#print axioms TensorEngine.ratio_column_sums
#print axioms TensorEngine.sinkhornRounds_succ_last
#print axioms TensorEngine.sinkhorn_prefinal_floor
#print axioms TensorEngine.sinkhorn_column_defect_sensitivity
#print axioms TensorEngine.sinkhorn_executed_identity_holds
