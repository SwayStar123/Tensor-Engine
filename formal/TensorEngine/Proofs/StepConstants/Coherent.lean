/- The function-space change of a step as a coherent part plus an incoherent part (`step_function_space_coherent`).

   One weight with m rows (outputs) and n input coordinates, used at K positions. In the positions model (T3,
   `AdamPositions`) the row i has backward signals g_i (a vector over the K positions) and the K positions' inputs at
   coordinate j are linear images of independent standard Gaussians. The step of row i on the input of position q is
   u_qi = Sum_j x_qj s(G_ij), and the change of a logit through the Jacobian entries J_i is Sum_i J_i u_qi. This file
   proves its second moment exactly (the sum over coordinates is a sum of independent terms) and the covariance identity
   that gives its mean over Gaussian Jacobians. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamPositions.General
import TensorEngine.Proofs.AdamPositions.Structure

open MeasureTheory ProbabilityTheory

namespace TensorEngine
open AdamPositions
namespace StepConstants

section Coherent

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {K R n m : ℕ}

set_option linter.unusedSectionVars false

/-- The term of coordinate j: the change of the logit through the m rows, Sum_i J_i x_qj s(G_ij). -/
noncomputable def termJ (A : Fin K → Fin R → ℝ) (q : Fin K) (J : Fin m → ℝ) (g : Fin m → Fin K → ℝ) (s : ℝ → ℝ)
    (Zj : Fin R → Ω → ℝ) (ω : Ω) : ℝ :=
  ∑ i, J i * (lin (A q) Zj ω * s (lin (gradVec A (g i)) Zj ω))

lemma memLp_termJ (A : Fin K → Fin R → ℝ) (q : Fin K) (J : Fin m → ℝ) (g : Fin m → Fin K → ℝ) (s : ℝ → ℝ)
    (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) {Zj : Fin R → Ω → ℝ} (hZ : StdNoise Zj) :
    MemLp (termJ A q J g s Zj) 2 := by
  unfold termJ
  exact memLp_finsetSum _ fun i _ => (memLp_term hZ (gradVec A (g i)) (A q) s hs hb).const_mul (J i)

/-- Exact second moment: E (Sum_j Sum_i J_i x_qj s(G_ij))^2 = n (n - 1) (Sum_i J_i mu_i)^2 + Sum_j E (term_j)^2, with the
    coherent mean mu_i = (gamma_i / w_i) coherentMean s w_i of row i (for the sign: sqrt(2/pi) gamma_i / sqrt(w_i)). -/
theorem coherent_second_moment (A : Fin K → Fin R → ℝ) (q : Fin K) (J : Fin m → ℝ) (g : Fin m → Fin K → ℝ)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j)) (hind : iIndepFun (fun j ω l => Z j l ω))
    (hw : ∀ i, posVar A (g i) ≠ 0) (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) :
    ∫ ω, (∑ j, ∑ i, J i * (lin (A q) (Z j) ω * s (∑ k, g i k * lin (A k) (Z j) ω))) ^ 2
      = n * (n - 1) * (∑ i, J i * ((posGamma A (g i) q / posVar A (g i)) * coherentMean s (posVar A (g i)))) ^ 2
        + ∑ j, ∫ ω, (∑ i, J i * (lin (A q) (Z j) ω * s (∑ k, g i k * lin (A k) (Z j) ω))) ^ 2 := by
  have hw' : ∀ i, ∑ l, gradVec A (g i) l * gradVec A (g i) l ≠ 0 := fun i => by rw [dot_gradVec_self]; exact hw i
  simp_rw [sum_lin_comb]
  have hind' : iIndepFun (fun j ω => termJ A q J g s (Z j) ω) := by
    have h := hind.comp (fun _ (v : Fin R → ℝ) => ∑ i, J i * ((∑ l, A q l * v l) * s (∑ l, gradVec A (g i) l * v l)))
      (fun _ => by
        refine Finset.measurable_sum _ fun i _ => ?_
        exact measurable_const.mul (Measurable.mul (by fun_prop) (hs.comp (by fun_prop))))
    exact h
  have hmean : ∀ j, ∫ ω, termJ A q J g s (Z j) ω
      = ∑ i, J i * ((posGamma A (g i) q / posVar A (g i)) * coherentMean s (posVar A (g i))) := by
    intro j
    unfold termJ
    rw [integral_finsetSum _ fun i _ => ((memLp_term (hZ j) (gradVec A (g i)) (A q) s hs hb).const_mul (J i)).integrable
      one_le_two]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_const_mul, stein_lin (hZ j) (gradVec A (g i)) (A q) (hw' i) s hs hb,
      (hZ j).integral_lin_mul _ (hw' i) s hs, dot_gradVec_row, dot_gradVec_self]
  exact sum_sq_indep (fun j ω => termJ A q J g s (Z j) ω) _ (fun j => memLp_termJ A q J g s hs hb (hZ j)) hind' hmean

/-- The incoherent part is nonnegative: the second moment is at least the coherent one. -/
theorem coherent_second_moment_ge (A : Fin K → Fin R → ℝ) (q : Fin K) (J : Fin m → ℝ) (g : Fin m → Fin K → ℝ)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j)) (hind : iIndepFun (fun j ω l => Z j l ω))
    (hw : ∀ i, posVar A (g i) ≠ 0) (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) :
    n * (n - 1) * (∑ i, J i * ((posGamma A (g i) q / posVar A (g i)) * coherentMean s (posVar A (g i)))) ^ 2
      ≤ ∫ ω, (∑ j, ∑ i, J i * (lin (A q) (Z j) ω * s (∑ k, g i k * lin (A k) (Z j) ω))) ^ 2 := by
  rw [coherent_second_moment A q J g Z hZ hind hw s hs hb]
  have : 0 ≤ ∑ j, ∫ ω, (∑ i, J i * (lin (A q) (Z j) ω * s (∑ k, g i k * lin (A k) (Z j) ω))) ^ 2 :=
    Finset.sum_nonneg fun j _ => integral_nonneg fun ω => sq_nonneg _
  linarith

/-- Each coordinate's term is at most (Sum_i |J_i|)^2 S_qq in mean square (|s| <= 1, E x_qj^2 = S_qq). -/
theorem coherent_term_le (A : Fin K → Fin R → ℝ) (q : Fin K) (J : Fin m → ℝ) (g : Fin m → Fin K → ℝ) (s : ℝ → ℝ)
    (_hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) {Zj : Fin R → Ω → ℝ} (hZ : StdNoise Zj) :
    ∫ ω, termJ A q J g s Zj ω ^ 2 ≤ (∑ i, |J i|) ^ 2 * ∑ l, A q l * A q l := by
  have hx := hZ.memLp_lin (A q)
  have h1 : ∀ ω, termJ A q J g s Zj ω ^ 2 ≤ (∑ i, |J i|) ^ 2 * lin (A q) Zj ω ^ 2 := fun ω => by
    have h : |termJ A q J g s Zj ω| ≤ (∑ i, |J i|) * |lin (A q) Zj ω| := by
      unfold termJ
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [abs_mul, abs_mul]
      have := hb (lin (gradVec A (g i)) Zj ω)
      nlinarith [abs_nonneg (J i), abs_nonneg (lin (A q) Zj ω), abs_nonneg (s (lin (gradVec A (g i)) Zj ω)),
        mul_nonneg (abs_nonneg (J i)) (abs_nonneg (lin (A q) Zj ω))]
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs, mul_pow, sq_abs] at h2
    exact h2
  calc ∫ ω, termJ A q J g s Zj ω ^ 2 ≤ ∫ ω, (∑ i, |J i|) ^ 2 * lin (A q) Zj ω ^ 2 :=
        integral_mono_of_nonneg (ae_of_all _ fun ω => sq_nonneg _) (hx.integrable_sq.const_mul _) (ae_of_all _ h1)
    _ = (∑ i, |J i|) ^ 2 * ∑ l, A q l * A q l := by rw [integral_const_mul, hZ.integral_sq_lin]

end Coherent

section Covariance

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {K V m : ℕ}

/-- The mean of the Jacobian-weighted gradient signal: for Jacobian entries W_k,vi of the K positions with covariance
    E W_k,vi W_k',wi' = sigma^2 rho_kk' [v = w, i = i'] (second moments only, no Gaussianity needed), the row signal of
    row i at position k is g_ki = Sum_w W_k,wi l_kw and the covariance of the entry (q, v, i) with
    gamma_qi = Sum_k S_qk g_ki is E W_q,vi gamma_qi = sigma^2 Sum_k S_qk rho_qk l_kv. -/
theorem jacobian_gradient_covariance (W : Fin K → Fin V → Fin m → Ω → ℝ) (hW : ∀ k v i, MemLp (W k v i) 2)
    (σ2 : ℝ) (ρ : Fin K → Fin K → ℝ) (S : Fin K → Fin K → ℝ) (l : Fin K → Fin V → ℝ)
    (hcov : ∀ k k' v w i i', ∫ ω, W k v i ω * W k' w i' ω = if v = w ∧ i = i' then σ2 * ρ k k' else 0)
    (q : Fin K) (v : Fin V) (i : Fin m) :
    ∫ ω, W q v i ω * ∑ k, S q k * ∑ w, W k w i ω * l k w = σ2 * ∑ k, S q k * ρ q k * l k v := by
  have hint : ∀ k w, Integrable fun ω => W q v i ω * W k w i ω := fun k w => (hW q v i).integrable_mul (hW k w i)
  have hrw : ∀ ω, W q v i ω * ∑ k, S q k * ∑ w, W k w i ω * l k w
      = ∑ k, ∑ w, (S q k * l k w) * (W q v i ω * W k w i ω) := fun ω => by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun w _ => by ring
  simp_rw [hrw]
  rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun w _ => (hint k w).const_mul _]
  have hk : ∀ k, ∫ ω, ∑ w, (S q k * l k w) * (W q v i ω * W k w i ω) = S q k * ρ q k * σ2 * l k v := by
    intro k
    rw [integral_finsetSum _ fun w _ => (hint k w).const_mul _]
    simp_rw [integral_const_mul, hcov q k v _ i i]
    simp [Finset.sum_ite_eq]
    ring
  simp_rw [hk]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

end Covariance

end StepConstants
end TensorEngine
