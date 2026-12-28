/- Evaluation on a fixed-degree polynomial space is controlled by Gaussian energy, uniformly
   in the coefficients. -/
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.RingTheory.MvPolynomial.Basic
import Mathlib.Topology.Algebra.MvPolynomial
import TensorEngine.Proofs.DyckTracking.GramFloor
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.Programs.GaussianGrowth

open MeasureTheory Finset MvPolynomial
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open Programs

variable {k : ℕ}

private lemma eval_growth {p : MvPolynomial (Fin k) ℝ} {D : ℕ} (hp : p.totalDegree ≤ D) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ x : Fin k → ℝ, |eval x p| ≤ A * (1 + ‖x‖)^D := by
  refine ⟨∑ e ∈ p.support, |p.coeff e|, sum_nonneg fun _ _ => abs_nonneg _, fun x => ?_⟩
  rw [MvPolynomial.eval_eq, sum_mul]
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun e he => ?_)
  rw [abs_mul, Finset.abs_prod]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  calc ∏ i ∈ e.support, |x i ^ e i| ≤ ∏ i ∈ e.support, (1 + ‖x‖) ^ e i := by
        refine Finset.prod_le_prod₀ (fun _ _ => abs_nonneg _) fun i _ => ?_
        rw [abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _)
          ((norm_le_pi_norm x i).trans (le_add_of_nonneg_left zero_le_one)) _
    _ = (1 + ‖x‖) ^ (e.sum fun _ a => a) := Finset.prod_pow_eq_pow_sum _ _ _
    _ ≤ _ := pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg x)) ((le_totalDegree he).trans hp)

/-- All polynomials of degree at most D, including those with profile-dependent coefficients,
obey the same point-evaluation estimate. -/
theorem polynomial_eval_energy (k D : ℕ) :
    ∃ A : ℝ, 0 < A ∧ ∀ p : MvPolynomial (Fin k) ℝ, p.totalDegree ≤ D →
      ∀ x : Fin k → ℝ, (eval x p)^2 ≤ A * (1 + ‖x‖)^(D*2) * ∫ z, (eval z p)^2 ∂stdPi k := by
  let V := restrictTotalDegree (Fin k) ℝ D
  let I := Fin (Module.finrank ℝ V)
  let b : Module.Basis I ℝ V := Module.finBasis ℝ V
  let F (i : I) (x : Fin k → ℝ) := eval x (b i).val
  let P (v : I → ℝ) : V := ∑ i, v i • b i
  have he (v : I → ℝ) (x : Fin k → ℝ) : eval x (P v).val = ∑ i, v i * F i x := by
    change aeval x (P v).val = ∑ i, v i * aeval x (b i).val
    simp only [P, Submodule.coe_sum, Submodule.coe_smul_of_tower, map_sum, map_smul, smul_eq_mul]
  choose A hA hA' using fun i : I => eval_growth ((mem_restrictTotalDegree _ _ _).mp (b i).property)
  have hi (i : I) (_ : i ∈ univ) (j : I) (_ : j ∈ univ) :
      Integrable (fun z => F i z * F j z) (stdPi k) := by
    refine integrable_stdPi_of_growth (C := A i * A j) (r := D*2)
      (((b i).val.continuous_eval.mul (b j).val.continuous_eval).aestronglyMeasurable) fun x => ?_
    rw [abs_mul, pow_mul, sq, mul_mul_mul_comm]
    exact mul_le_mul (hA' i x) (hA' j x) (abs_nonneg _) (mul_nonneg (hA i) (by positivity))
  have hli (v : I → ℝ) (hv : ∀ᵐ z ∂stdPi k, ∑ i, v i * F i z = 0) : ∀ i ∈ univ, v i = 0 := by
    have := isOpenPosMeasure_stdPi k
    have hae : (fun z => eval z (P v).val) =ᵐ[stdPi k] fun _ => 0 :=
      hv.mono fun z hz => (he v z).trans hz
    have hp : P v = 0 := by
      apply Subtype.ext
      apply MvPolynomial.funext
      intro z
      simpa using congrFun (Measure.eq_of_ae_eq hae (P v).val.continuous_eval continuous_const) z
    exact fun i _ => Fintype.linearIndependent_iff.mp b.linearIndependent v hp i
  obtain ⟨c, hc, hcf⟩ := gram_floor (F := F) (s := univ) (μ := fun _ : Unit => stdPi k)
    (β := stdPi k) (fun _ => le_rfl) hi hli fun _ v => integrable_sq_sum hi v
  let L := ∑ i, A i ^ 2
  have hL : 0 ≤ L := sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨(1 + L) / c, by positivity, fun p hp x => ?_⟩
  let q : V := ⟨p, (mem_restrictTotalDegree _ _ _).mpr hp⟩
  let v : I → ℝ := b.repr q
  have hq : P v = q := b.sum_repr q
  have hrep (z) : eval z p = ∑ i, v i * F i z := by
    simpa only [hq] using he v z
  have hx : ∑ i, F i x ^ 2 ≤ (1 + L) * (1 + ‖x‖) ^ (D*2) := by
    refine le_trans ?_ (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) (by positivity))
    unfold L
    rw [sum_mul, pow_mul]
    refine sum_le_sum fun i _ => ?_
    rw [← mul_pow]
    exact sq_le_sq.mpr ((hA' i x).trans (le_abs_self _))
  simp_rw [hrep]
  have hnorm := (le_div_iff₀ hc).mpr ((mul_comm _ _).trans_le (hcf () v))
  refine (sum_mul_sq_le_sq_mul_sq univ v (fun i => F i x)).trans ?_
  refine (mul_le_mul hnorm hx (sum_nonneg fun _ _ => sq_nonneg _) (by
    exact (sum_nonneg fun _ _ => sq_nonneg _).trans hnorm)).trans_eq ?_
  ring

end TensorEngine.DyckTracking
