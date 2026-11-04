/- A nondegenerate witness for the history CLT: a two-instruction program whose test statistic has a
   nonzero propagated (history) covariance term. -/
import TensorEngine.Proofs.CLT.NetsorCLT
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Blocks (PLx)
open Limits

/-- Instruction 0 multiplies by the constant vector, instruction 1 by g⁰, later ones by the constant. -/
def witnessφ : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 1 => fun u => u 0
  | _ => fun _ => 1

/-- The energy of g¹. -/
def witnessψ : (Fin 2 → ℝ) → ℝ := fun u => u 1 ^ 2

private lemma gaussIter_one (v : Fin 1 → NNReal) (f : (Fin 1 → ℝ) → ℝ) :
    gaussIter 1 v f = ∫ z, f (fun _ => z) ∂gaussianReal 0 (v 0) := by
  simp only [gaussIter]
  refine integral_congr_ae (Eventually.of_forall fun z => ?_)
  congr 1

private lemma progVar_one : progVar (fun _ => (1 : ℝ)) witnessφ 1 = fun _ => 1 := by
  funext i
  simp [progVar, gaussIter, witnessφ, Fin.fin_one_eq_zero i, Fin.snoc]

lemma witness_var_zero : netsorVar (fun _ => (1 : ℝ)) witnessφ 0 = 1 := by
  simp [netsorVar, gaussIter, witnessφ]

lemma witness_var_one : netsorVar (fun _ => (1 : ℝ)) witnessφ 1 = 1 := by
  rw [netsorVar, gaussIter_one, progVar_one]
  simpa [witnessφ] using integral_sq_gaussianReal_zero 1

private lemma gauss_int (k : ℕ) (hk : k ≠ 0) : Integrable (fun x : ℝ => x ^ k) (gaussianReal 0 1) := by
  have h := (memLp_id_gaussianReal' (μ := 0) (v := 1) (k : ENNReal) (ENNReal.natCast_ne_top k)).integrable_norm_pow hk
  refine h.mono' (by fun_prop) (Eventually.of_forall fun x => ?_)
  simp

private lemma witness_condAvg (u : Fin 1 → ℝ) :
    condAvg witnessψ (netsorVar (fun _ => (1 : ℝ)) witnessφ 1).toNNReal u = 1 := by
  rw [witness_var_one]
  simpa [condAvg, witnessψ, Fin.snoc] using integral_sq_gaussianReal_zero 1

private lemma witness_condAvg_sq (u : Fin 1 → ℝ) :
    condAvg (fun y => witnessψ y * witnessψ y) (netsorVar (fun _ => (1 : ℝ)) witnessφ 1).toNNReal u = 3 := by
  rw [witness_var_one]
  have : ∀ z : ℝ, Fin.snoc (α := fun _ => ℝ) u z 1 = z := fun z => by simp [Fin.snoc]
  simpa [condAvg, witnessψ, this, ← pow_add] using integral_pow_four_gaussianReal 1

private lemma witness_slope (w : Fin 1 → ℝ) :
    scaledGaussianSlope (fun y => witnessψ (Fin.snoc (α := fun _ => ℝ) w y)) 1
      (netsorVar (fun _ => (1 : ℝ)) witnessφ 1) = 1 := by
  rw [witness_var_one]
  have : ∀ z : ℝ, Fin.snoc (α := fun _ => ℝ) w z 1 = z := fun z => by simp [Fin.snoc]
  have h : ∀ x : ℝ, (1 * x) ^ 2 * (x ^ 2 - 1) / (2 * 1 ^ 2) = (x ^ 4 - x ^ 2) / 2 := fun x => by ring
  simp only [scaledGaussianSlope, witnessψ, this, h, Real.toNNReal_one]
  rw [integral_div, integral_sub (gauss_int 4 (by norm_num)) (gauss_int 2 (by norm_num)),
    integral_pow_four_gaussianReal, integral_sq_gaussianReal_zero]
  norm_num

lemma witness_freshCov : netsorFreshCov (fun _ => (1 : ℝ)) witnessφ 1 witnessψ witnessψ = 2 := by
  unfold netsorFreshCov
  simp only [witness_condAvg, witness_condAvg_sq]
  rw [gaussIter_one]
  simp
  norm_num

private lemma witness_lift (u : Fin 1 → ℝ) :
    netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ u = 1 + u 0 ^ 2 := by
  unfold netsorLift
  simp only [witness_condAvg, witness_slope, gaussIter_one]
  simp [witnessφ]

private lemma witness_lift_avg (u : Fin 0 → ℝ) :
    condAvg (netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ)
      (netsorVar (fun _ => (1 : ℝ)) witnessφ 0).toNNReal u = 2 := by
  rw [witness_var_zero]
  have : ∀ z : ℝ, Fin.snoc (α := fun _ => ℝ) u z 0 = z := fun z => by simp [Fin.snoc]
  simp only [condAvg, witness_lift, this, Real.toNNReal_one]
  rw [integral_add (integrable_const _) (gauss_int 2 (by norm_num)), integral_sq_gaussianReal_zero]
  norm_num

private lemma witness_lift_sq_avg (u : Fin 0 → ℝ) :
    condAvg (fun y => netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ y *
      netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ y)
      (netsorVar (fun _ => (1 : ℝ)) witnessφ 0).toNNReal u = 6 := by
  rw [witness_var_zero]
  have : ∀ z : ℝ, Fin.snoc (α := fun _ => ℝ) u z 0 = z := fun z => by simp [Fin.snoc]
  have h : ∀ z : ℝ, (1 + z ^ 2) * (1 + z ^ 2) = 1 + 2 * z ^ 2 + z ^ 4 := fun z => by ring
  simp only [condAvg, witness_lift, this, h, Real.toNNReal_one]
  have h2 : Integrable (fun z : ℝ => 1 + 2 * z ^ 2) (gaussianReal 0 1) :=
    (integrable_const _).add ((gauss_int 2 (by norm_num)).const_mul 2)
  rw [integral_add (f := fun z : ℝ => 1 + 2 * z ^ 2) (g := fun z => z ^ 4) h2 (gauss_int 4 (by norm_num)),
    integral_add (integrable_const _) ((gauss_int 2 (by norm_num)).const_mul 2), integral_const_mul,
    integral_sq_gaussianReal_zero, integral_pow_four_gaussianReal]
  norm_num

lemma witness_historyCov :
    netsorCov (fun _ => (1 : ℝ)) witnessφ 1 (netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ)
      (netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ) = 2 := by
  simp only [netsorCov, netsorFreshCov, witness_lift_avg, witness_lift_sq_avg]
  simp only [gaussIter, add_zero]
  norm_num

lemma witness_cov : netsorCov (fun _ => (1 : ℝ)) witnessφ 2 witnessψ witnessψ = 4 := by
  change netsorFreshCov _ witnessφ 1 witnessψ witnessψ + netsorCov _ witnessφ 1 _ _ = 4
  rw [witness_freshCov, witness_historyCov]
  norm_num

private lemma witnessφ_pl (k : ℕ) : PLx (witnessφ k) := by
  match k with
  | 0 => exact PLx.const 1
  | 1 => exact PLx.last (k := 0)
  | k + 2 => exact PLx.const 1

private lemma witnessψ_pl : PLx witnessψ := PLx.last (k := 1).sq

/-- The propagated history term is positive (fresh variance 2 < total 4), and the history CLT holds
    with the exact limit covariance. -/
theorem linear_netsor_clt_witness :
    netsorFreshCov (fun _ => (1 : ℝ)) witnessφ 1 witnessψ witnessψ = 2 ∧
    netsorCov (fun _ => (1 : ℝ)) witnessφ 1 (netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ)
      (netsorLift (fun _ => (1 : ℝ)) witnessφ 1 witnessψ) = 2 ∧
    netsorCov (fun _ => (1 : ℝ)) witnessφ 2 witnessψ witnessψ = 4 ∧
    netsorFreshCov (fun _ => (1 : ℝ)) witnessφ 1 witnessψ witnessψ <
      netsorCov (fun _ => (1 : ℝ)) witnessφ 2 witnessψ witnessψ ∧
    TendstoInDistribution
      (fun n (ω : PSpace n 2) => (WithLp.toLp 2 fun _ : Unit => Real.sqrt n *
        ((∑ i, witnessψ (gvars (fun _ => (1 : ℝ)) witnessφ n 2 ω i)) / n -
          gaussIter 2 (progVar (fun _ => (1 : ℝ)) witnessφ 2) witnessψ) : EuclideanSpace ℝ Unit))
      atTop id (fun n => progLaw n 2)
      (multivariateGaussian 0 (Matrix.of fun _ _ => (4 : ℝ))) := by
  refine ⟨witness_freshCov, witness_historyCov, witness_cov, ?_, ?_⟩
  · rw [witness_freshCov, witness_cov]
    norm_num
  · have hv : ∀ m < 2, 0 < netsorVar (fun _ => (1 : ℝ)) witnessφ m := fun m hm => by
      interval_cases m
      · rw [witness_var_zero]
        exact one_pos
      · rw [witness_var_one]
        exact one_pos
    have h := netsor_clt (σ := fun _ => (1 : ℝ)) (φ := witnessφ) witnessφ_pl 2 hv
      (T := Unit) (ψ := fun _ => witnessψ) fun _ => witnessψ_pl
    simpa only [witness_cov] using h

#print axioms linear_netsor_clt_witness

end TensorEngine.CLT
