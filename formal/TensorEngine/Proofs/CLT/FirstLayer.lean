import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.PLRows

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

open Programs Limits

/-- Pseudo-Lipschitz tests remain pseudo-Lipschitz after a rectangular linear map. -/
lemma pseudoLipschitz_comp_mulVec {k d : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (x : Matrix (Fin k) (Fin d) ℝ) :
    ∃ L' p', PseudoLipschitz (fun z => ψ (x *ᵥ z)) L' p' := by
  let C : (Fin d → ℝ) →L[ℝ] (Fin k → ℝ) :=
    LinearMap.toContinuousLinearMap (Matrix.mulVecLin x)
  refine ⟨|L| * max 1 ‖C‖ ^ p * ‖C‖, p, ?_⟩
  change PseudoLipschitz (fun z => ψ (C z)) _ _
  intro u v
  have hu := C.le_opNorm u
  have hv := C.le_opNorm v
  have hd : ‖C u - C v‖ ≤ ‖C‖ * ‖u - v‖ := by
    rw [← C.map_sub]
    exact C.le_opNorm (u - v)
  have hm : 1 + ‖C u‖ + ‖C v‖ ≤ max 1 ‖C‖ * (1 + ‖u‖ + ‖v‖) := by
    have h1 := le_max_left 1 ‖C‖
    have h2 := le_max_right 1 ‖C‖
    nlinarith [norm_nonneg u, norm_nonneg v]
  calc
    |ψ (C u) - ψ (C v)| ≤ |L| * (1 + ‖C u‖ + ‖C v‖) ^ p * ‖C u - C v‖ :=
      hψ.abs_const _ _
    _ ≤ |L| * (max 1 ‖C‖ * (1 + ‖u‖ + ‖v‖)) ^ p * (‖C‖ * ‖u - v‖) := by
      gcongr
    _ = |L| * max 1 ‖C‖ ^ p * ‖C‖ * (1 + ‖u‖ + ‖v‖) ^ p * ‖u - v‖ := by
      rw [mul_pow]
      ring

/-- A finite family of tests of a Gaussian first layer, jointly over fixed input vectors. -/
def layerFluctuation {k d : ℕ} {ι : Type*} [Fintype ι] (x : Fin k → Fin d → ℝ)
    (ψ : ι → (Fin k → ℝ) → ℝ) (n : ℕ) (U : Fin n → Fin d → ℝ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (fun a => Real.sqrt n *
    ((∑ i, ψ a (fun b => Ops.linear 1 U (x b) i)) / n -
      ∫ z, ψ a (x *ᵥ z) ∂stdPi d))

lemma layerFluctuation_eq {k d : ℕ} {ι : Type*} [Fintype ι] (x : Fin k → Fin d → ℝ)
    (ψ : ι → (Fin k → ℝ) → ℝ) (n : ℕ) (U : Fin n → Fin d → ℝ) :
    layerFluctuation x ψ n U = jointFluctuation (stdPi d) (fun a z => ψ a (x *ᵥ z)) n U := by
  ext a
  simp only [layerFluctuation, jointFluctuation, WithLp.ofLp_toLp, fluctuation_eq_sqrt_mean]
  congr 3
  apply Finset.sum_congr rfl
  intro i _
  congr 1
  funext b
  simp only [Ops.linear_apply, Matrix.mulVec, dotProduct, mul_one]
  apply Finset.sum_congr rfl
  intro j _
  exact mul_comm _ _

/-- The executed first-layer averages have a joint CLT, with the full cross-test covariance. -/
theorem first_layer_joint_clt {k d : ℕ} {ι : Type*} [Fintype ι] [DecidableEq ι]
    (x : Fin k → Fin d → ℝ) {ψ : ι → (Fin k → ℝ) → ℝ}
    (hψ : ∀ a, ∃ L p, PseudoLipschitz (ψ a) L p) :
    TendstoInDistribution (layerFluctuation x ψ) atTop id
      (fun n => weightLaw n d)
      (multivariateGaussian 0 (testCov (stdPi d) (fun a z => ψ a (x *ᵥ z)))) := by
  have hp (a : ι) : ∃ L p, PseudoLipschitz (fun z => ψ a (x *ᵥ z)) L p := by
    obtain ⟨L, p, h⟩ := hψ a
    exact pseudoLipschitz_comp_mulVec h x
  have heq : layerFluctuation x ψ = jointFluctuation (stdPi d) (fun a z => ψ a (x *ᵥ z)) := by
    funext n U
    exact layerFluctuation_eq x ψ n U
  rw [heq]
  simpa only [weightLaw_eq_pi] using
    iid_joint_clt (stdPi d) (fun a => (hp a).choose_spec.choose_spec.continuous.measurable)
      (fun a => memLp_two_of_pl (hp a).choose_spec.choose_spec)

/-- First layer, iid rows: the input-layer CLT for the executed `GenX.netH1` MLP instance. -/
theorem netsor_first_layer_joint_clt {k : ℕ} {ι : Type*} [Fintype ι] [DecidableEq ι]
    (x : Fin k → Fin 2 → ℝ) {ψ : ι → (Fin k → ℝ) → ℝ}
    (hψ : ∀ a, ∃ L p, PseudoLipschitz (ψ a) L p) :
    TendstoInDistribution
      (fun n (U : Fin n → Fin 2 → ℝ) => WithLp.toLp 2 (fun a => Real.sqrt n *
        ((∑ i, ψ a (fun b => GenX.netH1 U (x b) i)) / n -
          ∫ z, ψ a (x *ᵥ z) ∂stdPi 2))) atTop id
      (fun n => weightLaw n 2)
      (multivariateGaussian 0 (testCov (stdPi 2) (fun a z => ψ a (x *ᵥ z)))) :=
  first_layer_joint_clt x hψ

/-- First layer, iid rows: the squared-coordinate test has strictly positive CLT variance two. -/
theorem netsor_first_layer_square_clt :
    TendstoInDistribution
      (fun n (U : Fin n → Fin 2 → ℝ) => Real.sqrt n *
        ((∑ i, GenX.netH1 U ![1, 0] i ^ 2) / n - 1)) atTop id
      (fun n => weightLaw n 2) (gaussianReal 0 2) := by
  have hmap : (stdPi 2).map (fun z : Fin 2 → ℝ => z 0) = gaussianReal 0 1 := by
    rw [← stdG_fin, map_coord]
  have hp0 : PseudoLipschitz (fun z : Fin 2 → ℝ => z 0) 1 0 := by
    intro u v
    simpa only [pow_zero, one_mul, Real.norm_eq_abs, Pi.sub_apply] using
      norm_le_pi_norm (u - v) 0
  have hp : PseudoLipschitz (fun z : Fin 2 → ℝ => z 0 ^ 2) 2 1 := by
    convert Programs.PseudoLipschitz.mul' hp0 hp0 using 1 <;> norm_num [pow_two]
  have hm : (∫ z : Fin 2 → ℝ, z 0 ^ 2 ∂stdPi 2) = 1 := by
    have h := integral_map (μ := stdPi 2) (φ := fun z : Fin 2 → ℝ => z 0)
      (f := fun x : ℝ => x ^ 2) (measurable_pi_apply 0).aemeasurable (by fun_prop)
    rw [hmap] at h
    exact h.symm.trans (gaussAvg_sq 1)
  have hv : Var[fun z : Fin 2 → ℝ => z 0 ^ 2; stdPi 2] = 2 := by
    have h := variance_map (X := fun x : ℝ => x ^ 2) (μ := stdPi 2)
      (Y := fun z : Fin 2 → ℝ => z 0) (by fun_prop) (measurable_pi_apply 0).aemeasurable
    rw [hmap, variance_sq_gaussianReal] at h
    norm_num at h
    exact h.symm
  have h := iid_clt (stdPi 2) hp.continuous.measurable (memLp_two_of_pl hp)
  rw [hv] at h
  have hf : fluctuation (stdPi 2) (fun z : Fin 2 → ℝ => z 0 ^ 2) =
      fun (n : ℕ) (U : Fin n → Fin 2 → ℝ) => Real.sqrt n * ((∑ i, U i 0 ^ 2) / n - 1) := by
    funext n U
    rw [fluctuation_eq_sqrt_mean, hm]
  rw [hf] at h
  simpa only [GenX.netH1, Ops.linear_apply,
    Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    mul_one, mul_zero, add_zero, weightLaw_eq_pi, Real.toNNReal_ofNat] using h

#print axioms first_layer_joint_clt
#print axioms netsor_first_layer_joint_clt
#print axioms netsor_first_layer_square_clt

end TensorEngine.CLT
