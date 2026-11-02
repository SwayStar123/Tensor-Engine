/- A correlated two-test readout of an executed Gaussian GenX program, with nonsingular covariance. -/
import TensorEngine.Proofs.CLT.NetworkMlp
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

open MeasureTheory ProbabilityTheory Finset Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Programs Programs.GenX Limits

/-- The two tests share their first Gaussian feature. -/
def correlatedFeatures (a : Fin 2) (u : Fin 2 → ℝ) : ℝ :=
  Programs.mv ![![1, 0], ![1, 1]] u a

lemma correlatedFeatures_zero (u : Fin 2 → ℝ) : correlatedFeatures 0 u = u 0 := by
  simp [correlatedFeatures, Programs.mv, Fin.sum_univ_two]

lemma correlatedFeatures_one (u : Fin 2 → ℝ) : correlatedFeatures 1 u = u 0 + u 1 := by
  simp [correlatedFeatures, Programs.mv, Fin.sum_univ_two]

lemma correlatedFeatures_pl (a : Fin 2) : ∃ L p, PseudoLipschitz (correlatedFeatures a) L p :=
  ⟨_, _, Programs.PseudoLipschitz.comp_mv (pseudoLipschitz_coord a) ![![1, 0], ![1, 1]]⟩

/-- Two executed readouts share their Gaussian weights but have distinct, correlated features. -/
def correlatedNetworkReadout (n : ℕ) (p : (Idx 3 n → ℝ) × (Fin n → ℝ)) : Fin 2 → ℝ :=
  ![Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
      (fun i => initRows (fun _ => 1) p.1 i 0) 0,
    Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
      (fun i => initRows (fun _ => 1) p.1 i 0 + initRows (fun _ => 1) p.1 i 1) 0]

lemma correlatedNetworkReadout_eq : correlatedNetworkReadout =
    networkReadout initMat (fun _ => false) (fun _ => 1) (initPhi (fun _ => 1)) initPsi
      correlatedFeatures := by
  funext n p a
  fin_cases a <;> simp [correlatedNetworkReadout, networkReadout,
    correlatedFeatures, Programs.mv, Fin.sum_univ_two, initRows]

lemma initLimitRow_one (z : Fin 2 → ℝ) : initLimitRow (fun _ => 1) z = z := by
  ext a
  fin_cases a
  · exact init_limit_zero (fun _ => 1) (show 0 < 2 by decide) z
  · change initLimitRow (fun _ => 1) z 1 = z 1
    rw [init_limit_one]
    simp [initFirstVariance]

/-- The limiting covariance includes the nonzero cross-test entry. -/
theorem correlated_network_covariance :
    readoutCovariance initMat (fun _ => false) (fun _ => 1) (initPhi (fun _ => 1)) initPsi
      correlatedFeatures = !![1, 1; 1, 2] := by
  ext a b
  change (∫ z, correlatedFeatures a (initLimitRow (fun _ => 1) z) *
    correlatedFeatures b (initLimitRow (fun _ => 1) z) ∂stdPi 2) = _
  simp only [initLimitRow_one, correlatedFeatures]
  rw [integral_mv_mul]
  fin_cases a <;> fin_cases b <;> norm_num [Fin.sum_univ_two]

/-- The joint limit is nondegenerate, despite its correlated coordinates. -/
theorem correlated_network_covariance_det :
    (readoutCovariance initMat (fun _ => false) (fun _ => 1) (initPhi (fun _ => 1)) initPsi
      correlatedFeatures).det = 1 := by
  rw [correlated_network_covariance]
  norm_num [Matrix.det_fin_two]

/-- Two nonconstant tests of the actual GenX run have the joint Gaussian covariance [[1,1],[1,2]]. -/
theorem correlated_network_readout_clt :
    TendstoInDistribution correlatedNetworkReadout atTop WithLp.ofLp
      (fun n => (matsLaw 3 n).prod (stdPi n))
      (multivariateGaussian 0 !![1, 1; 1, 2]) := by
  have ha : Lip (fun _ : ℝ => (1 : ℝ)) := ⟨0, le_rfl, fun _ _ => by simp⟩
  have h := network_joint_readout_clt_free initMat (fun _ => false) (fun _ => 1)
    (initPhi_jointPL ha) initPsi_jointPL correlatedFeatures_pl (by
      intro k m m' u
      rfl)
  rwa [correlated_network_covariance, ← correlatedNetworkReadout_eq] at h

#print axioms correlated_network_covariance
#print axioms correlated_network_covariance_det
#print axioms correlated_network_readout_clt

end TensorEngine.CLT
