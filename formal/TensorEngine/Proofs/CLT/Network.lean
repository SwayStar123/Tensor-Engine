/- Fresh Gaussian readouts of executed NETSOR programs. The hidden empirical Gram converges by the
   existing master theorem; it is not assumed as a separate convergence hypothesis. -/
import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.CLT.JointGaussian

open MeasureTheory ProbabilityTheory Finset Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Programs Programs.GenX
open Limits (PseudoLipschitz)

section Network

variable {M K : ℕ} {β : Type*}
variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
variable (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
variable (F : β → (Fin K → ℝ) → ℝ)

/-- Joint covariance of the fresh readout, computed from the NETSOR limit recursion. -/
def readoutCovariance : Matrix β β ℝ := fun a b =>
  ∫ ξ, F a (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ) *
    F b (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)

/-- The hidden feature matrix with the engine's Gaussian fan-in multiplier. -/
def readoutCoefficients (n : ℕ) (Ws : Idx M n → ℝ) : Matrix β (Fin n) ℝ := fun a i =>
  F a (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i) / Real.sqrt n

/-- Fixed-dimensional output of the executed program with a fresh Gaussian readout vector. -/
def networkReadout (n : ℕ) (p : (Idx M n → ℝ) × (Fin n → ℝ)) : β → ℝ := fun a =>
  Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
    (fun i => F a (GenX.gvarsT mat tr (xM σ φ ψ) n K p.1 i)) 0

lemma networkReadout_eq_mulVec (n : ℕ) (p : (Idx M n → ℝ) × (Fin n → ℝ)) :
    networkReadout mat tr σ φ ψ F n p =
      readoutCoefficients mat tr σ φ ψ F n p.1 *ᵥ p.2 := by
  funext a
  simp only [networkReadout, Ops.linear_apply, readoutCoefficients, Matrix.mulVec,
    dotProduct, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  ring

lemma readoutCoefficients_gram (n : ℕ) (Ws : Idx M n → ℝ) (a b : β) :
    (readoutCoefficients mat tr σ φ ψ F n Ws *
      (readoutCoefficients mat tr σ φ ψ F n Ws).transpose) a b =
    (∑ i, F a (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i) *
      F b (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, readoutCoefficients,
    div_mul_div_comm, ← pow_two, Real.sq_sqrt (Nat.cast_nonneg n), Finset.sum_div]

variable {φ ψ F}
variable (hφ : JointPL φ) (hψ : JointPL ψ)
variable (hF : ∀ a, ∃ L p, PseudoLipschitz (F a) L p)
include hφ hψ hF

lemma measurable_readoutCoefficients (n : ℕ) :
    Measurable (fun Ws a i => readoutCoefficients mat tr σ φ ψ F n Ws a i) := by
  have hG := measurable_gvarsTM mat tr σ (meas_xM σ hφ hψ) K (n := n)
  refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun i => ?_
  obtain ⟨L, p, hf⟩ := hF a
  exact (hf.continuous.measurable.comp ((measurable_pi_apply i).comp hG)).div_const _

/-- Hidden feature Gram convergence is derived from the executed-program master theorem. -/
theorem network_gram_cvp (hRS : RankStableG mat tr σ φ ψ K) (a b : β) :
    CvP (matsLaw M) (fun n Ws =>
      (readoutCoefficients mat tr σ φ ψ F n Ws *
        (readoutCoefficients mat tr σ φ ψ F n Ws).transpose) a b)
      (readoutCovariance mat tr σ φ ψ F a b) := by
  obtain ⟨La, pa, ha⟩ := hF a
  obtain ⟨Lb, pb, hb⟩ := hF b
  have hf := Programs.PseudoLipschitz.mul' ha hb
  simpa only [CvP, readoutCoefficients_gram, readoutCovariance] using
    (netsorGenM_master_deg mat tr σ hφ hψ (K := K) le_rfl
      (pivotsOK_of_rankStable mat tr σ hRS K) _ _ _ hf)

/-- Moment-free hidden programs need no rank or nondegeneracy hypothesis. -/
theorem network_gram_cvp_free (hMF : MomentFree φ) (a b : β) :
    CvP (matsLaw M) (fun n Ws =>
      (readoutCoefficients mat tr σ φ ψ F n Ws *
        (readoutCoefficients mat tr σ φ ψ F n Ws).transpose) a b)
      (readoutCovariance mat tr σ φ ψ F a b) :=
  network_gram_cvp mat tr σ hφ hψ hF
    (rankStableG_of_momentFree mat tr σ hφ hψ hMF K) a b

theorem readoutCovariance_posSemidef [Fintype β] [DecidableEq β]
    (hRS : RankStableG mat tr σ φ ψ K) :
    (readoutCovariance mat tr σ φ ψ F).PosSemidef :=
  gram_limit_posSemidef (readoutCoefficients mat tr σ φ ψ F)
    (network_gram_cvp mat tr σ hφ hψ hF hRS)

/-- The executed fresh readout converges to a Gaussian with the recursively computed variance. -/
theorem network_readout_clt (hRS : RankStableG mat tr σ φ ψ K) (a : β) :
    TendstoInDistribution
      (fun n p => networkReadout mat tr σ φ ψ F n p a) atTop
      (fun z : ℝ => z) (fun n => (matsLaw M n).prod (stdPi n))
      (gaussianReal 0 (readoutCovariance mat tr σ φ ψ F a a).toNNReal) := by
  let h : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ :=
    fun n Ws i => F a (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i)
  have hh : ∀ n, Measurable (h n) := by
    intro n
    obtain ⟨L, p, hf⟩ := hF a
    exact measurable_pi_iff.2 fun i =>
      hf.continuous.measurable.comp ((measurable_pi_apply i).comp
        (measurable_gvarsTM mat tr σ (meas_xM σ hφ hψ) K))
  have hnonneg : 0 ≤ readoutCovariance mat tr σ φ ψ F a a :=
    integral_nonneg fun _ => mul_self_nonneg _
  have hc : CvP (matsLaw M) (fun n Ws => (∑ i, h n Ws i ^ 2) / n)
      (readoutCovariance mat tr σ φ ψ F a a).toNNReal := by
    simpa only [Real.coe_toNNReal _ hnonneg, readoutCoefficients_gram, pow_two, h] using
      network_gram_cvp mat tr σ hφ hψ hF hRS a a
  convert gaussian_readout_clt (matsLaw M) h hh
    (readoutCovariance mat tr σ φ ψ F a a).toNNReal hc using 1
  funext n p
  simp only [networkReadout, readout, h, Ops.linear_apply, div_eq_mul_inv, one_mul]

/-- At initialization, moment-free programs require only pseudo-Lipschitz nonlinearities and tests. -/
theorem network_readout_clt_free (hMF : MomentFree φ) (a : β) :
    TendstoInDistribution
      (fun n p => networkReadout mat tr σ φ ψ F n p a) atTop
      (fun z : ℝ => z) (fun n => (matsLaw M n).prod (stdPi n))
      (gaussianReal 0 (readoutCovariance mat tr σ φ ψ F a a).toNNReal) :=
  network_readout_clt mat tr σ hφ hψ hF
    (rankStableG_of_momentFree mat tr σ hφ hψ hMF K) a

/-- All fixed-dimensional readouts converge jointly, with their full cross-test covariance. -/
theorem network_joint_readout_clt [Fintype β] [DecidableEq β]
    (hRS : RankStableG mat tr σ φ ψ K) :
    TendstoInDistribution (networkReadout mat tr σ φ ψ F) atTop WithLp.ofLp
      (fun n => (matsLaw M n).prod (stdPi n))
      (multivariateGaussian 0 (readoutCovariance mat tr σ φ ψ F)) := by
  simpa only [← networkReadout_eq_mulVec, stdG_fin] using
    gaussian_matrix_clt (matsLaw M) (readoutCoefficients mat tr σ φ ψ F)
      (measurable_readoutCoefficients mat tr σ hφ hψ hF)
      (readoutCovariance mat tr σ φ ψ F) (network_gram_cvp mat tr σ hφ hψ hF hRS)

/-- Joint readout CLT for moment-free executed programs, with rank assumptions discharged. -/
theorem network_joint_readout_clt_free [Fintype β] [DecidableEq β]
    (hMF : MomentFree φ) :
    TendstoInDistribution (networkReadout mat tr σ φ ψ F) atTop WithLp.ofLp
      (fun n => (matsLaw M n).prod (stdPi n))
      (multivariateGaussian 0 (readoutCovariance mat tr σ φ ψ F)) :=
  network_joint_readout_clt mat tr σ hφ hψ hF
    (rankStableG_of_momentFree mat tr σ hφ hψ hMF K)

end Network

#print axioms network_readout_clt
#print axioms network_readout_clt_free
#print axioms network_joint_readout_clt
#print axioms network_joint_readout_clt_free

end TensorEngine.CLT
