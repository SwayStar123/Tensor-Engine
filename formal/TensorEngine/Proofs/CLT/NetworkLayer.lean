/- A fixed-dimensional Gaussian linear layer applied to an executed NETSOR hidden program. -/
import TensorEngine.Proofs.CLT.Network

open MeasureTheory ProbabilityTheory Finset Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {M K D : ℕ} {β : Type*}
variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
variable (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
variable (F : β → (Fin K → ℝ) → ℝ)

/-- Each output row uses an independent Gaussian weight vector, shared over the feature tests. -/
def layerCoefficients (n : ℕ) (Ws : Idx M n → ℝ) : Matrix (Fin D × β) (Fin D × Fin n) ℝ :=
  fun a i => if a.1 = i.1 then readoutCoefficients mat tr σ φ ψ F n Ws a.2 i.2 else 0

/-- Covariance between output rows is zero; cross-test covariance within a row is the hidden Gram. -/
def layerCovariance : Matrix (Fin D × β) (Fin D × β) ℝ := fun a b =>
  if a.1 = b.1 then readoutCovariance mat tr σ φ ψ F a.2 b.2 else 0

/-- The executed fixed-dimensional output layer, jointly evaluated on all feature tests. -/
def networkLayer (n : ℕ) (p : (Idx M n → ℝ) × (Fin D × Fin n → ℝ)) : Fin D × β → ℝ := fun a =>
  Ops.linear (1 / Real.sqrt n) (fun o i => p.2 (o, i))
    (fun i => F a.2 (GenX.gvarsT mat tr (xM σ φ ψ) n K p.1 i)) a.1

lemma layerCoefficients_gram (n : ℕ) (Ws : Idx M n → ℝ) (a b : Fin D × β) :
    (layerCoefficients (D := D) mat tr σ φ ψ F n Ws *
      (layerCoefficients (D := D) mat tr σ φ ψ F n Ws).transpose) a b =
    if a.1 = b.1 then
      (readoutCoefficients mat tr σ φ ψ F n Ws *
        (readoutCoefficients mat tr σ φ ψ F n Ws).transpose) a.2 b.2 else 0 := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, layerCoefficients,
    Fintype.sum_prod_type]
  by_cases hab : a.1 = b.1
  · simp [hab]
  · simp [hab]

lemma networkLayer_eq_mulVec (n : ℕ) (p : (Idx M n → ℝ) × (Fin D × Fin n → ℝ)) :
    networkLayer mat tr σ φ ψ F n p = layerCoefficients mat tr σ φ ψ F n p.1 *ᵥ p.2 := by
  funext a
  simp only [Matrix.mulVec, dotProduct, layerCoefficients, Fintype.sum_prod_type]
  simp only [ite_mul, zero_mul, Finset.sum_ite_irrel, Finset.sum_const_zero,
    Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  simp only [networkLayer, Ops.linear_apply, readoutCoefficients, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  ring

variable {φ ψ F}
variable (hφ : JointPL φ) (hψ : JointPL ψ)
variable (hF : ∀ a, ∃ L p, PseudoLipschitz (F a) L p)
variable [Fintype β] [DecidableEq β]
include hφ hψ hF

/-- The whole fixed-dimensional output matrix has a joint Gaussian limit, with computed covariance. -/
theorem network_layer_clt (hRS : RankStableG mat tr σ φ ψ K) :
    TendstoInDistribution (networkLayer (D := D) mat tr σ φ ψ F) atTop WithLp.ofLp
      (fun n => (matsLaw M n).prod (stdG (Fin D × Fin n)))
      (multivariateGaussian 0 (layerCovariance mat tr σ φ ψ F)) := by
  have hm : ∀ n, Measurable (layerCoefficients (D := D) mat tr σ φ ψ F n) := by
    intro n
    refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun i => ?_
    by_cases h : a.1 = i.1
    · simp only [layerCoefficients, h, ite_true]
      exact (measurable_pi_apply i.2).comp ((measurable_pi_apply a.2).comp
        (measurable_readoutCoefficients mat tr σ hφ hψ hF n))
    · simp only [layerCoefficients, h, ite_false]
      exact measurable_const
  have hc : ∀ a b : Fin D × β, CvP (matsLaw M) (fun n Ws =>
      (layerCoefficients (D := D) mat tr σ φ ψ F n Ws *
        (layerCoefficients (D := D) mat tr σ φ ψ F n Ws).transpose) a b)
      (layerCovariance mat tr σ φ ψ F a b) := by
    intro a b
    simp only [layerCoefficients_gram, layerCovariance]
    split_ifs
    · exact network_gram_cvp mat tr σ hφ hψ hF hRS a.2 b.2
    · exact CvP.const 0
  simpa only [← networkLayer_eq_mulVec] using
    gaussian_matrix_clt (matsLaw M) (layerCoefficients (D := D) mat tr σ φ ψ F) hm
      (layerCovariance mat tr σ φ ψ F) hc

/-- Moment-free hidden programs discharge all rank and nondegeneracy assumptions. -/
theorem network_layer_clt_free (hMF : MomentFree φ) :
    TendstoInDistribution (networkLayer (D := D) mat tr σ φ ψ F) atTop WithLp.ofLp
      (fun n => (matsLaw M n).prod (stdG (Fin D × Fin n)))
      (multivariateGaussian 0 (layerCovariance mat tr σ φ ψ F)) :=
  network_layer_clt mat tr σ hφ hψ hF (rankStableG_of_momentFree mat tr σ hφ hψ hMF K)

#print axioms network_layer_clt
#print axioms network_layer_clt_free

end TensorEngine.CLT
