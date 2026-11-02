/- Multi-input Gram fluctuations through every fixed depth of a Gaussian MLP, jointly with the next
   layer's statistics. -/
import TensorEngine.Proofs.CLT.GramStep

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

variable {k : ℕ}

/-- The Gram matrix of the inputs of layer l + 1 over k network inputs, as executed. -/
def gramPost (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin k → Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n l) :
    Matrix (Fin k) (Fin k) ℝ :=
  gram (fanIn d0 n l) (fun a => post d0 n σ φ (x a) l ω)

/-- The tests φ(u_a) φ(u_b) whose averages over units are the next Gram matrix. -/
def productTests (φ : ℝ → ℝ) : Fin k × Fin k → (Fin k → ℝ) → ℝ :=
  fun ab u => φ (u ab.1) * φ (u ab.2)

/-- The multi-input kernel recursion: K_(l+1) = E φ(U) φ(U)ᵀ, U ~ N(0, σ² K_l). -/
def gramKernel (σ : ℝ) (φ : ℝ → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) : ℕ → Matrix (Fin k) (Fin k) ℝ
  | 0 => K0
  | l + 1 => Matrix.of fun a b => gaussMean (productTests φ (a, b)) (σ ^ 2 • gramKernel σ φ K0 l)

/-- The Gram fluctuation covariance: fresh product-test covariance plus the previous Gram covariance
    propagated through the covariance gradient. -/
def gramVariance (σ : ℝ) (φ : ℝ → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) :
    ℕ → Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ
  | 0 => 0
  | l + 1 => gramTestCov σ (productTests φ) (gramKernel σ φ K0 l) +
      gramSlope σ (productTests φ) (gramKernel σ φ K0 l) * gramVariance σ φ K0 l *
        (gramSlope σ (productTests φ) (gramKernel σ φ K0 l))ᵀ

lemma gramVariance_posSemidef (σ : ℝ) (φ : ℝ → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ)
    (hφm : Measurable φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) :
    (gramVariance σ φ K0 l).PosSemidef := by
  sorry

/-- A nonconstant activation keeps the kernel nondegenerate at every depth. -/
theorem gramKernel_posDef {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (hnc : ∃ y z, φ y ≠ φ z)
    {K0 : Matrix (Fin k) (Fin k) ℝ} (hK0 : K0.PosDef) (l : ℕ) : (gramKernel σ φ K0 l).PosDef := by
  sorry

/-- **Gram CLT at every fixed depth.** The √n-centred Gram matrix of the inputs of layer l + 1. -/
theorem layered_gram_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m < l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gramPost d0 n σ φ x l ω ab.1 ab.2 - gramKernel σ φ (gram d0 x) l ab.1 ab.2) :
          EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVariance σ φ (gram d0 x) l)) := by
  sorry

/-- The Gram matrix entering layer l + 1 and statistics of its preactivation rows, √n-centred. -/
def layeredGramStatistic {d0 : ℕ} {T : Type*} (σ : ℝ) (φ : ℝ → ℝ) (ψ : T → (Fin k → ℝ) → ℝ)
    (x : Fin k → Fin d0 → ℝ) (l n : ℕ) (ω : Space d0 n (l + 1)) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  gramStepStatistic σ ψ (gramKernel σ φ (gram d0 x) l) (fanIn d0 n l) n
    (fun a => post d0 n σ φ (x a) l ω.1) ω.2

/-- **Joint multi-input CLT at every fixed depth.** The Gram matrix of layer l over k inputs and
    finitely many statistics of the layer-(l+1) preactivation rows converge jointly to a Gaussian whose
    covariance is given by the explicit recursion: Gram block `gramVariance`, cross block V Jᵀ, and
    statistic block C + J V Jᵀ (C the fresh test covariance, J the covariance gradient). -/
theorem layered_gram_statistic_joint_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m ≤ l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l)) (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) := by
  sorry

/-- The same with the nondegeneracy discharged: linearly independent inputs (nondegenerate input Gram)
    and a nonconstant activation. -/
theorem layered_gram_statistic_joint_clt_of_nonconstant {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hnc : ∃ y z, φ y ≠ φ z)
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (hx : (gram d0 x).PosDef) (l : ℕ) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l)) (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) :=
  layered_gram_statistic_joint_clt hσ hφc hφ hψc hψ d0 x l
    fun m _ => gramKernel_posDef hσ hφc hφ hnc hx m

end TensorEngine.CLT
