import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.TPCor.Rows

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.TPCor.GP

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)

variable {M d k b r : ℕ} (P : RowProgram M d)

/-- Columns sharing a reader use exactly the same fresh Gaussian weights [L:297,3873]. -/
structure Readouts (d k b r : ℕ) where
  reader : Fin b → Fin r
  scale : Fin r → ℝ
  feature : Fin b → (Fin (d + k) → ℝ) → ℝ
  borel : ∀ a, Measurable (feature a)
  controlled : ∀ a, Programs.Measurable.Controlled (feature a)

variable (R : Readouts d k b r)

def coefficients (n : ℕ) (q : Draw M d n) : Matrix (Fin b) (Fin r × Fin n) ℝ := fun a c =>
  if R.reader a = c.1 then R.scale c.1 * R.feature a (P.row k q c.2) / Real.sqrt n else 0

def kernel : Matrix (Fin b) (Fin b) ℝ := fun a b' =>
  if R.reader a = R.reader b' then
    R.scale (R.reader a) ^ 2 * P.meanTest (fun u => R.feature a u * R.feature b' u)
  else 0

theorem coefficients_measurable (n : ℕ) : Measurable (coefficients P R n) := by
  sorry

variable (htr : ∀ t < k, P.tr t = false) (hφ : ∀ t < k, Programs.Measurable.Controlled (P.φ t))
include htr hφ

/-- Conditional covariance, including cross-input entries and repeated readers [L:522-535]. -/
theorem gram_rate (a b' : Fin b) (ε : ℝ) (hε : 0 < ε) :
    Rate.InvSqRate fun n => IV.ivLaw M n P.μ P.S
      {q | ε ≤ |((coefficients P R n q) * (coefficients P R n q).transpose) a b' - kernel P R a b'|} := by
  sorry

/-- TP1 `cor:GPConv` [L:518-535], almost-sure convergence of the entire conditional kernel. -/
theorem kernel_ae {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (q : ∀ n, Ω → Draw M d n) (hq : GaussianDraws (fun _ => ν) P.μ P.S q) :
    ∀ᵐ ω ∂ν, ∀ a b', Tendsto
      (fun n => (coefficients P R n (q n ω) * (coefficients P R n (q n ω)).transpose) a b')
      atTop (𝓝 (kernel P R a b')) := by
  apply ae_all_iff.2
  intro a
  apply ae_all_iff.2
  intro b'
  exact ProgramsAS.ae_tendsto_of_summable (fun ε hε => Rate.invSq_summable
    (fun _ => prob_le_one) (gram_rate P R htr hφ a b' ε hε)) ν q hq.measurable hq.law

/-- TP1 `cor:GPConv` and the parameterless clause of `cor:GPConvergence` [L:518-545], joint finite-dimensional output law at initialization. -/
theorem netsor_gp_marginal :
    (kernel P R).PosSemidef ∧
    TendstoInDistribution (fun n (p : Draw M d n × ((Fin r × Fin n) → ℝ)) =>
      coefficients P R n p.1 *ᵥ p.2) atTop WithLp.ofLp
      (fun n => (IV.ivLaw M n P.μ P.S).prod (stdG (Fin r × Fin n)))
      (multivariateGaussian 0 (kernel P R)) := by
  have hg (a a' : Fin b) : CvP (fun n => IV.ivLaw M n P.μ P.S)
      (fun n q => (coefficients P R n q * (coefficients P R n q).transpose) a a') (kernel P R a a') :=
    fun ε hε => Rate.rateIdeal_invSqRate.null (gram_rate P R htr hφ a a' ε hε)
  exact ⟨CLT.gram_limit_posSemidef (coefficients P R) hg,
    CLT.gaussian_matrix_clt _ _ (coefficients_measurable P R) _ hg⟩

end TensorEngine.TPCor.GP
