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
  have hW : Measurable (fun q : Draw M d n => NoRank.Initial.zeroExtend q.2) := by
    refine measurable_pi_iff.2 ?_
    rintro ⟨w, ij⟩
    have hblock : Measurable (fun q : Draw M d n => fun j : Fin M => q.2 (j, ij)) :=
      measurable_pi_iff.2 fun j => (measurable_pi_apply (j, ij)).comp measurable_snd
    have hzero : Measurable (fun _ : Draw M d n => (0 : ℝ)) := measurable_const
    exact (measurable_pi_apply w).comp
      ((Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hblock.prodMk hzero))
  have hG := (IV.measurable_gvarsV (n := n) P.mat P.tr P.scale
    (ψ := IV.zeroV) (φ := IV.liftV P.φ) (fun _ => measurable_const)
    (fun j => (P.borel j).comp measurable_snd) k).comp (measurable_fst.prodMk hW)
  refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun c => ?_
  by_cases hc : R.reader a = c.1
  · simp only [coefficients, if_pos hc]
    have hrow : Measurable (fun q : Draw M d n => P.row k q c.2) :=
      (Fin.continuous_append d k).measurable.comp
        (((measurable_pi_apply c.2).comp measurable_fst).prodMk
          ((measurable_pi_apply c.2).comp hG))
    exact (((R.borel a).comp hrow).const_mul _).div_const _
  · simp only [coefficients, if_neg hc]
    exact measurable_const

/-- Each Gram entry sums only the weights shared by its two readouts. -/
private theorem gram_entry (n : ℕ) (q : Draw M d n) (a b' : Fin b) :
    (coefficients P R n q * (coefficients P R n q).transpose) a b' =
      if R.reader a = R.reader b' then
        R.scale (R.reader a) ^ 2 *
          ((∑ i : Fin n, R.feature a (P.row k q i) * R.feature b' (P.row k q i)) / n)
      else 0 := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  by_cases hr : R.reader a = R.reader b'
  · rw [if_pos hr, Fintype.sum_prod_type, Finset.sum_eq_single (R.reader a)]
    · rw [Finset.sum_div, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [coefficients, hr.symm, if_true]
      rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n)]
      ring
    · intro w _ hw
      simp only [coefficients, if_neg (Ne.symm hw), zero_mul, Finset.sum_const_zero]
    · intro h
      exact (h (Finset.mem_univ _)).elim
  · rw [if_neg hr]
    refine Finset.sum_eq_zero fun c _ => ?_
    by_cases hc : R.reader a = c.1
    · have hb : R.reader b' ≠ c.1 := fun h => hr (hc.trans h.symm)
      simp only [coefficients, if_neg hb, mul_zero]
    · simp only [coefficients, if_neg hc, zero_mul]

variable (htr : ∀ t < k, P.tr t = false) (hφ : ∀ t < k, Programs.Measurable.Controlled (P.φ t))
include htr hφ

/-- Conditional covariance, including cross-input entries and repeated readers [L:522-535]. -/
theorem gram_rate (a b' : Fin b) (ε : ℝ) (hε : 0 < ε) :
    Rate.InvSqRate fun n => IV.ivLaw M n P.μ P.S
      {q | ε ≤ |((coefficients P R n q) * (coefficients P R n q).transpose) a b' - kernel P R a b'|} := by
  by_cases hr : R.reader a = R.reader b'
  · let f : (Fin (d + k) → ℝ) → ℝ := fun u => R.feature a u * R.feature b' u
    have hm : Measurable f := (R.borel a).mul (R.borel b')
    have hf : Programs.Measurable.Controlled f := (R.controlled a).mul (R.controlled b')
    have hrate : P.TestRate f (P.meanTest f) := by
      rw [← P.regressionMean_eq hm (P.forward_row_law (fun i hi j hj _ => (htr i hi).trans (htr j hj).symm) hφ)]
      exact P.controlled_test_rate (tr' := fun _ => false) (fun _ _ _ => rfl)
        (fun j hj => (P.encTr_forward htr j hj).symm) hφ hm hf
    unfold RowProgram.TestRate at hrate
    have hscale : Continuous (fun x : ℝ => R.scale (R.reader a) ^ 2 * x) :=
      continuous_const.mul continuous_id
    have hscaled := Rate.CvI.comp Rate.rateIdeal_invSqRate.toRateClosed hrate _ hscale.continuousAt
    simpa only [gram_entry, kernel, if_pos hr, f] using hscaled ε hε
  · have hzero : Rate.CvI Rate.InvSqRate (fun n => IV.ivLaw M n P.μ P.S)
        (fun _ _ => 0) 0 := Rate.CvI.const Rate.rateIdeal_invSqRate.toRateClosed 0
    simpa only [gram_entry, kernel, if_neg hr] using hzero ε hε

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
