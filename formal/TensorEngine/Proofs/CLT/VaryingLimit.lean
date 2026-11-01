import TensorEngine.Proofs.CLT.Delta
import TensorEngine.Proofs.CLT.Transfer
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

section Lift

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]

/-- A dependent infinite product realizes every width's law by its own coordinate. -/
lemma infinitePi_lift_identDistrib {E : Type*} [MeasurableSpace E] (n : ℕ)
    {X : Ω n → E} (hX : AEMeasurable X (μ n)) :
    IdentDistrib (fun ω : ∀ k, Ω k => X (ω n)) X (Measure.infinitePi μ) (μ n) := by
  have hrow : IdentDistrib (fun ω : ∀ k, Ω k => ω n) id (Measure.infinitePi μ) (μ n) :=
    ⟨(measurable_pi_apply n).aemeasurable, aemeasurable_id, by
      simpa only [Measure.map_id] using Measure.infinitePi_map_eval μ n⟩
  have hm : AEMeasurable X ((Measure.infinitePi μ).map (fun ω : ∀ k, Ω k => ω n)) := by
    rwa [Measure.infinitePi_map_eval]
  exact hrow.comp_of_aemeasurable hm

lemma infinitePi_lift_tendstoInDistribution
    {E Ξ : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    [MeasurableSpace Ξ] {ν : Measure Ξ} [IsProbabilityMeasure ν]
    {X : ∀ n, Ω n → E} {Z : Ξ → E} (hX : TendstoInDistribution X atTop Z μ ν) :
    TendstoInDistribution (fun n (ω : ∀ k, Ω k) => X n (ω n)) atTop Z
      (fun _ => Measure.infinitePi μ) ν :=
  tendstoInDistribution_of_map_eq hX
    (fun n => (infinitePi_lift_identDistrib μ n (hX.forall_aemeasurable n)).aemeasurable_fst)
    (fun n => (infinitePi_lift_identDistrib μ n (hX.forall_aemeasurable n)).map_eq)

lemma infinitePi_lift_cvp {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (hXm : ∀ n, Measurable (X n)) (hX : CvP μ X c) :
    TendstoInMeasure (Measure.infinitePi μ) (fun n (ω : ∀ k, Ω k) => X n (ω n))
      atTop (fun _ => c) := by
  rw [tendstoInMeasure_iff_norm]
  intro ε hε
  have heq (n : ℕ) :
      (Measure.infinitePi μ) {ω : ∀ k, Ω k | ε ≤ ‖X n (ω n) - c‖} =
        μ n {x | ε ≤ |X n x - c|} := by
    have hs : MeasurableSet {x : Ω n | ε ≤ |X n x - c|} :=
      measurableSet_le measurable_const (continuous_abs.measurable.comp ((hXm n).sub_const c))
    rw [← Measure.infinitePi_map_eval μ n,
      Measure.map_apply (measurable_pi_apply n) hs]
    simp only [Set.preimage_ofPred_eq, Real.norm_eq_abs]
  exact (hX ε hε).congr' (Eventually.of_forall fun n => (heq n).symm)

end Lift

section Slutsky

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
variable {Ξ E F : Type*} [MeasurableSpace Ξ]
variable [SeminormedAddCommGroup E] [SecondCountableTopology E] [MeasurableSpace E] [BorelSpace E]
variable [TopologicalSpace F] [MeasurableSpace F] [BorelSpace F]
variable {ν : Measure Ξ} [IsProbabilityMeasure ν]

/-- Slutsky's theorem on width-dependent spaces, with the coupling constructed internally. -/
theorem varying_continuous_comp_prodMk_const
    {X : ∀ n, Ω n → E} {R : ∀ n, Ω n → ℝ} {Z : Ξ → E} {c : ℝ}
    (hX : TendstoInDistribution X atTop Z μ ν) (hRm : ∀ n, Measurable (R n))
    (hR : CvP μ R c) {g : E × ℝ → F} (hg : Continuous g) :
    TendstoInDistribution (fun n ω => g (X n ω, R n ω)) atTop
      (fun ξ => g (Z ξ, c)) μ ν := by
  have hL := infinitePi_lift_tendstoInDistribution μ hX
  have hRc := infinitePi_lift_cvp μ hRm hR
  have hRm' : ∀ n, AEMeasurable (fun ω : ∀ k, Ω k => R n (ω n)) (Measure.infinitePi μ) :=
    fun n => ((hRm n).comp (measurable_pi_apply n)).aemeasurable
  have h := hL.continuous_comp_prodMk_of_tendstoInMeasure_const hg hRc hRm'
  have hm : ∀ n, AEMeasurable (fun ω => g (X n ω, R n ω)) (μ n) :=
    fun n => hg.measurable.comp_aemeasurable ((hX.forall_aemeasurable n).prodMk (hRm n).aemeasurable)
  exact tendstoInDistribution_of_map_eq h hm
    (fun n => (infinitePi_lift_identDistrib μ n (hm n)).map_eq.symm)

/-- A vanishing scalar error can be added to the second component of a joint limit. -/
theorem varying_pair_add_error
    {X : ∀ n, Ω n → ℝ × ℝ} {R : ∀ n, Ω n → ℝ} {Z : Ξ → ℝ × ℝ}
    (hX : TendstoInDistribution X atTop Z μ ν) (hRm : ∀ n, Measurable (R n))
    (hR : CvP μ R 0) :
    TendstoInDistribution (fun n ω => ((X n ω).1, (X n ω).2 + R n ω)) atTop Z μ ν := by
  simpa only [add_zero, Prod.eta] using
    varying_continuous_comp_prodMk_const hX hRm hR
      (g := fun p : (ℝ × ℝ) × ℝ => (p.1.1, p.1.2 + p.2)) (by fun_prop)

end Slutsky

section Delta

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
variable {Ξ : Type*} [MeasurableSpace Ξ] (ν : Measure Ξ) [IsProbabilityMeasure ν]
variable {u : ∀ n, Ω n → ℝ} {q d : ℝ} {G : ℝ → ℝ} (a : ℕ → ℝ)
variable (hum : ∀ n, Measurable (u n)) (hu : CvP μ u q)
variable (hGm : Measurable G) (hG : HasDerivAt G d q)

include hum hu hGm hG

/-- The delta method applies directly to width-dependent source measures. -/
theorem varying_delta_method {Z : Ξ → ℝ}
    (hX : TendstoInDistribution (fun n ω => a n * (u n ω - q)) atTop Z μ ν) :
    TendstoInDistribution (fun n ω => a n * (G (u n ω) - G q)) atTop
      (fun ξ => d * Z ξ) μ ν := by
  have hL := infinitePi_lift_tendstoInDistribution μ hX
  have h := delta_method (Measure.infinitePi μ) ν a
    (fun n => (hum n).comp (measurable_pi_apply n)) (infinitePi_lift_cvp μ hum hu) hGm hG hL
  have hm : ∀ n, AEMeasurable (fun ω => a n * (G (u n ω) - G q)) (μ n) :=
    fun n => (((hGm.comp (hum n)).sub_const _).const_mul _).aemeasurable
  exact tendstoInDistribution_of_map_eq h hm
    (fun n => (infinitePi_lift_identDistrib μ n (hm n)).map_eq.symm)

/-- Joint delta propagation retains the input fluctuation and its correlation with the new statistic. -/
theorem varying_joint_delta_method {noise : ∀ n, Ω n → ℝ} {Z : Ξ → ℝ × ℝ}
    (hX : TendstoInDistribution (fun n ω => (noise n ω, a n * (u n ω - q))) atTop Z μ ν) :
    TendstoInDistribution
      (fun n ω => (a n * (u n ω - q), noise n ω + a n * (G (u n ω) - G q))) atTop
      (fun ξ => ((Z ξ).2, (Z ξ).1 + d * (Z ξ).2)) μ ν := by
  have hL := infinitePi_lift_tendstoInDistribution μ hX
  have h := joint_delta_method (Measure.infinitePi μ) ν a
    (fun n => (hum n).comp (measurable_pi_apply n)) (infinitePi_lift_cvp μ hum hu) hGm hG hL
  have hm : ∀ n, AEMeasurable
      (fun ω => (a n * (u n ω - q), noise n ω + a n * (G (u n ω) - G q))) (μ n) := by
    intro n
    have hn : AEMeasurable (noise n) (μ n) :=
      measurable_fst.comp_aemeasurable (hX.forall_aemeasurable n)
    exact (((hum n).sub_const q).const_mul _).aemeasurable.prodMk
      (hn.add (((hGm.comp (hum n)).sub_const _).const_mul _).aemeasurable)
  exact tendstoInDistribution_of_map_eq h hm
    (fun n => (infinitePi_lift_identDistrib μ n (hm n)).map_eq.symm)

end Delta

#print axioms varying_continuous_comp_prodMk_const
#print axioms varying_pair_add_error
#print axioms varying_delta_method
#print axioms varying_joint_delta_method

end TensorEngine.CLT
