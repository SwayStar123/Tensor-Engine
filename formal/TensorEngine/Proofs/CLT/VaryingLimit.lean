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

end Slutsky

#print axioms varying_continuous_comp_prodMk_const

end TensorEngine.CLT
