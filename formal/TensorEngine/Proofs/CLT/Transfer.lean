import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Probability.Independence.InfinitePi

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

/-- Transfer convergence in distribution across exact finite-width distributional representations. -/
theorem tendstoInDistribution_of_map_eq
    {Ω Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ω' n)]
    {μ : ∀ n, Measure (Ω n)} {ν : ∀ n, Measure (Ω' n)}
    [∀ n, IsProbabilityMeasure (μ n)] [∀ n, IsProbabilityMeasure (ν n)]
    {E Λ : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    [MeasurableSpace Λ] {ρ : Measure Λ} [IsProbabilityMeasure ρ]
    {X : ∀ n, Ω n → E} {Y : ∀ n, Ω' n → E} {Z : Λ → E}
    (hX : TendstoInDistribution X atTop Z μ ρ)
    (hY : ∀ n, AEMeasurable (Y n) (ν n))
    (hLaw : ∀ n, (ν n).map (Y n) = (μ n).map (X n)) :
    TendstoInDistribution Y atTop Z ν ρ := by
  refine ⟨hY, hX.aemeasurable_limit, ?_⟩
  exact hX.tendsto.congr' (Eventually.of_forall fun n => Subtype.ext (hLaw n).symm)

/-- Convergence to a pushforward law is convergence in distribution to the law itself. -/
lemma tendstoInDistribution_id_of_map_eq {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {Ξ E : Type*} [MeasurableSpace Ξ]
    [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    {ν : Measure Ξ} [IsProbabilityMeasure ν] {X : ∀ n, Ω n → E} {Z : Ξ → E}
    (h : TendstoInDistribution X atTop Z μ ν) {L : Measure E} [IsProbabilityMeasure L]
    (hZ : ν.map Z = L) : TendstoInDistribution X atTop id μ L := by
  refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := h.tendsto
  simpa only [hZ, Measure.map_id] using ht

/-- Prefixes of an infinite iid sequence have the finite iid law used by network widths. -/
theorem iid_prefix_law {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    (n : ℕ) :
    (Measure.infinitePi (fun _ : ℕ => ν)).map (fun y : ℕ → A => fun i : Fin n => y i) =
      Measure.pi (fun _ : Fin n => ν) := by
  simpa only [Measure.infinitePi_eq_pi] using
    (Measure.map_infinitePi_infinitePi_of_inj (P := fun _ : ℕ => ν)
      (f := fun i : Fin n => (i : ℕ)) Fin.val_injective)

end TensorEngine.CLT
