/- Measure-theoretic infrastructure for the no-atom results of the fixed-fan-in training theorems
   (formalization round 4, area TrainingNoAtom).

   * `stdPi_ac`: the standard Gaussian vector N(0, I_k) and Lebesgue measure on ℝ^k have the same null sets;
   * `NS`: a map is *nonsingular* for N(0, I_k) when preimages of null sets are null;
   * `NS.comp_family`: if F is nonsingular and G(z) is, at every z, one of finitely many invertible linear
     maps A_S applied to z (a piecewise linear map with invertible pieces; the choice S(z) may be arbitrary, no
     measurability of the pieces is needed), then G ∘ F is nonsingular. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Training.Law

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

/-- Two measure-preserving equivalences transfer absolute continuity. -/
lemma ac_of_equiv {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {μ μ' : Measure α}
    {ν ν' : Measure β} (e : α ≃ᵐ β) (h : MeasurePreserving e μ ν) (h' : MeasurePreserving e μ' ν')
    (hν : ν ≪ ν') : μ ≪ μ' := by
  refine Measure.AbsolutelyContinuous.mk fun N hN hN' => ?_
  have h1 : μ N = ν (e.symm ⁻¹' N) := by
    rw [← h.measure_preimage_equiv]
    congr 1
    ext x
    simp
  have h2 : μ' N = ν' (e.symm ⁻¹' N) := by
    rw [← h'.measure_preimage_equiv]
    congr 1
    ext x
    simp
  rw [h1]
  exact hν (by rw [← h2]; exact hN')

/-- N(0, I_k) and Lebesgue measure on ℝ^k have the same null sets. -/
theorem stdPi_ac (k : ℕ) :
    stdPi k ≪ (volume : Measure (Fin k → ℝ)) ∧ (volume : Measure (Fin k → ℝ)) ≪ stdPi k := by
  induction k with
  | zero =>
    have : stdPi 0 = (volume : Measure (Fin 0 → ℝ)) := by
      unfold stdPi
      rw [Measure.pi_of_empty, volume_pi, Measure.pi_of_empty]
    rw [this]
    exact ⟨Measure.AbsolutelyContinuous.refl _, Measure.AbsolutelyContinuous.refl _⟩
  | succ k ih =>
    have hmp : MeasurePreserving (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0)
        (stdPi (k + 1)) ((gaussianReal 0 1).prod (stdPi k)) := by
      have := measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => gaussianReal 0 1) 0
      simpa [stdPi] using this
    have hmpv : MeasurePreserving (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0)
        (volume : Measure (Fin (k + 1) → ℝ)) (volume.prod (volume : Measure (Fin k → ℝ))) := by
      exact volume_preserving_piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0
    have hg1 := gaussianReal_absolutelyContinuous 0 (one_ne_zero (α := NNReal))
    have hg2 := gaussianReal_absolutelyContinuous' 0 (one_ne_zero (α := NNReal))
    refine ⟨ac_of_equiv _ hmp hmpv (hg1.prod ih.1), ac_of_equiv _ hmpv hmp (hg2.prod ih.2)⟩

/-- Preimages of N(0, I_k)-null sets under an injective linear map are null. -/
lemma linear_preimage_null {k : ℕ} {A : (Fin k → ℝ) →ₗ[ℝ] (Fin k → ℝ)} (hA : Function.Injective A)
    {N : Set (Fin k → ℝ)} (hN : stdPi k N = 0) : stdPi k (A ⁻¹' N) = 0 := by
  have hdet : LinearMap.det A ≠ 0 := by
    intro h
    rw [LinearMap.det_eq_zero_iff_ker_ne_bot] at h
    exact h (LinearMap.ker_eq_bot.2 hA)
  have hv : (volume : Measure (Fin k → ℝ)) N = 0 := (stdPi_ac k).2 hN
  have h2 : (volume : Measure (Fin k → ℝ)) (A ⁻¹' N) = 0 := by
    rw [Measure.addHaar_preimage_linearMap volume hdet, hv, mul_zero]
  exact (stdPi_ac k).1 h2

/-- A map is nonsingular for N(0, I_k) when preimages of null sets are null. -/
def NS {k : ℕ} (F : (Fin k → ℝ) → (Fin k → ℝ)) : Prop :=
  ∀ N : Set (Fin k → ℝ), stdPi k N = 0 → stdPi k (F ⁻¹' N) = 0

lemma NS.id {k : ℕ} : NS (id : (Fin k → ℝ) → (Fin k → ℝ)) := fun _ h => h

/-- **Piecewise linear maps with invertible pieces preserve nonsingularity.** G(z) = A_i z for some index i
    (depending on z in any way) from a finite family of injective linear maps. -/
theorem NS.comp_family {k : ℕ} {F G : (Fin k → ℝ) → (Fin k → ℝ)} {ι : Type*} [Finite ι] (hF : NS F)
    (A : ι → ((Fin k → ℝ) →ₗ[ℝ] (Fin k → ℝ))) (hA : ∀ i, Function.Injective (A i))
    (hG : ∀ z, ∃ i, G z = A i z) : NS (G ∘ F) := by
  intro N hN
  have hsub : (G ∘ F) ⁻¹' N ⊆ ⋃ i, F ⁻¹' (A i ⁻¹' N) := by
    intro z hz
    obtain ⟨i, hi⟩ := hG (F z)
    simp only [Set.mem_iUnion, Set.mem_preimage]
    refine ⟨i, ?_⟩
    have : G (F z) ∈ N := hz
    rwa [hi] at this
  refine measure_mono_null hsub (measure_iUnion_null fun i => ?_)
  exact hF _ (linear_preimage_null (hA i) hN)

end TensorEngine.Programs.TrainNoAtom
