import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshChain
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.Probability.Kernel.Condexp

/-! Predictable means and centered increments of the resampling chain. -/

open MeasureTheory ProbabilityTheory Preorder Finset
open scoped ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {Ω B H : Type*} [MeasurableSpace Ω] [MeasurableSpace B] [StandardBorelSpace B] [Nonempty B]
  [NormedAddCommGroup H] [NormedSpace ℝ H] [CompleteSpace H]

/-- Integrating a function of consecutive points against the resampled transition gives the original prediction. -/
lemma resamplingLaw_predict (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B)
    (hY : ∀ i, Measurable (Y i)) (i : ℕ) {F : B × B → H} (hF : StronglyMeasurable F)
    (hI : Integrable (fun ω => F (Y i ω, Y (i + 1) ω)) μ) :
    let ν := resamplingLaw μ Y
    ν[fun z => F (z i, z (i + 1)) | (inferInstance : MeasurableSpace (Iic i → B)).comap (frestrictLe i)]
      =ᵐ[ν] fun z => ∫ y, F (z i, y) ∂condDistrib (Y (i + 1)) (Y i) μ (z i) := by
  let ν := resamplingLaw μ Y
  have : IsProbabilityMeasure ν := resamplingLaw_prob μ Y (hY 0)
  have hmeas (k : ℕ) : Measurable (fun z : ℕ → B => z k) := measurable_pi_apply k
  have hIpair : Integrable F (μ.map (fun ω => (Y i ω, Y (i + 1) ω))) :=
    (integrable_map_measure hF.aestronglyMeasurable ((hY i).prodMk (hY (i + 1))).aemeasurable).2 hI
  have hIres : Integrable (fun z : ℕ → B => F (z i, z (i + 1))) ν := by
    rw [← resamplingLaw_adjacent μ Y hY i] at hIpair
    exact (integrable_map_measure hF.aestronglyMeasurable ((hmeas i).prodMk (hmeas (i + 1))).aemeasurable).1 hIpair
  let last : (Iic i → B) → B := fun h => h ⟨i, mem_Iic.2 le_rfl⟩
  let G : (Iic i → B) × B → H := fun q => F (last q.1, q.2)
  have hlast : Measurable last := measurable_pi_apply _
  have hG : StronglyMeasurable G := hF.comp_measurable ((hlast.comp measurable_fst).prodMk measurable_snd)
  have hproj := condExp_prod_ae_eq_integral_condDistrib (μ := ν) (measurable_frestrictLe i)
    (hmeas (i + 1)).aemeasurable hG hIres
  refine hproj.trans ?_
  filter_upwards [ae_of_ae_map (measurable_frestrictLe i).aemeasurable (resamplingLaw_transition μ Y hY i)] with z hz
  simp only [G, last, frestrictLe_apply]
  rw [hz]
  rfl

/-- Predictable increments in the resampled chain have the same Lᵖ norm as the original predictions. -/
lemma resamplingLaw_predict_norm (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B)
    (hY : ∀ i, Measurable (Y i)) (i : ℕ) {F : B × B → H} (hF : StronglyMeasurable F)
    (hI : Integrable (fun ω => F (Y i ω, Y (i + 1) ω)) μ) (p : ℝ≥0∞) :
    let ν := resamplingLaw μ Y
    eLpNorm (ν[fun z => F (z i, z (i + 1)) | (inferInstance : MeasurableSpace (Iic i → B)).comap (frestrictLe i)]) p ν =
    eLpNorm (μ[fun ω => F (Y i ω, Y (i + 1) ω) | (inferInstance : MeasurableSpace B).comap (Y i)]) p μ := by
  let ν := resamplingLaw μ Y
  let f := fun z : ℕ → B => z i
  let K := condDistrib (Y (i + 1)) (Y i) μ
  let R := fun y => ∫ y', F (y, y') ∂K y
  have hf : Measurable f := measurable_pi_apply _
  have ht : ν.map f = μ.map (Y i) := by
    have h := congrArg Measure.fst (resamplingLaw_adjacent μ Y hY i)
    rw [Measure.fst_map_prodMk hf (measurable_pi_apply (i + 1)),
      Measure.fst_map_prodMk (hY i) (hY (i + 1))] at h
    exact h
  have hR : StronglyMeasurable R := hF.integral_kernel_prod_right' (κ := K)
  dsimp only
  rw [eLpNorm_congr_ae (resamplingLaw_predict μ Y hY i hF hI),
    eLpNorm_congr_ae (condExp_prod_ae_eq_integral_condDistrib (hY i) (hY (i + 1)).aemeasurable hF hI)]
  calc
    eLpNorm (R ∘ f) p ν = eLpNorm R p (ν.map f) :=
      (eLpNorm_map_measure hR.aestronglyMeasurable hf.aemeasurable).symm
    _ = eLpNorm R p (μ.map (Y i)) := by rw [ht]
    _ = eLpNorm (R ∘ Y i) p μ :=
      eLpNorm_map_measure hR.aestronglyMeasurable (hY i).aemeasurable

omit [MeasurableSpace B] [StandardBorelSpace B] [Nonempty B] in
/-- Jensen's inequality bounds the predictable Taylor remainder by the unconditioned remainder. -/
lemma predictable_increment_bound (μ : Measure Ω) (m : MeasurableSpace Ω) {A v : Ω → H}
    (hA : Integrable A μ) (hv : Integrable v μ) (h : ℝ) {p : ℝ≥0∞} (hp : 1 ≤ p) :
    eLpNorm (μ[A | m]) p μ ≤ ‖h‖ₑ * eLpNorm (μ[v | m]) p μ + eLpNorm (A - h • v) p μ := by
  have heq := (condExp_sub hA (hv.smul h) m).trans
    ((Filter.EventuallyEq.refl (ae μ) _).sub (condExp_smul h v m))
  have hsplit : μ[A | m] =ᵐ[μ] (h • μ[v | m]) + μ[A - h • v | m] := by
    filter_upwards [heq] with z hz
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply] at hz ⊢
    rw [hz]
    abel
  rw [eLpNorm_congr_ae hsplit]
  calc
    _ ≤ eLpNorm (h • μ[v | m]) p μ + eLpNorm (μ[A - h • v | m]) p μ := eLpNorm_add_le hp
    _ ≤ _ := by
      rw [eLpNorm_const_smul]
      gcongr
      exact eLpNorm_condExp_le_eLpNorm (A - h • v) hp

omit [MeasurableSpace B] [StandardBorelSpace B] [Nonempty B] in
/-- Centring an increment costs at most twice its unconditioned Lᵖ norm. -/
lemma centred_increment_bound (μ : Measure Ω) (m : MeasurableSpace Ω) (A : Ω → H)
    {p : ℝ≥0∞} (hp : 1 ≤ p) :
    eLpNorm (A - μ[A | m]) p μ ≤ 2 * eLpNorm A p μ := by
  rw [sub_eq_add_neg, two_mul]
  refine (eLpNorm_add_le hp).trans ?_
  rw [eLpNorm_neg]
  gcongr
  exact eLpNorm_condExp_le_eLpNorm A hp

end TensorEngine.Programs.OuterNG.Transcript
