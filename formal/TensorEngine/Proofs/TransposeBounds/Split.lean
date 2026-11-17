/- A table column block independent of the other columns (P51 §2.2): under the iid Gaussian table law, a function of
   columns outside the selected σ-columns is independent of the σ-block, so a slice bound on the fresh block bounds
   the joint event. -/
import TensorEngine.Proofs.Limits.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.TransposeBounds

variable {N K r : ℕ}

/-- The σ-block and the remaining columns of a row. -/
private def rowSplit (σ : Fin r → Fin K) (x : Fin K → ℝ) :
    (Fin r → ℝ) × ({k // k ∉ Set.range σ} → ℝ) :=
  (fun l => x (σ l), fun k => x k.1)

private lemma rowSplit_mp (σ : Fin r → Fin K) (hσ : Function.Injective σ) :
    MeasurePreserving (rowSplit σ) (Measure.pi fun _ : Fin K => gaussianReal 0 1)
      ((Measure.pi fun _ : Fin r => gaussianReal 0 1).prod
        (Measure.pi fun _ : {k // k ∉ Set.range σ} => gaussianReal 0 1)) := by
  classical
  let e : Fin r ≃ Set.range σ := Equiv.ofInjective σ hσ
  let _ : Fintype (Set.range σ) := Subtype.fintype (· ∈ Set.range σ)
  have h1 := measurePreserving_piEquivPiSubtypeProd (fun _ : Fin K => gaussianReal 0 1) (· ∈ Set.range σ)
  have h2 := (measurePreserving_piCongrLeft (α := fun _ : Set.range σ => ℝ)
    (fun _ => gaussianReal 0 1) e).symm
  have h3 := h2.prod (MeasurePreserving.id (Measure.pi fun _ : {k // k ∉ Set.range σ} => gaussianReal 0 1))
  convert h3.comp h1 using 1
  funext x
  refine Prod.ext ?_ rfl
  funext l
  exact (Equiv.piCongrLeft_symm_apply (fun _ => ℝ) e (fun k : Set.range σ => x k.1) l).symm

/-- The σ-block and remaining columns of a table. -/
private def tableSplit (σ : Fin r → Fin K) (E : Fin N → Fin K → ℝ) :
    (Fin N → Fin r → ℝ) × (Fin N → {k // k ∉ Set.range σ} → ℝ) :=
  (fun i => (rowSplit σ (E i)).1, fun i => (rowSplit σ (E i)).2)

private lemma tableSplit_mp (N : ℕ) (σ : Fin r → Fin K) (hσ : Function.Injective σ) :
    MeasurePreserving (tableSplit (N := N) σ) (Limits.weightLaw N K)
      ((Limits.weightLaw N r).prod
        (Measure.pi fun _ : Fin N => Measure.pi fun _ : {k // k ∉ Set.range σ} => gaussianReal 0 1)) := by
  have h1 := measurePreserving_pi (fun _ : Fin N => Measure.pi fun _ : Fin K => gaussianReal 0 1)
    (fun _ : Fin N => (Measure.pi fun _ : Fin r => gaussianReal 0 1).prod
      (Measure.pi fun _ : {k // k ∉ Set.range σ} => gaussianReal 0 1)) (fun _ => rowSplit_mp σ hσ)
  have h2 := measurePreserving_arrowProdEquivProdArrow (Fin r → ℝ) ({k // k ∉ Set.range σ} → ℝ) (Fin N)
    (fun _ => Measure.pi fun _ : Fin r => gaussianReal 0 1)
    (fun _ => Measure.pi fun _ : {k // k ∉ Set.range σ} => gaussianReal 0 1)
  exact h2.comp h1

/-- A function of columns outside A is independent of any fresh σ-block outside A. -/
theorem fresh_cols_bound {α : Type*} [MeasurableSpace α]
    (f : (Fin N → Fin K → ℝ) → α) (hf : Measurable f) (A : Finset (Fin K))
    (hfA : ∀ E E', (∀ i, ∀ k ∈ A, E i k = E' i k) → f E = f E')
    (σ : Fin r → Fin K) (hσ : Function.Injective σ) (hσA : ∀ l, σ l ∉ A)
    (bad : Set (α × (Fin N → Fin r → ℝ))) (hbad : MeasurableSet bad) {η : ENNReal}
    (hη : ∀ a, Limits.weightLaw N r {ξ | (a, ξ) ∈ bad} ≤ η) :
    Limits.weightLaw N K {E | (f E, fun i l => E i (σ l)) ∈ bad} ≤ η := by
  classical
  have : IsProbabilityMeasure (Limits.weightLaw N r) := by
    unfold Limits.weightLaw
    infer_instance
  let ρ := Measure.pi fun _ : Fin N => Measure.pi fun _ : {k // k ∉ Set.range σ} => gaussianReal 0 1
  let fill : (Fin N → {k // k ∉ Set.range σ} → ℝ) → Fin N → Fin K → ℝ :=
    fun y i k => if hk : k ∈ Set.range σ then 0 else y i ⟨k, hk⟩
  have hfill : Measurable fill := by
    refine Measurable.of_eval fun i => Measurable.of_eval fun k => ?_
    by_cases hk : k ∈ Set.range σ
    · simp only [fill, hk, dite_true]
      exact measurable_const
    · simp only [fill, hk, dite_false]
      exact (measurable_pi_apply _).comp (measurable_pi_apply i)
  have hfE : ∀ E, f E = f (fill (tableSplit σ E).2) := by
    intro E
    refine hfA _ _ fun i k hk => ?_
    have : k ∉ Set.range σ := fun ⟨l, hl⟩ => hσA l (hl ▸ hk)
    show E i k = fill _ i k
    simp only [fill, this, dite_false]
    rfl
  have hset : MeasurableSet {p : (Fin N → Fin r → ℝ) × _ | (f (fill p.2), p.1) ∈ bad} :=
    hbad.preimage ((hf.comp (hfill.comp measurable_snd)).prodMk measurable_fst)
  have hmp := tableSplit_mp N σ hσ
  have heq : {E | (f E, fun i l => E i (σ l)) ∈ bad} =
      tableSplit σ ⁻¹' {p | (f (fill p.2), p.1) ∈ bad} := by
    ext E
    show _ ∈ bad ↔ _ ∈ bad
    rw [hfE E]
    rfl
  rw [heq, hmp.measure_preimage hset.nullMeasurableSet, Measure.prod_apply_symm hset]
  calc ∫⁻ y, Limits.weightLaw N r ((fun x => (x, y)) ⁻¹' {p | (f (fill p.2), p.1) ∈ bad}) ∂ρ
      ≤ ∫⁻ _, η ∂ρ := lintegral_mono fun y => hη (f (fill y))
    _ = η := by simp

end TensorEngine.TransposeBounds
