import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Marked
import Mathlib.Probability.Kernel.IonescuTulcea.Traj

/-! A finite Markov resampling chain with exact edge laws and a preserved mark. -/

open MeasureTheory ProbabilityTheory Preorder Finset
open scoped ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {Ω B : Type*} [MeasurableSpace Ω] [MeasurableSpace B] [StandardBorelSpace B] [Nonempty B]

private def stepKernel (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B) (i : ℕ) :
    Kernel (Iic i → B) B :=
  (condDistrib (Y (i + 1)) (Y i) μ).comap (fun h => h ⟨i, mem_Iic.2 le_rfl⟩) (measurable_pi_apply _)

private instance (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B) (i : ℕ) :
    IsMarkovKernel (stepKernel μ Y i) := by
  unfold stepKernel
  infer_instance

/-- Each transition resamples the next marked point given only the current marked point. -/
def resamplingLaw (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B) : Measure (ℕ → B) :=
  Kernel.trajMeasure (X := fun _ : ℕ => B) (μ.map (Y 0)) (stepKernel μ Y)

lemma resamplingLaw_prob (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B) (hY : Measurable (Y 0)) :
    IsProbabilityMeasure (resamplingLaw μ Y) := by
  have : IsProbabilityMeasure (μ.map (Y 0)) :=
    (Measure.isProbabilityMeasure_map_iff hY.aemeasurable).2 inferInstance
  unfold resamplingLaw
  infer_instance

private lemma resamplingLaw_start (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B) :
    (resamplingLaw μ Y).map (fun z => z 0) = μ.map (Y 0) := by
  let a : Iic (0 : ℕ) := ⟨0, mem_Iic.2 le_rfl⟩
  let atZero : (Iic (0 : ℕ) → B) → B := fun z => z a
  have h0 : Measurable atZero := measurable_pi_apply _
  have heval : (fun z : ℕ → B => z 0) = atZero ∘ frestrictLe 0 := rfl
  rw [heval, ← Measure.map_map h0 (measurable_frestrictLe 0), resamplingLaw, Kernel.trajMeasure,
    Measure.map_comp _ _ (measurable_frestrictLe 0), Kernel.traj_map_frestrictLe_of_le (le_refl 0),
    Measure.deterministic_comp_eq_map]
  let e₀ := (MeasurableEquiv.piUnique (fun _ : Iic (0 : ℕ) => B)).symm
  let rest : (Iic (0 : ℕ) → B) → (Iic (0 : ℕ) → B) := frestrictLe₂ (π := fun _ : ℕ => B) (le_refl (0 : ℕ))
  have hr : Measurable rest := measurable_frestrictLe₂ _
  change (((μ.map (Y 0)).map e₀).map rest).map atZero = μ.map (Y 0)
  rw [Measure.map_map hr e₀.measurable, Measure.map_map h0 (hr.comp e₀.measurable)]
  have h : atZero ∘ (rest ∘ e₀) = id := rfl
  rw [h, Measure.map_id]

omit [StandardBorelSpace B] [Nonempty B] in
private lemma map_compProd_history {U H : Type*} [MeasurableSpace U] [MeasurableSpace H]
    (μ : Measure H) [IsFiniteMeasure μ] (κ : Kernel U B) [IsMarkovKernel κ] {f : H → U} (hf : Measurable f) :
    (μ ⊗ₘ κ.comap f hf).map (Prod.map f id) = μ.map f ⊗ₘ κ := by
  have hmap : Measurable (Prod.map f (id : B → B)) := hf.prodMap measurable_id
  ext s hs
  rw [Measure.map_apply hmap hs, Measure.compProd_apply (hmap hs), Measure.compProd_apply hs,
    lintegral_map (Kernel.measurable_kernel_prodMk_left hs) hf]
  rfl

/-- Marginals of consecutive original marked points are reproduced exactly. -/
theorem resamplingLaw_adjacent (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B)
    (hY : ∀ i, Measurable (Y i)) (i : ℕ) :
    (resamplingLaw μ Y).map (fun z => (z i, z (i + 1))) = μ.map (fun ω => (Y i ω, Y (i + 1) ω)) := by
  have := resamplingLaw_prob μ Y (hY 0)
  have : IsProbabilityMeasure (μ.map (Y 0)) :=
    (Measure.isProbabilityMeasure_map_iff (hY 0).aemeasurable).2 inferInstance
  let ν := resamplingLaw μ Y
  have hstep (k : ℕ) :
      ν.map (fun z => (z k, z (k + 1))) = ν.map (fun z => z k) ⊗ₘ condDistrib (Y (k + 1)) (Y k) μ := by
    let j : Iic k := ⟨k, mem_Iic.2 le_rfl⟩
    let last : (Iic k → B) → B := fun history => history j
    have hl : Measurable last := measurable_pi_apply _
    have ht : (ν.map (frestrictLe k)) ⊗ₘ stepKernel μ Y k =
        ν.map (fun z => (frestrictLe k z, z (k + 1))) :=
      Kernel.map_frestrictLe_trajMeasure_compProd_eq_map_trajMeasure
        (X := fun _ : ℕ => B) (μ₀ := μ.map (Y 0)) (κ := stepKernel μ Y) (a := k)
    have h := congrArg (fun q : Measure ((Iic k → B) × B) => q.map (Prod.map last id)) ht
    rw [Measure.map_map (hl.prodMap measurable_id) (by fun_prop)] at h
    change _ = ν.map (fun z => (z k, z (k + 1))) at h
    rw [stepKernel, map_compProd_history _ _ hl,
      Measure.map_map hl (measurable_frestrictLe k)] at h
    exact h.symm
  have hpoint (k : ℕ) : ν.map (fun z => z k) = μ.map (Y k) := by
    induction k with
    | zero => exact resamplingLaw_start μ Y
    | succ k ih =>
      have h := congrArg (fun ρ : Measure (B × B) => ρ.snd) (hstep k)
      rw [Measure.snd_compProd, Measure.snd, Measure.map_map measurable_snd (by fun_prop), ih,
        condDistrib_comp_map (hY k).aemeasurable (hY (k + 1)).aemeasurable] at h
      exact h
  rw [hstep i, hpoint i, compProd_map_condDistrib (hY i).aemeasurable (hY (i + 1)).aemeasurable]

/-- The next-point kernel forgets the earlier history once the current marked point is fixed. -/
theorem resamplingLaw_transition (μ : Measure Ω) [IsProbabilityMeasure μ] (Y : ℕ → Ω → B)
    (hY : ∀ i, Measurable (Y i)) (i : ℕ) :
    let ν := resamplingLaw μ Y
    letI : IsProbabilityMeasure ν := resamplingLaw_prob μ Y (hY 0)
    ∀ᵐ h ∂ν.map (frestrictLe i),
      condDistrib (fun z => z (i + 1)) (frestrictLe i) ν h =
        condDistrib (Y (i + 1)) (Y i) μ (h ⟨i, mem_Iic.2 le_rfl⟩) := by
  have : IsProbabilityMeasure (μ.map (Y 0)) :=
    (Measure.isProbabilityMeasure_map_iff (hY 0).aemeasurable).2 inferInstance
  exact Kernel.condDistrib_trajMeasure (X := fun _ : ℕ => B)
    (μ₀ := μ.map (Y 0)) (κ := stepKernel μ Y) (a := i)

section Mark

variable {A H : Type*} [MeasurableSpace A] [MeasurableSpace H] [StandardBorelSpace A]
  [StandardBorelSpace H] [Nonempty A] [Nonempty H] [MeasurableEq A]

/-- Reproducing consecutive pair laws preserves the original mark at every finite time. -/
lemma resamplingLaw_same_mark (μ : Measure Ω) [IsProbabilityMeasure μ] (mark : Ω → A)
    (X : ℕ → Ω → H) (hm : Measurable mark) (hX : ∀ i, Measurable (X i)) (i : ℕ) :
    ∀ᵐ z ∂resamplingLaw μ (fun k ω => (mark ω, X k ω)), (z i).1 = (z 0).1 := by
  let Y := fun k ω => (mark ω, X k ω)
  have hY : ∀ k, Measurable (Y k) := fun k => hm.prodMk (hX k)
  let ν := resamplingLaw μ Y
  change ∀ᵐ z ∂ν, (z i).1 = (z 0).1
  induction i with
  | zero => exact ae_of_all _ fun _ => rfl
  | succ k ih =>
    let f : (ℕ → A × H) → (A × H) × (A × H) := fun z => (z k, z (k + 1))
    have hf : Measurable f := (measurable_pi_apply _).prodMk (measurable_pi_apply _)
    have heq : MeasurableSet {v : (A × H) × (A × H) | v.2.1 = v.1.1} :=
      measurableSet_eq_fun (measurable_fst.comp measurable_snd) (measurable_fst.comp measurable_fst)
    have h : ∀ᵐ v ∂ν.map f, v.2.1 = v.1.1 := by
      rw [resamplingLaw_adjacent μ Y hY k]
      exact (ae_map_iff ((hY k).prodMk (hY (k + 1))).aemeasurable heq).2 (ae_of_all _ fun _ => rfl)
    filter_upwards [(ae_map_iff hf.aemeasurable heq).1 h, ih] with z hz hz'
    exact hz.trans hz'

end Mark

end TensorEngine.Programs.OuterNG.Transcript
