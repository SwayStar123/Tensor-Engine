import Mathlib.Probability.Kernel.Disintegration.StandardBorel

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- P74 Lem 4.4, attach a second realization conditionally on the common observed array. -/
theorem couple_over_image {A B T : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace T] [StandardBorelSpace B] [Nonempty B] [StandardBorelSpace T]
    (μ : Measure A) (ν : Measure B) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {f : A → T} {g : B → T} (hf : Measurable f) (hg : Measurable g) (hlaw : μ.map f = ν.map g) :
    ∃ π : Measure (A × B), π.map Prod.fst = μ ∧ π.map Prod.snd = ν ∧
      ∀ᵐ v ∂π, f v.1 = g v.2 := by
  let graph : B → T × B := fun b => (g b, b)
  have hgraph : Measurable graph := hg.prodMk measurable_id
  let ρ := ν.map graph
  have hfirst : ρ.fst = μ.map f :=
    (Measure.fst_map_prodMk (μ := ν) hg measurable_id).trans hlaw.symm
  -- Sample from the conditional law of b at the observation f a.
  let π := μ.compProd (ρ.condKernel.comap f hf)
  let q : A × B → T × B := Prod.map f id
  have hq : Measurable q := hf.prodMap measurable_id
  -- The observed pair has the graph law, by change of variables in the outer integral.
  have hjoint : π.map q = ρ := by
    calc
      π.map q = (μ.map f).compProd ρ.condKernel := by
        ext s hs
        calc
          (π.map q) s = ∫⁻ a, ρ.condKernel (f a) (Prod.mk (f a) ⁻¹' s) ∂μ := by
            rw [Measure.map_apply hq hs]
            exact Measure.compProd_apply (μ := μ) (κ := ρ.condKernel.comap f hf) (hq hs)
          _ = ∫⁻ t, ρ.condKernel t (Prod.mk t ⁻¹' s) ∂(μ.map f) :=
            (lintegral_map
              (ProbabilityTheory.Kernel.measurable_kernel_prodMk_left (κ := ρ.condKernel) hs) hf).symm
          _ = ((μ.map f).compProd ρ.condKernel) s := (Measure.compProd_apply hs).symm
      _ = ρ := by rw [← hfirst, ρ.disintegrate ρ.condKernel]
  refine ⟨π, Measure.fst_compProd μ (ρ.condKernel.comap f hf), ?_, ?_⟩
  · calc
      π.map Prod.snd = (π.map q).map Prod.snd := (Measure.map_map measurable_snd hq).symm
      _ = ρ.snd := congrArg (fun m : Measure (T × B) => m.map Prod.snd) hjoint
      _ = ν.map id := Measure.snd_map_prodMk hg measurable_id
      _ = ν := Measure.map_id
  · -- Pull the defining graph equality back to the coupled pair.
    have heq : ∀ᵐ t ∂ρ, t.1 = g t.2 :=
      (ae_map_iff hgraph.aemeasurable (measurableSet_eq_fun measurable_fst (hg.comp measurable_snd))).2
        (Filter.Eventually.of_forall fun _ => rfl)
    rw [← hjoint] at heq
    exact ae_of_ae_map hq.aemeasurable heq

end TensorEngine.Programs.OuterRate
