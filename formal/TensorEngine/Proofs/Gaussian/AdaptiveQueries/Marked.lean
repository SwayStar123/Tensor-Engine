import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Adaptive

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG)
open scoped ProbabilityTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A X : Type*} [Fintype A] [DecidableEq A] [MeasurableSpace X]

private def markedDraw (q : Queries A X) (m : A → ℝ) (b : ℝ) (k : ℕ)
    (z : (X × (Fin k → ℝ)) × (A → ℝ)) : A → ℝ :=
  measuredPart q z.1.1 m b k z.1.2 + (residual q z.1.1 k z.1.2).mulVec z.2

private lemma measurable_markedDraw (q : Queries A X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    Measurable (markedDraw q m b k) := by
  have h (i j : A) : Measurable fun z : (X × (Fin k → ℝ)) × (A → ℝ) =>
      residual q z.1.1 k z.1.2 i j :=
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp (measurable_residual q k))).comp
      measurable_fst
  exact ((measurable_measuredPart q b k).comp
    ((measurable_fst.comp measurable_fst).prodMk
      (measurable_const.prodMk (measurable_snd.comp measurable_fst)))).add
    (measurable_mv h measurable_snd)

/-- A posterior kernel indexed by the mark and the answers together. -/
def markedPosteriorKernel (q : Queries A X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    Kernel (X × (Fin k → ℝ)) (A → ℝ) :=
  mapParam (Kernel.const _ (stdG A)) (markedDraw q m b k)

instance (q : Queries A X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    IsMarkovKernel (markedPosteriorKernel q m b k) :=
  mapParam_markov _ (measurable_markedDraw q m b k)

lemma markedPosteriorKernel_apply (q : Queries A X) (m : A → ℝ) (b : ℝ) (k : ℕ)
    (x : X) (h : Fin k → ℝ) :
    markedPosteriorKernel q m b k (x,h) =
      (stdG A).map fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z := by
  rw [markedPosteriorKernel, mapParam_apply _ (measurable_markedDraw q m b k), Kernel.const_apply]
  rfl

lemma measurable_observe_affine (q : Queries A X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    Measurable (fun z : X × (A → ℝ) => observe q z.1 (m + b • z.2) k) :=
  (measurable_observe q k).comp
    (measurable_fst.prodMk (measurable_const.add (measurable_snd.const_smul b)))

/-- Disintegrate jointly over an independent mark, with no standard-Borel assumption on the mark. -/
theorem hasCondDistrib_adaptive_marked (ν : Measure X) [IsProbabilityMeasure ν]
    (q : Queries A X) (m : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    HasCondDistrib Prod.snd (fun z => (z.1, observe q z.1 (m + b • z.2) k))
      (markedPosteriorKernel q m b k) (ν.prod (stdG A)) := by
  let r := fun z : X × (A → ℝ) => observe q z.1 (m + b • z.2) k
  have hr : Measurable r := measurable_observe_affine q m b k
  apply parameter_update_joint (ν.prod (stdG A)) measurable_fst measurable_snd
    (Kernel.const X (stdG A)) hr (markedPosteriorKernel q m b k)
  · change (ν.prod (stdG A)).map id = _ ⊗ₘ _
    simp [Measure.map_fst_prod, Measure.compProd_const]
  · intro x
    rw [Kernel.const_apply]
    have he : (markedPosteriorKernel q m b k).comap (Prod.mk x) measurable_prodMk_left =
        posteriorKernel q x m b k := by
      ext1 h
      rw [Kernel.comap_apply, markedPosteriorKernel_apply, posteriorKernel_apply]
    rw [he]
    exact (hasCondDistrib_adaptive q x m hb k).map_eq

/-- The joint posterior also applies to independent random variables on any sample space. -/
theorem hasCondDistrib_adaptive_indep {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {ξ : Ω → X} {G : Ω → A → ℝ}
    (hξ : Measurable ξ) (hG : Measurable G) (hind : IndepFun ξ G μ)
    (hprior : μ.map G = stdG A) (q : Queries A X) (m : A → ℝ)
    {b : ℝ} (hb : 0 < b) (k : ℕ) :
    HasCondDistrib G (fun ω => (ξ ω, observe q (ξ ω) (m + b • G ω) k))
      (markedPosteriorKernel q m b k) μ := by
  let E := fun ω => (ξ ω, G ω)
  let H := fun z : X × (A → ℝ) => (z.1, observe q z.1 (m + b • z.2) k)
  have hE : Measurable E := hξ.prodMk hG
  have hH : Measurable H := measurable_fst.prodMk (measurable_observe_affine q m b k)
  have hlaw : μ.map E = (μ.map ξ).prod (stdG A) := by
    rw [← hprior]
    exact hind.map_prod_eq_prod_map_map hξ.aemeasurable hG.aemeasurable
  have : IsProbabilityMeasure (μ.map ξ) :=
    (Measure.isProbabilityMeasure_map_iff hξ.aemeasurable).2 inferInstance
  have h := (hasCondDistrib_adaptive_marked (μ.map ξ) q m hb k).map_eq
  change ((μ.map ξ).prod (stdG A)).map (fun z => (H z, z.2)) =
    ((μ.map ξ).prod (stdG A)).map H ⊗ₘ markedPosteriorKernel q m b k at h
  rw [← hlaw, Measure.map_map (hH.prodMk measurable_snd) hE, Measure.map_map hH hE] at h
  exact ⟨((hH.comp hE).prodMk hG).aemeasurable, h⟩

end TensorEngine.Gaussian.AdaptiveQueries
