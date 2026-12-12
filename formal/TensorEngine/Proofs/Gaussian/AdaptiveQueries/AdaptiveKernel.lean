import Mathlib.Probability.HasCondDistrib

open MeasureTheory ProbabilityTheory
open scoped ProbabilityTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

/-- Apply a measurable function of the kernel parameter and the new draw. -/
def mapParam {U V W : Type*} [MeasurableSpace U] [MeasurableSpace V] [MeasurableSpace W]
    (κ : Kernel U V) (f : U × V → W) : Kernel U W :=
  (Kernel.id ×ₖ κ).map f

lemma mapParam_apply {U V W : Type*} [MeasurableSpace U] [MeasurableSpace V] [MeasurableSpace W]
    (κ : Kernel U V) [IsSFiniteKernel κ] {f : U × V → W} (hf : Measurable f) (u : U) :
    mapParam κ f u = (κ u).map fun v => f (u, v) := by
  rw [mapParam, Kernel.map_apply _ hf, Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod,
    Measure.map_map hf measurable_prodMk_left]
  rfl

lemma mapParam_markov {U V W : Type*} [MeasurableSpace U] [MeasurableSpace V] [MeasurableSpace W]
    (κ : Kernel U V) [IsMarkovKernel κ] {f : U × V → W} (hf : Measurable f) :
    IsMarkovKernel (mapParam κ f) := by
  constructor
  intro u
  rw [mapParam_apply κ hf]
  exact (Measure.isProbabilityMeasure_map_iff (hf.comp measurable_prodMk_left).aemeasurable).2 inferInstance

lemma joint_mapParam {U V W : Type*} [MeasurableSpace U] [MeasurableSpace V] [MeasurableSpace W]
    (μ : Measure U) [IsFiniteMeasure μ] (κ : Kernel U V) [IsMarkovKernel κ]
    {f : U × V → W} (hf : Measurable f) :
    (μ ⊗ₘ κ).map (fun z => (z.1, f z)) = μ ⊗ₘ mapParam κ f := by
  have := mapParam_markov κ hf
  ext s hs
  rw [Measure.map_apply (measurable_fst.prodMk hf) hs,
    Measure.compProd_apply ((measurable_fst.prodMk hf) hs), Measure.compProd_apply hs]
  congr with u
  have hfu : Measurable (fun v => f (u, v)) := hf.comp measurable_prodMk_left
  rw [mapParam_apply κ hf, Measure.map_apply hfu (measurable_prodMk_left hs)]
  rfl

lemma parameter_update_joint {O U V W : Type*} [MeasurableSpace O] [MeasurableSpace U] [MeasurableSpace V] [MeasurableSpace W]
    (μ : Measure O) [IsProbabilityMeasure μ] {s : O → U} (hs : Measurable s)
    {Y : O → W} (hy : Measurable Y)
    (κ : Kernel U W) [IsMarkovKernel κ] {r : U × W → V} (hr : Measurable r)
    (η : Kernel (U × V) W) [IsMarkovKernel η]
    (hκ : μ.map (fun w => (s w,Y w)) = μ.map s ⊗ₘ κ)
    (hstep : ∀ h, (κ h).map (fun w => (r (h,w), w)) =
      ((κ h).map fun w => r (h,w)) ⊗ₘ η.comap (Prod.mk h) measurable_prodMk_left) :
    HasCondDistrib Y (fun w => (s w, r (s w,Y w))) η μ := by
  let F : U × W → V × W := fun z => (r z,z.2)
  have hF : Measurable F := hr.prodMk measurable_snd
  let kR := mapParam κ r
  have : IsMarkovKernel kR := mapParam_markov κ hr
  have hK : mapParam κ F = kR ⊗ₖ η := by
    ext1 h
    rw [mapParam_apply κ hF, Kernel.compProd_apply_eq_compProd_sectR, mapParam_apply κ hr]
    exact hstep h
  apply HasCondDistrib.of_compProd (κ := kR)
  refine ⟨by fun_prop, ?_⟩
  change μ.map (fun w => (s w,r (s w,Y w),Y w)) = (μ.map s) ⊗ₘ (kR ⊗ₖ η)
  have hsm : Measurable fun w : O => (s w, Y w) := hs.prodMk hy
  rw [← hK, ← joint_mapParam _ _ hF, ← hκ, Measure.map_map (measurable_fst.prodMk hF) hsm]
  rfl

/-- Transfer a product-prior disintegration to independent variables on any sample space. -/
lemma hasCondDistrib_of_indepFun_prod {Ω X V H : Type*}
    [MeasurableSpace Ω] [MeasurableSpace X] [MeasurableSpace V] [MeasurableSpace H]
    {μ : Measure Ω} [IsFiniteMeasure μ] {ξ : Ω → X} {Y : Ω → V}
    (hξ : Measurable ξ) (hY : Measurable Y) (hind : IndepFun ξ Y μ)
    {ν : Measure V} (hprior : μ.map Y = ν) {s : X × V → H} (hs : Measurable s)
    {κ : Kernel H V} (h : HasCondDistrib Prod.snd s κ ((μ.map ξ).prod ν)) :
    HasCondDistrib Y (fun ω => s (ξ ω, Y ω)) κ μ := by
  let E := fun ω => (ξ ω, Y ω)
  have hE : Measurable E := hξ.prodMk hY
  have hlaw : μ.map E = (μ.map ξ).prod ν := by
    rw [← hprior]
    exact hind.map_prod_eq_prod_map_map hξ.aemeasurable hY.aemeasurable
  have hj := h.map_eq
  rw [← hlaw, Measure.map_map (hs.prodMk measurable_snd) hE, Measure.map_map hs hE] at hj
  exact ⟨((hs.comp hE).prodMk hY).aemeasurable, hj⟩

end TensorEngine.Gaussian.AdaptiveQueries
