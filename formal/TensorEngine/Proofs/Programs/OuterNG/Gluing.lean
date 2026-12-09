/- The triangle inequality for `wasserstein` and `tensorWasserstein`, by gluing two couplings along the shared
   marginal through `Measure.condKernel`. -/
import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import TensorEngine.Proofs.Programs.OuterNG.PLWasserstein

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterRate

variable {j : ℕ}

/-- Gluing π₁ (marginals μ, ρ) to π₂ (marginals ρ, ν) along ρ: the law of (x, y, z) with (x, y) ~ π₁ and z drawn from
    π₂'s conditional law given y. -/
private def glue {A B C : Type*} [MeasurableSpace A] [MeasurableSpace B] [MeasurableSpace C]
    [StandardBorelSpace C] [Nonempty C]
    (π₁ : Measure (A × B)) (π₂ : Measure (B × C)) [IsFiniteMeasure π₂] :
    Measure ((A × B) × C) :=
  π₁ ⊗ₘ Kernel.prodMkLeft A π₂.condKernel

private lemma glue_left {A B C : Type*} [MeasurableSpace A] [MeasurableSpace B] [MeasurableSpace C]
    [StandardBorelSpace C] [Nonempty C]
    (π₁ : Measure (A × B)) (π₂ : Measure (B × C)) [IsFiniteMeasure π₁] [IsFiniteMeasure π₂] :
    (glue π₁ π₂).map Prod.fst = π₁ :=
  Measure.fst_compProd π₁ _

/-- The glued (y, z) pair has law π₂. -/
private lemma glue_right {A B C : Type*} [MeasurableSpace A] [MeasurableSpace B] [MeasurableSpace C]
    [StandardBorelSpace C] [Nonempty C]
    (π₁ : Measure (A × B)) (π₂ : Measure (B × C)) [IsFiniteMeasure π₁] [IsFiniteMeasure π₂]
    (h : π₁.snd = π₂.fst) :
    (glue π₁ π₂).map (fun p => (p.1.2, p.2)) = π₂ := by
  have hg : Measurable (fun p : (A × B) × C => (p.1.2, p.2)) :=
    (measurable_snd.comp measurable_fst).prodMk measurable_snd
  ext s hs
  have hk : Measurable fun y => π₂.condKernel y (Prod.mk y ⁻¹' s) :=
    Kernel.measurable_kernel_prodMk_left hs
  rw [Measure.map_apply hg hs, glue, Measure.compProd_apply (hg hs)]
  conv_rhs => rw [← π₂.disintegrate π₂.condKernel, Measure.compProd_apply hs, ← h, Measure.snd,
    lintegral_map hk measurable_snd]
  rfl

/-- **Coupling lift**: a coupling `γ` of the pushforwards `μ.map f`, `ν.map g` lifts to a coupling of `μ` and `ν`
    whose image under `Prod.map f g` is `γ` (two gluings along `condKernel`). -/
theorem exists_lift_coupling {X Y R : Type*} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace R]
    [StandardBorelSpace Y] [Nonempty Y] [StandardBorelSpace R] [Nonempty R]
    {μ : Measure X} {ν : Measure Y} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {f : X → R} {g : Y → R} (hf : Measurable f) (hg : Measurable g)
    {γ : Measure (R × R)} (h₁ : γ.fst = μ.map f) (h₂ : γ.snd = ν.map g) :
    ∃ Γ : Measure (X × Y), Γ.fst = μ ∧ Γ.snd = ν ∧ Γ.map (Prod.map f g) = γ := by
  have : IsProbabilityMeasure (μ.map f) := (Measure.isProbabilityMeasure_map_iff hf.aemeasurable).2 inferInstance
  have : IsProbabilityMeasure γ := ⟨by rw [← Measure.fst_univ, h₁, measure_univ]⟩
  -- First gluing: `(x, f x)` with `γ` along `R`, yielding a coupling `τ` of `μ` and `ν.map g`.
  let graphF : X → X × R := fun x => (x, f x)
  have hgraphF : Measurable graphF := measurable_id.prodMk hf
  let τ₀ : Measure (X × R) := μ.map graphF
  have : IsProbabilityMeasure τ₀ := (Measure.isProbabilityMeasure_map_iff hgraphF.aemeasurable).2 inferInstance
  have hτ₀_fst : τ₀.fst = μ := by
    dsimp only [τ₀]
    rw [Measure.fst, Measure.map_map measurable_fst hgraphF]
    exact Measure.map_id
  have hτ₀_snd : τ₀.snd = μ.map f := by
    dsimp only [τ₀]
    rw [Measure.snd, Measure.map_map measurable_snd hgraphF]
    rfl
  let ξ₁ : Measure ((X × R) × R) := glue τ₀ γ
  have hξ₁_left : ξ₁.map Prod.fst = τ₀ := glue_left τ₀ γ
  let right₁ : (X × R) × R → R × R := fun p => (p.1.2, p.2)
  have hright₁ : Measurable right₁ := (measurable_snd.comp measurable_fst).prodMk measurable_snd
  have hξ₁_right : ξ₁.map right₁ = γ := glue_right τ₀ γ (hτ₀_snd.trans h₁.symm)
  have : IsProbabilityMeasure ξ₁ := ⟨by rw [← Measure.fst_univ, Measure.fst, hξ₁_left, measure_univ]⟩
  let proj₁ : (X × R) × R → X × R := fun p => (p.1.1, p.2)
  have hproj₁ : Measurable proj₁ := (measurable_fst.comp measurable_fst).prodMk measurable_snd
  let τ : Measure (X × R) := ξ₁.map proj₁
  have : IsProbabilityMeasure τ := (Measure.isProbabilityMeasure_map_iff hproj₁.aemeasurable).2 inferInstance
  have hτ_fst : τ.fst = μ := by
    dsimp only [τ]
    rw [Measure.fst, Measure.map_map measurable_fst hproj₁, ← hτ₀_fst, Measure.fst, ← hξ₁_left,
      Measure.map_map measurable_fst measurable_fst]
    rfl
  have hτ_snd : τ.snd = ν.map g := by
    dsimp only [τ]
    rw [Measure.snd, Measure.map_map measurable_snd hproj₁, ← h₂, Measure.snd, ← hξ₁_right,
      Measure.map_map measurable_snd hright₁]
    rfl
  have hae_τ₀ : ∀ᵐ q ∂τ₀, f q.1 = q.2 :=
    (ae_map_iff (μ := μ) hgraphF.aemeasurable
      (measurableSet_eq_fun (hf.comp measurable_fst) measurable_snd)).2
      (ae_of_all μ fun _ => rfl)
  have hae₁' : ∀ᵐ q ∂(ξ₁.map Prod.fst), f q.1 = q.2 := by
    rw [hξ₁_left]
    exact hae_τ₀
  have hae₁ : ∀ᵐ p ∂ξ₁, f p.1.1 = p.1.2 := ae_of_ae_map measurable_fst.aemeasurable hae₁'
  have hτ_map : τ.map (Prod.map f (id : R → R)) = γ := by
    dsimp only [τ]
    rw [Measure.map_map (hf.prodMap measurable_id) hproj₁, ← hξ₁_right]
    refine Measure.map_congr ?_
    filter_upwards [hae₁] with p hp
    exact Prod.ext hp rfl
  -- Second gluing: `τ` with `(g y, y)` along `R`, yielding the lifted coupling `Γ` of `μ` and `ν`.
  let graphG : Y → R × Y := fun y => (g y, y)
  have hgraphG : Measurable graphG := hg.prodMk measurable_id
  let ρ : Measure (R × Y) := ν.map graphG
  have : IsProbabilityMeasure ρ := (Measure.isProbabilityMeasure_map_iff hgraphG.aemeasurable).2 inferInstance
  have hρ_fst : ρ.fst = ν.map g := by
    dsimp only [ρ]
    rw [Measure.fst, Measure.map_map measurable_fst hgraphG]
    rfl
  have hρ_snd : ρ.snd = ν := by
    dsimp only [ρ]
    rw [Measure.snd, Measure.map_map measurable_snd hgraphG]
    exact Measure.map_id
  let ξ₂ : Measure ((X × R) × Y) := glue τ ρ
  have hξ₂_left : ξ₂.map Prod.fst = τ := glue_left τ ρ
  let right₂ : (X × R) × Y → R × Y := fun p => (p.1.2, p.2)
  have hright₂ : Measurable right₂ := (measurable_snd.comp measurable_fst).prodMk measurable_snd
  have hξ₂_right : ξ₂.map right₂ = ρ := glue_right τ ρ (hτ_snd.trans hρ_fst.symm)
  let proj₂ : (X × R) × Y → X × Y := fun p => (p.1.1, p.2)
  have hproj₂ : Measurable proj₂ := (measurable_fst.comp measurable_fst).prodMk measurable_snd
  let Γ : Measure (X × Y) := ξ₂.map proj₂
  have hΓ_fst : Γ.fst = μ := by
    dsimp only [Γ]
    rw [Measure.fst, Measure.map_map measurable_fst hproj₂, ← hτ_fst, Measure.fst, ← hξ₂_left,
      Measure.map_map measurable_fst measurable_fst]
    rfl
  have hΓ_snd : Γ.snd = ν := by
    dsimp only [Γ]
    rw [Measure.snd, Measure.map_map measurable_snd hproj₂, ← hρ_snd, Measure.snd, ← hξ₂_right,
      Measure.map_map measurable_snd hright₂]
    rfl
  have hae_ρ : ∀ᵐ q ∂ρ, g q.2 = q.1 :=
    (ae_map_iff (μ := ν) hgraphG.aemeasurable
      (measurableSet_eq_fun (hg.comp measurable_snd) measurable_fst)).2
      (ae_of_all ν fun _ => rfl)
  have hae₂' : ∀ᵐ q ∂(ξ₂.map right₂), g q.2 = q.1 := by
    rw [hξ₂_right]
    exact hae_ρ
  have hae₂ : ∀ᵐ p ∂ξ₂, g p.2 = p.1.2 := ae_of_ae_map hright₂.aemeasurable hae₂'
  have hΓ_map : Γ.map (Prod.map f g) = γ := by
    dsimp only [Γ]
    rw [Measure.map_map (hf.prodMap hg) hproj₂, ← hτ_map, ← hξ₂_left,
      Measure.map_map (hf.prodMap measurable_id) measurable_fst]
    refine Measure.map_congr ?_
    filter_upwards [hae₂] with p hp
    exact Prod.ext rfl hp
  exact ⟨Γ, hΓ_fst, hΓ_snd, hΓ_map⟩

/-- A strict bound on `tensorWasserstein p (μ.map f) (ν.map g)` lifts to a coupling with `L^p` cost below it. -/
theorem exists_coupling_lt {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    [StandardBorelSpace Y] [Nonempty Y] {μ : Measure X} {ν : Measure Y}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {n k : ℕ} {f : X → Rows n k} {g : Y → Rows n k}
    (hf : Measurable f) (hg : Measurable g) {p : ℝ} (hp : 0 < p) {b : ℝ≥0∞}
    (h : tensorWasserstein p (μ.map f) (ν.map g) < b) :
    ∃ Γ : Measure (X × Y), Γ.fst = μ ∧ Γ.snd = ν ∧
      eLpNorm (fun z => traceDistance (f z.1) (g z.2)) (ENNReal.ofReal p) Γ < b := by
  have hflat : Measurable (scaledFlat (n := n) (k := k)) :=
    measurable_pi_iff.2 fun j => ((measurable_pi_apply _).comp (measurable_pi_apply _)).div_const _
  have hf' : Measurable (scaledFlat ∘ f) := hflat.comp hf
  have hg' : Measurable (scaledFlat ∘ g) := hflat.comp hg
  unfold tensorWasserstein wasserstein at h
  rw [Measure.map_map (μ := μ) hflat hf, Measure.map_map (μ := ν) hflat hg] at h
  rw [iInf_lt_iff] at h
  obtain ⟨γ, h⟩ := h
  rw [iInf_lt_iff] at h
  obtain ⟨h₁, h⟩ := h
  rw [iInf_lt_iff] at h
  obtain ⟨h₂, hcost⟩ := h
  obtain ⟨Γ, hΓ₁, hΓ₂, hΓmap⟩ := exists_lift_coupling hf' hg' h₁ h₂
  have htd : Measurable fun z : X × Y => traceDistance (f z.1) (g z.2) :=
    measurable_traceDistance_comp (hf.comp measurable_fst) (hg.comp measurable_snd)
  have hnorm : eLpNorm (fun z => traceDistance (f z.1) (g z.2)) (ENNReal.ofReal p) Γ =
      (∫⁻ z, rowDistance z.1 z.2 ^ p ∂γ) ^ (1 / p) := by
    rw [← hΓmap, lintegral_map (measurable_rowDistance.pow_const p) (hf'.prodMap hg'),
      eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hp).ne' ENNReal.ofReal_ne_top
        htd.aestronglyMeasurable, ENNReal.toReal_ofReal hp.le]
    congr 1
    refine lintegral_congr fun z => ?_
    rw [Prod.map_fst, Prod.map_snd]
    change ‖traceDistance (f z.1) (g z.2)‖ₑ ^ p =
      rowDistance (scaledFlat (f z.1)) (scaledFlat (g z.2)) ^ p
    rw [rowDistance_scaledFlat, Real.enorm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
  exact ⟨Γ, hΓ₁, hΓ₂, hnorm.trans_lt hcost⟩

/-- W_q is a metric on probability laws: the triangle inequality, q ≥ 1. -/
theorem wasserstein_triangle {q : ℝ} (hq : 1 ≤ q) (μ ρ ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure ρ] :
    wasserstein q μ ν ≤ wasserstein q μ ρ + wasserstein q ρ ν := by
  let cost (π : Measure ((Fin j → ℝ) × (Fin j → ℝ))) := (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q)
  have hq₀ : 0 < q := zero_lt_one.trans_le hq
  have hd : Measurable fun z : (Fin j → ℝ) × (Fin j → ℝ) => rowDistance z.1 z.2 ^ q :=
    measurable_rowDistance.pow_const q
  unfold wasserstein
  refine ENNReal.le_iInf_add_iInf fun π₁ π₂ => ENNReal.le_iInf_add_iInf fun h₁ h₂ =>
    ENNReal.le_iInf_add_iInf fun h₁' h₂' => ?_
  have : IsProbabilityMeasure π₁ := ⟨by rw [← Measure.snd_univ, h₁', measure_univ]⟩
  have : IsProbabilityMeasure π₂ := ⟨by rw [← Measure.fst_univ, h₂, measure_univ]⟩
  let γ := glue π₁ π₂
  let xz (p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ)) := (p.1.1, p.2)
  have hxz : Measurable xz := by fun_prop
  have hl := glue_left π₁ π₂
  have hr := glue_right π₁ π₂ (h₁'.trans h₂.symm)
  have hfst : (γ.map xz).fst = μ := by
    rw [Measure.fst, Measure.map_map measurable_fst hxz, ← h₁, Measure.fst, ← hl,
      Measure.map_map measurable_fst measurable_fst]
    rfl
  have hsnd : (γ.map xz).snd = ν := by
    rw [Measure.snd, Measure.map_map measurable_snd hxz, ← h₂', Measure.snd, ← hr,
      Measure.map_map measurable_snd (by fun_prop)]
    rfl
  let d₁ (p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ)) : ℝ≥0∞ := rowDistance p.1.1 p.1.2
  let d₂ (p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ)) : ℝ≥0∞ := rowDistance p.1.2 p.2
  have hd₁ : (∫⁻ p, d₁ p ^ q ∂γ) = ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π₁ := by
    conv_rhs => rw [← hl, lintegral_map hd measurable_fst]
  have hd₂ : (∫⁻ p, d₂ p ^ q ∂γ) = ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π₂ := by
    conv_rhs => rw [← hr, lintegral_map hd (by fun_prop)]
  have htri (p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ)) : rowDistance (xz p).1 (xz p).2 ≤ d₁ p + d₂ p :=
    edist_triangle _ _ _
  have hcost : cost (γ.map xz) ≤ (∫⁻ p, (d₁ + d₂) p ^ q ∂γ) ^ (1 / q) := by
    simp only [cost]
    rw [lintegral_map hd hxz]
    exact ENNReal.rpow_le_rpow (lintegral_mono fun p => ENNReal.rpow_le_rpow (htri p) hq₀.le) (by positivity)
  have hm₁ : Measurable d₁ := Measurable.comp (g := fun z : (Fin j → ℝ) × (Fin j → ℝ) => rowDistance z.1 z.2)
    (f := fun p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ) => p.1) measurable_rowDistance measurable_fst
  have hm₂ : Measurable d₂ := Measurable.comp (g := fun z : (Fin j → ℝ) × (Fin j → ℝ) => rowDistance z.1 z.2)
    (f := fun p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ) => (p.1.2, p.2)) measurable_rowDistance (by fun_prop)
  have hmink := ENNReal.lintegral_Lp_add_le (μ := γ) hm₁.aemeasurable hm₂.aemeasurable hq
  rw [hd₁, hd₂] at hmink
  exact (iInf_le_of_le (γ.map xz) (iInf_le_of_le hfst (iInf_le _ hsnd))).trans (hcost.trans hmink)

/-- The triangle inequality for TP4b's tensor W_q, q ≥ 1. -/
theorem tensorWasserstein_triangle {n k : ℕ} {q : ℝ} (hq : 1 ≤ q) (μ ρ ν : Measure (Rows n k))
    [IsProbabilityMeasure ρ] :
    tensorWasserstein q μ ν ≤ tensorWasserstein q μ ρ + tensorWasserstein q ρ ν :=
  wasserstein_triangle hq _ _ _

end TensorEngine.Programs.OuterNG
