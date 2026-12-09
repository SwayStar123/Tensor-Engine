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
private def glue (π₁ π₂ : Measure ((Fin j → ℝ) × (Fin j → ℝ))) [IsFiniteMeasure π₂] :
    Measure (((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ)) :=
  π₁ ⊗ₘ Kernel.prodMkLeft (Fin j → ℝ) π₂.condKernel

private lemma glue_left (π₁ π₂ : Measure ((Fin j → ℝ) × (Fin j → ℝ))) [IsFiniteMeasure π₁]
    [IsFiniteMeasure π₂] : (glue π₁ π₂).map Prod.fst = π₁ :=
  Measure.fst_compProd π₁ _

/-- The glued (y, z) pair has law π₂. -/
private lemma glue_right (π₁ π₂ : Measure ((Fin j → ℝ) × (Fin j → ℝ))) [IsFiniteMeasure π₁]
    [IsFiniteMeasure π₂] (h : π₁.snd = π₂.fst) :
    (glue π₁ π₂).map (fun p => (p.1.2, p.2)) = π₂ := by
  have hg : Measurable (fun p : ((Fin j → ℝ) × (Fin j → ℝ)) × (Fin j → ℝ) => (p.1.2, p.2)) := by fun_prop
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
  sorry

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
