/-
Copyright (c) 2026 Tensor Engine authors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tensor Engine authors
-/
import TensorEngine.Proofs.Readouts.Composition
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution

/-!
# Probabilistic functional random-readout composition

The coupled theorem uses the compact-open metrics: on compact `H` the execution metric is uniform
convergence, and the field metric is local uniform convergence.  The abstract hypotheses do not
imply separability of these spaces, so the in-law result below isolates the Slutsky step under the
standard second-countability assumptions rather than silently adding them to the coupled theorem.
-/

namespace TensorEngine.Readouts

open Filter Topology MeasureTheory

set_option maxHeartbeats 800000

variable {Ω H V : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- A continuous map preserves convergence in probability. -/
theorem tendstoInMeasure_continuous {E F : Type*} [PseudoEMetricSpace E] [PseudoEMetricSpace F]
    [IsFiniteMeasure μ] {X : ℕ → Ω → E} {Y : Ω → E}
    (hXm : ∀ n, AEStronglyMeasurable (X n) μ) (hX : TendstoInMeasure μ X atTop Y)
    (g : E → F) (hg : Continuous g)
    (hgm : ∀ n, AEStronglyMeasurable (fun ω ↦ g (X n ω)) μ) :
    TendstoInMeasure μ (fun n ω ↦ g (X n ω)) atTop (fun ω ↦ g (Y ω)) := by
  rw [exists_seq_tendstoInMeasure_atTop_iff hgm]
  intro ns hns
  obtain ⟨ms, hms, hlim⟩ := (exists_seq_tendstoInMeasure_atTop_iff hXm).mp hX ns hns
  refine ⟨ms, hms, ?_⟩
  filter_upwards [hlim] with ω hω
  exact hg.continuousAt.tendsto.comp hω

/-- Two convergences in probability give convergence of the coupled pair. -/
theorem TendstoInMeasure.prodMk {E F : Type*} [PseudoEMetricSpace E] [PseudoEMetricSpace F]
    [IsFiniteMeasure μ] {X : ℕ → Ω → E} {Y : ℕ → Ω → F} {x : Ω → E} {y : Ω → F}
    (hXm : ∀ n, AEStronglyMeasurable (X n) μ) (hYm : ∀ n, AEStronglyMeasurable (Y n) μ)
    (hpm : ∀ n, AEStronglyMeasurable (fun ω ↦ (X n ω, Y n ω)) μ)
    (hX : TendstoInMeasure μ X atTop x) (hY : TendstoInMeasure μ Y atTop y) :
    TendstoInMeasure μ (fun n ω ↦ (X n ω, Y n ω)) atTop (fun ω ↦ (x ω, y ω)) := by
  rw [exists_seq_tendstoInMeasure_atTop_iff hpm]
  intro ns hns
  obtain ⟨ms, hms, hxl⟩ := (exists_seq_tendstoInMeasure_atTop_iff hXm).mp hX ns hns
  obtain ⟨ks, hks, hyl⟩ :=
    (exists_seq_tendstoInMeasure_atTop_iff hYm).mp hY (ns ∘ ms) (hns.comp hms)
  refine ⟨ms ∘ ks, hms.comp hks, ?_⟩
  filter_upwards [hxl, hyl] with ω hx hy
  exact (hx.comp hks.tendsto_atTop).prodMk_nhds hy

variable [TopologicalSpace H] [TopologicalSpace V]
variable [LocallyCompactSpace H] [LocallyCompactSpace V]
variable [TopologicalSpace.PseudoMetrizableSpace C(H × V, V)]
variable [TopologicalSpace.PseudoMetrizableSpace C(H, V)] [IsFiniteMeasure μ]

noncomputable section

local instance : PseudoMetricSpace C(H × V, V) :=
  TopologicalSpace.pseudoMetrizableSpacePseudoMetric C(H × V, V)
local instance : PseudoMetricSpace C(H, V) :=
  TopologicalSpace.pseudoMetrizableSpacePseudoMetric C(H, V)

/-- Coupled local-uniform field convergence propagates through a finite causal execution. -/
theorem tendstoInMeasure_causalExecution
    (T : ℕ → Ω → ℕ → C(H × V, V)) (Tl : Ω → ℕ → C(H × V, V))
    (Z₀ : ℕ → Ω → C(H, V)) (Zl : Ω → C(H, V))
    (hZm : ∀ r n, AEStronglyMeasurable (fun ω ↦ causalExecution (T n ω) (Z₀ n ω) r) μ)
    (hp : ∀ r, TendstoInMeasure μ
      (fun n ω ↦ (T n ω r, causalExecution (T n ω) (Z₀ n ω) r)) atTop
      (fun ω ↦ (Tl ω r, causalExecution (Tl ω) (Zl ω) r)))
    (hpm : ∀ r n, AEStronglyMeasurable
      (fun ω ↦ (T n ω r, causalExecution (T n ω) (Z₀ n ω) r)) μ)
    (hZ₀ : TendstoInMeasure μ Z₀ atTop Zl) (r : ℕ) :
    TendstoInMeasure μ (fun n ω ↦ causalExecution (T n ω) (Z₀ n ω) r) atTop
      (fun ω ↦ causalExecution (Tl ω) (Zl ω) r) := by
  induction r with
  | zero => exact hZ₀
  | succ r ihr =>
      exact tendstoInMeasure_continuous (fun n ↦ hpm r n) (hp r)
        (fun p ↦ evaluateAlong p.1 p.2) continuous_evaluateAlong (hZm (r + 1))

/-- Slutsky supplies the continuous deterministic-error step needed for the in-law version. -/
theorem slutzky_continuous_readout {E E' F : Type*} [MeasurableSpace E]
    [SeminormedAddCommGroup E] [SecondCountableTopology E] [BorelSpace E]
    [MeasurableSpace E'] [SeminormedAddCommGroup E'] [SecondCountableTopology E'] [BorelSpace E']
    [TopologicalSpace F] [MeasurableSpace F] [BorelSpace F]
    [IsProbabilityMeasure μ]
    {Ω' : Type*} [MeasurableSpace Ω'] {μ' : Measure Ω'} [IsProbabilityMeasure μ']
    {X : ℕ → Ω → E} {Y : ℕ → Ω → E'} {Z : Ω' → E} {c : E'}
    (hX : TendstoInDistribution X atTop Z (fun _ ↦ μ) μ')
    (hY : TendstoInMeasure μ Y atTop (fun _ ↦ c))
    (hYm : ∀ n, AEMeasurable (Y n) μ) {g : E × E' → F} (hg : Continuous g) :
    TendstoInDistribution (fun n ω ↦ g (X n ω, Y n ω)) atTop
      (fun ω ↦ g (Z ω, c)) (fun _ ↦ μ) μ' := by
  exact hX.continuous_comp_prodMk_of_tendstoInMeasure_const hg hY hYm

/-- The perturbation in a genuinely varying affine field vanishes locally uniformly. -/
theorem affine_perturbation_witness (e : ℝ) :
    Tendsto (fun n : ℕ ↦ e / (n + 1)) atTop (𝓝 0) := by
  apply tendsto_const_nhds.div_atTop
  exact tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop

end

end TensorEngine.Readouts
