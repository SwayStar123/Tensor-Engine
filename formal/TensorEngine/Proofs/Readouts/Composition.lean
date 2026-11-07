import Mathlib.Topology.CompactOpen

/-!
# Functional random-readout composition

This file proves the deterministic continuous-mapping core of the composition theorem; the in-law
composition is in `CompositionLaw`.

The state `V` contains all readouts already produced.  Thus stage `r` can only inspect the state
handed to it by stages `< r`; `causalExecution` makes that ordering explicit.  Taking
`V = Fin R → ℝ` and having stage `r` replace coordinate `r` gives the encoding of scalar readouts.
-/

namespace TensorEngine.Readouts

open Filter Topology

variable {H V : Type*} [TopologicalSpace H] [TopologicalSpace V]

/-- Evaluate a readout field along a continuous state-dependent graph. -/
def evaluateAlong (A : C(H × V, V)) (Z : C(H, V)) : C(H, V) :=
  A.comp (ContinuousMap.prodMk (ContinuousMap.id H) Z)

variable [LocallyCompactSpace H] [LocallyCompactSpace V]

/-- Substitution of a continuous state into a readout field is jointly continuous. -/
theorem continuous_evaluateAlong :
    Continuous (fun p : C(H × V, V) × C(H, V) ↦ evaluateAlong p.1 p.2) := by
  unfold evaluateAlong
  have hgraph : Continuous (fun Z : C(H, V) ↦
      ContinuousMap.prodMk (ContinuousMap.id H) Z) := by
    apply ContinuousMap.continuous_of_continuous_uncurry
    exact continuous_snd.prodMk
      (continuous_eval.comp (continuous_fst.prodMk continuous_snd))
  exact ContinuousMap.continuous_comp'.comp
    ((hgraph.comp continuous_snd).prodMk continuous_fst)

/-- Execute the first `r` readout stages in their causal order. -/
def causalExecution (T : ℕ → C(H × V, V)) (Z₀ : C(H, V)) : ℕ → C(H, V)
  | 0 => Z₀
  | r + 1 => evaluateAlong (T r) (causalExecution T Z₀ r)

/-- Each causal execution depends continuously on the stage fields and the initial field. -/
theorem continuous_causalExecution (r : ℕ) :
    Continuous (fun p : (ℕ → C(H × V, V)) × C(H, V) ↦ causalExecution p.1 p.2 r) := by
  induction r with
  | zero => exact continuous_snd
  | succ r ih => exact continuous_evaluateAlong.comp (((continuous_apply r).comp continuous_fst).prodMk ih)

end TensorEngine.Readouts
