/-
Copyright (c) 2026 Tensor Engine authors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tensor Engine authors
-/
import Mathlib.Topology.CompactOpen

/-!
# Functional random-readout composition

This file proves the deterministic continuous-mapping core of the composition theorem.  Its probabilistic
consequences are proved in `CompositionProb`.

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

/-- Finite causal substitution preserves compact-open convergence. -/
theorem tendsto_causalExecution {ι : Type*} {l : Filter ι}
    (T : ι → ℕ → C(H × V, V)) (Tlim : ℕ → C(H × V, V))
    (Z₀ : ι → C(H, V)) (Zlim : C(H, V))
    (hT : ∀ r, Tendsto (fun i ↦ T i r) l (𝓝 (Tlim r)))
    (hZ₀ : Tendsto Z₀ l (𝓝 Zlim)) (r : ℕ) :
    Tendsto (fun i ↦ causalExecution (T i) (Z₀ i) r) l
      (𝓝 (causalExecution Tlim Zlim r)) := by
  induction r with
  | zero => exact hZ₀
  | succ r ihr =>
      exact continuous_evaluateAlong.continuousAt.tendsto.comp ((hT r).prodMk_nhds ihr)

end TensorEngine.Readouts
