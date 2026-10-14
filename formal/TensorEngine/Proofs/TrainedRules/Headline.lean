/- The trained 2-hidden-layer ReLU MLP + Adam with Gaussian init: the engine's exponents bound the network's own
   changes on the operator-norm event (probability 1 - O((9 e^-8)^width)), for any training history. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Gauss
import TensorEngine.Proofs.TrainedRules.Mlp2Thm
import TensorEngine.Proofs.TrainedRules.Trunc

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- The complement of the three-matrix event has probability at most the sum of the three tails. -/
theorem measure_mlp2Event_compl (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ)
    (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ) (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (hind1 : ∀ N, iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2))
    (hlaw1 : ∀ N i j, HasLaw (Z1 N i j) (gaussianReal 0 1))
    (hind2 : ∀ N, iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2))
    (hlaw2 : ∀ N i j, HasLaw (Z2 N i j) (gaussianReal 0 1))
    (hind3 : ∀ N, iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2))
    (hlaw3 : ∀ N i j, HasLaw (Z3 N i j) (gaussianReal 0 1)) (N : ℝ) :
    volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N)) := by
  have h1 := measure_gaussEv_compl Z1 hind1 hlaw1 N
  have h2 := measure_gaussEv_compl Z2 hind2 hlaw2 N
  have h3 := measure_gaussEv_compl Z3 hind3 hlaw3 N
  have hsub : (Mlp2Event Z1 Z2 Z3 N)ᶜ ⊆ ((GaussEv Z1 N)ᶜ ∪ (GaussEv Z2 N)ᶜ) ∪ (GaussEv Z3 N)ᶜ := by
    intro ω hω
    simp only [Mlp2Event, Set.mem_compl_iff, Set.mem_inter_iff, not_and_or] at hω
    simp only [Set.mem_union, Set.mem_compl_iff]
    tauto
  calc volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ volume (((GaussEv Z1 N)ᶜ ∪ (GaussEv Z2 N)ᶜ) ∪ (GaussEv Z3 N)ᶜ) :=
        measure_mono hsub
    _ ≤ volume ((GaussEv Z1 N)ᶜ ∪ (GaussEv Z2 N)ᶜ) + volume (GaussEv Z3 N)ᶜ := measure_union_le _ _
    _ ≤ volume (GaussEv Z1 N)ᶜ + volume (GaussEv Z2 N)ᶜ + volume (GaussEv Z3 N)ᶜ :=
        add_le_add_left (measure_union_le _ _) _
    _ ≤ _ := by
        refine add_le_add (add_le_add ?_ ?_) ?_
        · simpa [add_comm] using h1
        · simpa [add_comm] using h2
        · simpa [add_comm] using h3

/-- **The trained Gaussian MLP.** With Gaussian init matrices W0 = sd Z (independent standard Gaussian entries), the
    truncation of any network M of the shape to the event E (all three operator-norm bounds) satisfies the engine's
    exponents (`Mlp2.vals`), given `Mlp2TClaims`; on E the truncated network's changes ARE M's (`Mlp2Agree`), and
    E fails with probability at most the sum of the three tails (9 e^-8)^(n+m). -/
theorem mlp2_relu_adam_trained_gaussian (hr : ∀ a, 0 ≤ r a) (M : Mlp2Net Ω d0 n1 n2 n3)
    (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ) (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ)
    (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (hind1 : ∀ N, iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2))
    (hlaw1 : ∀ N i j, HasLaw (Z1 N i j) (gaussianReal 0 1))
    (hind2 : ∀ N, iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2))
    (hlaw2 : ∀ N i j, HasLaw (Z2 N i j) (gaussianReal 0 1))
    (hind3 : ∀ N, iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2))
    (hlaw3 : ∀ N i j, HasLaw (Z3 N i j) (gaussianReal 0 1)) (hg : Mlp2IsGauss M Z1 Z2 Z3)
    (hM : Mlp2TClaims (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) A r (Mlp2Event Z1 Z2 Z3)) :
    (∀ i (hi : i < Mlp2.vals.length), ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) M).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Ω N), ω ∈ Mlp2Event Z1 Z2 Z3 N → Mlp2Agree M (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  ⟨mlp2_relu_adam_trained hr (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M)
      (mlp2Hop_of_gauss (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) Z1 Z2 Z3 hg) hM,
    fun N ω hω => mlp2Trunc_agree _ M N ω hω,
    measure_mlp2Event_compl Z1 Z2 Z3 hind1 hlaw1 hind2 hlaw2 hind3 hlaw3⟩

end Mlp2

end TensorEngine.Rules.Trained
