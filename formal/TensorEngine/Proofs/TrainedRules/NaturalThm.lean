/- The natural trained theorems: Gaussian init, any network whose layers' steps are Adam's (resp. Muon's) executed
   directions of arbitrary gradients. The only hypotheses left are the base point's forward claims, the sizes and
   scales, integrability, and the shape of the trajectories: no gradient independence, no assumed actions. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

theorem measurableSet_mlp2Event (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ)
    (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ) (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (h1 : ∀ N i j, Measurable (Z1 N i j)) (h2 : ∀ N i j, Measurable (Z2 N i j))
    (h3 : ∀ N i j, Measurable (Z3 N i j)) (N : ℝ) : MeasurableSet (Mlp2Event Z1 Z2 Z3 N) :=
  ((measurableSet_gaussEv Z1 h1 N).inter (measurableSet_gaussEv Z2 h2 N)).inter (measurableSet_gaussEv Z3 h3 N)

/-- **The trained Gaussian MLP with Adam, natural form.** M is any network whose three matrices' steps and grown
    parts are Adam's executed directions (`Mlp2Adam`: arbitrary gradient sequences, learning rates of the model's
    scales), with Gaussian init matrices (measurable standard Gaussian Z_l, independent entries). If the truncation of
    M to the operator-norm event satisfies the base-point hypotheses `Mlp2TBase` (forward claims, sizes, scales,
    integrability: nothing about the update), then the engine's exponents bound the truncated network, which equals
    M on the event (probability >= 1 - the three tails). -/
theorem mlp2_relu_adam_trained_natural (hr : ∀ a, 0 ≤ r a) (M : Mlp2Net Ω d0 n1 n2 n3)
    (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ) (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ)
    (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (hm1 : ∀ N i j, Measurable (Z1 N i j)) (hm2 : ∀ N i j, Measurable (Z2 N i j))
    (hm3 : ∀ N i j, Measurable (Z3 N i j))
    (hind1 : ∀ N, iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2))
    (hlaw1 : ∀ N i j, HasLaw (Z1 N i j) (gaussianReal 0 1))
    (hind2 : ∀ N, iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2))
    (hlaw2 : ∀ N i j, HasLaw (Z2 N i j) (gaussianReal 0 1))
    (hind3 : ∀ N, iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2))
    (hlaw3 : ∀ N i j, HasLaw (Z3 N i j) (gaussianReal 0 1)) (hg : Mlp2IsGauss M Z1 Z2 Z3)
    (hAd : Mlp2Adam M A r)
    (hM : Mlp2TBase (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) A r) :
    (∀ i (hi : i < Mlp2.vals.length), ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) M).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Ω N), ω ∈ Mlp2Event Z1 Z2 Z3 N → Mlp2Agree M (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) := by
  have hE := measurableSet_mlp2Event Z1 Z2 Z3 hm1 hm2 hm3
  have hAd' : Mlp2Adam (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) A r :=
    ⟨adamLayer_trLayer _ hE hAd.1, adamLayer_trLayer _ hE hAd.2.1, adamLayer_trLayer _ hE hAd.2.2⟩
  exact ⟨mlp2_relu_adam_trained_adam hr (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M)
      (mlp2Hop_of_gauss (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) Z1 Z2 Z3 hg) hM
      (fun N ω hω => mlp2Trunc_vanish _ M N ω hω) hAd',
    fun N ω hω => mlp2Trunc_agree _ M N ω hω,
    measure_mlp2Event_compl Z1 Z2 Z3 hind1 hlaw1 hind2 hlaw2 hind3 hlaw3⟩

/-- **The same for Muon** (plain Muon, `MlpMuon.ops`): no gradient independence, no assumed actions. -/
theorem mlp2_relu_muon_trained_natural (hr : ∀ a, 0 ≤ r a) (M : Mlp2Net Ω d0 n1 n2 n3)
    (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ) (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ)
    (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (hm1 : ∀ N i j, Measurable (Z1 N i j)) (hm2 : ∀ N i j, Measurable (Z2 N i j))
    (hm3 : ∀ N i j, Measurable (Z3 N i j))
    (hind1 : ∀ N, iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2))
    (hlaw1 : ∀ N i j, HasLaw (Z1 N i j) (gaussianReal 0 1))
    (hind2 : ∀ N, iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2))
    (hlaw2 : ∀ N i j, HasLaw (Z2 N i j) (gaussianReal 0 1))
    (hind3 : ∀ N, iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2))
    (hlaw3 : ∀ N i j, HasLaw (Z3 N i j) (gaussianReal 0 1)) (hg : Mlp2IsGauss M Z1 Z2 Z3)
    (hMu : Mlp2Muon M A r)
    (hM : Mlp2TBase (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) A r) :
    (∀ i (hi : i < Mlp2.vals.length), ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) M).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Ω N), ω ∈ Mlp2Event Z1 Z2 Z3 N → Mlp2Agree M (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) := by
  have hE := measurableSet_mlp2Event Z1 Z2 Z3 hm1 hm2 hm3
  have hMu' : Mlp2Muon (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) A r :=
    ⟨muonLayer_trLayer _ hE hMu.1, muonLayer_trLayer _ hE hMu.2.1, muonLayer_trLayer _ hE hMu.2.2⟩
  exact ⟨mlp2_relu_muon_trained hr (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M)
      (mlp2Hop_of_gauss (mlp2Trunc (Mlp2Event Z1 Z2 Z3) M) Z1 Z2 Z3 hg) hM
      (fun N ω hω => mlp2Trunc_vanish _ M N ω hω) hMu',
    fun N ω hω => mlp2Trunc_agree _ M N ω hω,
    measure_mlp2Event_compl Z1 Z2 Z3 hind1 hlaw1 hind2 hlaw2 hind3 hlaw3⟩

end Mlp2

end TensorEngine.Rules.Trained
