/- The part of `Proofs/TrainedAttention/Natural.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.FinalModelClaims
import TensorEngine.Proofs.TrainedAttention.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

/-! ### the network -/

section Net

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {V H D T : ℝ → ℕ} (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N))

variable {p : Par} {Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ}
  {Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ} {Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ}

/-- **The trained attention block with Adam and Gaussian init (head_dim growing, bounded heads)**: every hypothesis of
    `attnHd_adam_trained` about the init matrices and the steps is DERIVED (`cond_of_natural`): E is any measurable
    event inside the Gaussian operator-norm event of the six init matrices and the base point's lower-bound event. -/
theorem attnHd_adam_trained_natural {A : Finset String} {r : String → ℝ} {β KS KZ KU : ℝ}
    (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T (Attn.width 1) (Attn.width (-1)))
    (hS : Struct net p) (hA : AdamNet net p) (hG : GaussInit net p Ze Zq Zk Zv Zo Zu)
    {E : ∀ N, Set (Ω N)} (hmeas : ∀ N, MeasurableSet (E N))
    (hE : ∀ N, E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N)
    (hB : BaseOnly A r p V H D T net E β KS KZ KU) (hH : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ β) :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) AttnHd.vals[i] :=
  attnHd_adam_trained hr S ⟨hB, hmeas, cond_of_natural net hS hA hG hE⟩ hH

/-- **The heads-growing block with Adam and Gaussian init**: as `attn_plain_adam_trained` with `Cond` derived
    (`cond_of_natural`); the per-head conditions `HeadSup` and the uniform score bounds M0, M1 stay HYPOTHESES (see
    `heads_concentration`). -/
theorem attn_plain_adam_trained_natural {A : Finset String} {r : String → ℝ} {β KS KZ KU : ℝ}
    (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T one one)
    (hS : Struct net p) (hA : AdamNet net p) (hG : GaussInit net p Ze Zq Zk Zv Zo Zu)
    {E : ∀ N, Set (Ω N)} (hmeas : ∀ N, MeasurableSet (E N))
    (hE : ∀ N, E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N)
    (hB : BaseOnly A r p V H D T net E β KS KZ KU)
    (hhead : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N,
      HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N (net N ω)) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Attn.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) Attn.vals[i] :=
  attn_plain_adam_trained hr S ⟨hmeas, cond_of_natural net hS hA hG hE, hhead, hB.fS, hB.fZ, hB.fU, hB.iZ, hB.iO, hB.iR,
    hB.iY, hB.hβ, hB.hKS, hB.hKZ, hB.hKU⟩ M0 M1 hM0 hM1

end Net

end TensorEngine.Rules.TrainedAttn
