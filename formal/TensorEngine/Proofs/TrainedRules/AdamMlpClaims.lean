/- The part of `Proofs/TrainedRules/AdamMlp.lean` with the results that use proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.ActionsTrained
import TensorEngine.Proofs.TrainedRules.AdamMlp
import TensorEngine.Proofs.UpdateActions.AdamClaims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Base

variable {m nn : ℝ → ℕ}

/-- **A trained layer's actions from Adam's executed step**, no independence: the field `ActionsHyp` with the
    update gains `[fi]` (the model's gains for the sign structure with one position, and for the aligned one). -/
theorem actionsHyp_of_adam_layer {L : LinLayer Ω m nn} {X : ∀ N, Ω N → Fin (nn N) → ℝ}
    {DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ} {σ k fi fo μ gr : Exp} {E : ∀ N, Set (Ω N)}
    (hb : TBase L A r X DX σ k fi fo)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0) (hAd : AdamLayer L A r μ gr) :
    ActionsHyp L A r X DX μ gr [fi] := by
  obtain ⟨b1, b2, ε, g, t, η, ηm, hb1, hb12, hb2, hε, ht, hη, hΔ, hG, hΔm, hGm, hmu, hgr⟩ := hAd
  exact actionsHyp_of_zeroInit L X DX
    (Actions.actions_of_adam (zeroInit L) X DX hb.hm hb.hnn hb.hX2 hb.hD2 (zeroInit_memLp L)
      (zeroInit_indep L DX) hΔm hGm hb1 hb12 hb2 hε g t ht η ηm hη hΔ hG hmu hgr (upperSum_sq_fanin hb.hn))
    (msInt_init_of_event L E DX hb.hm hb.hnn hb.hD2 hb.hW2 hop hDz)

end Base

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

end Mlp2

end TensorEngine.Rules.Trained
