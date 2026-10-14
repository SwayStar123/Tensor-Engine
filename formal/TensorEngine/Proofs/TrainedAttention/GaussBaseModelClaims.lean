/- The part of `Proofs/TrainedAttention/GaussBase.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.TrainedAttention.FinalModel
import TensorEngine.Proofs.TrainedAttention.GaussBase

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-! ### pointwise bounds on E (for integrability) -/

/-- The uniform score bounds of the bounded-heads block (`score_consts` for the witness). -/
theorem score_bounds_ex : ∃ M0 M1 : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Ev N,
    (∀ hd s, |(net N ω).S hd s| ≤ M0) ∧ ∀ c hd s, |(net N ω).dS c hd s| ≤ M1 := by
  obtain ⟨M0, M1, -, -, hsc⟩ := score_consts (p := p) (V := V) (H := H) (D := D) (T := T) r_nonneg scales (Cfg.Hn : ℝ)
    (by positivity)
  refine ⟨M0, M1, fun N hN ω hω => ?_⟩
  have hC := ev_cond N hN ω hω
  exact hsc N hN (net N ω) hC (headSup_of_heads_le A r p V H D T N (Cfg.Hn : ℝ) (NW_pos N hN) (net N ω) hC (hH_le N hN))

end TensorEngine.Rules.TrainedAttn.Gw
