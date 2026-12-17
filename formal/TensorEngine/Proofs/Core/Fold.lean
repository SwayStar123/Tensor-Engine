/- What the engine may take from a fold reply. Structural only: the depth and capture
   claims applied to that structure retain their own hypotheses. -/
import TensorEngine.Core.Fold

namespace TensorEngine.Core.Fold

/-- Rebuild the step and account for every input occurrence. Subjects include state
    only in the subtracted endpoint, never in the imposed-scale or transport scope. -/
inductive Split : Expr → List Nat → List Nat → List Nat → List Nat → Prop where
  | replacement : Split (.input b) [b] [] [] []
  | history : Split (.append .state (.input b)) [b] [] [] []
  | additive : Split (.add .state (.mul (.input b) .factor)) [b] [] [] []
  | projected : Split (.project (.add .state (.mul (.mul .factor .param) (.sub (.input b) .state))))
      [0, b] [] [] [b]
  | mixed : Split (.add (.mix .state (.input m)) (.mul .factor (.mul (.input c) (.input b))))
      [b] [c] [m] []

theorem read_sound {e : Expr} {w : Write} (h : read e = some w) :
    Split e w.subjects w.coefficients w.deferred w.scaled := by
  unfold read at h
  split at h <;> cases h <;> constructor

/-- The state port checked here is the same DAG node cut out of the arithmetic
    (including under a projection), whether or not it occurs in the step. -/
theorem decide_sound {t : Term.Valued} {w : Write} (h : decide t = some w) :
    ∃ ls step state, t.nd t.term.root = .fold ls step state ∧
      expr t t.term.nodes.size t.term.nodes.size state = .input 0 ∧
      Split (expr t state t.term.nodes.size step) w.subjects w.coefficients w.deferred w.scaled := by
  unfold decide at h
  simp only [Option.bind_eq_bind, Option.bind] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  exact ⟨_, _, _, by assumption, by assumption, read_sound h⟩


end TensorEngine.Core.Fold
