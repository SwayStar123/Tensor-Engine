/- What the engine may take from a fold reply. Structural only: the depth and capture
   claims applied to that structure retain their own hypotheses. -/
import TensorEngine.Core.Fold

namespace TensorEngine.Core.Fold

/-- Rebuild the step and account for every input occurrence. Subjects include state
    only in the subtracted endpoint, never in the imposed-scale or transport scope. -/
inductive Split : String → Expr → List Nat → List Nat → List Nat → List Nat → Prop where
  | replacement : Split "replace" (.input b) [b] [] [] []
  | history : Split "append" (.append .state (.input b)) [b] [] [] []
  | additive : Split "add" (.add .state (.mul (.input b) .factor)) [b] [] [] []
  | projected : Split "add" (.project (.add .state (.mul (.mul .factor .param) (.sub (.input b) .state))))
      [0, b] [] [] [b]
  | mixed : Split "add" (.add (.mix .state (.input m)) (.mul .factor (.mul (.input c) (.input b))))
      [b] [c] [m] []

theorem read_sound {e : Expr} {w : Write} (h : read e = some w) :
    Split w.mode e w.subjects w.coefficients w.deferred w.scaled := by
  unfold read at h
  split at h <;> cases h <;> constructor

/-- The state port checked here is the same DAG node cut out of the arithmetic
    (including under a projection), whether or not it occurs in the step. -/
theorem decide_sound {t : Term.Valued} {w : Write} (h : decide t = some w) :
    ∃ ls step state, t.nd t.term.root = .fold ls step state ∧
      expr t t.term.nodes.size t.term.nodes.size state = .input 0 ∧
      w.ports.Nodup ∧
      Split w.mode (expr t state t.term.nodes.size step) w.subjects w.coefficients w.deferred w.scaled := by
  unfold decide at h
  simp only [Option.bind_eq_bind, Option.bind] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  dsimp only at h
  split at h <;> try contradiction
  cases h
  exact ⟨_, _, _, by assumption, by assumption, by assumption, read_sound (by assumption)⟩

/-- The state-direction claim may only remove the history input of an entry
    mixture, and (given graph identity) its extra entry, never a coefficient. -/
theorem history_sound {t : Term.Valued} {s : Nat} {rest : List Nat} (h : history t = some (s, rest)) :
    ∃ ls weights values axis, t.nd t.term.root = .ein ls [weights, values] ∧
      t.summed ls [weights, values] = [axis] ∧
      (Term.labelOf t.term axis).sort == Term.Kind.entries ∧ scores t axis weights values = true ∧
      (let v := expr t t.term.nodes.size t.term.nodes.size values
       (v = .input s ∧ rest = []) ∨ ∃ i, v = .append (.input s) (.input i) ∧ rest = [i]) := by
  unfold history at h
  simp only [Option.bind_eq_bind, Option.bind] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  rename_i hroot _ _ hsum hscore
  have ⟨entry, keys⟩ := Bool.and_eq_true_iff.mp hscore
  refine ⟨_, _, _, _, hroot, hsum, entry, keys, ?_⟩
  split at h <;> cases h
  · exact .inl ⟨by assumption, rfl⟩
  · rename_i eq
    exact .inr ⟨_, eq, rfl⟩

end TensorEngine.Core.Fold
