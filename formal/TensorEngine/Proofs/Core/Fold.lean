/- Structural certificates on the actual Valued DAG. No denotation of Fold or Cat is
   assumed. In particular these are not proofs of transport, accumulation or Euler. -/
import TensorEngine.Core.Fold

namespace TensorEngine.Core.Fold

open Term

/-- Only broadcasts and singleton removals may intervene before the named input. -/
inductive Port (t : Valued) : Nat → Nat → Prop where
  | input : t.nd n = .input i ls → Port t n i
  | move : t.nd n = .move ls [e] → view t ls e → Port t e.1 i → Port t n i

theorem port_sound {t : Valued} {fuel n i} (h : port t fuel n = some i) : Port t n i := by
  induction fuel generalizing n with
  | zero => contradiction
  | succ fuel ih =>
    rw [port] at h
    split at h
    · cases h
      exact .input (by assumption)
    · split at h <;> try contradiction
      exact .move (by assumption) (by assumption) (ih h)
    · contradiction

/-- Exact operand edges, including the node identity at both occurrences of state.
    The four lists are law subjects, write coefficients, composed inputs and imposed-scale ports. -/
inductive Split (t : Valued) (copies : List Nat) (s n i : Nat) :
    String → List Nat → List Nat → List Nat → List Nat → Prop where
  | replacement : t.labelsOf n = t.labelsOf s → Port t n b → Split t copies s n i "replace" [b] [] [] []
  | history : t.nd n = .move ys edges → appended t ys edges = some (s,v) → Port t v b →
    Split t copies s n i "append" [b] [] [] []
  | additive : t.nd n = .co (t.labelsOf s) "add" [s,w] → t.nd w = .co ws "mul" [v,f] →
    t.labelsOf v = t.labelsOf s → factor t f → Port t v b →
    Split t copies s n i "add" [b] [] [] []
  | projected : t.nd n = .co (t.labelsOf s) "mul" [h,inv] → t.nd h = .co (t.labelsOf s) "add" [s,w] →
    t.nd w = .co ws "mul" [k,d] → t.nd k = .co ks "mul" [f,p] → t.nd d = .co ds "sub" [v,s] →
    t.labelsOf v = t.labelsOf s → factor t f → gain t s p → radial t h inv (features t s) → Port t v b →
    Split t copies s n i "add" [i,b] [] [] [b]
  | mixed : t.nd n = .co ls "add" [a,w] → t.nd a = .ein ls [s,m] → t.nd w = .co ws "mul" [f,v] →
    t.nd v = .co vs "mul" [c,b] → factor t f → transport t copies ls s m c b →
    Port t m j → Port t c k → Port t b l → Split t copies s n i "add" [l] [k] [j] []

set_option maxHeartbeats 800000 in
theorem read_sound {t : Valued} {copies s n w} (i : Nat) (h : read t copies s n = some w) :
    Split t copies s n i w.mode (w.subjects i) w.coefficients w.deferred w.scaled := by
  unfold read at h
  simp only [Option.bind_eq_bind, Option.bind, Option.map_eq_map, Option.map, Option.pure_def] at h
  repeat' first | contradiction | split at h | dsimp only at h
  all_goals
    cases h
    simp only [Bool.and_eq_true, beq_iff_eq] at *
  · rename_i same shape
    obtain ⟨⟨rfl, _⟩, _⟩ := shape
    subst_vars
    exact .additive (by assumption) (by assumption) (by assumption) (by assumption) (port_sound (by assumption))
  · rename_i shape
    obtain ⟨⟨⟨rfl, rfl⟩, _⟩, _⟩ := shape
    exact .mixed (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
      (by assumption) (port_sound (by assumption)) (port_sound (by assumption)) (port_sound (by assumption))
  · rename_i shape
    obtain ⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩ := shape
    subst_vars
    exact .projected (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
      (by assumption) (by assumption) (by assumption) (by assumption) (port_sound (by assumption))
  · subst_vars
    exact .history (by assumption) (by assumption) (port_sound (by assumption))
  · rename_i hm _ _ _ _ hp he
    exact .replacement (by rw [Valued.labelsOf, hm]; exact he) (port_sound hp)
  · rename_i hn he
    exact .replacement (by rw [Valued.labelsOf, hn]; exact he) (.input hn)

theorem decide_sound {t : Valued} {copies i w} (h : decide t copies = some (i,w)) :
    ∃ ls step state, t.nd t.term.root = .fold ls step state ∧ Port t state i ∧
      (w.ports i).Nodup ∧ Split t copies state step i w.mode (w.subjects i) w.coefficients w.deferred w.scaled := by
  unfold decide at h
  simp only [Option.bind_eq_bind, Option.bind] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  dsimp only at h
  split at h <;> try contradiction
  dsimp only at h
  split at h <;> try contradiction
  cases h
  exact ⟨_, _, _, by assumption, port_sound (by assumption), by assumption, read_sound _ (by assumption)⟩

theorem history_sound {t : Valued} {s : Nat} {rest : List Nat} (h : history t = some (s,rest)) :
    ∃ ls weights values axis, t.nd t.term.root = .ein ls [weights,values] ∧
      t.summed ls [weights,values] = [axis] ∧
      (labelOf t.term axis).sort == Kind.entries ∧ scores t axis weights values = true ∧
      ((∃ ys, t.nd values = .input s ys) ∧ rest = [] ∨
       ∃ ys edges a b xs vs j, t.nd values = .move ys edges ∧ appended t ys edges = some (a,b) ∧
         t.nd a = .input s xs ∧ t.nd b = .input j vs ∧ rest = [j]) := by
  unfold history at h
  simp only [Option.bind_eq_bind, Option.bind, Option.pure_def] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  rename_i hroot _ _ hsum hscore
  have ⟨entry, keys⟩ := Bool.and_eq_true_iff.mp hscore
  refine ⟨_, _, _, _, hroot, hsum, entry, keys, ?_⟩
  split at h
  · cases h
    exact .inl ⟨⟨_, by assumption⟩, rfl⟩
  · split at h <;> try contradiction
    dsimp only at h
    split at h <;> try contradiction
    split at h <;> try contradiction
    cases h
    exact .inr ⟨_, _, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption, rfl⟩
  · contradiction

end TensorEngine.Core.Fold
