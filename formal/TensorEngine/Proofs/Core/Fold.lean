/- Structural certificates on the actual Valued DAG. No denotation of Fold or Cat is
   assumed. In particular these are not proofs of transport, accumulation or Euler. -/
import TensorEngine.Core.Fold

namespace TensorEngine.Core.Fold

open Term

inductive View (t : Valued) (ls : List Nat) : Movement → Prop where
  | broadcast : ls.length = (t.labelsOf a).length + 1 → ls.filter (t.labelsOf a).contains = t.labelsOf a →
      View t ls (a, [], .copy)
  | singleton : (labelOf t.term l).extent = .lit 1 → l ∈ t.labelsOf a → ls = (t.labelsOf a).erase l →
      View t ls (a, [l], .pick 0)

theorem view_sound {t : Valued} {ls e} (h : view t ls e) : View t ls e := by
  unfold view at h
  split at h <;> try contradiction
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact .broadcast h.1 h.2
  · simp only [Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at h
    exact .singleton h.1.1 h.1.2 h.2

/-- Only broadcasts and singleton removals may intervene before the named input. -/
inductive Port (t : Valued) : Nat → Nat → Prop where
  | input : t.nd n = .input i ls → Port t n i
  | move : t.nd n = .move ls [e] → View t ls e → Port t e.1 i → Port t n i

theorem port_sound {t : Valued} {fuel n i} (h : port t fuel n = some i) : Port t n i := by
  induction fuel generalizing n with
  | zero => contradiction
  | succ fuel ih =>
    rw [port] at h
    split at h
    · cases h
      exact .input (by assumption)
    · split at h <;> try contradiction
      exact .move (by assumption) (view_sound (by assumption)) (ih h)
    · contradiction

/-- The nonzero floor is a literal on the same reduction, not a feature of some other projection. -/
def Radial (t : Valued) (x inv : Nat) (over : List Nat) : Prop :=
  over ≠ [] ∧ ∃ ls den stat eps sq q,
    t.nd inv = .co ls "rsqrt" [den] ∧ t.nd den = .co ls "add" [stat,eps] ∧
    t.nd eps = .leaf [] ∧ t.val eps = .lit q ∧ 0 < q ∧
    t.nd stat = .red ls over sq false ∧ t.val stat = .how .mean ∧
    t.nd sq = .co (t.labelsOf x) "sq" [x]

theorem radial_sound {t : Valued} {x inv over} (h : radial t x inv over) : Radial t x inv over := by
  unfold radial at h
  simp only [Id.run, pure, Pure.pure] at h
  repeat' first | contradiction | split at h | dsimp only at h
  simp [and_assoc] at h
  obtain ⟨rfl, pos, ne, rfl, eq, rfl, rfl, _⟩ := h
  subst_vars
  exact ⟨ne, _, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption, pos,
    by assumption, by assumption, by assumption⟩

/-- Only the declared source label is exchanged; the branch lacks it and the
    coefficient carries its target, not the contracted source. -/
def Transport (t : Valued) (copies ls : List Nat) (s m c b : Nat) : Prop :=
  ∃ x y, copies = [x] ∧ x ∈ t.labelsOf s ∧ y ∉ t.labelsOf s ∧
    (labelOf t.term x).sort == Kind.feature ∧ (labelOf t.term y).sort == Kind.feature ∧
    (labelOf t.term x).scale = 1 ∧ (labelOf t.term y).extent = .axis x ∧
    ls = (t.labelsOf s).map (fun l => if l = x then y else l) ∧
    t.labelsOf m = ((t.labelsOf s).filter fun l => (labelOf t.term l).sort != .feature) ++ [x,y] ∧
    t.labelsOf c = ((t.labelsOf s).filter fun l => (labelOf t.term l).sort != .feature) ++ [y] ∧
    t.labelsOf b = (t.labelsOf s).erase x

theorem transport_sound {t : Valued} {copies ls s m c b}
    (h : transport t copies ls s m c b) : Transport t copies ls s m c b := by
  unfold transport at h
  simp only [Id.run, pure, Pure.pure] at h
  repeat' first | contradiction | split at h | dsimp only at h
  rename_i x _ y fresh
  simp [and_assoc] at h
  obtain ⟨src, fixed, tgt, extent, used, out, matrix, weight, branch⟩ := h
  have absent : y ∉ t.labelsOf s := by
    have mem : y ∈ ls.filter (fun l => !(t.labelsOf s).contains l) := by
      rw [fresh]
      simp
    simpa using (List.mem_filter.mp mem).2
  exact ⟨x, y, rfl, used, absent, src, tgt, fixed, extent, out, matrix, weight, branch⟩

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
    t.labelsOf v = t.labelsOf s → factor t f → gain t s p → Radial t h inv (features t s) → Port t v b →
    Split t copies s n i "add" [i,b] [] [] [b]
  | mixed : t.nd n = .co ls "add" [a,w] → t.nd a = .ein ls [s,m] → t.nd w = .co ws "mul" [f,v] →
    t.nd v = .co vs "mul" [c,b] → factor t f → Transport t copies ls s m c b →
    Port t m j → Port t c k → Port t b l → Split t copies s n i "add" [l] [k] [j] []

set_option maxHeartbeats 800000 in
theorem read_sound {t : Valued} {copies s n w} (i : Nat) (h : read t copies s n = some w) :
    Split t copies s n i w.mode (w.subjects i) w.coefficients w.deferred w.scaled := by
  unfold read at h
  simp only [Option.bind_eq_bind, Option.bind, Option.map_eq_map, Option.map, Option.pure_def] at h
  repeat' first | contradiction | split at h | dsimp only at h
  all_goals
    cases h
    simp only [Bool.and_eq_true, beq_iff_eq, and_assoc] at *
  · rename_i same shape
    obtain ⟨_, dims, fac⟩ := shape
    subst_vars
    exact .additive (by assumption) (by assumption) dims fac (port_sound (by assumption))
  · rename_i shape
    obtain ⟨rfl, rfl, fac, axes⟩ := shape
    exact .mixed (by assumption) (by assumption) (by assumption) (by assumption) fac
      (transport_sound axes) (port_sound (by assumption)) (port_sound (by assumption)) (port_sound (by assumption))
  · rename_i shape
    obtain ⟨_, _, _, _, dims, fac, param, norm⟩ := shape
    subst_vars
    exact .projected (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
      dims fac param (radial_sound norm) (port_sound (by assumption))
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
