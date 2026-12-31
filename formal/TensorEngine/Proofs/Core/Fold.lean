/- Structural certificates on the actual Valued DAG. No denotation of Fold or Cat is
   assumed. In particular these are not proofs of transport, accumulation or Euler. -/
import TensorEngine.Core.Fold

namespace TensorEngine.Core.Fold

open Term

inductive View (t : Diagram) (ls : List Nat) : Movement → Prop where
  | broadcast : ls.length = (t.labelsOf a).length + 1 → ls.filter (t.labelsOf a).contains = t.labelsOf a →
      View t ls (a, [], .copy)
  | singleton : (labelOf t.term l).extent = .lit 1 → l ∈ t.labelsOf a → ls = (t.labelsOf a).erase l →
      View t ls (a, [l], .pick 0)

theorem view_sound {t : Diagram} {ls e} (h : view t ls e) : View t ls e := by
  unfold view at h
  split at h <;> try contradiction
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact .broadcast h.1 h.2
  · simp only [Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at h
    exact .singleton h.1.1 h.1.2 h.2

/-- Only broadcasts and singleton removals may intervene before the named input. -/
inductive Port (t : Diagram) : Nat → Nat → Prop where
  | input : t.nd n = .input i ls → Port t n i
  | move : t.nd n = .move ls [e] → View t ls e → Port t e.1 i → Port t n i

theorem port_sound {t : Diagram} {fuel n i} (h : port t fuel n = some i) : Port t n i := by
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
def Radial (t : Diagram) (x inv : Nat) (over : List Nat) : Prop :=
  over ≠ [] ∧ ∃ ls den stat eps sq q,
    t.nd inv = .co ls "rsqrt" [den] ∧ t.nd den = .co ls "add" [stat,eps] ∧
    t.nd eps = .leaf [] ∧ t.val eps = .lit q ∧ 0 < q ∧
    t.nd stat = .red ls over sq false ∧ t.val stat = .how .mean ∧
    t.nd sq = .co (t.labelsOf x) "sq" [x] ∧ ls = (t.labelsOf x).filter (fun l => !over.contains l)

theorem radial_sound {t : Diagram} {x inv over} (h : radial t x inv over) : Radial t x inv over := by
  unfold radial at h
  simp only [Id.run, pure, Pure.pure] at h
  repeat' first | contradiction | split at h | dsimp only at h
  simp [and_assoc] at h
  obtain ⟨rfl, pos, ne, rfl, eq, rfl, rfl, rfl⟩ := h
  subst_vars
  exact ⟨ne, _, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption, pos,
    by assumption, by assumption, by assumption, by simp⟩

/-- Only the declared source label is exchanged; the branch lacks it and the
    coefficient carries its target, not the contracted source. -/
def Transport (t : Diagram) (copies ls : List Nat) (s m c b : Nat) : Prop :=
  ∃ x y, copies = [x] ∧ x ∈ t.labelsOf s ∧ y ∉ t.labelsOf s ∧
    (labelOf t.term x).sort == Kind.feature ∧ (labelOf t.term y).sort == Kind.feature ∧
    (labelOf t.term x).scale = 1 ∧ (labelOf t.term y).extent = .axis x ∧
    ls = (t.labelsOf s).map (fun l => if l = x then y else l) ∧
    t.labelsOf m = ((t.labelsOf s).filter fun l => (labelOf t.term l).sort != .feature) ++ [x,y] ∧
    t.labelsOf c = ((t.labelsOf s).filter fun l => (labelOf t.term l).sort != .feature) ++ [y] ∧
    t.labelsOf b = (t.labelsOf s).erase x

theorem transport_sound {t : Diagram} {copies ls s m c b}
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

/-- The extra source occupies one entry on the actual concatenation axis.
    This checks the executed broadcast, not just its advertised label extent. -/
def Append (t : Diagram) (ls : List Nat) (edges : List Movement) (s v l : Nat) : Prop :=
  ∃ x b y bs, edges = [(s,[x],.part l 0 [x,y]),(b,[y],.part l 1 [x,y])] ∧
    t.nd b = .move bs [(v,[],.copy)] ∧ t.bc b = some (y,.lit 1) ∧
    (labelOf t.term y).extent = .lit 1 ∧ t.labelsOf v = ls.erase l ∧
    t.labelsOf s = ls.map (fun k => if k = l then x else k) ∧
    bs = ls.map (fun k => if k = l then y else k)

theorem appended_sound {t : Diagram} {ls edges s v l}
    (h : appended t ls edges = some (s,v,l)) : Append t ls edges s v l := by
  unfold appended at h
  simp only [Option.bind_eq_bind, Option.bind, Option.pure_def, guard] at h
  repeat' first | contradiction | split at h | dsimp only at h
  cases h
  rename_i checked
  split at checked <;> try contradiction
  rename_i ok
  simp [and_assoc] at ok
  obtain ⟨bc, same, xs, ys, _, _, _, _, one, left, right, value⟩ := ok
  subst_vars
  exact ⟨_, _, _, _, rfl, by assumption, bc, one, value, left, rfl⟩

/-- Exact operand edges, including the node identity at both occurrences of state.
    The four lists are law subjects, write coefficients, composed inputs and imposed-scale ports. -/
inductive Split (t : Diagram) (copies : List Nat) (s n i : Nat) :
    String → List Nat → List Nat → List Nat → List Nat → Prop where
  | replacement : t.labelsOf n = t.labelsOf s → Port t n b → Split t copies s n i "replace" [b] [] [] []
  | history : t.nd n = .move ys edges → Append t ys edges s v l → Port t v b →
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
    t.nd m = .input j ms → Port t c k → Port t b l → Split t copies s n i "add" [l] [k] [j] []

set_option maxHeartbeats 800000 in
theorem read_sound {t : Diagram} {copies s n w} (i : Nat) (h : read t copies s n = some w) :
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
      (transport_sound axes) (by assumption) (port_sound (by assumption)) (port_sound (by assumption))
  · rename_i shape
    obtain ⟨_, _, _, _, dims, fac, param, norm⟩ := shape
    subst_vars
    exact .projected (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
      dims fac param (radial_sound norm) (port_sound (by assumption))
  · subst_vars
    exact .history (by assumption) (appended_sound (by assumption)) (port_sound (by assumption))
  · rename_i hm _ _ _ _ hp he
    exact .replacement (by rw [Valued.labelsOf, hm]; exact he) (port_sound hp)
  · rename_i hn he
    exact .replacement (by rw [Valued.labelsOf, hn]; exact he) (.input hn)

theorem decide_sound {t : Diagram} {copies bounded source inputs i w}
    (h : decide t copies bounded source inputs = some (i,w)) :
    w.deferred = bounded.toList ∧ (∀ j ∈ w.deferred, inputs[j]? = some source) ∧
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
  rename_i checked
  refine ⟨checked.2.1, ?_, _, _, _, by assumption, port_sound (by assumption), checked.1, read_sound _ (by assumption)⟩
  simpa using checked.2.2

def Initial (t : Diagram) (i : Nat) : Prop :=
  ∃ ls n batch pos axis rest x, t.nd t.term.root = .fold ls n n ∧
    t.nd n = .move (batch :: pos :: axis :: rest) [(x,[],.copy)] ∧
    t.bc n = some (axis,.lit 1) ∧ t.nd x = .input i (batch :: pos :: rest)

theorem initial_sound {t : Diagram} {i} (h : initial t = some i) : Initial t i := by
  unfold initial at h
  simp only [Option.bind_eq_bind, Option.bind, Option.pure_def, guard] at h
  repeat' first | contradiction | split at h | dsimp only at h
  rename_i checked
  cases h
  split at checked <;> try contradiction
  rename_i ok
  simp [and_assoc] at ok
  obtain ⟨same, _, _, _, _, bc, axes⟩ := ok
  subst_vars
  exact ⟨_, _, _, _, _, _, _, by assumption, by assumption, bc, by assumption⟩

inductive Sources (t : Diagram) (axis values : Nat) : Nat → List Nat → Prop where
  | plain : t.nd values = .input i ls → Sources t axis values i []
  | extra : t.nd values = .move ls edges → Append t ls edges a b axis →
    t.nd a = .input i xs → t.nd b = .input j ys → j ≠ i → Sources t axis values i [j]

theorem sources_sound {t : Diagram} {axis values i rest}
    (h : sources t axis values = some (i,rest)) : Sources t axis values i rest := by
  unfold sources at h
  simp only [Option.bind_eq_bind, Option.bind] at h
  repeat' first | contradiction | split at h | dsimp only at h
  · cases h
    exact .plain (by assumption)
  · rename_i check
    simp at check
    obtain ⟨rfl, ne⟩ := check
    cases h
    exact .extra (by assumption) (appended_sound (by assumption)) (by assumption) (by assumption) ne

/-- The softmax is over precisely the contracted axis, using one common shift. -/
def Weights (t : Diagram) (axis weights z : Nat) : Prop :=
  ∃ ls ds num den arg shift mx,
    t.nd weights = .co ls "div" [num,den] ∧ t.nd den = .red ds [axis] num true ∧
    t.val den = .how .sum ∧ t.nd num = .co ls "exp" [arg] ∧ t.nd arg = .co ls "sub" [z,shift] ∧
    t.nd shift = .stop ds mx ∧ t.nd mx = .red ds [axis] z false ∧ t.val mx = .how .max

theorem logits_sound {t : Diagram} {axis weights z}
    (h : logits t axis weights = some z) : Weights t axis weights z := by
  unfold logits at h
  simp only [Option.bind_eq_bind, Option.bind, Option.pure_def, guard] at h
  repeat' first | contradiction | split at h | dsimp only at h
  rename_i checked
  cases h
  split at checked <;> try contradiction
  rename_i ok
  simp [and_assoc] at ok
  obtain ⟨_, _, _, _, _, _, _, _, _, _⟩ := ok
  subst_vars
  exact ⟨_, _, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption,
         by assumption, by assumption, by assumption, by assumption⟩

/-- The keys are formed from the very values being mixed, with no entry coordinate
    on the parameter. Both batch/position views are actual broadcasts. -/
def Keys (t : Diagram) (axis z values : Nat) : Prop :=
  ∃ batch pos keys inv query p w qs ps over,
    t.nd z = .ein [batch,pos,axis] [keys,query] ∧
    t.nd keys = .co (t.labelsOf values) "mul" [values,inv] ∧
    t.labelsOf values = [batch,pos,axis] ++ over ∧ over = features t values ∧ Radial t values inv over ∧
    t.nd query = .move qs [(p,[],.copy)] ∧ t.bc query = some (batch,.axis batch) ∧
    t.nd p = .move ps [(w,[],.copy)] ∧ t.bc p = some (pos,.axis pos) ∧ gain t values w

theorem scores_sound {t : Diagram} {axis z values}
    (h : scores t axis z values) : Keys t axis z values := by
  unfold scores at h
  simp only [Id.run, pure, Pure.pure] at h
  repeat' first | contradiction | split at h | dsimp only at h
  simp only [Bool.and_eq_true, beq_iff_eq, and_assoc] at h
  obtain ⟨same, value, feat, _, _, axes, labels, _, _, top, bottom, param, norm⟩ := h
  subst_vars
  exact ⟨_, _, _, _, _, _, _, _, _, _, by assumption, by assumption, axes, feat,
         radial_sound norm, by assumption, top, by assumption, bottom, param⟩

/-- Under the graph's tensor identities, the exact reply consumed by state_reads:
    the requested stack and, when every update between the start and the read appends,
    precisely those extra keys identical to its first entry. -/
theorem history_sound {t start : Diagram} {requested args origins chain removed}
    (h : history t start requested args origins chain = some removed) :
    ∃ weights values axis z extras first key,
      t.nd t.term.root = .ein ((t.labelsOf values).erase axis) [weights,values] ∧
      (labelOf t.term axis).sort == Kind.entries ∧ Weights t axis weights z ∧ Keys t axis z values ∧
      Sources t axis values requested extras ∧ Initial start first ∧ origins[first]? = some key ∧
      removed = requested ::
        (if chain.all (· == "append") then extras.filter (fun j => args[j]? == some key) else []) ∧
      ∀ j, j ∈ removed ↔ j = requested ∨ (∀ m ∈ chain, m = "append") ∧ j ∈ extras ∧ args[j]? = some key := by
  unfold history at h
  simp only [Option.bind_eq_bind, Option.bind] at h
  repeat' first | contradiction | split at h | dsimp only at h
  rename_i ok _ _ key identity
  simp only [Bool.and_eq_true, beq_iff_eq, and_assoc] at ok
  obtain ⟨entry, keys, out, req, _, _⟩ := ok
  subst_vars
  cases h
  refine ⟨_, _, _, _, _, _, _, by assumption, entry, logits_sound (by assumption), scores_sound keys,
          sources_sound (by assumption), initial_sound (by assumption), identity, rfl, ?_⟩
  intro j
  by_cases appends : ∀ m ∈ chain, m = "append"
  · have : chain.all (· == "append") = true := List.all_eq_true.mpr (by simpa using appends)
    simp only [repeated, this, ↓reduceIte, List.mem_cons, List.mem_filter, beq_iff_eq]
    exact ⟨fun h => h.imp_right fun h => ⟨appends, h⟩, fun h => h.imp_right And.right⟩
  · have : chain.all (· == "append") = false := by
      simpa [List.all_eq_true] using appends
    simp [repeated, this, appends]

end TensorEngine.Core.Fold
