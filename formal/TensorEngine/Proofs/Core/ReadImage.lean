import TensorEngine.Core.ReadImage
import TensorEngine.Proofs.Core.Term

namespace TensorEngine.Core.ReadImage

open Term

variable {t : Term} {b : Build} {i a : Nat} {y z : Coord}

/-- A live structural path cannot cross a detach or a discrete selection. -/
def PathEdge (t : Term) (b : Build) (grad : Bool) (k : Nat) : Term.Edge :=
  fun i y a z => Unroll t b k i y a z ∧ (grad → differentiates (node t i))

def Holds (o x : Coord) (grad : Bool) (r : Image) : Prop :=
  (∀ l ∈ r.fixed, x l = o l) ∧ (∀ l ∈ r.earlier, x l ≤ o l) ∧ (grad → r.live)

def Models (t : Term) (y z : Coord) (a : Nat) (e : Edge) : Prop :=
  e.src = a ∧ (∀ l ∈ (node t a).labels, l ∈ e.same → z l = y l) ∧
    (∀ l ∈ e.earlier, z l ≤ y l)

private theorem ordinary {n : Node} {arc : Arc} (hm : arc ∈ arcs t n)
    (hr : ∀ l ∈ (node t arc.arg).labels, (arc.action l).Read b l y z) :
    ∃ e ∈ edges t n, Models t y z arc.arg e := by
  cases n with
  | co ls fn args =>
    have general (a : Nat) (h : a ∈ args) (he : ∀ l ∈ (node t a).labels, z l = y l) :
        ∃ e ∈ edges t (.co ls fn args), Models t y z a e :=
      ⟨⟨a,ls,[]⟩, List.mem_map.mpr ⟨a,h,rfl⟩, rfl, fun l hl _ => he l hl, by simp⟩
    unfold arcs at hm
    split at hm <;> try contradiction
    all_goals simp only [Node.co.injEq] at * <;> obtain ⟨rfl,rfl,rfl⟩ := ‹_ ∧ _ ∧ _›
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl | rfl
      · exact general _ (by simp) hr
      · apply general _ (by simp)
        intro l hl
        specialize hr l hl
        dsimp only at hr
        split at hr
        · split at hr
          · exact hr.1
          · exact hr
        · exact hr
      · exact general _ (by simp) hr
    · obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hm
      exact general _ ha hr
    · obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hm
      exact general _ ha hr
  | ein ls args =>
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hm
    refine ⟨⟨a,ls,[]⟩, List.mem_map.mpr ⟨a,ha,rfl⟩, rfl, ?_, by simp⟩
    intro l hl hm
    specialize hr l hl
    simp [hm, Action.Read] at hr
    exact hr
  | move ls es =>
    obtain ⟨⟨a,axes,act⟩,ha,rfl⟩ := List.mem_map.mp hm
    refine ⟨_, List.mem_map.mpr ⟨_,ha,rfl⟩, rfl, ?_, by simp⟩
    intro l hl hm
    specialize hr l hl
    cases act <;> simp at hm hr <;> try simp [hm] at hr
    all_goals try exact hr
    rcases hm.2 with he | he <;> simp [he, Action.Read] at hr <;> exact hr
  | red | sel =>
    simp [arcs] at hm
    subst arc
    simp [edges, Models]
    intros
    specialize hr _ (by assumption)
    simp_all [Action.Read]
  | stop | shape | fold =>
    simp [arcs] at hm
    subst arc
    simp [edges, Node.operands, Node.labels, Models]
    exact fun l hl _ => hr l hl
  | «opaque» =>
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hm
    exact ⟨_, List.mem_map.mpr ⟨a,ha,rfl⟩, by simp [Models]⟩
  | _ => simp [arcs] at hm

private theorem model {k : Nat} (h : Unroll t b k i y a z) :
    ∃ e ∈ edges t (node t i), Models t y z a e := by
  cases k with
  | zero => contradiction
  | succ k =>
    rcases h with ⟨arc,hm,rfl,hr⟩ | ⟨ls,args,st,slots,nx,out,p,sl,x,hn,hp,ha,_,ht⟩
    · exact ordinary hm hr
    rw [hn]
    refine ⟨_, List.mem_map.mpr ⟨a,(List.of_mem_zip ha).1,rfl⟩, rfl, by simp, ?_⟩
    simp only [hp, Option.toList_some, List.mem_singleton]
    rintro _ rfl
    rcases ht with ⟨eq,_⟩ | ⟨lt,_⟩ <;> omega

variable {o x : Coord} {g : Bool} {s : Store} {n : Node} {e : Edge} {r : Image}

private theorem propagate (h : Models t y z a e) (hr : Holds o y g r)
    (hg : g → differentiates n) : Holds o z g (transfer t n r e) := by
  obtain ⟨rfl,he,ht⟩ := h
  simp only [Holds, transfer, List.mem_filter, Bool.and_eq_true, Bool.or_eq_true, List.contains_iff_mem]
  refine ⟨?_, ?_, fun h => ⟨hr.2.2 h,hg h⟩⟩
  · rintro l ⟨hl,hm,hs⟩
    exact (he l hl hs).trans (hr.1 l hm)
  · rintro l ⟨hl,hm,hs⟩
    apply Nat.le_trans _ (hr.2.1 l hm)
    exact hs.elim (fun h => Nat.le_of_eq (he l hl h)) (ht l)

def Marked (s : Store) (i : Nat) (o x : Coord) (g : Bool) :=
  ∃ r, s[i]? = some (some r) ∧ Holds o x g r

private theorem join_holds {p q : Image} (h : Holds o x g p ∨ Holds o x g q) :
    Holds o x g (join p q) := by
  simp only [Holds, join, List.mem_filter, List.contains_iff_mem, Bool.or_eq_true]
  rcases h with ⟨hf,he,hg⟩ | ⟨hf,he,hg⟩
  · exact ⟨fun l m => hf l m.1, fun l m => he l m.1, fun h => .inl (hg h)⟩
  · exact ⟨fun l m => hf l m.2, fun l m => he l m.2, fun h => .inr (hg h)⟩

private theorem keep (h : Marked s i o x g) (e : Edge) (r : Image) :
    Marked (put s e r) i o x g := by
  obtain ⟨p,hp,hh⟩ := h
  by_cases eq : e.src = i
  · refine ⟨_, ?_, join_holds (p := r) (.inr hh)⟩
    simp [put, Array.getElem?_modify, eq, hp]
  · exact ⟨p, by simp [put, Array.getElem?_modify, eq, hp], hh⟩

private theorem insert (h : Holds o x g r) (ha : e.src < s.size) : Marked (put s e r) e.src o x g := by
  cases hv : s[e.src] with
  | none => exact ⟨r, by simp [put, Array.getElem_modify_self, ha, hv, Option.elim], h⟩
  | some p =>
    exact ⟨_, by simp [put, Array.getElem_modify_self, ha, hv, Option.elim], join_holds (q := p) (.inl h)⟩

private theorem distribute (f : Edge → Image) (es : List Edge) (hi : i < s.size)
    (h : Marked s i o x g ∨ ∃ e ∈ es, e.src = i ∧ Holds o x g (f e)) :
    Marked (es.foldl (fun u e => put u e (f e)) s) i o x g := by
  induction es generalizing s with
  | nil => simpa using h
  | cons a es ih =>
    apply ih (by simpa [put] using hi)
    rcases h with h | ⟨e,he,rfl,hh⟩
    · exact .inl (keep h _ _)
    rcases List.mem_cons.mp he with rfl | he
    · exact .inl (insert hh hi)
    · exact .inr ⟨e,he,rfl,hh⟩

private theorem visit_size : (visit t i s).size = s.size := by
  have size (es : List Edge) (f : Edge → Image) (st : Store) :
      (es.foldl (fun u e => put u e (f e)) st).size = st.size := by
    induction es generalizing st with
    | nil => rfl
    | cons a es ih => rw [List.foldl_cons, ih]; simp [put]
  exact size _ _ _

private theorem walk {k d : Nat} (hs : d ≤ s.size) (hi : i < d) (h : Marked s i o y g)
    (path : Depends (PathEdge t b g k) a x i y) : Marked (sweep t d s) a o x g := by
  induction d generalizing i y s with
  | zero => omega
  | succ d ih =>
    rw [sweep]
    have hs' : d ≤ (visit t d s).size := by rw [visit_size]; omega
    by_cases eq : i = d
    · subst i
      cases path with
      | here =>
        have retain (j : Nat) (u : Store) (m : Marked u a o x g) (ha : a < u.size) :
            Marked (sweep t j u) a o x g := by
          induction j generalizing u with
          | zero => exact m
          | succ j ih =>
            exact ih _ (distribute _ _ ha (.inl m)) (by rw [visit_size]; exact ha)
        exact retain (a+1) s h (by omega)
      | @via _ _ j z lt edge tail =>
        apply ih hs' lt _ tail
        obtain ⟨e,he,hm⟩ := model edge.1
        apply distribute _ _ (by omega : j < s.size)
        refine .inr ⟨e,he,hm.1,propagate hm ?_ edge.2⟩
        obtain ⟨r,hr,hv⟩ := h
        simpa [atNode, hr] using hv
    · exact ih hs' (by omega : i < d) (distribute _ _ (by omega) (.inl h)) path

/-- For *any* demanded output set, the union of the returned cylinders covers
    every input read. For gradient support use g=true; live is a may, not a must. -/
theorem image_sound (ht : t.root < t.nodes.size) {k : Nat}
    (path : Depends (PathEdge t b g k) i x t.root o) :
    Holds o x g (atNode (analyse t) i) := by
  let ls := (node t t.root).labels
  let seed : Store := (Array.replicate t.nodes.size none).setIfInBounds t.root (some ⟨ls,ls,true⟩)
  have init : Marked seed t.root o o g :=
    ⟨⟨ls,ls,true⟩, by simp [seed,ht], fun _ _ => rfl, fun _ _ => Nat.le_refl _, fun _ => rfl⟩
  obtain ⟨r,hr,hv⟩ := walk (d := t.root+1) (by simp [seed]; omega) (Nat.lt_succ_self _) init path
  change (analyse t)[i]? = _ at hr
  simpa [atNode,hr] using hv

theorem diagonal_sound (ht : t.root < t.nodes.size) {k : Nat}
    (path : Depends (PathEdge t b g k) i x t.root o) (ok : diagonal t (analyse t) i) :
    (frame t (node t i).labels).map x = (frame t (node t t.root).labels).map o := by
  simp [diagonal] at ok
  rw [← ok.1]
  exact List.map_congr_left fun l hl => (image_sound ht path).1 l (ok.2 l hl)

theorem local_sound (ht : t.root < t.nodes.size) {k : Nat} {xs ys : Dims} {d : String}
    (path : Depends (PathEdge t b g k) i x t.root o) (ok : localAt t (analyse t) i xs ys d) :
    (frame t (node t i).labels).map x = (frame t (node t t.root).labels).map o ∧
    (occurrences xs d).map x = (occurrences ys d).map o := by
  simp only [localAt, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.contains_iff_mem] at ok
  refine ⟨diagonal_sound ht path ok.1.1.1, ?_⟩
  rw [← ok.1.2]
  exact List.map_congr_left fun l hl => (image_sound ht path).1 l (ok.2 l hl)

/-- A direct view transports a whole input assignment, with exactly the same
    admissible box. Reading in source order handles transposes of repeated dims. -/
theorem view_sound {v : Valued} {port : Nat} (ok : view v.term = some port)
    (last : v.term.root + 1 = v.term.nodes.size) {α : Type} [Num α] (env : Env α) :
    ∃ src dst, v.nd 0 = .input port src ∧ v.nd v.term.root = .move dst [(0,[],.radix [] [])] ∧
      (∀ l, l ∈ src ↔ l ∈ dst) ∧
      ∀ c : Coord, (∀ l ∈ dst, c l < env.ext l) → v.eval env c = env.input port (src.map c) := by
  unfold view at ok
  split at ok <;> try contradiction
  rename_i dst j src h1 h0
  split at ok <;> try contradiction
  rename_i h
  simp at h
  cases ok
  rw [h.1.1] at last ⊢
  refine ⟨src,dst,h0,h1,fun l => ⟨h.1.2 l,h.2 l⟩,?_⟩
  intro c hc
  have valid : ∀ l ∈ src, decide (c l < env.ext l) = true := fun l hl => decide_eq_true (hc l (h.1.2 l hl))
  simp [Valued.eval, Valued.values, Valued.valuesWith, h.1.1, ← last, List.range_succ, Valued.step,
    Valued.nd,h0,h1,readAt,Valued.pull,Action.index,digits,Valued.labelsOf,Coord.put,Node.labels]
  split
  · rename_i hsome
    split at hsome
    · cases hsome
      rfl
    · contradiction
  · rename_i hnone
    split at hnone <;> contradiction

theorem links_sound {xs : List Dims} {ys : Dims} {p : Placement}
    {src dst : List Nat} {attrs : Bindings}
    (ok : links t (analyse t) xs ys p = some (src,dst,attrs)) :
    ∃ ds ls, xs = [ds] ∧ node t 0 = .input 0 ls ∧
      placed t ls ds p.src ∧ placed t (node t t.root).labels ys p.dst ∧
      src = ds.map Prod.snd ∧ dst = ys.map Prod.snd ∧ attrs = p.attrs ∧
      (∀ l ∈ src, l ∈ dst → ∀ {b : Build} {k} {o x : Coord} {g},
        t.root < t.nodes.size → Depends (PathEdge t b g k) 0 x t.root o → x l = o l) ∧
      ∀ l ∈ src, l ∉ dst → (∃ j, (l,j) ∈ attrs) ∧
        ∃ n ∈ t.nodes.toList, ∃ ls over sum, n = .red ls over 0 sum ∧ l ∈ over := by
  unfold links at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  rename_i ds _ ls hn
  dsimp only at ok
  split at ok <;> try contradiction
  rename_i h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  cases ok
  refine ⟨ds,ls,rfl,hn,h.1.1.2,h.1.2,rfl,rfl,rfl,?_,?_⟩
  · intro l hl hy b k o x g ht path
    apply (image_sound ht path).1
    simpa [hy] using h.2 l hl
  · intro l hl hy
    have hh := h.2 l hl
    simp [hy] at hh
    obtain ⟨⟨n,hm,he⟩,ha⟩ := hh
    refine ⟨ha,n,by simpa using hm,?_⟩
    split at he
    · exact ⟨_,_,_,rfl,he⟩
    · contradiction

theorem mask_sound {v : Valued} {port : Nat} {e : Ix} (ok : mask v = some (port,e))
    (ext : Nat → Nat) (c : Coord) (key : Nat) :
    ∃ ls p a b ps test, v.nd v.term.root = .co ls "where" [p,a,b] ∧ v.nd a = .input port ls ∧
      v.nd b = .masked ∧ v.nd p = .pred ps test ∧ v.val p = .pred e ∧
      ∀ k, k ∈ visible ext c key e ↔ k < ext key ∧ e.eval ext (c.set key k) ≠ 0 := by
  unfold mask at ok
  split at ok <;> try contradiction
  rename_i ls p a b h
  split at ok <;> try contradiction
  rename_i j src ps test expr ha hb hp hv
  split at ok <;> try contradiction
  rename_i eq
  simp at eq ok
  obtain ⟨rfl,rfl⟩ := ok
  subst src
  exact ⟨ls,p,a,b,ps,test,h,ha,hb,hp,hv,by simp [visible]⟩

/-- For distinct input ports (not necessarily distinct tensors), the two
    *per-port* multipliers really are the opposite operand, at the same digit.
    An unknown multiplier cannot witness a guaranteed read. -/
theorem gate_sound {v : Valued} {i j : Nat} (ok : gate v.term = some (i,j))
    {α : Type} [Num α] (env : Env α) (dy : Tensor α) :
    ∃ a b ls, i ≠ j ∧ v.nd a = .input i ls ∧ v.nd b = .input j ls ∧
      v.send env (fun n => v.step env (fun _ _ => 0) n) v.term.root dy =
        [(a, fun c => dy c * env.input j (ls.map c)), (b, fun c => dy c * env.input i (ls.map c))] := by
  unfold gate at ok
  split at ok <;> try contradiction
  rename_i ls a b hn
  split at ok <;> try contradiction
  rename_i u xs w ys ha hb
  split at ok <;> try contradiction
  rename_i h
  simp at h ok
  obtain ⟨rfl,rfl⟩ := ok
  obtain ⟨⟨rfl,rfl⟩,hne⟩ := h
  refine ⟨a,b,ls,hne,ha,hb,?_⟩
  have empty : ls.filter (fun l => !decide (l ∈ ls)) = [] := by simp [List.filter_eq_nil_iff]
  simp [Valued.send,Valued.nd,hn,Valued.labelsOf,ha,hb,Node.labels,Fn.ofName,Valued.step,
    Fn.partial,empty,boxSum,List.zipIdx]

/-- Equality at a demanded point, and the complete pullback scatter including
    all copies. No inference that a sum of contributions is nonzero. -/
theorem direct_sound {v : Valued} {port : Nat} {point : Option Coord} {c : Coord}
    {α : Type} [Num α] (env : Env α) (dy : Tensor α)
    (ok : direct v env.ext c = some (port,point)) :
    ∃ a ls src axes act, v.nd a = .input port src ∧
      v.nd v.term.root = .move ls [(a,axes,act)] ∧ v.nodeOk v.term.root ∧
      v.step env (fun n => v.step env (fun _ _ => 0) n) v.term.root c =
        point.elim 0 (fun z => env.input port (src.map z)) ∧
      v.send env (fun _ _ => 0) v.term.root dy = [(a, fun z =>
        boxSum env.ext (v.moved ls a axes act)
          (sendAt src (v.pull env.ext v.term.root a axes act) dy z) z)] := by
  unfold direct at ok
  split at ok <;> try contradiction
  rename_i ls a axes act hn
  split at ok <;> try contradiction
  rename_i i src ha
  split at ok <;> try contradiction
  rename_i hv
  cases ok
  refine ⟨a,ls,src,axes,act,ha,hn,hv,?_,?_⟩
  · simp only [Valued.step,hn,readAt,ha]
    cases v.pull env.ext v.term.root a axes act c <;> rfl
  · simp only [Valued.send,hn,Valued.labelsOf,ha,Node.labels]

/-- A direct view contributes exactly dy at each valid source coordinate;
    there is no broadcast, reduction or unvisited row. -/
theorem view_send {v : Valued} {port : Nat} (ok : view v.term = some port)
    (last : v.term.root + 1 = v.term.nodes.size) {α : Type} [Num α] (env : Env α) (dy : Tensor α) :
    ∃ src f, v.nd 0 = .input port src ∧ v.send env (fun _ _ => 0) v.term.root dy = [(0,f)] ∧
      ∀ c : Coord, (∀ l ∈ src, c l < env.ext l) → f c = dy c := by
  obtain ⟨src,dst,hs,hd,eq,_⟩ := view_sound ok last env
  have empty : v.moved dst 0 [] (.radix [] []) = [] := by
    simp [Valued.moved,Action.reads,Valued.labelsOf,hs,Node.labels,List.filter_eq_nil_iff,eq]
  refine ⟨src,(fun z => sendAt src (v.pull env.ext v.term.root 0 [] (.radix [] [])) dy z z),hs,?_,?_⟩
  · simp only [Valued.send,hd,empty,boxSum,Valued.labelsOf,hs,Node.labels]
  intro c hc
  have pulled : v.pull env.ext v.term.root 0 [] (.radix [] []) c = some c := by
    simp only [Valued.pull,Action.index,digits,Option.bind_some,Valued.labelsOf,hs,Node.labels]
    split
    · rfl
    · rename_i h
      exact False.elim (h (List.all_eq_true.mpr fun l hl => decide_eq_true (hc l hl)))
  simp [sendAt,pulled]

/-- A direct masked row is an option-valued tensor: 'none' is the mask
    sentinel, not a real zero. Only the finite branch pulls a cotangent. -/
def maskedCell {α : Type} (v : Valued) (env : Env α) (c : Coord) : Option α := do
  let .co _ "where" [p,a,b] := v.nd v.term.root | none
  let .pred _ _ := v.nd p | none
  let .pred expr := v.val p | none
  let .input port src := v.nd a | none
  let .masked := v.nd b | none
  if expr.eval env.ext c == 0 then none else some (env.input port (src.map c))

theorem visible_sound {v : Valued} {port : Nat} {e : Ix} (ok : mask v = some (port,e))
    {α : Type} (env : Env α) (c : Coord) (key : Nat) {k : Nat} (hk : k < env.ext key) :
    maskedCell v env (c.set key k) =
      if k ∈ visible env.ext c key e then
        some (env.input port ((v.labelsOf v.term.root).map (c.set key k))) else none := by
  obtain ⟨ls,p,a,b,ps,test,h,ha,hb,hp,hv,hk'⟩ := mask_sound ok env.ext c key
  by_cases nz : e.eval env.ext (c.set key k) = 0 <;>
    simp [maskedCell,h,hp,hv,ha,hb,hk',hk,nz,Valued.labelsOf,Node.labels]

#print axioms visible_sound

#print axioms view_send
#print axioms direct_sound
#print axioms image_sound
#print axioms diagonal_sound
#print axioms local_sound
#print axioms view_sound
#print axioms links_sound
#print axioms mask_sound
#print axioms gate_sound

end TensorEngine.Core.ReadImage
