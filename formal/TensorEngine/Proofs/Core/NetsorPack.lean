/- A fixed digit travelling with a growing digit is a factorisation of one NETSOR coordinate.
   Changing that factorisation permutes the entries of each input and draw and the summands
   of every contraction, including the adjoints. -/
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Core.Term

private theorem tag_at (ls : List ℕ) (tag i : ℕ × Bool) (a : Array Incidence) (l : ℕ) (hl : l < a.size) :
    let b := ls.foldl (fun tab u => tab.modify u (tag :: ·)) a
    b.size = a.size ∧ (i ∈ b.getD l [] ↔ i ∈ a.getD l [] ∨ i = tag ∧ l ∈ ls) := by
  induction ls generalizing a with
  | nil => simp
  | cons u us ih =>
    simp only [List.foldl_cons]
    rw [(ih _ (by simpa using hl)).1, Array.size_modify]
    refine ⟨rfl, ?_⟩
    rw [(ih _ (by simpa using hl)).2]
    by_cases h : u = l
    · subst u
      simp [Array.getD_eq_getD_getElem?, Array.getElem_modify_self, hl]
      tauto
    simp [Array.getD_eq_getD_getElem?, Array.getElem?_modify, h, Ne.symm h]

private theorem incidence (t : Valued) (l : ℕ) (hl : l < t.term.labels.size) (i : ℕ × Bool) :
    i ∈ (occurrences t).getD l [] ↔ ∃ ls, (i,ls) ∈ boxes t ∧ l ∈ ls := by
  unfold occurrences
  generalize boxes t = bs
  suffices h : ∀ a : Array Incidence, l < a.size →
      (i ∈ (bs.foldl (fun tab b => b.2.foldl (fun a l => a.modify l (b.1 :: ·)) tab) a).getD l [] ↔
        i ∈ a.getD l [] ∨ ∃ ls, (i,ls) ∈ bs ∧ l ∈ ls) by
    simpa [Array.getD_eq_getD_getElem?, hl] using h (Array.replicate t.term.labels.size []) (by simpa using hl)
  induction bs with
  | nil => simp
  | cons b bs ih =>
    intro a ha
    have H := tag_at b.2 b.1 i a l ha
    rw [List.foldl_cons, ih _ (by rw [H.1]; exact ha), H.2]
    cases b
    simp [or_and_right, exists_or, or_assoc]

/-- Equality of the cached incidence lists witnesses every node and reduction box. -/
def paired (t : Valued) (f w : ℕ) : Prop :=
  packable t ∧ ∀ i ls, (i, ls) ∈ boxes t → (f ∈ ls ↔ w ∈ ls)

/-- Replace extents (1, k*d) by (k, d). Either digit can be the fast one. -/
structure Split where
  f : ℕ
  w : ℕ
  ne : f ≠ w
  k : ℕ
  d : ℕ
  minor : Bool

namespace Split

variable (s : Split)

def ext (e : ℕ → ℕ) (l : ℕ) := if l = s.f then s.k else if l = s.w then s.d else e l

def index (i j : ℕ) := if s.minor then j * s.k + i else i * s.d + j

def pack (z : Coord) : Coord :=
  fun l => if l = s.f then 0 else if l = s.w then s.index (z s.f) (z s.w) else z l

def pull (x : Tensor ℝ) : Tensor ℝ := fun z => x (s.pack z)

def Together (ls : List ℕ) := s.f ∈ ls ↔ s.w ∈ ls

def Fits (e : ℕ → ℕ) := e s.f = 1 ∧ e s.w = s.k * s.d

private theorem blocks (g : ℕ → ℝ) (k d : ℕ) :
    ∑ i ∈ Finset.range k, ∑ j ∈ Finset.range d, g (i*d+j) = ∑ r ∈ Finset.range (k*d), g r := by
  induction k with
  | zero => simp
  | succ k ih => rw [Finset.sum_range_succ, Nat.succ_mul, Finset.sum_range_add, ih]

theorem sum_index (g : ℕ → ℝ) :
    ∑ i ∈ Finset.range s.k, ∑ j ∈ Finset.range s.d, g (s.index i j) =
      ∑ r ∈ Finset.range (s.k*s.d), g r := by
  unfold index
  split
  · rw [Finset.sum_comm, Nat.mul_comm s.k]
    exact blocks g _ _
  · exact blocks g _ _

private theorem outside {e : ℕ → ℕ} {ls : List ℕ} (hf : s.f ∉ ls) (hw : s.w ∉ ls)
    (x : Tensor ℝ) (z : Coord) :
    boxSum (s.ext e) ls (s.pull x) z = boxSum e ls x (s.pack z) := by
  induction ls generalizing z with
  | nil => rfl
  | cons l ls ih =>
    simp only [List.mem_cons, not_or] at hf hw
    rw [boxSum_cons, boxSum_cons, show s.ext e l = e l by simp [ext, Ne.symm hf.1, Ne.symm hw.1]]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ih hf.2 hw.2]
    congr 1
    funext a
    by_cases h : a = l
    · subst a
      simp [pack, Ne.symm hf.1, Ne.symm hw.1]
    simp [pack, Coord.set_apply, h, hf.1, hw.1]

private theorem rest {ls : List ℕ} :
    s.f ∉ ls.filter (fun l => !([s.f, s.w].contains l)) ∧
    s.w ∉ ls.filter (fun l => !([s.f, s.w].contains l)) := by simp

private theorem perm {ls : List ℕ} (hd : ls.Nodup) (ht : s.Together ls) (hf : s.f ∈ ls) :
    ([s.f,s.w] ++ ls.filter fun l => !([s.f, s.w].contains l)).Perm ls := by
  apply perm_split (by simp [s.ne]) hd
  simpa using And.intro hf (ht.mp hf)

theorem sum_pull {e : ℕ → ℕ} (he : s.Fits e) {ls : List ℕ} (hd : ls.Nodup) (ht : s.Together ls)
    (x : Tensor ℝ) : boxSum (s.ext e) ls (s.pull x) = s.pull (boxSum e ls x) := by
  funext z
  by_cases hf : s.f ∈ ls
  · have hp := s.perm hd ht hf
    change _ = boxSum e ls x (s.pack z)
    rw [boxSum_perm _ hp.symm, boxSum_perm e hp.symm]
    simp only [List.cons_append, List.nil_append, boxSum_cons, he.1, he.2,
      show s.ext e s.f = s.k by simp [ext], show s.ext e s.w = s.d by simp [ext, s.ne.symm],
      Finset.sum_range_one]
    rw [← s.sum_index (fun r => boxSum e _ x (((s.pack z).set s.f 0).set s.w r))]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [s.outside s.rest.1 s.rest.2]
    congr 1
    funext a
    by_cases h : a = s.w
    · subst a
      simp [pack, Coord.set_apply, s.ne, s.ne.symm]
    by_cases h' : a = s.f <;> simp [pack, Coord.set_apply, h, h', s.ne]
  · exact s.outside hf (mt ht.mpr hf) x z

theorem count {e : ℕ → ℕ} (he : s.Fits e) {ls : List ℕ} (hd : ls.Nodup) (ht : s.Together ls) :
    Valued.count (s.ext e) ls = Valued.count e ls := by
  have aux : ∀ l, s.f ≠ l → s.w ≠ l → s.ext e l = e l :=
    fun l h g => by simp [ext, Ne.symm h, Ne.symm g]
  unfold Valued.count
  rw [← List.prod_eq_foldl, ← List.prod_eq_foldl]
  by_cases hf : s.f ∈ ls
  · have hp := s.perm hd ht hf
    rw [(hp.map (s.ext e)).symm.prod_eq, (hp.map e).symm.prod_eq]
    simp only [List.map_append, List.prod_append, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
      he.1, he.2, show s.ext e s.f = s.k by simp [ext], show s.ext e s.w = s.d by simp [ext, s.ne.symm],
      mul_one, one_mul]
    congr 2
    refine List.map_congr_left fun l hl => aux l ?_ ?_ <;> intro eq <;> subst l <;> simp at hl
  · congr 1
    exact List.map_congr_left fun l hl => aux l (fun h => hf (h ▸ hl)) (fun h => hf (ht.mpr (h ▸ hl)))

/-- Pull a tensor in the wire's label order back along the packing map. -/
def args (ls xs : List ℕ) := ls.map (s.pack (Coord.put (fun _ => 0) ls xs))

def env (t : Valued) (E : Env ℝ) : Env ℝ where
  ext := s.ext E.ext
  input i xs := E.input i (s.args (inLabels t i) xs)
  leaf m xs := E.leaf m (s.args (t.labelsOf m) xs)
  draw m xs := E.draw m (s.args (t.labelsOf m) xs)

private theorem put {ls : List ℕ} (hd : ls.Nodup) (ht : s.Together ls) (z : Coord) :
    s.pack (Coord.put (fun _ => 0) ls (ls.map z)) =
      Coord.put (fun _ => 0) ls (ls.map (s.pack z)) := by
  funext l
  by_cases h : l ∈ ls
  · rw [Coord.put_map _ _ hd h]
    by_cases hw : l = s.w
    · subst l
      simp [pack, Coord.put_map _ _ hd h, Coord.put_map _ _ hd (ht.mpr h)]
    simp [pack, hw, Coord.put_map _ _ hd h]
  rw [Coord.put_not_mem _ h]
  by_cases hw : l = s.w
  · subst l
    simp [pack, Coord.put_not_mem _ h, Coord.put_not_mem _ (mt ht.mp h), index]
  simp [pack, hw, Coord.put_not_mem _ h]

private theorem args_map {ls : List ℕ} (hd : ls.Nodup) (ht : s.Together ls) (z : Coord) :
    s.args ls (ls.map z) = ls.map (s.pack z) := by
  rw [args, s.put hd ht]
  exact List.map_congr_left fun _ hl => Coord.put_map _ _ hd hl

structure Valid (t : Valued) (E : Env ℝ) : Prop where
  ev : t.evaluable
  pair : paired t s.f s.w
  fit : s.Fits E.ext

variable {s} {t : Valued} {E : Env ℝ} (h : s.Valid t E)

namespace Valid

include h

private theorem node {m : ℕ} (hm : m < t.term.nodes.size) :
    s.Together (t.labelsOf m) ∧ (match t.nd m with
      | .input .. | .leaf .. | .co .. | .ein .. | .stop .. => True
      | .red _ over _ _ => s.Together over ∧ t.val m ≠ .how .max
      | _ => False) := by
  have hk := List.all_eq_true.mp h.pair.1 m (List.mem_range.mpr hm)
  refine ⟨h.pair.2 (m,false) _ (List.mem_flatMap.mpr ⟨m, List.mem_range.mpr hm, List.mem_cons_self⟩), ?_⟩
  cases hd : t.nd m <;> simp only [hd] at hk ⊢ <;> try contradiction
  refine ⟨h.pair.2 (m,true) _ ?_, fun hv => by rw [hv] at hk; exact Bool.false_ne_true hk⟩
  exact List.mem_flatMap.mpr ⟨m, List.mem_range.mpr hm, by simp [hd]⟩

private theorem sum_axes {ls args : List ℕ} (hl : s.Together ls) (hd : ls.Nodup)
    (ha : ∀ a ∈ args, a < t.term.nodes.size) :
    s.Together (t.summed ls args) ∧ (ls ++ t.summed ls args).Nodup := by
  constructor
  · simp only [Together, Valued.mem_summed]
    exact and_congr (exists_congr fun a => and_congr_right fun hm => (h.node (ha a hm)).1) (not_congr hl)
  · refine List.nodup_append.mpr ⟨hd, (nodup_eraseDups _).filter _, ?_⟩
    rintro a hm _ hn rfl
    exact (t.mem_summed.mp hn).2 hm

private theorem forward {m : ℕ} (hm : m < t.term.nodes.size) :
    t.v (s.env t E) m = s.pull (t.v E m) := by
  induction m using Nat.strong_induction_on with
  | h m ih =>
    obtain ⟨hok, hops, hd⟩ := t.evaluable_node h.ev hm
    obtain ⟨hl, hk⟩ := h.node hm
    rw [t.v_fix h.ev _ hm, t.v_fix h.ev E hm, t.step_congr _ m (g := fun a => s.pull (t.v E a))
      (fun a ha => ih a (hops a ha) ((hops a ha).trans hm))]
    unfold Valued.step
    cases hn : t.nd m <;> simp only [Valued.labelsOf, hn, Node.labels, Node.operands] at hk hd hl hops ⊢ <;>
      try contradiction
    case input i ls =>
      funext z
      simp only [env, inLabels_eq h.ev hm hn, s.args_map hd hl, pull]
    case leaf ls =>
      cases hv : t.val m <;> funext z <;>
        simp only [env, Valued.labelsOf, hn, Node.labels, s.args_map hd hl, pull]
    case co => split <;> rfl
    case ein ls args =>
      exact s.sum_pull h.fit ((nodup_eraseDups _).filter _)
        (h.sum_axes hl hd (fun a ha => (hops a ha).trans hm)).1 (fun z => prodList (args.map (t.v E · z)))
    case red ls over a b =>
      obtain ⟨how, hv, nd, -⟩ := t.red_ok hok hn
      rw [hv]
      have hs := s.sum_pull h.fit nd.of_append_right hk.1 (t.v E a)
      have hc := s.count h.fit nd.of_append_right hk.1
      cases how with
      | max => exact absurd hv hk.2
      | sum => exact hs
      | mean => simp only [env, hs, hc]; rfl

theorem eval (z : Coord) : t.eval (s.env t E) z = t.eval E (s.pack z) :=
  congrFun (h.forward (t.evaluable_root h.ev)) z

private theorem diff {ls : List ℕ} {a : ℕ} (hl : s.Together ls) (ha : a < t.term.nodes.size) :
    s.Together (ls.filter fun l => !(t.labelsOf a).contains l) := by
  simp [Together]
  exact and_congr hl (not_congr (h.node ha).1)

private theorem send {m : ℕ} (hm : m < t.term.nodes.size) (dy : Tensor ℝ) :
    t.send (s.env t E) (t.v (s.env t E)) m (s.pull dy) =
      (t.send E (t.v E) m dy).map (fun x => (x.1, s.pull x.2)) := by
  obtain ⟨hok, hops, hd⟩ := t.evaluable_node h.ev hm
  obtain ⟨hl, hk⟩ := h.node hm
  have hv : ∀ a ∈ (t.nd m).operands, t.v (s.env t E) a = s.pull (t.v E a) :=
    fun a ha => h.forward ((hops a ha).trans hm)
  unfold Valued.send
  cases hn : t.nd m <;> simp only [Valued.labelsOf, hn, Node.labels, Node.operands] at hk hd hl hops hv <;>
    try contradiction
  case ein ls args =>
    obtain ⟨hs, nd⟩ := h.sum_axes hl hd (fun a ha => (hops a ha).trans hm)
    have ht : s.Together (ls ++ t.summed ls args) := by
      simp only [Together, List.mem_append]
      exact or_congr hl hs
    rw [List.map_map]
    refine List.map_congr_left ?_
    rintro ⟨a, os⟩ ha
    obtain ⟨ha, ho⟩ := Valued.mem_leaveOut ha
    simp only [Function.comp_apply, Prod.mk.injEq, true_and]
    rw [← s.sum_pull h.fit (nd.filter _) (h.diff ht ((hops a ha).trans hm))]
    congr 1
    funext z
    simp only [pull]
    rw [List.map_congr_left (show ∀ x ∈ os, t.v (s.env t E) x z = t.v E x (s.pack z) from
      fun x hx => congrFun (hv x (ho x hx)) z)]
  case co ls fn args =>
    dsimp only
    split
    · rw [List.map_map]
      refine List.map_congr_left ?_
      rintro ⟨a, j⟩ ha
      have ha' : a ∈ args := by simpa using List.mem_map_of_mem (f := Prod.fst) ha
      simp only [Function.comp_apply, Prod.mk.injEq, true_and]
      rw [← s.sum_pull h.fit (hd.filter _) (h.diff hl ((hops a ha').trans hm))]
      congr 1
      funext z
      simp only [pull]
      rw [List.map_congr_left (show ∀ x ∈ args, t.v (s.env t E) x z = t.v E x (s.pack z) from
        fun x hx => congrFun (hv x hx) z)]
    · rfl
  case red ls over a b =>
    obtain ⟨how, hv, nd, -⟩ := t.red_ok hok hn
    rw [hv]
    cases how with
    | max => exact absurd hv hk.2
    | sum => rfl
    | mean => simp only [env, s.count h.fit nd.of_append_right hk.1]; rfl
  all_goals rfl

omit h in
private theorem get (s : Split) (cs : Array (Tensor ℝ)) (m : ℕ) :
    (cs.map s.pull).getD m (fun _ => 0) = s.pull (cs.getD m fun _ => 0) := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases cs[m]? <;> rfl

omit h in
private theorem gather (s : Split) (xs : List (ℕ × Tensor ℝ)) (cs : Array (Tensor ℝ)) :
    (xs.map fun x => (x.1, s.pull x.2)).foldl (fun a x => Valued.addAt a x.1 x.2) (cs.map s.pull) =
      (xs.foldl (fun a x => Valued.addAt a x.1 x.2) cs).map s.pull := by
  induction xs generalizing cs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.foldl_cons, ← ih]
    congr 1
    apply Array.ext_getElem?
    intro j
    simp only [Valued.addAt, Array.getElem?_modify, Array.getElem?_map]
    split <;> cases cs[j]? <;> rfl

theorem cotangents (dy : Tensor ℝ) :
    t.cotangents (s.env t E) (s.pull dy) = (t.cotangents E dy).map s.pull := by
  let step := fun (e : Env ℝ) (m : ℕ) (cs : Array (Tensor ℝ)) =>
    (t.send e (t.v e) m (cs.getD m fun _ => 0)).foldl (fun a x => Valued.addAt a x.1 x.2) cs
  have aux : ∀ (ms : List ℕ), (∀ m ∈ ms, m < t.term.nodes.size) → ∀ cs,
      ms.foldr (step (s.env t E)) (cs.map s.pull) = (ms.foldr (step E) cs).map s.pull := by
    intro ms
    induction ms with
    | nil => exact fun _ _ => rfl
    | cons m ms ih =>
      intro hm cs
      rw [List.foldr_cons, List.foldr_cons, ih (fun i hi => hm i (List.mem_cons_of_mem _ hi))]
      unfold step
      rw [get, h.send (hm m List.mem_cons_self), gather]
  let init := (Array.replicate t.term.nodes.size fun _ : Coord => (0 : ℝ)).set! t.term.root dy
  have hi : init.map s.pull =
      (Array.replicate t.term.nodes.size fun _ => 0).set! t.term.root (s.pull dy) := by
    simp only [init, Array.set!_eq_setIfInBounds, Array.map_setIfInBounds, Array.map_replicate]
    rfl
  have hs := aux (List.range t.term.nodes.size) (fun _ hm => List.mem_range.mp hm) init
  rw [hi] at hs
  exact hs

theorem vjp (dy : Tensor ℝ) (i : ℕ) (z : Coord) :
    t.vjpInput (s.env t E) (s.pull dy) i ((inLabels t i).map z) =
      t.vjpInput E dy i ((inLabels t i).map (s.pack z)) := by
  unfold Valued.vjpInput
  refine List.foldl_ext _ _ _ ?_
  intro acc m hm
  have hm' := List.mem_range.mp hm
  cases hn : t.nd m <;> try rfl
  rename_i j ls
  dsimp only
  split
  · subst j
    have nd := (t.evaluable_node h.ev hm').2.2
    have ht := (h.node hm').1
    simp only [Valued.labelsOf, hn, Node.labels] at nd ht
    rw [h.cotangents, get, pull, inLabels_eq h.ev hm' hn, s.put nd ht]
  · rfl

end Valid

end Split

/-- The compiler's only way to pack a fixed label is a witnessed pair with a growing label. -/
theorem axOf_packed {c : Cert.Cert} {g : Cert.GOp} {D : String} {t : Valued} {f : ℕ} {r : Ax}
    (hu : r = .unit ∨ r = .width) :
    axOf c g D t f = some r ↔ f < t.term.labels.size ∧
      let raw := roles c g D t
      packedAxis t raw (occurrences t) (companions t raw (occurrences t)).read (packable t) (Packing.total c).base f =
        some r := by
  simp only [axOf, axes, labelTable, Array.getD_eq_getD_getElem?, Array.getElem?_map, Array.getElem?_range]
  split
  · rename_i h
    simp only [Option.map_some, Option.getD_some, h, true_and]
    split
    · rename_i he
      have hf := beq_iff_eq.mp (Bool.and_eq_true_iff.mp he).1
      rcases hu with rfl | rfl <;> simp [hf]
    · rfl
  · simp_all

theorem packed_witness {c : Cert.Cert} {g : Cert.GOp} {D : String} {t : Valued} {f : ℕ}
    (hf : roles c g D t f = some .fixed) (hp : axOf c g D t f = some .unit) :
    ∃ w, (companions t (roles c g D t) (occurrences t)).read f = some w ∧ paired t f w := by
  obtain ⟨hfl, hp⟩ := (axOf_packed (.inl rfl)).mp hp
  let raw := roles c g D t
  change packedAxis t raw (occurrences t) (companions t raw (occurrences t)).read (packable t) (Packing.total c).base f =
    some .unit at hp
  change raw f = some .fixed at hf
  unfold packedAxis at hp
  split at hp
  · rename_i h
    simp only [Bool.and_eq_true, Option.any_eq_true, Option.isSome_iff_exists, beq_iff_eq] at h
    obtain ⟨⟨_, hen⟩, w, hm, ⟨⟨hw, ⟨xs, hx⟩⟩, heq⟩, -⟩ := h
    have hwlt : w < t.term.labels.size := by
      have le : (occurrences t).size = t.term.labels.size := by
        unfold occurrences
        have size : ∀ (bs : List ((ℕ × Bool) × List ℕ)) (a : Array Incidence),
            (bs.foldl (fun tab b => b.2.foldl (fun a l => a.modify l (b.1 :: ·)) tab) a).size = a.size := by
          intro bs
          induction bs with
          | nil => exact fun _ => rfl
          | cons b bs ih =>
            intro a
            rw [List.foldl_cons, ih]
            generalize b.2 = ls
            induction ls generalizing a with
            | nil => rfl
            | cons _ _ ih => rw [List.foldl_cons, ih, Array.size_modify]
        rw [size, Array.size_replicate]
      rw [← le]
      exact (Array.getElem?_eq_some_iff.mp hx).1
    refine ⟨w, hm, hen, ?_⟩
    intro i ls hi
    let labels := fun i : ℕ × Bool => if i.2 then match t.nd i.1 with
      | .red _ over .. => over
      | _ => []
      else t.labelsOf i.1
    have key : ∀ ls', (i,ls') ∈ boxes t → ls' = labels i := by
      intro ls' hi'
      obtain ⟨m, -, hm⟩ := List.mem_flatMap.mp hi'
      rcases List.mem_cons.mp hm with hm | hm
      · cases hm
        rfl
      split at hm <;> try contradiction
      rename_i e
      cases List.mem_singleton.mp hm
      simp [labels, e]
    have unique := fun ls' hm => (key ls' hm).trans (key ls hi).symm
    have exists_mem : ∀ l, (∃ ls', (i,ls') ∈ boxes t ∧ l ∈ ls') ↔ l ∈ ls :=
      fun l => ⟨fun ⟨ls', hh, hm⟩ => unique ls' hh ▸ hm, fun hm => ⟨ls, hi, hm⟩⟩
    rw [← exists_mem f, ← exists_mem w, ← incidence t f hfl, ← incidence t w hwlt,
      Array.getD_eq_getD_getElem?, Array.getD_eq_getD_getElem?, heq]
  · simp [hf] at hp

/-- Move a program row coordinate to its two digits. -/
def Split.unpack (s : Split) (z : Coord) : Coord :=
  let r := z s.w
  fun l => if l = s.f then (if s.minor then r % s.k else r / s.d)
    else if l = s.w then (if s.minor then r / s.k else r % s.d) else z l

theorem Split.roundtrip (s : Split) (z : Coord) (hf : z s.f = 0) : s.pack (s.unpack z) = z := by
  funext l
  by_cases h : l = s.w
  · subst l
    cases hm : s.minor <;>
      simp [Split.pack, Split.unpack, Split.index, hm, s.ne.symm, Nat.div_add_mod']
  by_cases h' : l = s.f
  · subst l
    simp [Split.pack, hf]
  simp [Split.pack, Split.unpack, h, h']

/-- A sequence of independent digit splits. The program and its draws never change.
    `P` maps the new coordinates back to the original row. -/
inductive Relayout (t : Valued) (E : Env ℝ) : Env ℝ → (Coord → Coord) → Prop
  | refl : Relayout t E E id
  | split {F P} (layout : Relayout t E F P) (s : Split) (valid : s.Valid t F) :
      Relayout t E (s.env t F) (P ∘ s.pack)

theorem Relayout.input {t : Valued} {E F : Env ℝ} {P : Coord → Coord} (h : Relayout t E F P)
    {m k : ℕ} {ls : List ℕ} (hm : m < t.term.nodes.size) (hi : t.nd m = .input k ls) (z : Coord) :
    F.input k (ls.map z) = E.input k (ls.map (P z)) := by
  induction h generalizing z with
  | refl => rfl
  | @split F P _ s hs ih =>
    have hd := (t.evaluable_node hs.ev hm).2.2
    have hl := (hs.node hm).1
    simp only [Valued.labelsOf, hi, Node.labels] at hd hl
    simp only [Split.env, inLabels_eq hs.ev hm hi, s.args_map hd hl, Function.comp_apply, ih]

/-- The factorisation preserves the actual cardinality of every tensor, including contractions. -/
theorem Relayout.count {t : Valued} {E F : Env ℝ} {P : Coord → Coord} (h : Relayout t E F P)
    {j : ℕ} (hj : j < t.term.nodes.size) :
    Valued.count F.ext (t.labelsOf j) = Valued.count E.ext (t.labelsOf j) := by
  induction h with
  | refl => rfl
  | split _ s hs ih =>
    exact (s.count hs.fit (t.evaluable_node hs.ev hj).2.2 (hs.node hj).1).trans ih

theorem Relayout.equations {t : Valued} {E F : Env ℝ} {P : Coord → Coord} (h : Relayout t E F P) :
    (∀ z, t.eval F z = t.eval E (P z)) ∧ ∀ (dy : Tensor ℝ) i z,
      t.vjpInput F (dy ∘ P) i ((inLabels t i).map z) =
        t.vjpInput E dy i ((inLabels t i).map (P z)) := by
  induction h with
  | refl => exact ⟨fun _ => rfl, fun _ _ _ => rfl⟩
  | @split F P _ s hs ih =>
    refine ⟨fun z => (hs.eval z).trans (ih.1 _), fun dy i z => ?_⟩
    exact (hs.vjp (dy ∘ P) i z).trans (ih.2 _ _ _)


namespace Packing

def Index.eval (i : ℕ) : Index → ℕ
  | .zero => 0
  | .row => i
  | .div j k => j.eval i / k
  | .mod j k => j.eval i % k

def Spec.row (a : Spec) (i : ℕ) : Coord := fun l => if a.ax l = some Ax.width then i else 0

/-- Execution of the digit table at multiple m. A unit cell's base is its entire extent;
    a growing cell's base multiplies m. The selector invariant is shared by all wire uses. -/
structure Realised (a : Spec) (m : ℕ) (E : Env ℝ) (v : Table) where
  actual : Env ℝ
  pack : Coord → Coord
  expand : Coord → Coord
  digits : Relayout a.t E actual pack
  unit : ∀ l, a.ax l = some .unit → actual.ext l = (v.getD l default).base
  width : ∀ l, a.ax l = some .width → actual.ext l = (v.getD l default).base * m
  fresh : ∀ l, a.ax l = some .unit → (v.getD l default).index = .zero → ∀ z, expand z l = z l
  inverse : ∀ z, (∀ l, a.ax l = some .unit → z l = 0) → pack (expand z) = z
  selector : ∀ i l, expand (a.row i) l = Index.eval i (v.getD l default).index
  bound : ∀ i < a.total.base * m, ∀ l, a.ax l = some .unit ∨ a.ax l = some .width →
    expand (a.row i) l < actual.ext l

variable {a : Spec} {m : ℕ} {E : Env ℝ} {v : Table}

private theorem put_cell {f w : ℕ} (hf : f < v.size) (hw : w < v.size) (k l : ℕ) :
    (put v f w k).getD l default =
      if w = l then ⟨(v.getD w default).base / k, .div (v.getD w default).index k⟩
      else if f = l then ⟨k, .mod (v.getD w default).index k⟩ else v.getD l default := by
  simp only [put, Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds, Array.size_setIfInBounds]
  split_ifs <;> simp_all

private theorem realise_put (R : Realised a m E v) (hev : a.t.evaluable)
    {f w k : ℕ} (hf : f < v.size) (hw : w < v.size) (hax : a.ax f = some .unit)
    (hwx : a.ax w = some .width) (hpair : paired a.t f w) (hnew : v.getD f default = ⟨1, .zero⟩)
    (hd : (v.getD w default).base % k = 0) : Nonempty (Realised a m E (put v f w k)) := by
  have ne : f ≠ w := fun eq => by rw [eq, hwx] at hax; contradiction
  let s : Split := ⟨f, w, ne, k, (v.getD w default).base / k * m, true⟩
  have fit : s.Fits R.actual.ext := by
    refine ⟨?_, ?_⟩
    · change R.actual.ext f = 1
      rw [R.unit f hax, hnew]
    · change R.actual.ext w = k * (_ * m)
      rw [R.width w hwx, ← Nat.mul_assoc, Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hd)]
  refine ⟨⟨s.env a.t R.actual, R.pack ∘ s.pack, s.unpack ∘ R.expand, .split R.digits s ⟨hev, hpair, fit⟩,
    ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
  · intro l hl
    have hlw : l ≠ w := fun eq => by rw [eq, hwx] at hl; contradiction
    rw [put_cell hf hw]
    by_cases h : l = f
    · subst l
      simp [s, Split.env, Split.ext, ne.symm]
    simp [s, Split.env, Split.ext, h, Ne.symm h, hlw, hlw.symm, R.unit l hl]
  · intro l hl
    have hlf : l ≠ f := fun eq => by rw [eq, hax] at hl; contradiction
    rw [put_cell hf hw]
    by_cases h : l = w
    · subst l
      simp [s, Split.env, Split.ext, ne.symm]
    simp [s, Split.env, Split.ext, h, Ne.symm h, hlf, hlf.symm, R.width l hl]
  · intro l hl hzero z
    rw [put_cell hf hw] at hzero
    split at hzero <;> try contradiction
    rename_i hw'
    split at hzero <;> try contradiction
    rename_i hf'
    simp [s, Split.unpack, Ne.symm hf', Ne.symm hw', R.fresh l hl hzero]
  · intro z hz
    have hz' : R.expand z s.f = 0 := (R.fresh f hax (by rw [hnew]) z).trans (hz f hax)
    simp only [Function.comp_apply, s.roundtrip _ hz', R.inverse z hz]
  · intro i l
    rw [put_cell hf hw]
    by_cases hl : l = f
    · subst l
      simp [s, Split.unpack, ne.symm, Index.eval, R.selector]
    by_cases hl' : l = w
    · subst l
      simp [s, Split.unpack, ne.symm, Index.eval, R.selector]
    simp [s, Split.unpack, hl, Ne.symm hl, hl', Ne.symm hl', R.selector]
  · intro i hi l hl
    have hu := R.bound i hi w (Or.inr hwx)
    rw [show R.actual.ext w = k * s.d from fit.2] at hu
    have hk : 0 < k := Nat.pos_of_ne_zero fun eq => by simp [eq] at hu
    by_cases h : l = f
    · subst l
      simpa [Split.unpack, Split.env, Split.ext, s, ne.symm] using
        Nat.mod_lt (R.expand (a.row i) w) hk
    by_cases h' : l = w
    · subst l
      have q := (Nat.div_lt_iff_lt_mul hk).mpr (show R.expand (a.row i) w < s.d * k by
        rw [Nat.mul_comm]
        exact hu)
      simpa [Split.unpack, Split.env, Split.ext, s, ne.symm] using q
    simpa [s, Split.unpack, Split.env, Split.ext, h, h'] using R.bound i hi l hl

theorem realise (hev : a.t.evaluable)
    (hu : ∀ l, a.ax l = some .unit → E.ext l = 1)
    (hw : ∀ l, a.ax l = some .width → E.ext l = a.total.base * m)
    (valid : ∀ l, a.ax l ≠ none → l < a.t.term.labels.size)
    (pair : ∀ f w, a.digit f → a.mate f = some w → paired a.t f w)
    (hr : a.run = .ok v) : Nonempty (Realised a m E v) := by
  have ini : Nonempty (Realised a m E a.initial) := by
    refine ⟨⟨E, id, id, .refl, ?_, ?_, fun _ _ _ _ => rfl, fun _ _ => rfl, ?_, ?_⟩⟩
    · intro l hl
      have h := valid l (by simp [hl])
      simp [Spec.initial, Array.getD_eq_getD_getElem?, h, hl, hu l hl]
    · intro l hl
      have h := valid l (by simp [hl])
      simp [Spec.initial, Array.getD_eq_getD_getElem?, h, hl, hw l hl]
    · intro i l
      simp only [Spec.initial, Array.getD_eq_getD_getElem?, Array.getElem?_map, Array.getElem?_range]
      split
      · simp [Spec.row]
        split <;> simp [Index.eval]
      · rename_i hl
        have hn : a.ax l = none := Classical.byContradiction fun h => hl (valid l h)
        simp [Spec.row, hn]
        rfl
    · intro i hi l hl
      rcases hl with h | h
      · simp [Spec.row, h, hu l h]
      · simpa [Spec.row, h, hw l h] using hi
  suffices ∀ (ls : List ℕ) (u : Table), Nonempty (Realised a m E u) →
      ls.foldlM a.step u = .ok v → Nonempty (Realised a m E v) from
    this _ _ ini hr
  intro ls
  induction ls with
  | nil =>
    intro u h ht
    simp only [List.foldlM_nil, pure_ok_iff] at ht
    exact ht ▸ h
  | cons f ls ih =>
    rintro u ⟨R⟩ h
    rw [List.foldlM_cons, Time.bind_ok] at h
    obtain ⟨v', hs, ht⟩ := h
    apply ih v' _ ht
    unfold Spec.step at hs
    dsimp only at hs
    split at hs
    · simp only [pure_ok_iff] at hs
      exact hs ▸ ⟨R⟩
    rename_i hf
    have hf' : a.digit f := by simpa using hf
    have hax : a.ax f = some .unit := by
      simp only [Spec.digit, Bool.and_eq_true, beq_iff_eq] at hf'
      exact hf'.2
    split at hs <;> try refuse hs
    rename_i w hm
    split at hs
    · refuse hs
    split at hs
    · refuse hs
    rename_i h1
    split at hs
    · refuse hs
    rename_i h2
    simp only [Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h1
    simp only [bne_iff_ne, not_not] at h2
    simp only [pure_ok_iff] at hs
    subst v'
    exact realise_put R hev h1.1.1.1 h1.1.1.2 hax h1.1.2 (pair f w hf' hm) h1.2 h2

/-- A common symbol (if any), integer divisibility at every split, and agreement
    of ordered feature slots at each occurrence of a wire. -/
structure Checked (g : Cert.GOp) (a : Spec) (v : Table) (signature : String → List Cell) : Prop where
  run : a.run = .ok v
  fits : ∀ l < a.t.term.labels.size, a.fault v l = none
  same : ∀ p ∈ ports g a v, p.shape = signature p.key

private theorem signatures {ps : List Port} (hc : coherent ps) :
    ∃ S : String → List Cell, ∀ p ∈ ps, p.shape = S p.key := by
  let n := ps.length
  let tab := buckets Port.key n ps
  let first := fun k => (tab[bucket n k]?.getD []).find? (·.key == k)
  refine ⟨fun k => ((first k).map Port.shape).getD [], fun p hp => ?_⟩
  have hh : (first p.key).any (fun y => decide (p.shape = y.shape)) = true :=
    List.all_eq_true.mp hc p hp
  obtain ⟨q, hq, he⟩ := Option.any_eq_true _ _ |>.mp hh
  simpa [hq] using of_decide_eq_true he

theorem checked {c : Cert.Cert} (h : fault c = none) :
    0 < (total c).base ∧ ∃ S : String → List Cell, ∀ g ∈ c.ops, ∀ t, termOf g = some t →
      ∃ v, Checked g (spec c (total c) g t) v S := by
  unfold fault at h
  dsimp only at h
  split at h
  · contradiction
  rename_i hpos
  refine ⟨Nat.pos_of_ne_zero (by simpa using hpos), ?_⟩
  let rs := c.ops.map (inspectOp c (total c))
  change (rs.findSome? Prod.fst <|> if coherent (rs.flatMap Prod.snd) then none else some _) = none at h
  cases hr : rs.findSome? Prod.fst with
  | some _ => simp [hr] at h
  | none =>
    have hc : coherent (rs.flatMap Prod.snd) := by
      by_contra he
      simp [hr, he] at h
    obtain ⟨S, hs⟩ := signatures hc
    refine ⟨S, fun g hg t ht => ?_⟩
    let a := spec c (total c) g t
    have hm : inspect g a ∈ rs := by
      have he : inspectOp c (total c) g = inspect g a := by simp [inspectOp, ht, a]
      rw [← he]
      exact List.mem_map_of_mem hg
    have hn : (inspect g a).1 = none := List.findSome?_eq_none_iff.mp hr _ hm
    cases hv : a.run with
    | error _ => simp [inspect, hv] at hn
    | ok v =>
      refine ⟨v, hv, ?_, ?_⟩
      · simp only [inspect, hv] at hn
        exact fun l hl => List.findSome?_eq_none_iff.mp hn _ (List.mem_range.mpr hl)
      · intro p hp
        exact hs p (List.mem_flatMap.mpr ⟨inspect g a, hm, by simpa [inspect, hv] using hp⟩)

namespace Checked

variable {g : Cert.GOp} {S : String → List Cell} (h : Checked g a v S)
include h

theorem size_width {l : ℕ} (hl : l < a.t.term.labels.size) (hw : a.ax l = some .width) :
    ∃ d, (labelOf a.t.term l).extent = .dim d ∧
      a.total.symbol = (if (labelOf a.t.term l).base == 0 then some d else none) ∧
      (v.getD l default).base = (labelOf a.t.term l).base.max 1 ∧
      S ("d" ++ d) = [⟨(v.getD l default).base, .zero⟩] := by
  have ok := h.fits l hl
  simp only [Spec.fault, hw, beq_self_eq_true, ite_true] at ok
  split at ok
  · rename_i d hd
    generalize hu : (if (labelOf a.t.term l).base == 0 then some d else none) = sym at ok ⊢
    split at ok
    · contradiction
    rename_i hsym
    split at ok
    · contradiction
    rename_i hbase
    refine ⟨d, hd, by simpa [← hu] using hsym, by simpa using hbase, ?_⟩
    · symm
      apply h.same ⟨"d" ++ d, [⟨(v.getD l default).base, .zero⟩]⟩
      unfold ports
      apply List.mem_append_right
      exact List.mem_filterMap.mpr ⟨l, List.mem_range.mpr hl, by simp [hw, hd]⟩
  · contradiction

theorem size_digit {l : ℕ} (hl : l < a.t.term.labels.size) (hf : a.digit l) :
    0 < (labelOf a.t.term l).base ∧ (v.getD l default).base = (labelOf a.t.term l).base ∧
    ∀ d, (labelOf a.t.term l).extent = .dim d → S ("d" ++ d) = [⟨(v.getD l default).base, .zero⟩] := by
  have hu := hf
  simp only [Spec.digit, Bool.and_eq_true, beq_iff_eq] at hu
  have ok := h.fits l hl
  simp only [Spec.fault, hu.2, hf, ite_true] at ok
  simp at ok
  refine ⟨Nat.pos_of_ne_zero ok.1, by simpa using ok.2, fun d hd => ?_⟩
  symm
  apply h.same ⟨"d" ++ d, [⟨(v.getD l default).base, .zero⟩]⟩
  unfold ports
  apply List.mem_append_right
  exact List.mem_filterMap.mpr ⟨l, List.mem_range.mpr hl, by simp [hf, hd]⟩

theorem output :
    shape a.t v (a.t.labelsOf a.t.term.root) = S ("o" ++ g.out) :=
  h.same ⟨_, _⟩ (List.mem_append_left _ List.mem_cons_self)

theorem input {k j : ℕ} {u : String} {ls : List ℕ}
    (hj : j < a.t.term.nodes.size) (hi : a.t.nd j = .input k ls) (hk : g.ins[k]? = some u) :
    shape a.t v ls = S ("o" ++ u) := by
  apply h.same ⟨"o" ++ u, shape a.t v ls⟩
  unfold ports
  exact List.mem_append_left _ (List.mem_cons_of_mem _ (List.mem_filterMap.mpr
    ⟨j, List.mem_range.mpr hj, by simp [hi, hk]⟩))

end Checked

end Packing

end TensorEngine.Core.Netsor
