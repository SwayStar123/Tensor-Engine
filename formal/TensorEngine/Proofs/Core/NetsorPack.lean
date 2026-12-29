/- A fixed digit travelling with a growing digit is a factorisation of one NETSOR coordinate.
   Changing that factorisation permutes the entries of each input and draw and the summands
   of every contraction, including the adjoints. -/
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Core.Term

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
  have ha := List.all_eq_true.mp h.pair m (List.mem_range.mpr hm)
  simp only [Bool.and_eq_true] at ha
  obtain ⟨hl, hk⟩ := ha
  have both : ∀ {ls : List ℕ}, (ls.contains s.f == ls.contains s.w) = true → s.Together ls := by
    intro ls hl
    unfold Together
    rw [← List.contains_iff_mem, ← List.contains_iff_mem, beq_iff_eq.mp hl]
  refine ⟨both hl, ?_⟩
  cases hd : t.nd m <;> simp only [hd] at hk ⊢ <;> try contradiction
  simp only [Bool.and_eq_true] at hk
  exact ⟨both hk.1, fun hv => by rw [hv] at hk; exact Bool.false_ne_true hk.2⟩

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
theorem packed_witness {t : Valued} {raw : ℕ → Option Ax} {f : ℕ}
    (hf : raw f = some .fixed) (hp : (axes t raw).read f = some .unit) :
    ∃ w, f ≠ w ∧ paired t f w ∧ (axes t raw).read w = some .width := by
  simp only [axes, Array.getD_eq_getD_getElem?, Array.getElem?_map, Array.getElem?_range] at hp ⊢
  split at hp
  · simp only [Option.map_some, Option.getD_some, packedAxis, hf] at hp
    split at hp
    · rename_i h
      simp only [Bool.and_eq_true] at h
      obtain ⟨_, hw⟩ := h
      obtain ⟨w, hw, h⟩ := List.any_eq_true.mp hw
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      exact ⟨w, fun he => by subst w; simp [hf] at h, h.2, by simp [List.mem_range.mp hw, packedAxis, h.1]⟩
    · cases hp
  · cases hp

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

end TensorEngine.Core.Netsor
