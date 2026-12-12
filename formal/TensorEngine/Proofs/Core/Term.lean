/- Soundness of the read map the verified core composes from a primitive's term (`Core/Term.lean`, `reads.term`).

   The model. A label's coordinates are naturals; a reading relates an output coordinate `o` to the operand
   coordinates `x` it may read (`Mode.Up`) and those it certainly reads (`Mode.Lo`): `point` its own, `pfx` those up
   to it, `whole` every one, `window` and `top` some (never certain). A path from the root to an operand composes its
   instructions' readings (`Mode.then`), several paths join (`Mode.join`).

   The theorems: the readings form a join-semilattice (`le_join_left`, `le_join_right`, `join_le`) whose order is
   inclusion of `Up` (`up_mono`); composing along a path is sound both ways (`then_up`: whatever the path may read its
   composed reading allows; `then_lo`: whatever the composed reading says is certain, some intermediate coordinate
   reads certainly at each step); `reach` joins every path's reading above each path's own (`reach_upper`), a reading
   it calls realised is one path's own (`reach_realized`: across `reach`'s paths; a recurrence's own joins inside one
   path are not checked so), and its lag is every path's least (`reach_live`); a recurrence's state reading is a
   fixpoint of its growth above its seed or every label top (`settle_sound`); `passes` holds only where each dim both
   name once is one label read at its own coordinate (`passes_shared`, `Map.Shared`'s premise); a `localAlong`
   verdict of true reads the dim at its own coordinate, one example, its other positions at their own and its lead
   position at its own or a window (`localAlong_true`).
   Not covered (these are the definitions themselves, with no semantics of a term to prove them against): that
   each instruction's own reading is the one `visit` assigns it, `visit`'s traversal, a recurrence's rules (when it
   reads a certain prefix, its lag), the lag's composition, `relation`, `keys`, `rows` and the text protocol. The
   label rules are checked against execution through `index_map` (`soundness.py`); each under-read the statement
   review built is a regression test (`tests/test_defn_reads.py`). -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term

/-! ### Readings -/

def Mode.le (a b : Mode) : Prop := a.join b = b

/-- Output coordinate `o` may read operand coordinate `x`. -/
def Mode.Up : Mode → Nat → Nat → Prop
  | .point, o, x => x = o
  | .pfx, o, x => x ≤ o
  | _, _, _ => True

/-- Output coordinate `o` certainly reads operand coordinate `x`. -/
def Mode.Lo : Mode → Nat → Nat → Prop
  | .point, o, x => x = o
  | .pfx, o, x => x ≤ o
  | .whole, _, _ => True
  | _, _, _ => False

theorem le_join_left (a b : Mode) : a.le (a.join b) := by
  unfold Mode.le
  cases a <;> cases b <;> rfl

theorem le_join_right (a b : Mode) : b.le (a.join b) := by
  unfold Mode.le
  cases a <;> cases b <;> rfl

theorem join_le {a b c : Mode} (ha : a.le c) (hb : b.le c) : (a.join b).le c := by
  unfold Mode.le at *
  cases a <;> cases b <;> cases c <;> simp_all [Mode.join]

theorem up_mono {a b : Mode} (h : a.le b) {o x : Nat} (hu : a.Up o x) : b.Up o x := by
  unfold Mode.le at h
  cases a <;> cases b <;> simp_all [Mode.join, Mode.Up]

/-- A path's reading allows all its instructions' readings allow together. -/
theorem then_up {a b : Mode} {o y x : Nat} (ha : a.Up o y) (hb : b.Up y x) : (a.then b).Up o x := by
  cases a <;> cases b <;> simp_all [Mode.then, Mode.Up] <;> omega

/-- What a path's reading calls certain is certain through each instruction. -/
theorem then_lo {a b : Mode} {o x : Nat} (h : (a.then b).Lo o x) : ∃ y, a.Lo o y ∧ b.Lo y x := by
  cases a <;> cases b <;> simp_all [Mode.then, Mode.Lo]
  all_goals first | exact ⟨x, by omega⟩ | exact ⟨o, by omega⟩ | exact ⟨0, by omega⟩ | skip

theorem Mode.le_refl (a : Mode) : a.le a := by
  unfold Mode.le; cases a <;> rfl

theorem Mode.le_trans {a b c : Mode} (h1 : a.le b) (h2 : b.le c) : a.le c := by
  unfold Mode.le at *; cases a <;> cases b <;> cases c <;> simp_all [Mode.join]

theorem Mode.beq_iff {a b : Mode} : (a == b) = true ↔ a = b := by
  cases a <;> cases b <;> decide

theorem Mode.le_top (a : Mode) : a.le .top := by
  unfold Mode.le; cases a <;> rfl

/-! ### Joining paths -/

theorem get_cons (k : Nat) (m : Mode) (c : Ctx) (l : Nat) :
    Ctx.get ((k, m) :: c) l = if k = l then m else c.get l := by
  by_cases h : k = l <;> simp [Ctx.get, h]

theorem get_joinCtx (a b : Ctx) (l : Nat) :
    (a.get l).le ((joinCtx a b).get l) ∧ (b.get l).le ((joinCtx a b).get l) := by
  induction a with
  | nil => exact ⟨Mode.le_top _, Mode.le_top _⟩
  | cons p a ih =>
    obtain ⟨k, m⟩ := p
    have e : joinCtx ((k, m) :: a) b = (k, m.join (b.get k)) :: joinCtx a b := rfl
    rw [e, get_cons, get_cons]
    by_cases h : k = l
    · subst h; simp only [ite_true]; exact ⟨le_join_left _ _, le_join_right _ _⟩
    · simpa [h] using ih

theorem fold_ge (hs : List Hit) (c : Ctx) (l : Nat) :
    (c.get l).le ((hs.foldl (fun c h => joinCtx c h.ctx) c).get l) ∧
      ∀ h ∈ hs, (h.ctx.get l).le ((hs.foldl (fun c h => joinCtx c h.ctx) c).get l) := by
  induction hs generalizing c with
  | nil => simp [Mode.le_refl]
  | cons h hs ih =>
    obtain ⟨ih1, ih2⟩ := ih (joinCtx c h.ctx)
    have g := get_joinCtx c h.ctx l
    simp only [List.foldl_cons]
    refine ⟨Mode.le_trans g.1 ih1, fun h' hm => ?_⟩
    rcases List.mem_cons.1 hm with rfl | hm
    · exact Mode.le_trans g.2 ih1
    · exact ih2 h' hm

theorem fold_lag (hs : List Hit) (n : Nat) :
    hs.foldl (fun n h => min n h.lag) n ≤ n ∧ ∀ h ∈ hs, hs.foldl (fun n h => min n h.lag) n ≤ h.lag := by
  induction hs generalizing n with
  | nil => simp
  | cons h hs ih =>
    obtain ⟨ih1, ih2⟩ := ih (min n h.lag)
    simp only [List.foldl_cons]
    refine ⟨by omega, fun h' hm => ?_⟩
    rcases List.mem_cons.1 hm with rfl | hm
    · omega
    · exact ih2 h' hm

/-- `h` reaches op input `i`. -/
def Reaches (t : Term) (i : Nat) (h : Hit) : Prop := ∃ ls, node t h.node = Node.input i ls

theorem mine_iff (t : Term) (i : Nat) (h : Hit) :
    (match node t h.node with | .input j _ => j == i | _ => false) = true ↔ Reaches t i h := by
  unfold Reaches
  generalize node t h.node = nd
  cases nd <;> simp

theorem reach_spec {t : Term} {hits : List Hit} {i : Nat} {r : Reach} (hr : reach t hits i = some r) :
    ∃ h0 hs, (∀ h, h ∈ h0 :: hs ↔ h ∈ hits ∧ Reaches t i h) ∧
      r.ctx = hs.foldl (fun c h => joinCtx c h.ctx) h0.ctx ∧
      r.lag = hs.foldl (fun n h => min n h.lag) h0.lag ∧
      (r.realized = true → ∃ h ∈ h0 :: hs, sameCtx r.ctx h.ctx = true) ∧
      (r.live = false → ∀ h ∈ hits, Reaches t i h → h.sel = true) := by
  unfold reach at hr
  dsimp only at hr
  generalize hmine : List.filter _ hits = mine at hr
  have hm : ∀ x, x ∈ mine ↔ x ∈ hits ∧ Reaches t i x := fun x => by
    rw [← hmine, List.mem_filter]; exact and_congr_right fun _ => mine_iff t i x
  cases mine with
  | nil => simp at hr
  | cons h hs =>
    simp only [Option.some.injEq] at hr
    subst hr
    refine ⟨h, hs, hm, rfl, rfl, fun hz => ?_, fun hf x hx hx' => ?_⟩
    · obtain ⟨x, hx, hr⟩ := List.any_eq_true.1 hz
      exact ⟨x, hx, (Bool.and_eq_true_iff.1 hr).2⟩
    · simpa using List.any_eq_false.1 hf x ((hm x).2 ⟨hx, hx'⟩)

/-- Every path's reading of each label is below the joined one. -/
theorem reach_upper {t : Term} {hits : List Hit} {i : Nat} {r : Reach} (hr : reach t hits i = some r)
    {h : Hit} (hh : h ∈ hits) (hi : Reaches t i h) (l : Nat) :
    (h.ctx.get l).le (r.ctx.get l) := by
  obtain ⟨h0, hs, hmem, hctx, -, -, -⟩ := reach_spec hr
  obtain ⟨g1, g2⟩ := fold_ge hs h0.ctx l
  rw [hctx]
  rcases List.mem_cons.1 ((hmem h).2 ⟨hh, hi⟩) with e | hm
  · rw [e]; exact g1
  · exact g2 h hm

/-- A realised reading is one path's own, at its lag or later. -/
theorem reach_realized {t : Term} {hits : List Hit} {i : Nat} {r : Reach} (hr : reach t hits i = some r)
    (hz : r.realized = true) :
    ∃ h ∈ hits, Reaches t i h ∧ r.lag ≤ h.lag ∧
      ∀ l m, (l, m) ∈ r.ctx → h.ctx.get l = m := by
  obtain ⟨h0, hs, hmem, -, hlag, hreal, -⟩ := reach_spec hr
  obtain ⟨h, hm, hsame⟩ := hreal hz
  obtain ⟨hh, hi⟩ := (hmem h).1 hm
  refine ⟨h, hh, hi, ?_, fun l m hlm => ?_⟩
  · obtain ⟨f1, f2⟩ := fold_lag hs h0.lag
    rw [hlag]
    rcases List.mem_cons.1 hm with e | hm
    · rw [e]; exact f1
    · exact f2 h hm
  · exact Mode.beq_iff.1 (List.all_eq_true.1 hsame (l, m) hlm)

/-- No gradient path (outside a `sel`) reaches an input `reach` calls detached, and its lag is every path's least. -/
theorem reach_live {t : Term} {hits : List Hit} {i : Nat} {r : Reach} (hr : reach t hits i = some r) :
    (r.live = false → ∀ h ∈ hits, Reaches t i h → h.sel = true) ∧
      ∀ h ∈ hits, Reaches t i h → r.lag ≤ h.lag := by
  obtain ⟨h0, hs, hmem, -, hlag, -, hdet⟩ := reach_spec hr
  refine ⟨hdet, fun h hh hi => ?_⟩
  obtain ⟨f1, f2⟩ := fold_lag hs h0.lag
  rw [hlag]
  rcases List.mem_cons.1 ((hmem h).2 ⟨hh, hi⟩) with e | hm
  · rw [e]; exact f1
  · exact f2 h hm

/-! ### Dependence through a shared subterm -/

abbrev Coord := Nat → Nat

/-- A path to an operand entry follows one instruction's index relation at each step. -/
inductive Depends (edge : Nat → Coord → Nat → Coord → Prop) (i : Nat) (x : Coord) : Nat → Coord → Prop
  | here : Depends edge i x i x
  | via {n y a z} : a < n → edge n y a z → Depends edge i x a z → Depends edge i x n y

def Hit.Allows (h : Hit) (o x : Coord) : Prop := ∀ l, (h.ctx.get l).Up (o l) (x l)

theorem merge_upper (h : Hit) (hs : List Hit) {a : Hit} (ha : a ∈ h :: hs) (l : Nat) :
    (a.ctx.get l).le ((merge h hs).ctx.get l) := by
  obtain ⟨hl, hr⟩ := fold_ge hs h.ctx l
  rcases List.mem_cons.1 ha with rfl | ha
  · exact hl
  · exact hr a ha

theorem distribute_keeps (f : Hit → List Hit) (n : Nat) {h : Hit} {hs : List Hit} (hh : h ∈ hs) :
    h ∈ distribute f n hs := by
  unfold distribute
  split
  · exact hh
  · exact List.mem_append_right _ hh

/-- One step is sound if each indexed operand entry gets a message allowing it. -/
def Transfers (f : Hit → List Hit) (edge : Nat → Coord → Nat → Coord → Prop) : Prop :=
  ∀ (h : Hit) (o y : Coord) (a : Nat) (z : Coord), h.Allows o y → edge h.node y a z →
    ∃ b ∈ f h, b.node = a ∧ b.Allows o z

theorem sweep_upper {f : Hit → List Hit} {edge : Nat → Coord → Nat → Coord → Prop} (ht : Transfers f edge)
    {i : Nat} {o x : Coord} (k : Nat) {hs : List Hit} {h : Hit} (hh : h ∈ hs) (hk : h.node < k)
    {y : Coord} (hu : h.Allows o y) (hd : Depends edge i x h.node y) :
    ∃ b ∈ (List.range k).foldr (distribute f) hs, b.node = i ∧ b.Allows o x := by
  induction k generalizing h hs y with
  | zero => omega
  | succ k ih =>
    rw [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil]
    by_cases hn : h.node = k
    · rw [hn] at hd
      cases hd with
      | here =>
        have keep : ∀ ns : List Nat, h ∈ ns.foldr (distribute f) (distribute f i hs) := by
          intro ns
          induction ns with
          | nil => exact distribute_keeps _ _ hh
          | cons n ns hn => exact distribute_keeps _ _ hn
        exact ⟨h, keep _, hn, hu⟩
      | @via _ _ a z ha he hd =>
        have mem : h ∈ hs.filter (·.node == k) := List.mem_filter.2 ⟨hh, by simp [hn]⟩
        unfold distribute
        generalize hlist : List.filter _ hs = ls at mem ⊢
        cases ls with
        | nil => simp at mem
        | cons p ps =>
          have hp := List.mem_filter.1 (show p ∈ hs.filter (·.node == k) by rw [hlist]; simp)
          have eq : (merge p ps).node = k := by simpa [merge] using hp.2
          have hm : (merge p ps).Allows o y := fun l => up_mono (merge_upper p ps mem l) (hu l)
          rw [← eq] at he
          obtain ⟨b, hb, eb, ub⟩ := ht _ o y a z hm he
          exact ih (List.mem_append_left _ hb) (eb.symm ▸ ha) ub (eb.symm ▸ hd)
    · exact ih (distribute_keeps _ _ hh) (by omega) hu hd

/-- A particular build gives each label its extent, and evaluates the count operands of instructions. -/
structure Build where
  extent : Nat → Nat
  value : Size → Int

def flatIndex (b : Build) (ls : List Nat) (x : Coord) : Nat :=
  ls.foldl (fun n l => n * b.extent l + x l) 0

def fromEnd (n : Nat) (i : Int) : Int := if i < 0 then n + i else i

/-- Coordinate relation of an instruction. Packed spatial windows and unknown maps are unconstrained here. -/
def Action.Read (b : Build) (l : Nat) (y z : Coord) : Action → Prop
  | .copy => z l = y l
  | .bind => True
  | .earlier w => z l = y l ∧ z l ≤ y w
  | .table w rows => (rows.getD (y w) []).getD (z l) 0 ≠ 0
  | .affine w tap [f] =>
    let j := (tap.map y).getD 0
    (z l : Int) = b.value f.stride * y w + b.value f.dilation * j - b.value f.lo
  | .affine .. | .unknown => True
  | .roll w s _ => (z l : Int) = ((y w : Int) - b.value s) % b.extent l
  | .pick i => (z l : Int) = fromEnd (b.extent l) i
  | .gather w ids => ∃ j, ids[y w]? = some j ∧ (z l : Int) = fromEnd (b.extent l) j
  | .slice w a c s =>
    let ij := TensorEngine.Core.Reads.indices (b.extent l) a c s
    (z l : Int) = ij.1 + (y w : Int) * ij.2.2
  | .part w i axes => y w = ((axes.take i).map b.extent).sum + z l
  | .radix axes outs => flatIndex b axes z = flatIndex b outs y

/-- An instruction may consult this operand entry. Uses of a slot across time are treated separately. -/
def Step (t : Term) (b : Build) (n : Nat) (y : Coord) (a : Nat) (z : Coord) : Prop :=
  ∃ e ∈ arcs t (node t n), e.arg = a ∧ ∀ l ∈ (node t a).labels, (e.action l).Read b l y z

theorem onLabels_get (ls : List Nat) (f : Nat → Mode) (l : Nat) :
    (onLabels ls f).get l = if l ∈ ls then f l else .top := by
  induction ls with
  | nil => rfl
  | cons a ls ih =>
    change Ctx.get ((a, f a) :: onLabels ls f) l = _
    rw [get_cons, ih]
    by_cases h : a = l <;> simp [h, Ne.symm]

theorem transfer_up (ctx : Ctx) (b : Build) (o y z : Coord) (l : Nat) (op : Action)
    (hu : ∀ j, (ctx.get j).Up (o j) (y j)) (he : op.Read b l y z) :
    (transfer ctx l op).Up (o l) (z l) := by
  cases op with
  | copy => rw [show z l = y l from he]; exact hu l
  | earlier w =>
    have hz : z l = y l ∧ z l ≤ y w := he
    rw [hz.1]
    exact hu l
  | affine w tap frame =>
    simp only [transfer]
    split
    · cases ctx.get w <;> trivial
    · trivial
  | _ => trivial

theorem send_transfers (t : Term) (b : Build) (body : Body) :
    Transfers (send t body) (Step t b) := by
  intro h o y a z hu he
  obtain ⟨e, he, rfl, hm⟩ := he
  refine ⟨e.emit t h, ?_, rfl, ?_⟩
  · have eq : send t body h = (arcs t (node t h.node)).map (fun a => a.emit t h) := by
      unfold send
      dsimp only
      cases hnd : node t h.node <;> first | rfl | simp [hnd, arcs] at he
    rw [eq]
    exact List.mem_map.2 ⟨e, he, rfl⟩
  · intro l
    simp only [Arc.emit, onLabels_get]
    split
    · exact transfer_up h.ctx b o y z l _ hu (hm l ‹_›)
    · trivial

/-- The contexts the engine computes at op inputs cover every dependence path in an acyclic body. -/
theorem analyse_upper (t : Term) (b : Build) {i n : Nat} {ls : List Nat} {o x : Coord}
    (hi : node t n = .input i ls) (hd : Depends (Step t b) n x t.root o) :
    ∃ r, reach t (analyse t) i = some r ∧ ∀ l, (r.ctx.get l).Up (o l) (x l) := by
  let c := onLabels (node t t.root).labels fun _ => .point
  let seed : Hit := {node := t.root, ctx := c, sel := false, lag := 0,
                     indices := c.map fun (l, _) => (l, [.output l])}
  have hu : seed.Allows o o := by
    intro l
    simp only [seed, c, onLabels_get]
    split <;> trivial
  obtain ⟨a, ha, hn, hu⟩ := sweep_upper (send_transfers t b (analyseFrom t t.nodes.size)) (t.root + 1)
    (hs := [seed]) (h := seed) (by simp) (Nat.lt_succ_self _) hu hd
  change a ∈ analyse t at ha
  have hr : Reaches t i a := ⟨ls, hn.symm ▸ hi⟩
  cases h : reach t (analyse t) i with
  | none =>
    have mem : a ∈ (analyse t).filter (fun h => match node t h.node with
        | .input j _ => j == i | _ => false) := List.mem_filter.2 ⟨ha, (mine_iff t i a).2 hr⟩
    unfold reach at h
    dsimp only at h
    split at h
    · rename_i eq
      exact False.elim (List.ne_nil_of_mem mem eq)
    · contradiction
  | some r => exact ⟨r, rfl, fun l => up_mono (reach_upper h ha hr l) (hu l)⟩

/-! ### Recurrences -/

/-- The state's reading: where `grow` only raises readings, above the seed and a fixpoint of `grow` on its labels, or
    every label of `ls` top. -/
theorem settle_sound (grow : Ctx → Ctx) (seed : Ctx) (ls : List Nat)
    (inflate : ∀ (s : Ctx) l, (s.get l).le ((grow s).get l)) :
    let s : Ctx := settle grow seed ls
    (∀ l, (seed.get l).le (s.get l)) ∧ grow s = s
      ∨ s = onLabels ls fun _ => .top := by
  have iter : ∀ (xs : List Nat) (c : Ctx) l,
      (c.get l).le ((xs.foldl (fun s _ => grow s) c).get l) := by
    intro xs
    induction xs with
    | nil => intro c l; exact Mode.le_refl _
    | cons _ xs ih => intro c l; exact Mode.le_trans (inflate c l) (ih (grow c) l)
  unfold settle
  by_cases h : grow ((List.range (3 * ls.length + 1)).foldl (fun s _ => grow s) seed) =
      (List.range (3 * ls.length + 1)).foldl (fun s _ => grow s) seed
  · left
    simp only [h, ↓reduceIte]
    exact ⟨iter _ seed, trivial⟩
  · right
    simp only [h, ↓reduceIte]

/-! ### The map -/

/-- `passes` only where every dim named once by both the input and the output is one label, read at its own
    coordinate (so `Map.Shared`'s coordinatewise read is the term's). -/
theorem passes_shared {ctx : Ctx} {x y : Dims} (h : passes ctx x y = true) {d : String} {l : Nat}
    (hx : (d, l) ∈ x) (cx : (names x).count d = 1) (cy : (names y).count d = 1) :
    (d, l) ∈ y ∧ ctx.get l = .point := by
  unfold passes at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  have hs : (d, l) ∈ x.filter fun (d, _) => (names x).count d == 1 && (names y).count d == 1 :=
    List.mem_filter.2 ⟨hx, by simp [cx, cy]⟩
  obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.1 (List.all_eq_true.1 h.2 _ hs)
  obtain ⟨p, hp, hpl⟩ : ∃ p, y.find? (·.1 == d) = some p ∧ p.2 = l := by
    cases e : y.find? (·.1 == d) <;> simp_all
  have hd : p.1 = d := by simpa using List.find?_some hp
  refine ⟨?_, Mode.beq_iff.1 h2⟩
  have : p = (d, l) := Prod.ext hd hpl
  exact this ▸ List.mem_of_find?_eq_some hp

/-- A dim of the input is local only where each of its axes is read at its own coordinate, at its own example, at
    its own other positions and at its own lead position or a window of them. -/
theorem localAlong_true {t : Term} {ls : List Nat} {ctx : Ctx} {x : Dims} {d : String}
    (h : localAlong t ls ctx x (some d) = some true) :
    (∃ e ∈ x, e.1 = d) ∧ (∀ e ∈ x, e.1 = d → ctx.get e.2 = .point) ∧
      (∀ l ∈ ls, (labelOf t l).sort = .batch → ctx.get l = .point) ∧
      (∀ l ∈ ls, (labelOf t l).sort = .position → lead t ls ≠ some l → ctx.get l = .point) ∧
      ∀ p, lead t ls = some p → ctx.get p = .point ∨ ctx.get p = .window := by
  unfold localAlong at h
  split at h
  · cases h
  · simp only at h
    by_cases he : (x.filter (·.1 == d)).isEmpty = true
    · simp [he] at h
    · simp only [he, Bool.false_eq_true, ↓reduceIte, Option.some.injEq, Bool.and_eq_true] at h
      obtain ⟨⟨⟨hb, ho⟩, hp⟩, hall⟩ := h
      refine ⟨?_, fun e he' hd => ?_, fun l hl hb' => ?_, fun l hl hs hne => ?_, fun p hpl => ?_⟩
      · obtain ⟨l, hl⟩ : ∃ l, (d, l) ∈ x := by simpa using he
        exact ⟨(d, l), hl, rfl⟩
      · exact Mode.beq_iff.1 (List.all_eq_true.1 hall e (List.mem_filter.2 ⟨he', by simp [hd]⟩))
      · have := List.all_eq_true.1 hb l hl
        simp [hb'] at this
        exact Mode.beq_iff.1 (this.resolve_left (by decide))
      · have := List.all_eq_true.1 ho l hl
        have hlead : (some l == lead t ls) = false := by simpa using fun e => hne e.symm
        simp only [hs, hlead, Bool.or_eq_true, Bool.false_eq_true, or_false] at this
        rcases this with e | e
        · exact absurd e (by decide)
        · exact Mode.beq_iff.1 e
      · simp [hpl] at hp
        rcases hp with hp | hp <;> simp [Mode.beq_iff.1 hp]

end TensorEngine.Core.Term
