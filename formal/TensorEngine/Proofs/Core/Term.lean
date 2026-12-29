/- Structural dependence in a labelled term. `Step` relates a coordinate to the entries consulted by one
   instruction. `analyse_upper` proves that every such path in a DAG is covered by both the modes and the index
   expressions from the reverse sweep. `analyse_certain` proves product coverage for dense unguarded bodies.
   `time_upper` and `time_certain` treat the loop separately, given the time edges of one step. The structural
   model does not assert numerical sensitivity, floating point behaviour or the wire encoding. -/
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
      (r.realized = true → ∃ h ∈ h0 :: hs, h.realized = true ∧ sameCtx r.ctx h.ctx = true ∧ h.sel = false ∧ h.lag = r.lag) ∧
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
      obtain ⟨ha,hb⟩ := Bool.and_eq_true_iff.1 hr
      obtain ⟨hz,hc⟩ := Bool.and_eq_true_iff.1 ha
      obtain ⟨hs,he⟩ := Bool.and_eq_true_iff.1 hb
      exact ⟨x, hx, hz, hc, by simpa using hs, by simpa [merge] using he⟩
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
  obtain ⟨h, hm, -, hsame, -, -⟩ := hreal hz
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

/-- A path to an operand entry follows one instruction's index relation at each step. -/
inductive Depends (edge : Nat → Coord → Nat → Coord → Prop) (i : Nat) (x : Coord) : Nat → Coord → Prop
  | here : Depends edge i x i x
  | via {n y a z} : a < n → edge n y a z → Depends edge i x a z → Depends edge i x n y

/-- A particular build gives each label its extent, and evaluates the count operands of instructions. -/
structure Build where
  extent : Nat → Nat
  value : Size → Int

def Test.BandHolds (b : Build) (x : Coord) : Test → Prop
  | .band i j m n w => x i ≤ x j ∧ (x m : Int) < (x n : Int) + b.value w
  | _ => False

/-- A row claimed covered has a witness in the unmasked input at each query, under the encoded
    count and layout premises (positive graph dims, literals exact, keys on the query positions). -/
theorem Test.coversPair_sound (b : Build) (k q : Nat) (test : Test) (x : Coord)
    (dims : ∀ d, 0 < b.value (.dim d)) (lit : ∀ n, b.value (.lit n) = n)
    (aligned : b.extent k = b.extent q) (query : x q < b.extent q)
    (covered : test.coversPair k q = true) :
    ∃ y : Coord, y q = x q ∧ y k < b.extent k ∧ (∀ i, i ≠ k → y i = x i) ∧ test.BandHolds b y := by
  cases test with
  | band i j m n w =>
    simp [Test.coversPair] at covered
    obtain ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, hw⟩ := covered
    have pos : 0 < b.value w := by
      cases w <;> simp_all
    refine ⟨fun l => if l = n then x m else x l, ?_, ?_, ?_, ?_⟩
    · simp
    · simp [aligned, query]
    · intro l h
      simp [h]
    · simp [Test.BandHolds]
      omega
  | _ => simp [Test.coversPair] at covered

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
    let j : Int := (tap.map y).getD 0
    ∃ k, (k = j ∨ k = b.value f.kernel - 1 - j) ∧
      let i := b.value f.stride * y w + b.value f.dilation * k - b.value f.lo
      (0 ≤ i → i < b.extent l → (z l : Int) = i)
  | .affine .. | .unknown => True
  | .roll w s _ => (z l : Int) = ((y w : Int) - b.value s) % b.extent l
  | .pick i => (z l : Int) = fromEnd (b.extent l) i
  | .gather w ids => ∃ j, ids[y w]? = some j ∧ (z l : Int) = fromEnd (b.extent l) j
  | .slice w a c s =>
    let ij := TensorEngine.Core.Reads.indices (b.extent l) a c s
    (z l : Int) = ij.1 + (y w : Int) * ij.2.2
  | .part w i axes => y w = ((axes.take i).map b.extent).sum + z l
  | .radix axes outs => flatIndex b axes z = flatIndex b outs y

/-- A symbolic coordinate denotes the values obtained by evaluating its index maps from an output entry. -/
def Expr.May (b : Build) (o : Coord) (v : Nat) : Expr → Prop
  | .unknown | .bound _ => True
  | .output l => v = o l
  | .apply l op e => ∃ y z : Coord, e.May b o (y (op.source l)) ∧ op.Read b l y z ∧ z l = v

def Includes (b : Build) (o : Coord) (v : Nat) (es : List Expr) := ∃ e ∈ es, e.May b o v

def Describes (b : Build) (o x : Coord) (xs : Indices) := ∀ l, Includes b o (x l) (lookup xs l)

theorem any_index (b : Build) (o : Coord) (v : Nat) : Includes b o v [.unknown] :=
  ⟨_, .head _, trivial⟩

theorem substitute_may {b : Build} {o y z : Coord} {xs : Indices} (hy : Describes b o y xs)
    (l : Nat) (op : Action) (he : op.Read b l y z) : Includes b o (z l) (substitute xs l op) := by
  have mapped : Includes b o (z l) ((lookup xs (op.source l)).map (.apply l op ·)) := by
    obtain ⟨e, hm, hv⟩ := hy (op.source l)
    exact ⟨_, List.mem_map.2 ⟨e, hm, rfl⟩, y, z, hv, he, rfl⟩
  have single : Includes b o (z l) [.apply l op .unknown] :=
    ⟨_, .head _, y, z, trivial, he, rfl⟩
  cases op with
  | copy =>
    rw [show z l = y l from he]
    exact hy l
  | bind => exact ⟨_, .head _, trivial⟩
  | unknown => exact any_index _ _ _
  | pick => exact single
  | radix =>
    simp only [substitute]
    split <;> first | exact single | exact any_index _ _ _
  | affine =>
    simp only [substitute]
    split <;> first | exact mapped | exact any_index _ _ _
  | _ => exact mapped

theorem lookup_cons (l i : Nat) (es : List Expr) (xs : Indices) :
    lookup ((i, es) :: xs) l = if l = i then es else lookup xs l := by
  by_cases h : l = i
  · subst i
    simp [lookup]
  · simp only [lookup, List.lookup_cons, show (l == i) = false by simp [h], h, ite_false]

theorem joinIndices_may {b : Build} {o : Coord} {v : Nat} {xs ys : Indices} {l : Nat}
    (h : Includes b o v (lookup xs l) ∨ Includes b o v (lookup ys l)) :
    Includes b o v (lookup (joinIndices xs ys) l) := by
  induction xs with
  | nil => exact any_index _ _ _
  | cons a xs ih =>
    obtain ⟨i, es⟩ := a
    unfold joinIndices
    rw [List.map_cons, lookup_cons]
    rw [lookup_cons] at h
    by_cases eq : l = i
    · subst i
      simp only [ite_true] at h ⊢
      split
      · exact any_index _ _ _
      · rcases h with ⟨e, hm, hv⟩ | ⟨e, hm, hv⟩
        · exact ⟨e, List.mem_eraseDups.2 (List.mem_append_left _ hm), hv⟩
        · exact ⟨e, List.mem_eraseDups.2 (List.mem_append_right _ hm), hv⟩
    · simp only [eq, ite_false] at h ⊢
      exact ih h

theorem merge_indices (b : Build) (o x : Coord) (h : Hit) (hs : List Hit) {a : Hit}
    (ha : a ∈ h :: hs) (hu : Describes b o x a.indices) : Describes b o x (merge h hs).indices := by
  have join : ∀ (ls : List Hit) (xs : Indices),
      Describes b o x xs ∨ a ∈ ls → Describes b o x (ls.foldl (fun c y => joinIndices c y.indices) xs) := by
    intro ls
    induction ls with
    | nil => simp
    | cons h hs ih =>
      intro xs hx
      apply ih
      rcases hx with hx | ha
      · exact .inl (fun l => joinIndices_may (.inl (hx l)))
      rcases List.mem_cons.1 ha with rfl | ha
      · exact .inl (fun l => joinIndices_may (.inr (hu l)))
      · exact .inr ha
  apply join hs h.indices
  rcases List.mem_cons.1 ha with rfl | ha
  · exact .inl hu
  · exact .inr ha

theorem emit_indices (t : Term) (b : Build) (o y z : Coord) (h : Hit) (e : Arc)
    (hy : Describes b o y h.indices) (he : ∀ l ∈ (node t e.arg).labels, (e.action l).Read b l y z) :
    Describes b o z (e.emit t h).indices := by
  intro l
  simp only [Arc.emit]
  generalize (node t e.arg).labels = ls at he ⊢
  induction ls with
  | nil => exact any_index _ _ _
  | cons i ls ih =>
    rw [List.map_cons, lookup_cons]
    split
    · subst i
      exact substitute_may hy _ _ (he l (by simp))
    · exact ih (fun j hj => he j (List.mem_cons_of_mem _ hj))

theorem seed_indices (b : Build) (o : Coord) (ctx : Ctx) :
    Describes b o o (ctx.map fun (l, _) => (l, [.output l])) := by
  intro l
  induction ctx with
  | nil => exact any_index _ _ _
  | cons h ctx ih =>
    obtain ⟨i,m⟩ := h
    rw [List.map_cons, lookup_cons]
    split
    · subst i
      exact ⟨_, .head _, rfl⟩
    · exact ih

def Hit.Allows (h : Hit) (b : Build) (o origin x : Coord) : Prop :=
  (∀ l, (h.ctx.get l).Up (o l) (x l)) ∧ Describes b origin x h.indices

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
def Transfers (b : Build) (f : Hit → List Hit) (edge : Nat → Coord → Nat → Coord → Prop) : Prop :=
  ∀ (h : Hit) (o origin y : Coord) (a : Nat) (z : Coord), h.Allows b o origin y → edge h.node y a z →
    ∃ m ∈ f h, m.node = a ∧ m.Allows b o origin z

theorem sweep_upper {b : Build} {f : Hit → List Hit} {edge : Nat → Coord → Nat → Coord → Prop} (ht : Transfers b f edge)
    {i : Nat} {o origin x : Coord} (k : Nat) {hs : List Hit} {h : Hit} (hh : h ∈ hs) (hk : h.node < k)
    {y : Coord} (hu : h.Allows b o origin y) (hd : Depends edge i x h.node y) :
    ∃ m ∈ (List.range k).foldr (distribute f) hs, m.node = i ∧ m.Allows b o origin x := by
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
          have hm : (merge p ps).Allows b o origin y :=
            ⟨fun l => up_mono (merge_upper p ps mem l) (hu.1 l), merge_indices b origin y p ps mem hu.2⟩
          rw [← eq] at he
          obtain ⟨b, hb, eb, ub⟩ := ht _ o origin y a z hm he
          exact ih (List.mem_append_left _ hb) (eb.symm ▸ ha) ub (eb.symm ▸ hd)
    · exact ih (distribute_keeps _ _ hh) (by omega) hu hd

/-- An instruction may consult this operand entry. Uses of a slot across time are treated separately. -/
def Step (t : Term) (b : Build) (n : Nat) (y : Coord) (a : Nat) (z : Coord) : Prop :=
  ∃ e ∈ arcs t (node t n), e.arg = a ∧ ∀ l ∈ (node t a).labels, (e.action l).Read b l y z

def Inside (b : Build) (ls : List Nat) (x : Coord) := ∀ l ∈ ls, x l < b.extent l

private def Literals (t : Term) (b : Build) :=
  ∀ l, (labelOf t l).extent = .lit 1 → b.extent l = 1

/-- Primal and directional derivative at all-one inputs, in the nonnegative
    polynomial fragment of the executed DAG. The direction is one on slot i.
    A positive tangent is a witness against an identically zero pullback, not a
    non-cancellation claim at a particular sample. -/
inductive GridJet (t : Term) (b : Build) (i : Nat) : Nat → Coord → Nat → Nat → Prop
  | input {n j ls o} : node t n = .input j ls → GridJet t b i n o 1 (if i = j then 1 else 0)
  | move {n ls a axes ix o z v d} : node t n = .move ls [(a, axes, ix)] →
      (ix = .copy ∨ ix = .pick 0) → Step t b n o a z → Inside b (node t a).labels z →
      GridJet t b i a z v d → GridJet t b i n o v d
  | add {n ls a c o v w d e} : node t n = .co ls "add" [a,c] →
      GridJet t b i a o v d → GridJet t b i c o w e → GridJet t b i n o (v+w) (d+e)
  | mul {n ls a c o v w d e} : node t n = .co ls "mul" [a,c] →
      GridJet t b i a o v d → GridJet t b i c o w e → GridJet t b i n o (v*w) (d*w+v*e)

private def UnitWitness (t : Term) (b : Build) (i n : Nat) (o : Coord) :=
  ∃ a ls x, node t a = .input i ls ∧ unitGrid t ls ∧ Inside b ls x ∧ Depends (Step t b) a x n o

private theorem gridMove_sound {t : Term} {b : Build} (lit : Literals t b) {n a : Nat}
    {dst axes : List Nat} {ix : Action} (hn : node t n = .move dst [(a, axes, ix)])
    (ht : gridMove t (node t a).labels dst axes ix) (o : Coord) (ho : Inside b dst o) :
    (ix = .copy ∨ ix = .pick 0) ∧ ∃ z, Inside b (node t a).labels z ∧ Step t b n o a z := by
  simp only [gridMove, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, List.isEmpty_iff] at ht
  let z : Coord := fun l => if axes.contains l then 0 else o l
  have both (l) (hl : l ∈ (node t a).labels) :
      z l < b.extent l ∧ (if axes.contains l then ix else Action.copy).Read b l o z := by
    have hh := List.all_eq_true.mp ht.2 l hl
    by_cases h : l ∈ axes
    · have pick : ix = .pick 0 := ht.1.resolve_left (by
        rintro ⟨_,rfl⟩
        simp at h)
      simp [h, unitPosition] at hh
      simp [z, h, pick, lit l hh.2, Action.Read, fromEnd]
    · simp [h] at hh
      simp [z, h, ho l hh, Action.Read]
  have ix' : ix = .copy ∨ ix = .pick 0 := ht.1.imp_left And.left
  refine ⟨ix',z,fun l h => (both l h).1,?_⟩
  have via := fun l h => (both l h).2
  rcases ix' with rfl | rfl <;> simpa [Step, hn, arcs] using via

private def GridSound (t : Term) (b : Build) (i n m : Nat) :=
  ∀ o, Inside b (node t n).labels o → ∃ v d, GridJet t b i n o v d ∧ 0 < v ∧
    (m.testBit i → 0 < d ∧ UnitWitness t b i n o)

private theorem gridJets_sound {t : Term} {b : Build} (lit : Literals t b) (i k : Nat) :
    ∀ n m, (gridJets t k)[n]? = some (some m) → GridSound t b i n m := by
  induction k with
  | zero => simp [gridJets]
  | succ k ih =>
    intro n m hn
    rw [gridJets, Array.getElem?_push] at hn
    split at hn
    · rename_i eq
      subst n
      simp only [Option.some.injEq, gridStep] at hn
      intro o ho
      split at hn <;> try contradiction
      · rename_i j ls h
        split at hn <;> try contradiction
        cases hn
        refine ⟨_,_,.input h,by decide,?_⟩
        intro bit
        by_cases active : unitGrid t ls
        · simp [active, Nat.testBit_two_pow] at bit
          subst j
          rw [h] at ho
          exact ⟨by simp,_,ls,o,h,active,ho,.here⟩
        · simp [active] at bit
      · rename_i dst a axes ix h
        rw [h] at ho
        split at hn <;> try contradiction
        rename_i held
        obtain ⟨ok,z,hz,step⟩ := gridMove_sound lit h held o ho
        have prev := Option.join_eq_some_iff.mp hn
        obtain ⟨v,d,jet,pos,live⟩ := ih a m prev z hz
        refine ⟨v,d,.move h ok step hz jet,pos,fun hm => ?_⟩
        obtain ⟨hd,u,ls,x,hu,hg,hx,dep⟩ := live hm
        exact ⟨hd,u,ls,x,hu,hg,hx,.via (Array.getElem?_eq_some_iff.mp prev).choose step dep⟩
      · rename_i dst fn a c h
        rw [h] at ho
        split at hn <;> try contradiction
        rename_i valid
        simp [Option.bind_eq_some_iff, Option.join_eq_some_iff] at hn
        obtain ⟨ma,ha,mc,hc,rfl⟩ := hn
        simp at valid
        obtain ⟨⟨how,la⟩,lc⟩ := valid
        obtain ⟨v,d,jv,pv,lv⟩ := ih a ma ha o fun l hl => ho l (la l hl)
        obtain ⟨w,e,jw,pw,lw⟩ := ih c mc hc o fun l hl => ho l (lc l hl)
        have va : a < (gridJets t k).size := (Array.getElem?_eq_some_iff.mp ha).choose
        have vc : c < (gridJets t k).size := (Array.getElem?_eq_some_iff.mp hc).choose
        have step (p) (hp : p = a ∨ p = c) : Step t b (gridJets t k).size o p o := by
          rcases how with hf | hf <;> rcases hp with rfl | rfl <;>
            simp [Step, h, hf, arcs, Action.Read]
        have live (bit : (ma ||| mc).testBit i) :
            (0 < d ∨ 0 < e) ∧ UnitWitness t b i (gridJets t k).size o := by
          rcases Bool.or_eq_true_iff.mp (Nat.testBit_or _ _ _ ▸ bit) with hv | hw
          · obtain ⟨hd,u,ls,x,hu,hg,hx,dep⟩ := lv hv
            exact ⟨.inl hd,u,ls,x,hu,hg,hx,.via va (step a (.inl rfl)) dep⟩
          · obtain ⟨he,u,ls,x,hu,hg,hx,dep⟩ := lw hw
            exact ⟨.inr he,u,ls,x,hu,hg,hx,.via vc (step c (.inr rfl)) dep⟩
        rcases how with rfl | rfl
        · refine ⟨_,_,.add h jv jw,by omega,fun bit => ⟨?_, (live bit).2⟩⟩
          have := (live bit).1
          omega
        · refine ⟨_,_,.mul h jv jw,Nat.mul_pos pv pw,fun bit => ⟨?_, (live bit).2⟩⟩
          rcases (live bit).1 with hd | he
          · have := Nat.mul_pos hd pw
            omega
          · have := Nat.mul_pos pv he
            omega
    · exact ih n m hn

/-- At every output entry a positive tangent and a complete path to the
    selected slot at its sole position. -/
theorem unitGrid_sound {t : Term} {drops : Array Bool} {i : Nat} (h : (gridMask t drops).testBit i)
    (b : Build) (lit : ∀ l, (labelOf t l).extent = .lit 1 → b.extent l = 1)
    (o : Coord) (ho : Inside b (node t t.root).labels o) :
    (∀ n, n < t.nodes.size → ∀ dst a axes, node t n = .move dst [(a, axes, .pick 0)] →
      drops[n]? = some true) ∧
    (∃ v d, GridJet t b i t.root o v d ∧ 0 < d) ∧
    ∃ a ls x, node t a = .input i ls ∧ Inside b ls x ∧ Depends (Step t b) a x t.root o ∧
      ∀ l ∈ ls, (labelOf t l).sort = .position → b.extent l = 1 ∧ x l = 0 := by
  unfold gridMask at h
  split at h
  case isFalse => simp at h
  rename_i checked
  refine ⟨?_,?_⟩
  · intro n hn dst a axes he
    have hc := List.all_eq_true.mp checked n (List.mem_range.mpr hn)
    simpa [he] using hc
  cases hm : (gridJets t t.nodes.size)[t.root]? with
  | none => simp [hm] at h
  | some mask =>
    cases mask with
    | none => simp [hm] at h
    | some m =>
      simp [hm] at h
      obtain ⟨v,d,jet,_,live⟩ := gridJets_sound lit i _ _ _ hm o ho
      obtain ⟨hd,a,ls,x,ha,hg,hx,dep⟩ := live h
      refine ⟨⟨v,d,jet,hd⟩,a,ls,x,ha,hx,dep,?_⟩
      intro l hl hp
      have hh := List.all_eq_true.mp (Bool.and_eq_true_iff.mp hg).2 l (List.mem_filter.mpr ⟨hl, by
        rw [hp]
        rfl⟩)
      simp only [unitPosition, Bool.and_eq_true, beq_iff_eq] at hh
      have hlt := hx l hl
      rw [lit l hh.1.2] at hlt
      exact ⟨lit l hh.1.2, by omega⟩

private theorem offset_append (b : Build) (ls : List Nat) (l : Nat) (x : Coord) :
    flatIndex b (ls ++ [l]) x = flatIndex b ls x * b.extent l + x l := by
  simp [flatIndex, List.foldl_append]

/-- Row-major offsets are a bijection. The inverse writes only the digits of the block. -/
private theorem offsets (b : Build) (ls : List Nat) (nd : ls.Nodup) :
    (∀ x, Inside b ls x → flatIndex b ls x < (ls.map b.extent).prod) ∧
    (∀ (x : Coord) k, k < (ls.map b.extent).prod → ∃ y, Inside b ls y ∧ flatIndex b ls y = k ∧
      (∀ j, j ∉ ls → y j = x j) ∧
      ∀ z, Inside b ls z → flatIndex b ls z = k → ∀ j ∈ ls, z j = y j) := by
  rw [← List.reverse_reverse ls] at nd ⊢
  generalize ls.reverse = ds at nd ⊢
  induction ds with
  | nil =>
    simp [Inside, flatIndex]
    exact fun x => ⟨x, fun _ => rfl⟩
  | cons l ds ih =>
    rw [List.reverse_cons] at nd ⊢
    obtain ⟨hn, -, hd⟩ := List.nodup_append.mp nd
    obtain ⟨bound, inv⟩ := ih hn
    have split (x : Coord) : Inside b (ds.reverse ++ [l]) x ↔ Inside b ds.reverse x ∧ x l < b.extent l := by
      simp [Inside]
      grind
    simp only [List.map_append, List.map_singleton, List.prod_append, List.prod_singleton, offset_append, split]
    constructor
    · rintro x ⟨hx, h⟩
      have hh := Nat.mul_le_mul_right (b.extent l) (Nat.succ_le_of_lt (bound x hx))
      rw [Nat.succ_mul] at hh
      omega
    intro x k hk
    have pos := Nat.pos_of_lt_mul_left hk
    obtain ⟨y, hy, he, same, uniq⟩ := inv (fun j => if j = l then k % b.extent l else x j)
      (k / b.extent l) ((Nat.div_lt_iff_lt_mul pos).mpr hk)
    have yl : y l = k % b.extent l := by
      rw [same l (fun h => hd l h l (by simp) rfl)]
      simp
    refine ⟨y, ⟨hy, yl ▸ Nat.mod_lt _ pos⟩, ?_, ?_, ?_⟩
    · rw [he, yl, Nat.mul_comm, Nat.add_comm, Nat.mod_add_div]
    · intro j hj
      rw [same j (fun h => hj (List.mem_append_left _ h))]
      simp [show j ≠ l from fun h => hj (by simp [h])]
    · rintro z ⟨hz, hl⟩ eq j hj
      rw [← eq, Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt hl, Nat.add_zero] at uniq
      rcases List.mem_append.mp hj with h | h
      · exact uniq z hz rfl j h
      · obtain rfl := List.mem_singleton.mp h
        rw [yl, ← eq, Nat.mul_add_mod_of_lt hl]

private theorem sameOffset (b : Build) (x y : Coord) (ls : List Nat) (h : ∀ l ∈ ls, x l = y l) :
    flatIndex b ls x = flatIndex b ls y := by
  unfold flatIndex
  generalize 0 = k
  induction ls generalizing k with
  | nil => rfl
  | cons l ls ih =>
    simp only [List.foldl_cons, h l (by simp)]
    exact ih (fun j hj => h j (by simp [hj])) _

/-- On every arc, two entries in the same output position can read only one
    operand position. This composes along a fixed path through the DAG. In
    particular a regroup accepted here cannot hide different positions amongst
    the channels of one row, irrespective of how those channels are later mixed. -/
theorem separatesRows_sound {t : Term} (h : separatesRows t) (b : Build) {n : Nat}
    (hn : n < t.nodes.size) {e : Arc} (he : e ∈ arcs t (node t n))
    {x y u v : Coord} (hu : Inside b (node t e.arg).labels u) (hv : Inside b (node t e.arg).labels v)
    (hx : ∀ l ∈ (node t e.arg).labels, (e.action l).Read b l x u)
    (hy : ∀ l ∈ (node t e.arg).labels, (e.action l).Read b l y v)
    (same : ∀ l ∈ (node t n).labels, ((labelOf t l).sort == .position) = true → x l = y l) :
    ∀ l ∈ (node t e.arg).labels, ((labelOf t l).sort == .position) = true → u l = v l := by
  intro l hl hp
  have nodeOK := List.all_eq_true.mp h n (List.mem_range.mpr hn)
  have arcOK := List.all_eq_true.mp nodeOK e he
  have digit := List.all_eq_true.mp arcOK l hl
  simp only [hp, ite_true] at digit
  specialize hx l hl
  specialize hy l hl
  cases eq : e.action l <;> simp only [eq, rowDigit, Action.Read] at digit hx hy <;> try contradiction
  · exact hx.trans ((same l (List.contains_iff_mem.mp digit) hp).trans hy.symm)
  · rename_i ins outs
    simp only [Bool.and_eq_true, decide_eq_true_eq] at digit
    obtain ⟨⟨⟨mem, nd⟩, src⟩, dst⟩ := digit
    have flat : flatIndex b ins u = flatIndex b ins v := by
      rw [hx, hy]
      apply sameOffset
      intro j hj
      have hh := Bool.and_eq_true_iff.mp (List.all_eq_true.mp dst j hj)
      exact same j (List.contains_iff_mem.mp hh.1) hh.2
    have sub (j) (hj : j ∈ ins) := List.contains_iff_mem.mp (List.all_eq_true.mp src j hj)
    have iu : Inside b ins u := fun j hj => hu j (sub j hj)
    have iv : Inside b ins v := fun j hj => hv j (sub j hj)
    obtain ⟨bound, invert⟩ := offsets b ins nd
    obtain ⟨z, _, _, _, unique⟩ := invert u _ (bound u iu)
    have hit := List.contains_iff_mem.mp mem
    exact (unique u iu rfl l hit).trans (unique v iv flat.symm l hit).symm

/-- Every route back to a port, including the empty route. -/
inductive Feeds (g : Array Feed) : Nat → Nat → Prop
  | here {i} : Feeds g i i
  | via {i j k} : j ∈ (g.getD i default).parents → Feeds g j k → Feeds g i k

/-- No contributing port or intervening vertex is shared. In particular
    duplicating the broadcast expression cannot hide a fork at its input. -/
theorem privateFeeds_sound {g : Array Feed} {n i j : Nat}
    (h : (privateFeeds g n).getD i false = true) (path : Feeds g i j) :
    (g.getD j default).uses = 1 := by
  have size (k : Nat) : (privateFeeds g k).size = k := by
    induction k with
    | zero => rfl
    | succ k ih => simp [privateFeeds, ih]
  induction n generalizing i j with
  | zero => simp [privateFeeds, Array.getD] at h
  | succ n ih =>
    rw [privateFeeds, Array.getD_eq_getD_getElem?, Array.getElem?_push, size] at h
    split at h
    · subst i
      simp only [Option.getD_some, Bool.and_eq_true, beq_iff_eq] at h
      cases path with
      | here => exact h.1
      | via mem prev => exact ih (List.all_eq_true.mp h.2 _ mem) prev
    · rw [← Array.getD_eq_getD_getElem?] at h
      exact ih h path

/-- All direct paths, at one arbitrary seed coordinate. The graph walk
    passes each target's checked frame as part of the reader record.
    A row function may be arbitrary, but has only one outgoing edge at
    a successful change of frame. Copies use the same row on every edge. -/
inductive RowPath (g : Nat → List RowReader) {α : Type} (seed : α) (change : Nat → α → α) :
    Nat → α → Prop
  | root : g 0 = [] → RowPath g seed change 0 seed
  | via {n e x} : e ∈ g n → e.target < n → e.frame = rowFrame e.target (g e.target) →
      RowPath g seed change e.target x →
      RowPath g seed change n (if e.copy then x else change n x)

private theorem rowStep {n : Nat} {es : List RowReader} {e : RowReader}
    (valid : 2 ≤ rowFrame n es) (mem : e ∈ es) :
    2 ≤ e.frame ∧ (if e.copy then rowFrame n es = e.frame else
      rowFrame n es = n + 2 ∧ es = [e]) := by
  unfold rowFrame at valid
  split at valid <;> try omega
  next h =>
    split at valid <;> try omega
    next h' =>
      have good : 2 ≤ e.frame := by
        have hn : e.frame ≠ 0 := fun eq => h (List.any_eq_true.mpr ⟨e,mem,beq_iff_eq.mpr eq⟩)
        have ho : e.frame ≠ 1 := fun eq => h' (List.any_eq_true.mpr ⟨e,mem,beq_iff_eq.mpr eq⟩)
        omega
      refine ⟨good, ?_⟩
      simp only [rowFrame, ite_eq_right h, ite_eq_right h']
      match es with
      | [] => contradiction
      | [a] =>
        obtain rfl := List.mem_singleton.mp mem
        cases hx : e.copy <;> simp [hx]
      | a :: b :: rest =>
        simp only at valid
        split at valid <;> try omega
        next ok =>
          have he := List.all_eq_true.mp (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).2 e mem
          simp [Bool.and_eq_true, beq_iff_eq] at he
          simp only [he.1, ite_true, ok, he.2]

private theorem anchor {g : Nat → List RowReader} {α : Type} {seed : α} {change : Nat → α → α}
    {n : Nat} {x : α} (p : RowPath g seed change n x) {k : Nat}
    (h : rowFrame n (g n) = k + 2) :
    k ≤ n ∧ ((k = 0 ∧ x = seed) ∨ ∃ e y, g k = [e] ∧ e.target < k ∧
      2 ≤ rowFrame e.target (g e.target) ∧ RowPath g seed change e.target y ∧ x = change k y) := by
  induction p with
  | root hg =>
    simp [hg, rowFrame] at h
    subst k
    simp
  | @via n e x mem lt sent path ih =>
    obtain ⟨good, step⟩ := rowStep (by omega : 2 ≤ rowFrame n (g n)) mem
    split at step
    · rename_i same
      obtain ⟨le, result⟩ := ih (sent.symm.trans (step.symm.trans h))
      exact ⟨by omega, by simpa [same] using result⟩
    · rename_i different
      have eq : k = n := by omega
      subst k
      exact ⟨Nat.le_refl n, .inr ⟨e, x, step.2, lt, sent ▸ good, path, ite_eq_right different⟩⟩

/-- Joint separation: the two paths from the seed need not agree at ANY
    intermediate node. The same seed coordinate can reach only one row. -/
theorem rowFrame_sound {g : Nat → List RowReader} {α : Type} {seed : α} {change : Nat → α → α}
    {n : Nat} (valid : 2 ≤ rowFrame n (g n)) {x y : α}
    (p : RowPath g seed change n x) (q : RowPath g seed change n y) : x = y := by
  induction n using Nat.strongRecOn generalizing x y with
  | ind n ih =>
    obtain ⟨k, hk⟩ : ∃ k, rowFrame n (g n) = k + 2 := ⟨rowFrame n (g n) - 2, by omega⟩
    obtain ⟨le, a⟩ := anchor p hk
    have b := (anchor q hk).2
    rcases a with ⟨rfl,rfl⟩ | ⟨e,u,he,lt,ok,pu,rfl⟩ <;>
      rcases b with ⟨_,rfl⟩ | ⟨f,v,hf,lt',_,pv,rfl⟩ <;> try omega
    · rfl
    · have eq : e = f := by simpa using he.symm.trans hf
      subst f
      exact congrArg _ (ih _ (by omega) ok pu pv)

private theorem cuts_ordered {axis : Nat} {prev : Rat} {es : List RowReader}
    (h : apartCuts axis prev es) :
    (∀ e ∈ es, e.axis = axis ∧ prev ≤ e.lo) ∧ es.Pairwise (fun a b => a.hi ≤ b.lo) := by
  induction es generalizing prev with
  | nil => simp
  | cons e es ih =>
    simp only [apartCuts, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨eq, le, lt⟩, rest⟩ := h
    obtain ⟨all, pw⟩ := ih rest
    refine ⟨?_, List.pairwise_cons.mpr ⟨fun f hf => (all f hf).2, pw⟩⟩
    intro f hf
    rcases List.mem_cons.mp hf with rfl | m
    · exact ⟨eq, le⟩
    · exact ⟨(all f m).1, Rat.le_trans le (Rat.le_trans (Rat.le_of_lt lt) (all f m).2)⟩

/-- Every accepted fan-out is a disjoint family of half-open intervals on
    one feature coordinate, also after any monotone rounding of endpoints. -/
theorem rowFrame_cuts {n : Nat} {a b : RowReader} {es : List RowReader}
    (valid : 2 ≤ rowFrame n (a :: b :: es)) (edge : Rat → Nat)
    (mono : ∀ x y, x ≤ y → edge x ≤ edge y) :
    a.axis ≠ 0 ∧ (∀ r ∈ a :: b :: es, r.axis = a.axis) ∧
      (a :: b :: es).Pairwise (fun r s => edge r.hi ≤ edge s.lo) := by
  unfold rowFrame at valid
  split at valid <;> try omega
  split at valid <;> try omega
  simp only at valid
  split at valid <;> try omega
  next h =>
    simp only [Bool.and_eq_true, bne_iff_ne] at h
    obtain ⟨all,pw⟩ := cuts_ordered h.2
    exact ⟨h.1.1, fun r hr => (all r hr).1, pw.imp (fun le => mono _ _ le)⟩

/-- Every input entry is read at the same batch coordinate, at exactly one output
    coordinate of the new radix. Equal block volumes are the runtime reshape check. -/
private theorem frame_cover {t : Term} {before after axes outs : List Nat}
    (hf : regroupFrame t before after axes outs) (b : Build)
    (size : (axes.map b.extent).prod = (outs.map b.extent).prod)
    (x : Coord) (hx : Inside b before x) :
    ∃ y, Inside b after y ∧ y (before.headD 0) = x (before.headD 0) ∧
      (∀ l ∈ before, (if axes.contains l then Action.radix axes outs else .copy).Read b l y x) ∧
      ∀ z, Inside b outs z → flatIndex b outs z = flatIndex b axes x → ∀ l ∈ outs, z l = y l := by
  unfold regroupFrame at hf
  split at hf <;> try contradiction
  rename_i batch src c dst
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hf
  obtain ⟨⟨⟨⟨⟨⟨⟨hb,rfl⟩,-⟩,ht⟩,⟨hi,ho⟩⟩,si⟩,so⟩,keep⟩ := hf
  have batchSort : (labelOf t batch).sort = .batch := by
    cases e : (labelOf t batch).sort <;> rw [e] at hb <;> first | rfl | contradiction
  have outside : batch ∉ outs := by
    intro hm
    have ht' := List.all_eq_true.mp ht batch (List.contains_iff_mem.mp (List.all_eq_true.mp so batch hm))
    rw [batchSort] at ht'
    contradiction
  have bound := (offsets b axes hi).1 x fun l hl =>
    hx l (List.mem_cons_of_mem _ (List.contains_iff_mem.mp (List.all_eq_true.mp si l hl)))
  rw [size] at bound
  obtain ⟨y,hy,eq,rest,uniq⟩ := (offsets b outs ho).2 x _ bound
  have fixed (l) (hl : l ∈ src) (hn : l ∉ axes) : y l = x l := by
    have mem : l ∈ src.filter (fun j => !axes.contains j) := by simp [hl, hn]
    exact rest l (by simpa using (List.mem_filter.mp (keep.mem_iff.mp mem)).2)
  refine ⟨y, ?_, rest batch outside, ?_, uniq⟩
  · intro l hl
    rcases List.mem_cons.mp hl with rfl | hm
    · rw [rest _ outside]
      exact hx _ (by simp)
    by_cases hn : l ∈ outs
    · exact hy l hn
    have mem : l ∈ dst.filter (fun j => !outs.contains j) := by simp [hm, hn]
    have mem := keep.mem_iff.mpr mem
    rw [rest l hn]
    exact hx _ (List.mem_cons_of_mem _ (List.mem_filter.mp mem).1)
  · intro l hl
    by_cases hin : l ∈ axes
    · simpa [hin, Action.Read] using eq.symm
    simp [hin, Action.Read]
    rcases List.mem_cons.mp hl with rfl | hm
    · exact (rest _ outside).symm
    exact (fixed l hm hin).symm

/-- For every executed radix move the two blocks have equal volumes (the runtime
    reshape check). No equality of individual dimensions is assumed. -/
def Volumes (t : Term) (b : Build) := ∀ n dst a ins outs,
    node t n = .move dst [(a, ins, .radix ins outs)] →
    (ins.map b.extent).prod = (outs.map b.extent).prod

private theorem regroup_path {t : Term} {i : Nat} (b : Build) (hv : Volumes t b)
    (fuel n : Nat) (h : regroups t i fuel n) :
    ∃ a ls, node t a = .input i ls ∧ ∀ x, Inside b ls x →
      ∃ y, Inside b (node t n).labels y ∧ Depends (Step t b) a x n y := by
  induction fuel generalizing n with
  | zero => contradiction
  | succ fuel ih =>
    rw [regroups] at h
    split at h <;> try contradiction
    · rename_i j ls hn
      obtain rfl := beq_iff_eq.mp h
      exact ⟨n,ls,hn,fun x hx => ⟨x, by rwa [hn], .here⟩⟩
    · rename_i dst m axes ins outs hn
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨⟨lt,rfl⟩,frame⟩,prev⟩ := h
      obtain ⟨a,ls,ha,go⟩ := ih m prev
      refine ⟨a,ls,ha,?_⟩
      intro x hx
      obtain ⟨z,hz,path⟩ := go x hx
      have step : ∃ y, Inside b dst y ∧ Step t b n y m z := by
        unfold radixStep at frame
        split at frame
        · rename_i same
          obtain ⟨y,hy,_,he,_⟩ := frame_cover frame b rfl z hz
          refine ⟨y,hy,?_⟩
          simp [Step, hn, arcs, beq_iff_eq.mp same]
          simpa [Action.Read] using he
        · rename_i ne
          obtain ⟨y,hy,_,he,_⟩ := frame_cover frame b (hv _ _ _ _ _ hn) z hz
          refine ⟨y,hy,?_⟩
          simp only [Step, hn, arcs, List.map_cons, List.map_nil, List.mem_singleton,
            exists_eq_left, ite_eq_right ne]
          exact ⟨trivial, he⟩
      obtain ⟨y,hy,hs⟩ := step
      exact ⟨y, by rwa [hn], .via lt hs path⟩

/-- Physical read transfer. If the output seed reads the entire coordinate space,
    so does its pullback, not merely every visible point. Thus the operand can use
    seedAt_holds / seedEventually_holds with its own view and floor. -/
theorem coversRegroup_sound {t : Term} {i : Nat} {dense cut : Bool} (h : coversRegroup t i dense cut)
    (b : Build) (hv : Volumes t b) (read : Coord → Prop)
    (seed : dense → ∀ y, Inside b (node t t.root).labels y → read y) :
    cut = false ∧ ∃ a ls, node t a = .input i ls ∧ ∀ x, Inside b ls x →
      ∃ y, Inside b (node t t.root).labels y ∧ read y ∧ Depends (Step t b) a x t.root y := by
  simp only [coversRegroup, Bool.and_eq_true, Bool.not_eq_true'] at h
  obtain ⟨a,ls,ha,go⟩ := regroup_path b hv _ _ h.2
  refine ⟨h.1.2,a,ls,ha,?_⟩
  intro x hx
  obtain ⟨y,hy,hd⟩ := go x hx
  exact ⟨y,hy,seed h.1.1 y hy,hd⟩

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
  | copy =>
    rw [show z l = y l from he]
    exact hu l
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
    Transfers b (send t body) (Step t b) := by
  intro h o origin y a z hu he
  obtain ⟨e, he, rfl, hm⟩ := he
  refine ⟨e.emit t h, ?_, rfl, ?_⟩
  · have eq : send t body h = (arcs t (node t h.node)).map (fun a => a.emit t h) := by
      unfold send
      dsimp only
      cases hnd : node t h.node <;> first | rfl | simp [hnd, arcs] at he
    rw [eq]
    exact List.mem_map.2 ⟨e, he, rfl⟩
  · refine ⟨?_, emit_indices t b origin y z h e hu.2 hm⟩
    intro l
    simp only [Arc.emit, onLabels_get]
    split
    · exact transfer_up h.ctx b o y z l _ hu.1 (hm l ‹_›)
    · trivial

/-! ### Realised products -/

/-- The box of certain reads for a product of point and whole axes. -/
def Box (c : Ctx) (o x : Coord) : Prop := ∀ l, x l = o l ∨ c.get l = .whole

theorem get_mem {c : Ctx} {l : Nat} (h : c.get l = .whole) : (l, Mode.whole) ∈ c := by
  induction c with
  | nil => contradiction
  | cons a c ih =>
    obtain ⟨k, m⟩ := a
    rw [get_cons] at h
    split at h
    · subst k
      simp [h]
    · exact List.mem_cons_of_mem _ (ih h)

theorem box_same {a c : Ctx} {o x : Coord} (he : sameCtx c a = true) (h : Box c o x) :
    Box a o x := by
  intro l
  rcases h l with e | e
  · exact Or.inl e
  · exact Or.inr (Mode.beq_iff.1 (List.all_eq_true.1 he _ (get_mem e)))

/-- Unmasked pointwise operations, broadcasts and dense reductions in topological order. -/
structure Dense (t : Term) : Prop where
  acyclic : ∀ n e, e ∈ arcs t (node t n) → e.arg < n
  action : ∀ n e, e ∈ arcs t (node t n) → ∀ l, e.action l = .copy ∨ e.action l = .bind
  plain : ∀ n e, e ∈ arcs t (node t n) → e.detached = false ∧ e.guarded = false
  body : ∀ n ls args s slots nx out, node t n ≠ .recur ls args s slots nx out

def Witness (t : Term) (b : Build) (o : Coord) (h : Hit) : Prop :=
  h.realized = true → ∀ x, Box h.ctx o x → Depends (Step t b) h.node x t.root o

theorem extend_path {edge : Nat → Coord → Nat → Coord → Prop} {n i a : Nat} {o y z : Coord}
    (h : Depends edge n y i o) (ha : a < n) (he : edge n y a z) : Depends edge a z i o := by
  induction h with
  | here => exact .via ha he .here
  | via h e _ ih => exact .via h e ih

theorem emit_witness {t : Term} (d : Dense t) (b : Build) (o : Coord) {h : Hit} (hw : Witness t b o h)
    {e : Arc} (he : e ∈ arcs t (node t h.node)) : Witness t b o (e.emit t h) := by
  intro hr x hx
  let y : Coord := fun l => if l ∈ (node t e.arg).labels ∧ e.action l = .copy then x l else o l
  have hy : Box h.ctx o y := by
    intro l
    unfold y
    split
    · rename_i hyes
      have hxl := hx l
      simpa only [Arc.emit, onLabels_get, hyes.1, ite_true, hyes.2, transfer] using hxl
    · exact Or.inl rfl
  have path := hw (Bool.and_eq_true_iff.1 hr).1 y hy
  refine extend_path path (d.acyclic _ e he) ⟨e, he, rfl, ?_⟩
  intro l hl
  change l ∈ (node t e.arg).labels at hl
  rcases d.action _ e he l with hc | hc
  · simp [hc, Action.Read, y, hl]
  · rw [hc]
    trivial

theorem merge_witness {t : Term} {b : Build} {o : Coord} {h : Hit} {hs : List Hit}
    (hw : ∀ a ∈ h :: hs, Witness t b o a ∧ a.node = h.node) : Witness t b o (merge h hs) := by
  intro hr x hx
  obtain ⟨a, ha, he⟩ := List.any_eq_true.1 hr
  obtain ⟨hm, eq⟩ := hw a ha
  obtain ⟨hz, hc⟩ := Bool.and_eq_true_iff.1 (Bool.and_eq_true_iff.1 he).1
  change Depends _ h.node _ _ _
  rw [← eq]
  exact hm hz x (box_same hc hx)

theorem distribute_witness {t : Term} (d : Dense t) (b : Build) (o : Coord) (body : Body)
    {hs : List Hit} (hw : ∀ h ∈ hs, Witness t b o h) (n : Nat) :
    ∀ h ∈ distribute (send t body) n hs, Witness t b o h := by
  unfold distribute
  generalize he : List.filter _ hs = ls
  cases ls with
  | nil => exact hw
  | cons a as =>
    have members : ∀ x ∈ a :: as, Witness t b o x ∧ x.node = n := by
      intro x hx
      rw [← he] at hx
      obtain ⟨hm, hn⟩ := List.mem_filter.1 hx
      exact ⟨hw x hm, by simpa using hn⟩
    have hm : Witness t b o (merge a as) := merge_witness fun x hx =>
      ⟨(members x hx).1, (members x hx).2.trans (members a (by simp)).2.symm⟩
    intro h hh
    rcases List.mem_append.1 hh with hnew | hold
    · let u := merge a as
      have hsnd : send t body u = (arcs t (node t u.node)).map (fun a => a.emit t u) := by
        unfold send
        dsimp only
        cases hnd : node t u.node <;> first | rfl | exact False.elim (d.body _ _ _ _ _ _ _ hnd)
      rw [hsnd] at hnew
      obtain ⟨e, hem, rfl⟩ := List.mem_map.1 hnew
      exact emit_witness d b o hm hem
    · exact hw _ hold

theorem analyse_witness (t : Term) (d : Dense t) (b : Build) (o : Coord) :
    ∀ h ∈ analyse t, Witness t b o h := by
  unfold analyse
  rw [analyseFrom]
  dsimp only [sweep]
  generalize List.range (t.root + 1) = ns
  induction ns with
  | nil =>
    simp only [List.foldr_nil, List.mem_singleton]
    intro h he
    subst h
    intro _ x hx
    have eq : x = o := by
      funext l
      rcases hx l with e | e
      · exact e
      · simp only [onLabels_get] at e
        split at e <;> contradiction
    rw [eq]
    exact .here
  | cons n ns ih => exact distribute_witness d b o _ ih n

/-- Where a dense DAG realises the join, every entry in its product is read, not only each projection. -/
theorem analyse_certain (t : Term) (d : Dense t) (b : Build) {i : Nat} {r : Reach} {o x : Coord}
    (hr : reach t (analyse t) i = some r) (hz : r.realized = true) (hx : Box r.ctx o x) :
    ∃ n ls, node t n = .input i ls ∧ Depends (Step t b) n x t.root o := by
  obtain ⟨_, _, hmem, -, -, hreal, -⟩ := reach_spec hr
  obtain ⟨a, ha, har, hc, _, _⟩ := hreal hz
  obtain ⟨hm, ls, hi⟩ := (hmem a).1 ha
  exact ⟨a.node, ls, hi, analyse_witness t d b o a hm har x (box_same hc hx)⟩

/-- A bounded sum must be a denominator over exactly the numerator entries, with at most one extra exponential. -/
theorem normalizer_spec {t : Term} {n : Node} {r : Normalizer} (h : normalizer t n = some r) :
    ∃ ls e d te a z,
      n = .co ls "div" [e, d] ∧ node t e = .co te "exp" [a] ∧ r.axis ∈ te ∧
      node t r.total = .red z [r.axis] e true ∧
      (if r.extra then ∃ u v w y, node t d = .co u "add" [r.total, v] ∧ node t v = .co w "exp" [y]
       else d = r.total) := by
  unfold normalizer at h
  simp only [bind, Option.bind, pure, Pure.pure] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h
  · split at h <;> try contradiction
    split at h <;> try contradiction
    simp_all [guard, and_assoc]
    split at h <;> try contradiction
    rename_i ok
    split at ok <;> try contradiction
    rename_i guardOk
    obtain ⟨rfl, hk⟩ := guardOk
    cases h
    simp_all [Node.labels]
  · split at h <;> try contradiction
    simp_all [guard, and_assoc]
    split at h <;> try contradiction
    rename_i ok
    split at ok <;> try contradiction
    rename_i guardOk
    obtain ⟨rfl, hk⟩ := guardOk
    cases h
    simp_all [Node.labels]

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

/-! ### Dependencies through a state slot -/

abbrev Edge := Nat → Coord → Nat → Coord → Prop

/-- State coordinates needed by the output, closed under passing to the preceding update. -/
inductive Needed (edge : Edge) (state next out : Nat) (y : Coord) : Coord → Prop
  | start {z} : Depends edge state z out y → Needed edge state next out y z
  | prev {u z} : Needed edge state next out y u → Depends edge state z next u → Needed edge state next out y z

/-- A slot is used at the output's own step or by a state update at an earlier step.
    Forget the length of the chain, not its direction. -/
def Loop (t : Term) (edge : Edge) (n : Nat) (y : Coord) (a : Nat) (z : Coord) : Prop :=
  ∃ ls args state slots next out p sl x,
    node t n = .recur ls args state slots next out ∧
    (ls.find? fun l => (labelOf t l).sort == .position) = some p ∧ (a, sl) ∈ args.zip slots ∧
    (∀ l, l ≠ p → z l = x l) ∧
    ((z p = y p ∧ Depends edge sl x out y) ∨
     (z p < y p ∧ ∃ u, Needed edge state next out y u ∧ Depends edge sl x next u))

/-- Unfold loops to their nesting depth, with arbitrarily many time steps at each level. -/
def Unroll (t : Term) (b : Build) : Nat → Edge
  | 0 => fun _ _ _ _ => False
  | k+1 => fun n y a z => Step t b n y a z ∨ Loop t (Unroll t b k) n y a z

def Contains (c : Ctx) (o x : Coord) := ∀ l, (c.get l).Up (o l) (x l)

def BodySound (body : Body) (edge : Edge) : Prop :=
  ∀ c o y i x n, Contains c o y → Depends edge i x n y →
    ∃ h ∈ body n c, h.node = i ∧ Contains h.ctx o x

theorem filter_position (c : Ctx) (o y : Coord) (p : Nat) (h : Contains c o y) :
    Contains (c.filter fun a => some a.1 != some p) o y := by
  intro l
  have eq : ∀ xs : Ctx, Ctx.get (xs.filter fun a => some a.1 != some p) l =
      if l = p then .top else xs.get l := by
    intro xs
    induction xs with
    | nil => simp [Ctx.get]
    | cons a xs ih =>
      obtain ⟨i,m⟩ := a
      rw [List.filter_cons]
      by_cases hi : i = p
      · subst i
        simp [get_cons, ih, eq_comm]
        split <;> simp_all
      · simp only [bne_iff_ne, ne_eq, Option.some.injEq, hi, not_false_eq_true, ite_true, get_cons, ih]
        split <;> split <;> simp_all
  rw [eq]
  split
  · trivial
  · exact h l

def addHits (hs : List Hit) (i : Nat) (s : Ctx) :=
  (hs.filter (·.node == i)).foldl (fun c h => joinCtx c h.ctx) s

theorem addHits_upper {h : Hit} {hs : List Hit} {i : Nat} {s : Ctx} {o x : Coord}
    (hm : h ∈ hs) (hn : h.node = i) (hu : Contains h.ctx o x) : Contains (addHits hs i s) o x :=
  fun l => up_mono ((fold_ge _ s l).2 h (List.mem_filter.2 ⟨hm, by simp [hn]⟩)) (hu l)

theorem needed_upper (body : Body) (edge : Edge) (hb : BodySound body edge)
    (state next out : Nat) (c : Ctx) (ls : List Nat) {o y u : Coord} (hu : Contains c o y)
    (hd : Needed edge state next out y u) :
    Contains (settle (fun s => addHits (body next s) state s)
      (addHits (body out c) state (onLabels ls fun _ => .point)) ls) o u := by
  let seed := addHits (body out c) state (onLabels ls fun _ => .point)
  let grow := fun s => addHits (body next s) state s
  let fix := settle grow seed ls
  rcases settle_sound grow seed ls (fun s l => (fold_ge _ s l).1) with ⟨hs, he⟩ | he
  · change Contains fix o u
    induction hd with
    | start hd =>
      obtain ⟨h, hm, hn, hh⟩ := hb _ _ _ _ _ _ hu hd
      exact fun l => up_mono (hs l) (addHits_upper hm hn hh l)
    | prev _ hd ih =>
      obtain ⟨h, hm, hn, hh⟩ := hb _ _ _ _ _ _ ih hd
      have hnext : Contains (grow fix) o _ := addHits_upper hm hn hh
      rwa [show grow fix = fix from he] at hnext
  · change Contains (settle grow seed ls) o u
    rw [he]
    intro l
    rw [onLabels_get]
    split <;> trivial

theorem loop_transfers (t : Term) (b : Build) (body : Body) (edge : Edge) (hb : BodySound body edge) :
    Transfers b (send t body) (Loop t edge) := by
  intro h o origin y a z hu he
  obtain ⟨ls, args, state, slots, next, out, p, sl, x, hn, hp, ha, hx, hr⟩ := he
  let c := h.ctx.filter fun a => some a.1 != some p
  let fromOut := body out c
  let stateLs := (node t state).labels
  let fix := settle (fun s => addHits (body next s) state s)
    (addHits fromOut state (onLabels stateLs fun _ => .point)) stateLs
  let later := body next fix
  have hc : Contains c o y := filter_position h.ctx o y p hu.1
  have read : (z p = y p ∧ ∃ k ∈ fromOut, k.node = sl ∧ Contains k.ctx o x) ∨
      (z p < y p ∧ ∃ k ∈ later, k.node = sl ∧ Contains k.ctx o x) := by
    rcases hr with ⟨hz,hd⟩ | ⟨hz,u,hneed,hd⟩
    · exact .inl ⟨hz, hb _ _ _ _ _ _ hc hd⟩
    · exact .inr ⟨hz, hb fix _ _ _ _ _ (needed_upper body edge hb state next out c stateLs hc hneed) hd⟩
  let own := addHits (fromOut ++ later) sl (onLabels (node t sl).labels fun _ => .point)
  have ho : Contains own o x := by
    rcases read with ⟨_, k, hm, hk, hu⟩ | ⟨_, k, hm, hk, hu⟩
    · exact addHits_upper (List.mem_append_left _ hm) hk hu
    · exact addHits_upper (List.mem_append_right _ hm) hk hu
  have ht : ∀ carries reaches free, (TimeEdges.mk (fromOut.any (·.node == sl))
      (later.any (·.node == sl)) carries reaches free).mode.Up (y p) (z p) := by
    intro carries reaches free
    unfold TimeEdges.mode
    rcases read with ⟨hz, _⟩ | ⟨hz, k, hm, hk, _⟩
    · split <;> split <;> simp [Mode.Up, hz]
    · have hwrite : later.any (·.node == sl) = true := List.any_eq_true.2 ⟨k, hm, by simp [hk]⟩
      simp only [hwrite, Bool.not_true, Bool.false_eq_true, ite_false]
      split
      · exact Nat.le_of_lt hz
      · trivial
  unfold send
  dsimp only
  rw [hn]
  simp only [hp, Option.map_some, Option.getD_some]
  refine ⟨_, List.mem_map.2 ⟨(a, sl), ha, rfl⟩, rfl, ?_, fun l => any_index _ _ _⟩
  intro l
  rw [onLabels_get]
  split
  · by_cases eq : l = p
    · subst l
      simp only [beq_self_eq_true, ite_true]
      exact then_up (hu.1 p) (ht _ _ _)
    · simp only [beq_iff_eq, Option.some.injEq, eq, ite_false, hx l eq]
      exact ho l
  · trivial

theorem unroll_transfers (t : Term) (b : Build) (k : Nat)
    (hb : BodySound (analyseFrom t k) (Unroll t b k)) :
    Transfers b (send t (analyseFrom t k)) (Unroll t b (k+1)) := by
  intro h o origin y a z hu he
  rcases he with he | he
  · exact send_transfers t b _ _ _ _ _ _ _ hu he
  · exact loop_transfers t b _ _ hb _ _ _ _ _ _ hu he

theorem body_sound (t : Term) (b : Build) (k : Nat) :
    BodySound (analyseFrom t k) (Unroll t b k) := by
  induction k with
  | zero =>
    intro c o y i x n hu hd
    cases hd with
    | here => exact ⟨_, .head _, rfl, hu⟩
    | via _ he _ => contradiction
  | succ k ih =>
    intro c o y i x n hu hd
    let seed : Hit := {node := n, ctx := c, sel := false, lag := 0,
                       indices := c.map fun (l, _) => (l, [.output l])}
    have hs : seed.Allows b o y y := ⟨hu, seed_indices b y c⟩
    obtain ⟨a, ha, hn, hu⟩ := sweep_upper (unroll_transfers t b k ih) (n+1)
      (hs := [seed]) (h := seed) (by simp) (Nat.lt_succ_self _) hs hd
    exact ⟨a, ha, hn, hu.1⟩

/-- At each input the engine covers every structural dependency, through any number of state updates. -/
theorem analyse_upper (t : Term) (b : Build) {i n : Nat} {ls : List Nat} {o x : Coord}
    (hi : node t n = .input i ls) (hd : Depends (Unroll t b (t.nodes.size+1)) n x t.root o) :
    ∃ r, reach t (analyse t) i = some r ∧ (∀ l, (r.ctx.get l).Up (o l) (x l)) ∧ Describes b o x r.indices := by
  let c := onLabels (node t t.root).labels fun _ => .point
  let seed : Hit := {node := t.root, ctx := c, sel := false, lag := 0,
                     indices := c.map fun (l, _) => (l, [.output l])}
  have hu : seed.Allows b o o o := by
    refine ⟨?_, seed_indices b o c⟩
    intro l
    simp only [seed, c, onLabels_get]
    split <;> trivial
  obtain ⟨a, ha, hn, hu⟩ := sweep_upper (unroll_transfers t b t.nodes.size (body_sound t b _)) (t.root + 1)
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
  | some r =>
    refine ⟨r, rfl, fun l => up_mono (reach_upper h ha hr l) (hu.1 l), ?_⟩
    have mem : a ∈ (analyse t).filter (fun h => match node t h.node with
        | .input j _ => j == i | _ => false) := List.mem_filter.2 ⟨ha, (mine_iff t i a).2 hr⟩
    unfold reach at h
    dsimp only at h
    split at h
    · contradiction
    · rename_i h0 hs eq
      have ha' : a ∈ h0 :: hs := by rw [← eq]; exact mem
      cases h
      exact merge_indices b o x h0 hs ha' hu.2

/-- Position s contributes to the state after t: written now, or carried from the previous state. -/
inductive InState (e : TimeEdges) (s : Nat) : Nat → Prop
  | write : e.writes = true → InState e s s
  | carry {t} : InState e s t → e.carries = true → InState e s (t + 1)

/-- The output may use a slot now, through the new state, or through a direct read of the previous
    state (before the update). At zero the slot must have a use not annihilated by the zero state. -/
def AtTime (e : TimeEdges) (old : Bool) (t s : Nat) : Prop :=
  (e.free = true ∨ s > 0) ∧ ((e.current = true ∧ s = t) ∨ (e.readsNext = true ∧ InState e s t) ∨
    (old = true ∧ ∃ u, t = u + 1 ∧ InState e s u))

theorem state_time {e : TimeEdges} {t s : Nat} (h : InState e s t) :
    e.writes = true ∧ s ≤ t ∧ (s = t ∨ e.carries = true) := by
  induction h with
  | write hw => exact ⟨hw, Nat.le_refl _, Or.inl rfl⟩
  | carry _ hc ih => exact ⟨ih.1, Nat.le_succ_of_le ih.2.1, Or.inr hc⟩

theorem state_accumulates {e : TimeEdges} (hw : e.writes = true) (hc : e.carries = true)
    {t s : Nat} (h : s ≤ t) : InState e s t := by
  induction t with
  | zero => have : s = 0 := by omega
            subst s
            exact .write hw
  | succ t ih =>
    by_cases he : s = t + 1
    · subst s
      exact .write hw
    · exact .carry (ih (by omega)) hc

/-- An incoming lag is preserved on a point, but is never added to an annihilated first write. -/
theorem time_upper {e : TimeEdges} {old : Bool} {t s k : Nat} (hk : k ≤ t) (h : AtTime e old t s) :
    e.mode.Up t s ∧ e.lag k ≤ s := by
  have hf : (if e.free then 0 else 1) ≤ s := by
    rcases h.1 with h | h <;> split <;> first | omega | contradiction
  unfold TimeEdges.mode TimeEdges.lag
  rcases h.2 with ⟨hc, rfl⟩ | ⟨_, hs⟩ | ⟨_, u, rfl, hs⟩
  · cases e.writes <;> cases e.carries <;> cases e.readsNext <;> simp_all [Mode.Up] <;> omega
  · obtain ⟨hw, hl, _⟩ := state_time hs
    simp [hw, hf]
    split <;> first | exact hl | trivial
  · obtain ⟨hw, hl, _⟩ := state_time hs
    simp [hw, hf]
    split <;> first | exact Nat.le_succ_of_le hl | trivial

/-- A claimed prefix contains a write at every admitted time, connected to the output by state carries.
    A pure delay or a state not reaching the output cannot supply that witness. -/
theorem time_certain {e : TimeEdges} (old : Bool) {t s k : Nat} (hm : e.mode.Lo t s)
    (hs : e.lag k ≤ s) : AtTime e old t s := by
  constructor
  · cases hf : e.free
    · right
      unfold TimeEdges.lag at hs
      simp only [hf, Bool.false_eq_true, ite_false] at hs
      split at hs <;> omega
    · exact .inl rfl
  · unfold TimeEdges.mode at hm
    split at hm
    · split at hm
      · exact .inl ⟨‹_›, hm⟩
      · contradiction
    · rename_i hw
      split at hm
      · rename_i hc
        obtain ⟨ha, hn⟩ := Bool.and_eq_true_iff.1 hc
        exact .inr (.inl ⟨hn, state_accumulates (by simpa using hw) ha hm⟩)
      · contradiction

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

/-- Every input coordinate of a covered, contiguous window occurs in some output, and every
    output contains an input. Padding alone is not a read. -/
theorem covered_interval (lo hi k n m : Int) (h : covered [⟨.lit lo, .lit hi, .lit 1, .lit 1, .lit k⟩] = true)
    (hn : 0 < n) (hm : 0 < m) (size : m = n + lo + hi - k + 1) :
    (∀ x, 0 ≤ x → x < n → ∃ w j, 0 ≤ w ∧ w < m ∧ 0 ≤ j ∧ j < k ∧ x = w + j - lo) ∧
    (∀ w, 0 ≤ w → w < m → ∃ j, 0 ≤ j ∧ j < k ∧ 0 ≤ w + j - lo ∧ w + j - lo < n) := by
  simp [covered, causalFrame] at h
  constructor
  · intro x hx hu
    exact ⟨min (x + lo) (m-1), x + lo - min (x + lo) (m-1), by omega⟩
  · intro w hw hu
    exact ⟨max 0 (lo-w), by omega⟩

theorem stride_not_covered (lo hi d k : Size) (s : Int) (hs : s ≠ 1) :
    covered [⟨lo, hi, .lit s, d, k⟩] = false := by
  simp [covered, causalFrame, hs]
  split <;> simp [hs]

/-- Selection's value consults the full axis, regardless of the incoming demand. -/
theorem selection_whole (t : Term) (body : Body) (h : Hit) {ls : List Nat} {l a : Nat}
    (hn : node t h.node = .sel ls l a) (hl : l ∈ (node t a).labels) :
    ∃ c ∈ send t body h, c.node = a ∧ c.ctx.get l = .whole ∧ c.sel = true := by
  simp [send, hn, arcs, Arc.emit, onLabels_get, transfer, hl]

theorem other_position (t : Term) (ls : List Nat) (c : Ctx) {l : Nat}
    (hl : l ∈ ls) (hs : (labelOf t l).sort = .position) (hp : lead t ls ≠ some l) (hc : c.get l = .whole) :
    relation t ls c = (.top, false) := by
  have he : others t ls c = false := by
    apply Bool.eq_false_iff.2
    intro h
    have := List.all_eq_true.1 h l hl
    have hne : (some l == lead t ls) = false := by simpa using fun e => hp e.symm
    simp [hs, hne, hc] at this
    exact absurd this (by decide)
  simp [relation, he]

theorem kept_key (t : Term) (ls : List Nat) (ks : String) (xs : Indices) {k : Nat}
    (hk : key t ls = some k) (ho : k ∈ (node t t.root).labels) :
    consumed t ls ks xs = false := by
  simp [consumed, hk, ho]

theorem rows_unknown (t : Term) (h : ∃ n ∈ t.nodes.toList, rowFactor t n = none) :
    tableRows t = none := by
  unfold tableRows
  generalize t.nodes.toList = ns at *
  suffices ∀ r : Option Nat, r = none ∨ (∃ n ∈ ns, rowFactor t n = none) →
      ns.foldl (fun rows n => (do return (← rows) * (← rowFactor t n))) r = none from this _ (.inr h)
  clear h
  induction ns with
  | nil => simp
  | cons n ns ih =>
    intro r hr
    rw [List.foldl_cons]
    apply ih
    rcases hr with rfl | ⟨k, hk, hm⟩
    · exact .inl rfl
    rcases List.mem_cons.1 hk with rfl | hk
    · left
      cases r <;> simp [hm]
    · exact .inr ⟨k, hk, hm⟩

/-- The pointwise restrictions of a classified position read. Families such as an unknown
    permutation additionally make global claims about the set of outputs. -/
def PositionMay (t : Term) (b : Build) (p : Nat) (o x : Coord) : TensorEngine.Core.Reads.Rel → Prop
  | .identity => x p = o p
  | .pfx => ∃ w, samePosition t w ∧ x p ≤ o w
  | .pick i => (x p : Int) = fromEnd (b.extent p) i
  | .slice a c s =>
    let ij := TensorEngine.Core.Reads.indices (b.extent p) (a.lit?.getD none) (c.lit?.getD none) (s.lit?.getD none)
    ∃ w, samePosition t w ∧ (x p : Int) = ij.1 + (o w : Int) * ij.2.2
  | .table data => ∃ w, samePosition t w ∧ (x p : Int) ∈ data.getD (o w) []
  | .part i => ∃ w, ∃ axes : List Nat, samePosition t w ∧ o w = ((axes.take i).map b.extent).sum + x p
  | _ => True

theorem support_mem {rows : List (List Int)} {i j : Nat} (h : (rows.getD i []).getD j 0 ≠ 0) :
    (j : Int) ∈ (support rows).getD i [] := by
  have hi : i < rows.length := by
    by_cases hn : i < rows.length
    · exact hn
    · simp [List.getD, List.getElem?_eq_none (Nat.le_of_not_gt hn)] at h
  have hx : rows.getD i [] = rows[i] := by simp [List.getD, hi]
  rw [hx] at h
  have hj : j < rows[i].length := by
    by_cases hn : j < rows[i].length
    · exact hn
    · simp [List.getD, List.getElem?_eq_none (Nat.le_of_not_gt hn)] at h
  simp only [support, List.getD, List.getElem?_map, List.getElem?_eq_getElem hi, Option.map_some, Option.getD_some]
  apply List.mem_filterMap.2
  exact ⟨j, List.mem_range.2 hj, by simpa [List.getD] using h⟩

theorem positionExpr_upper (t : Term) (b : Build) (p : Nat) (o x : Coord) {es : List Expr}
    {r : TensorEngine.Core.Reads.Rel} (h : Includes b o (x p) es) (hr : positionExpr t p es = some r) :
    PositionMay t b p o x r := by
  unfold positionExpr at hr
  split at hr
  · rename_i i
    split at hr <;> try contradiction
    rename_i ok
    have := (Bool.and_eq_true_iff.1 ok).1
    simp only [beq_iff_eq] at this
    subst p
    cases hr
    obtain ⟨e, he, hv⟩ := h
    obtain rfl := List.mem_singleton.1 he
    obtain ⟨y,z,_,hz,eq⟩ := hv
    unfold PositionMay
    rw [← eq]
    exact hz
  · split at hr <;> try contradiction
    cases hr
    trivial
  · rename_i j ix w _ _
    split at hr <;> try contradiction
    rename_i hw
    simp at hw
    obtain ⟨rfl,hh⟩ := hw
    obtain ⟨e, he, hv⟩ := h
    obtain rfl := List.mem_singleton.1 he
    obtain ⟨y,z,hy,hz,eq⟩ := hv
    cases ix <;> simp only [Option.some.injEq, Expr.May, Action.source, Action.Read] at hr hy hz <;> try contradiction
    case earlier =>
      split at hr <;> try contradiction
      cases hr
      exact ⟨w, hh, eq ▸ hy ▸ hz.2⟩
    case table =>
      subst r
      exact ⟨w, hh, support_mem (by rwa [← eq, ← hy])⟩
    case gather =>
      subst r
      trivial
    case roll =>
      subst r
      split <;> trivial
    case slice a i j k _ _ =>
      subst r
      refine ⟨w, hh, ?_⟩
      rw [← eq, ← hy]
      cases i <;> cases j <;> cases k <;> exact hz
    case part a i axes _ _ =>
      subst r
      exact ⟨w, axes, hh, by rwa [← eq, ← hy]⟩
  · contradiction

/-- If the final classification selects a direct position expression, every structural path
    from that output entry to the input obeys its pointwise restriction. -/
theorem analyse_position (t : Term) (b : Build) {i n : Nat} {ls : List Nat} {o x : Coord} {r : Reach}
    (hi : node t n = .input i ls) (hd : Depends (Unroll t b (t.nodes.size+1)) n x t.root o)
    (hr : reach t (analyse t) i = some r) {p : Nat} {rel : TensorEngine.Core.Reads.Rel}
    (hc : positionExpr t p (lookup r.indices p) = some rel) :
    PositionMay t b p o x rel := by
  obtain ⟨r', he, _, hu⟩ := analyse_upper t b hi hd
  rw [hr] at he
  cases he
  exact positionExpr_upper t b p o x (hu p) hc

/-- An actual operand coordinate constrained only on its own labels. The unobserved labels
    can be chosen to witness the dependence, as in the read pullback's lower premise. -/
theorem certain_projection (t : Term) (d : Dense t) (b : Build) {i : Nat} {r : Reach} {o x : Coord}
    (hr : reach t (analyse t) i = some r) (hz : r.realized = true)
    (hx : ∀ n ls, node t n = .input i ls → ∀ l ∈ ls, x l = o l ∨ r.ctx.get l = .whole) :
    ∃ n ls z, node t n = .input i ls ∧ (∀ l ∈ ls, z l = x l) ∧ Depends (Step t b) n z t.root o := by
  let z := fun l => if r.ctx.get l = .whole then x l else o l
  have hb : Box r.ctx o z := by
    intro l
    unfold z
    split <;> simp_all
  obtain ⟨n,ls,hi,hd⟩ := analyse_certain t d b hr hz hb
  refine ⟨n, ls, z, hi, ?_, hd⟩
  intro l hl
  rcases hx n ls hi l hl with e | e <;> simp [z, e]

/-! ### The assembled reply -/

theorem final_position (t : Term) (b : Build) (p : Nat) (o x : Coord) (r : Reach)
    (hu : Contains r.ctx o x) (hi : Describes b o x r.indices) (rel : TensorEngine.Core.Reads.Rel) :
    PositionMay t b p o x (positionAt t r p rel) := by
  have he : PositionMay t b p o x ((positionExpr t p (lookup r.indices p)).getD .top) := by
    cases eq : positionExpr t p (lookup r.indices p) with
    | none => trivial
    | some a => exact positionExpr_upper t b p o x (hi p) eq
  cases rel <;> simp only [positionAt] <;> first | trivial | exact he | skip
  · split
    · rename_i h
      simpa only [Mode.beq_iff.1 h, Mode.Up, PositionMay] using hu p
    · trivial
  · split
    · rename_i h
      obtain ⟨hp, hs⟩ := Bool.and_eq_true_iff.1 h
      exact ⟨p, hs, by simpa only [Mode.beq_iff.1 hp, Mode.Up] using hu p⟩
    · exact he

def KeyMay (t : Term) (k : Nat) (o x : Coord) (ks : String) : Prop :=
  (ks = "identity" → x k = o k) ∧ (ks = "prefix" → ∃ q, samePosition t q ∧ x k ≤ o q)

theorem final_key (t : Term) (b : Build) (k : Nat) (o x : Coord) (r : Reach)
    (hu : Contains r.ctx o x) (hi : Describes b o x r.indices) (ks : String) :
    KeyMay t k o x (keysAt t r k ks) := by
  unfold keysAt
  split
  · split
    · rename_i h
      simp only [KeyMay, true_implies, String.reduceEq, false_implies, and_true]
      simpa only [Mode.beq_iff.1 h, Mode.Up] using hu k
    · simp [KeyMay]
  · have hm := hi k
    split
    · rename_i j w q eq
      split
      · rename_i he
        obtain ⟨hj,hq⟩ := Bool.and_eq_true_iff.1 he
        obtain rfl : j = k := by simpa using hj
        rw [eq] at hm
        obtain ⟨e,he,hv⟩ := hm
        obtain rfl := List.mem_singleton.1 he
        obtain ⟨y,z,hy,hz,hx⟩ := hv
        change y w = o q at hy
        change z j = y j ∧ z j ≤ y w at hz
        exact ⟨by simp, fun _ => ⟨q,hq,hx ▸ hy ▸ hz.2⟩⟩
      · simp [KeyMay]
    · simp [KeyMay]
  · simp_all [KeyMay]

/-- Equal-length windows have the literal frame length n + (k-1) - (k-1) at unit stride. -/
def SameFrame (r : Reach) (p : Nat) : Prop :=
  ∃ w tap name, lookup r.indices p =
    [.apply p (.affine w tap [⟨.add (.dim name) (.lit (-1)), .lit 0, .lit 1, .lit 1, .dim name⟩]) (.output w)]

theorem same_frame (r : Reach) (p : Nat) (rel : TensorEngine.Core.Reads.Rel)
    (hs : sameWindow r p rel) : rel = .window true ∧ SameFrame r p := by
  unfold sameWindow at hs
  split at hs <;> try contradiction
  rename_i a w tap f j eq
  simp only [Bool.and_eq_true, beq_iff_eq] at hs
  obtain ⟨⟨rfl,rfl⟩, hc⟩ := hs
  obtain ⟨lo,hi,stride,dilation,k⟩ := f
  simp only [causalFrame] at hc
  split at hc <;> try contradiction
  simp only [beq_iff_eq] at hc
  subst_vars
  exact ⟨rfl, _, _, _, eq⟩

/-- An actual input entry must obey the transmitted position and key constraints.
    The lower contract is an aligned, live path witness; for dense programs this
    witnesses every point of the product, not just its individual projections. -/
structure Reply (t : Term) (b : Build) (i : Nat) (ans : Reading) : Prop where
  upper : ∀ n ls o x, node t n = .input i ls → Depends (Unroll t b (t.nodes.size+1)) n x t.root o →
    ∃ r, reach t (analyse t) i = some r ∧ Contains r.ctx o x ∧ Describes b o x r.indices ∧
      (∀ p, lead t (sourceLabels t i r) = some p → PositionMay t b p o x ans.map.rel) ∧
      (ans.map.detached = false → ∀ k, key t (sourceLabels t i r) = some k → KeyMay t k o x ans.keys)
  length : ans.same = true → ans.map.rel = .window true ∧
    ∃ r p, reach t (analyse t) i = some r ∧ lead t (sourceLabels t i r) = some p ∧ SameFrame r p
  lower : ans.through = false → ans.map.detached = false → ans.map.unsure = false →
    ∃ r, reach t (analyse t) i = some r ∧
      (∃ h ∈ analyse t, Reaches t i h ∧ h.sel = false ∧ h.lag = r.lag ∧ sameCtx r.ctx h.ctx) ∧
      (Dense t → ∀ o x : Coord, (∀ n ls, node t n = .input i ls → ∀ l ∈ ls, x l = o l ∨ r.ctx.get l = .whole) →
        ∃ n ls, ∃ z : Coord, node t n = .input i ls ∧ (∀ l ∈ ls, z l = x l) ∧ Depends (Step t b) n z t.root o)

theorem reading_sound (t : Term) (b : Build) (i : Nat) (ds y : Dims) :
    Reply t b i (reading t (analyse t) i ds y) := by
  constructor
  · intro n ls o x hn hd
    obtain ⟨r, hr, hu, hi⟩ := analyse_upper t b hn hd
    refine ⟨r, hr, hu, hi, ?_, ?_⟩
    · intro p hp
      simp only [reading, hr, finish, hp, Option.map_some, Option.getD_some]
      exact final_position t b p o x r hu hi _
    · intro hl k hk
      simp only [reading, hr, finish] at hl
      simp only [reading, hr, finish, hl, hk, Bool.false_eq_true, ite_false, Option.map_some, Option.getD_some]
      exact final_key t b k o x r hu hi _
  · intro hs
    cases hr : reach t (analyse t) i with
    | none =>
      simp only [reading, hr] at hs
      split at hs <;> contradiction
    | some r =>
      simp only [reading, hr, finish] at hs ⊢
      cases hp : lead t (sourceLabels t i r) with
      | none => rw [hp] at hs; contradiction
      | some p =>
        rw [hp] at hs
        obtain ⟨he,hf⟩ := same_frame r p _ hs
        exact ⟨he,r,p,rfl,hp,hf⟩
  · intro ht hd hs
    cases hr : reach t (analyse t) i with
    | none =>
      simp only [reading, hr] at ht hs
      split at ht <;> simp_all
    | some r =>
      have hz : r.realized = true := by
        simp only [reading, hr, finish] at hd hs
        simp [hd] at hs
        exact hs.2
      refine ⟨r, rfl, ?_, fun d _ _ hx => certain_projection t d b hr hz hx⟩
      obtain ⟨_, _, hmem, _, _, hreal, _⟩ := reach_spec hr
      obtain ⟨a, ha, _, hc, hl, he⟩ := hreal hz
      obtain ⟨hm, hi⟩ := (hmem a).1 ha
      exact ⟨a, hm, hi, hl, he, hc⟩

def RowsSound (t : Term) (rs : List Reading) (n : Nat) : Prop :=
  (n = 1 ∧ ∀ a ∈ rs, a.map.detached = true) ∨
    (tableRows t = some n ∧ movedRows t = false ∧
      ∀ a ∈ rs, (a.map.rel == .identity) = true ∧ a.keys = "identity")

/-- The list and row count serialized by reads.term, not an intermediate path set. -/
theorem readings_sound (t : Term) (b : Build) (xs : List Dims) (y : Dims) :
    (∀ i, i < xs.length → ∃ a, (readings t xs y).1[i]? = some a ∧ Reply t b i a) ∧
    (∀ n, (readings t xs y).2 = some n → RowsSound t (readings t xs y).1 n) := by
  constructor
  · intro i hi
    have pair : ((List.range xs.length).zip xs)[i]? = some (i, xs[i]) :=
      List.getElem?_zip_eq_some.2 ⟨List.getElem?_range hi, List.getElem?_eq_getElem hi⟩
    refine ⟨_, ?_, reading_sound t b i xs[i] y⟩
    simp only [readings, List.getElem?_map, pair, Option.map_some]
  · intro n hn
    simp only [readings] at hn ⊢
    split at hn
    · rename_i h
      cases hn
      exact .inl ⟨rfl, List.all_eq_true.1 (Bool.and_eq_true_iff.1 h).2⟩
    · split at hn
      · rename_i h
        obtain ⟨hp,hr⟩ := Bool.and_eq_true_iff.1 h
        refine .inr ⟨hn, by simpa using (Bool.and_eq_true_iff.1 hp).2, ?_⟩
        intro a ha
        obtain ⟨he,hk⟩ := Bool.and_eq_true_iff.1 (List.all_eq_true.1 hr a ha)
        exact ⟨he,by simpa using hk⟩
      · contradiction

/-- All links on a certified aligned pair lead back to earlier nodes and copy both axes.
    Induction over the certificate therefore ends at a contraction, never at an unknown source. -/
theorem aligned_sound {nodes : List Origin} (h : aligned nodes = true) :
    ∀ x ∈ nodes.zipIdx, match x.1 with
      | .pair => True
      | .unknown => False
      | .via edges => edges ≠ [] ∧ ∀ e ∈ edges, e.1 < x.2 ∧ e.2.1 = "identity" ∧ e.2.2 = "identity" := by
  intro x hx
  obtain ⟨n,i⟩ := x
  have hn := List.all_eq_true.1 (Bool.and_eq_true_iff.1 h).2 (n,i) hx
  cases n with
  | pair => trivial
  | unknown => contradiction
  | via edges =>
    simp [Origin.keeps, List.all_eq_true] at hn
    simp [and_assoc] at hn ⊢
    exact hn

/-- If all sibling outputs have the same size, a certified tile has exact endpoints even
    when `edge` rounds: the adjacent lengths force every endpoint to a multiple of that size. -/
theorem tiled_sound {parts : List (Rat × Rat)} {lo hi : Rat} (h : tiled parts lo hi)
    (edge : Rat → Nat) (m : Nat) (hz : edge 0 = 0)
    (lengths : ∀ a b, (a,b) ∈ parts → edge b = edge a + m) :
    edge 1 = parts.length * m ∧ ∃ i < parts.length,
      lo = (i : Rat) / parts.length ∧ hi = ((i : Rat) + 1) / parts.length ∧
      edge lo = i * m ∧ edge hi = (i + 1) * m := by
  obtain ⟨hl, ha⟩ := Bool.and_eq_true_iff.mp h
  obtain ⟨i, hi', he⟩ := List.getElem_of_mem (List.contains_iff_mem.mp hl)
  have row : ∀ j, j < parts.length →
      parts[j]? = some ((j : Rat) / parts.length, ((j : Rat) + 1) / parts.length) := by
    intro j hj
    exact beq_iff_eq.mp (List.all_eq_true.mp ha j (List.mem_range.mpr hj))
  have exactAt : ∀ k, k ≤ parts.length → edge ((k : Rat) / parts.length) = k * m := by
    intro k hk
    induction k with
    | zero => simp [Rat.div_def, hz]
    | succ k ih =>
      have lt : k < parts.length := hk
      have step := lengths _ _ (List.mem_of_getElem? (row k lt))
      simpa only [Rat.natCast_add, Rat.natCast_ofNat, Nat.succ_eq_add_one, Nat.add_mul, Nat.one_mul,
        ih (Nat.le_of_lt lt)] using step
  have hn : (parts.length : Rat) ≠ 0 := fun h =>
    Nat.ne_of_gt (by omega : 0 < parts.length) (Rat.natCast_eq_zero_iff.mp h)
  have full := exactAt parts.length (by omega)
  rw [Rat.div_def, Rat.mul_inv_cancel _ hn] at full
  have atI := row i hi'
  rw [List.getElem?_eq_getElem hi', he] at atI
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj atI)
  refine ⟨full, i, hi', rfl, rfl, exactAt i (by omega), ?_⟩
  simpa using exactAt (i + 1) hi'

/-- Exact fractional boundaries on every integer multiple of an executed group size. -/
theorem wholeCut_sound {s : Size} {lo hi : Rat} (h : wholeCut s lo hi)
    (value : Size → Int) (hm : ∀ k x, value (.mul (.lit k) x) = k * value x) :
    ∃ a b : Int, lo * value s = a ∧ hi * value s = b := by
  unfold wholeCut at h
  split at h <;> try contradiction
  rename_i k x
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  have point (q : Rat) (hq : (q * k).den = 1) :
      q * (value (.mul (.lit k) x) : Rat) = ((q * k).num * value x : Int) := by
    have hc : ((q * k).num : Rat) = q * k := Rat.ext rfl hq.symm
    rw [hm, Rat.intCast_mul, Rat.intCast_mul, hc, Rat.mul_assoc]
  exact ⟨_, _, point lo h.1.2, point hi h.2⟩

/-! Coordinate reader. The kernel binds the extents of the labels and
    checks reshape products. Each statement is about the input coordinate
    of the very same arc (or path of arcs) as the term reading. -/

private theorem flat_cons (b : Build) (l : Nat) (ls : List Nat) (x : Coord) :
    flatIndex b (l :: ls) x = x l * (ls.map b.extent).prod + flatIndex b ls x := by
  rw [← List.reverse_reverse ls]
  generalize ls.reverse = ds
  induction ds with
  | nil => simp [flatIndex]
  | cons k ks ih =>
    rw [List.reverse_cons, ← List.cons_append, offset_append, ih, offset_append]
    simp [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

/-- Every executed radix arc equates block volumes. Crops in this
    movement fragment have a single in-range tap (no boundary padding). -/
def Realized (b : Build) (l : Nat) (y : Coord) : Action → Prop
  | .radix ins outs => (ins.map b.extent).prod = (outs.map b.extent).prod
  | .affine w none [f] =>
    b.value f.kernel = 1 ∧ 0 ≤ b.value f.stride * y w - b.value f.lo ∧
      b.value f.stride * y w - b.value f.lo < b.extent l
  | _ => True

private theorem sameDigit_sound {b : Build} {src dst : List Nat} {l : Nat} {act : Action}
    {x y : Coord} (h : sameDigit src dst l act)
    (hx : Inside b src x) (hy : Inside b dst y) (m : l ∈ src)
    (v : Realized b l y act) (r : act.Read b l y x) : x l = y l := by
  unfold sameDigit at h
  split at h
  · exact r
  · rename_i i is j js
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨rfl,rfl⟩,⟨ni,nj⟩⟩,si⟩,sj⟩ := h
    have xi := (offsets b is ni).1 x fun k hk =>
      hx k (List.contains_iff_mem.mp (List.all_eq_true.mp si _ hk))
    have yj := (offsets b js nj).1 y fun k hk =>
      hy k (List.contains_iff_mem.mp (List.all_eq_true.mp sj _ hk))
    simp only [Realized, List.map_cons, List.prod_cons] at v
    have eq := Nat.eq_of_mul_eq_mul_left (Nat.zero_lt_of_lt (hx _ m)) v
    simp only [Action.Read, flat_cons, eq] at r
    rw [eq] at xi
    have pos := Nat.zero_lt_of_lt yj
    rw [Nat.mul_comm (x _), Nat.mul_comm (y _)] at r
    have quot := congrArg (· / (js.map b.extent).prod) r
    simpa only [Nat.mul_add_div pos, Nat.div_eq_of_lt xi, Nat.div_eq_of_lt yj, Nat.add_zero] using quot
  · contradiction

/-- A path of executed Step edges with the intermediate coordinates in bounds. -/
inductive CoordinatePath (t : Term) (b : Build) (x : Coord) : Nat → Coord → Prop
  | input : CoordinatePath t b x 0 x
  | step {n e y z} : n < t.nodes.size → e ∈ arcs t (node t n) → e.arg < n →
      Inside b (node t e.arg).labels z → Inside b (node t n).labels y →
      (∀ l ∈ (node t e.arg).labels, Realized b l y (e.action l) ∧ (e.action l).Read b l y z) →
      CoordinatePath t b x e.arg z → CoordinatePath t b x n y

private theorem fixedDigit_path {t : Term} {b : Build} {x y : Coord} {n l : Nat}
    (h : fixedDigit t l) (p : CoordinatePath t b x n y) : x l = y l := by
  induction p with
  | input => rfl
  | @step n e y z hn he lt hz hy read _ ih =>
    have atNode := List.all_eq_true.mp h n (List.mem_range.mpr hn)
    have atArg := List.all_eq_true.mp h e.arg (List.mem_range.mpr (Nat.lt_trans lt hn))
    have m := List.contains_iff_mem.mp (Bool.and_eq_true_iff.mp atArg).1
    have hd := List.all_eq_true.mp (Bool.and_eq_true_iff.mp atNode).2 e he
    exact ih.trans (sameDigit_sound hd hz hy m (read l m).1 (read l m).2)

/-- A positive shared-feature answer ties the logical output slot to
    exactly the same executed digit, including through packed views. -/
theorem keptAxis_sound {t : Term} {b : Build} {x y : Coord} {ds : Dims} {d : String × Nat}
    (h : keptAxis t ds d) (p : CoordinatePath t b x t.root y) :
    d ∈ ds ∧ x d.2 = y d.2 := by
  exact ⟨List.contains_iff_mem.mp (Bool.and_eq_true_iff.mp h).1,
    fixedDigit_path (Bool.and_eq_true_iff.mp h).2 p⟩

private theorem stripUnits {t : Term} {b : Build} (lit : Literals t b) (xs : List Nat)
    (x : Coord) (hx : Inside b xs x) :
    flatIndex b (xs.filter (!unitPosition t ·)) x = flatIndex b xs x := by
  rw [← List.reverse_reverse xs] at hx ⊢
  generalize xs.reverse = ds at hx ⊢
  induction ds with
  | nil => rfl
  | cons l ds ih =>
    rw [List.reverse_cons] at hx ⊢
    have front : Inside b ds.reverse x := fun j hj => hx j (List.mem_append_left _ hj)
    rw [List.filter_append, offset_append]
    cases hu : unitPosition t l
    · simp [hu, offset_append, ih front, -List.filter_reverse]
    · have h := hx l (by simp)
      have one := lit l (beq_iff_eq.mp (Bool.and_eq_true_iff.mp hu).2)
      have zero : x l = 0 := by omega
      simp [hu, one, zero, ih front, -List.filter_reverse]

private theorem rowImage_sound {t : Term} {b : Build} (lit : Literals t b) {src dst : List Nat}
    {x y : Coord} (hx : Inside b src x) (hy : Inside b dst y)
    {l j : Nat} {a : Action} (h : rowImage t src dst l a = some j)
    (r : a.Read b l y x) : x l = y j := by
  unfold rowImage at h
  split at h
  · obtain rfl := Option.some.inj h
    exact r
  · rename_i ins outs
    split at h <;> try contradiction
    rename_i i k hi hk
    split at h <;> try contradiction
    rename_i ok
    obtain rfl := Option.some.inj h
    simp only [Bool.and_eq_true, beq_iff_eq] at ok
    obtain ⟨⟨⟨⟨rfl,_⟩,_⟩,si⟩,so⟩ := ok
    have left := stripUnits lit ins x fun u hu =>
      hx u (List.contains_iff_mem.mp (List.all_eq_true.mp si _ hu))
    have right := stripUnits lit outs y fun u hu =>
      hy u (List.contains_iff_mem.mp (List.all_eq_true.mp so _ hu))
    rw [hi] at left
    rw [hk] at right
    simpa [flatIndex] using left.trans (Eq.trans r right.symm)
  · contradiction

/-- Every arc has one fixed permutation of the row labels, independent
    of the example or entry. It preserves their order when requested.
    The kernel checks the unit axes omitted from either tuple. -/
theorem rowView_sound {t : Term} {b : Build} {ordered : Bool}
    (lit : ∀ l, (labelOf t l).extent = .lit 1 → b.extent l = 1)
    (h : rowView t ordered) {n : Nat} (hn : n < t.nodes.size) {e : Arc} (he : e ∈ arcs t (node t n)) :
    let src := (node t e.arg).labels
    let dst := (node t n).labels
    ∃ f : Nat → Nat, ((rowAxes t src).map f).Perm (rowAxes t dst) ∧
      (ordered → (rowAxes t src).map f = rowAxes t dst) ∧
      ∀ x y, Inside b src x → Inside b dst y →
        (∀ l ∈ src, (e.action l).Read b l y x) → ∀ l ∈ rowAxes t src, x l = y (f l) := by
  intro src dst
  let image := fun l => rowImage t src dst l (e.action l)
  let left := (rowAxes t src).map image
  let right := (rowAxes t dst).map some
  have cert : (if ordered then left == right else decide (left.Perm right)) = true :=
    List.all_eq_true.mp (List.all_eq_true.mp h n (List.mem_range.mpr hn)) e he
  have same : ordered → left = right := fun ho => by simpa [ho] using cert
  have perm : left.Perm right := by
    cases ho : ordered
    · simpa [ho] using cert
    · exact List.Perm.of_eq (same ho)
  let axis := fun k : Option Nat => k.getD 0
  refine ⟨axis ∘ image, ?_, ?_, ?_⟩
  · simpa [left, right, List.map_map, Function.comp_def, axis] using perm.map axis
  · intro ho
    simpa [left, right, List.map_map, Function.comp_def, axis] using congrArg (List.map axis) (same ho)
  intro x y hx hy read l hl
  have m := perm.mem_iff.mp (List.mem_map_of_mem (f := image) hl)
  obtain ⟨j, _, hj⟩ := List.mem_map.mp m
  simp only [Function.comp_apply, ← hj]
  exact rowImage_sound lit hx hy hj.symm (read l (List.mem_filter.mp hl).1)

private theorem featureOnly_sound {t : Term} {b : Build} {src dst : List Nat} {l : Nat}
    (lit : Literals t b) (hp : ((labelOf t l).sort == .feature) = true)
    {x y u v : Coord} (hu : Inside b src u) (hv : Inside b src v)
    (ix : Inside b dst x) (iy : Inside b dst y)
    (same : ∀ j ∈ dst, ((labelOf t j).sort == .feature) = true → x j = y j)
    {a : Action} (h : featureOnly t src dst l a)
    (hx : Realized b l x a ∧ a.Read b l x u) (hy : Realized b l y a ∧ a.Read b l y v) :
    u l = v l := by
  unfold featureOnly at h
  split at h
  · exact hx.2.trans ((same l (List.contains_iff_mem.mp h) hp).trans hy.2.symm)
  · simp only [Action.Read] at hx hy
    omega
  · rename_i w f
    simp only [Bool.and_eq_true] at h
    have eq := same w (List.contains_iff_mem.mp h.1.1) h.1.2
    simp only [Realized, Action.Read] at hx hy
    obtain ⟨⟨kernel,lo,hi⟩,k,hk,hx⟩ := hx
    obtain ⟨_,j,hj,hy⟩ := hy
    have hk' : k = 0 := by simpa [kernel] using hk
    have hj' : j = 0 := by simpa [kernel] using hj
    simp only [hj', hk', ← eq, Int.mul_zero, Int.add_zero] at hx hy
    have := hx lo hi
    have := hy lo hi
    omega
  · rename_i ins outs
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨mem, nd⟩, is⟩, os⟩ := h
    have flat : flatIndex b ins u = flatIndex b ins v := by
      rw [show flatIndex b ins u = flatIndex b outs x from hx.2,
        show flatIndex b ins v = flatIndex b outs y from hy.2]
      apply sameOffset
      intro j hj
      obtain ⟨m, kind⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp os j hj)
      have hd := List.contains_iff_mem.mp m
      rcases Bool.or_eq_true_iff.mp kind with f | unit
      · exact same j hd f
      · have ej := lit j (beq_iff_eq.mp (Bool.and_eq_true_iff.mp unit).2)
        have := ix j hd
        have := iy j hd
        omega
    have sub j (hj : j ∈ ins) := List.contains_iff_mem.mp (List.all_eq_true.mp is j hj)
    have iu : Inside b ins u := fun j hj => hu j (sub j hj)
    have iv : Inside b ins v := fun j hj => hv j (sub j hj)
    obtain ⟨bound, invert⟩ := offsets b ins nd
    obtain ⟨_, _, _, _, unique⟩ := invert u _ (bound u iu)
    have hit := List.contains_iff_mem.mp mem
    exact (unique u iu rfl l hit).trans (unique v iv flat.symm l hit).symm
  · contradiction

/-- Two output entries that agree on all features read the same input
    features, independently of their row. Compose along unary movements. -/
theorem rowIndependent_sound {t : Term} {b : Build} (h : rowIndependent t)
    (lit : ∀ j, (labelOf t j).extent = .lit 1 → b.extent j = 1)
    {n : Nat} (hn : n < t.nodes.size) {e : Arc} (he : e ∈ arcs t (node t n))
    {x y u v : Coord} (hu : Inside b (node t e.arg).labels u) (hv : Inside b (node t e.arg).labels v)
    (ix : Inside b (node t n).labels x) (iy : Inside b (node t n).labels y)
    (hx : ∀ l ∈ (node t e.arg).labels, Realized b l x (e.action l) ∧ (e.action l).Read b l x u)
    (hy : ∀ l ∈ (node t e.arg).labels, Realized b l y (e.action l) ∧ (e.action l).Read b l y v)
    (same : ∀ j ∈ (node t n).labels, ((labelOf t j).sort == .feature) = true → x j = y j) :
    ∀ l ∈ (node t e.arg).labels, ((labelOf t l).sort == .feature) = true → u l = v l := by
  intro l hl hp
  have nodeOK := List.all_eq_true.mp h n (List.mem_range.mpr hn)
  have arcOK := List.all_eq_true.mp nodeOK e he
  have digit := List.all_eq_true.mp arcOK l hl
  simp only [hp, ite_true] at digit
  exact featureOnly_sound lit hp hu hv ix iy same digit (hx l hl) (hy l hl)

/-- The reported partition has exactly the executed digit equation, in
    the reported direction. The kernel checks the corresponding volume. -/
theorem partitionOf_sound {t : Term} {b : Build} {ds es : Dims} {p : Partition}
    (h : partitionOf t ds es = some p) (vol : Volumes t b) {x y : Coord}
    (r : Step t b t.root y 0 x) :
    b.extent p.joint = b.extent p.major * b.extent p.minor ∧
    (if p.split then x p.joint = y p.major * b.extent p.minor + y p.minor
     else y p.joint = x p.major * b.extent p.minor + x p.minor) := by
  have frame : partitionFrame t p := by
    unfold partitionOf at h
    split at h <;> try contradiction
    split at h <;> simp only [bind, Option.bind_eq_some_iff, guard, Option.pure_def] at h
    all_goals
      obtain ⟨q, first, _, hq, _, _, _, _, eq⟩ := h
      obtain rfl := Option.some.inj eq
      split at hq
      · exact (Bool.and_eq_true_iff.mp (by assumption : partitionFrame t q && rowView t true)).1
      · cases hq
  unfold partitionFrame at frame
  cases hs : p.split <;> simp only [hs, Bool.false_eq_true, ↓reduceIte] at frame
  all_goals
    split at frame <;> try contradiction
    rename_i src dst axes left right hin hout
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at frame
    obtain ⟨⟨⟨⟨⟨⟨ha,hl⟩,hr⟩,_⟩,si⟩,_⟩,_⟩ := frame
    subst axes left right
    have he := vol _ _ _ _ _ hout
    simp [Step, hin, hout, arcs] at r
    simp at si he ⊢
  · refine ⟨he.symm, ?_⟩
    symm
    simpa [Action.Read, flatIndex] using r p.major si.1
  · exact ⟨he, by simpa [Action.Read, flatIndex] using r p.joint si⟩

/-- Cell counts are exact for a fixed major; for a growing major the
    declared build divisor must keep dividing it (SCALED_REGROUP_DIVISIBLE). -/
theorem partitionCells_sound (t : Term) (b : Build) (built : Array Nat) (p : Partition)
    (fixed : (labelOf t p.major).scale = 1 → b.extent p.major = (labelOf t p.major).base)
    (scaled : (partitionCells t built p).2 → built.getD p.major 0 ∣ b.extent p.major) :
    (partitionCells t built p).1 ∣ b.extent p.major ∧
      ((partitionCells t built p).2 = false → (partitionCells t built p).1 = b.extent p.major) := by
  by_cases h : (labelOf t p.major).scale = 1
  · simp [partitionCells, h, fixed h]
  · simp [partitionCells, h] at scaled ⊢
    exact scaled

/-- Once projected onto a single axis, there is no hidden varying
    non-batch, non-feature coordinate. Each omitted unit axis is zero. -/
theorem singleGrid_sound {t : Term} {ls : List Nat} (h : singleGrid t ls)
    (b : Build) (lit : ∀ j, (labelOf t j).extent = .lit 1 → b.extent j = 1)
    {x y : Coord} (hx : Inside b ls x) (hy : Inside b ls y) :
    let varies := fun l => l ∈ ls ∧ ((labelOf t l).sort != .batch) = true ∧
      ((labelOf t l).sort != .feature) = true ∧ x l ≠ y l
    ∀ i j, varies i → varies j → i = j := by
  intro varies
  let digits := (rowAxes t ls).filter fun l => (labelOf t l).sort != .batch
  have bound : digits.length ≤ 1 := of_decide_eq_true h
  have mem (l) (hl : varies l) : l ∈ digits := by
    obtain ⟨hl, hb, hf, ne⟩ := hl
    have hu : unitPosition t l = false := by
      cases hh : unitPosition t l
      · rfl
      simp only [unitPosition, Bool.and_eq_true, beq_iff_eq] at hh
      have size := lit l hh.2
      have lx := hx l hl
      have ly := hy l hl
      omega
    exact List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨hl, by simp [hf, hu]⟩, hb⟩
  intro i j hi hj
  have mi := mem i hi
  have mj := mem j hj
  cases hd : digits with
  | nil => simp [hd] at mi
  | cons a rest =>
    simp [hd] at bound
    simp [hd, bound] at mi mj
    exact mi.trans mj.symm

end TensorEngine.Core.Term
