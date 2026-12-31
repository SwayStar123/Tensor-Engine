/- The decoded network on `T` positions of one position axis (`forwardT`): each op's term at extent `T` (any `T`) of
   its output's first non-singleton position label, its inputs read at their own position coordinate, its parameters
   `envOf`'s, shared by every position by construction. At a successful compile, the forward row of an op in a closed
   slice (every produced input in its cone a row: no fixed-side or band output), read at any position `s` whose
   external inputs are the model's features, is the program's row (`forwardT_row`): `compile_positions` composed
   through the forward pass. In the width-body frame (`envTb`), one op on `T` positions read at `s` (`evalT_eval`),
   one reader's input VJP (`vjpT_eval`) and a readout-role op's loss seed (`seedT_eval`) are the one-position ones when
   the inputs, loss gradient and output cotangent at `s` are; a gradient row is the sum of its readers' VJPs on `T`
   positions at `s`, the loss seeding readout-role readers (`backwardT_row`). Not covered: the backward pass composed
   end to end (every other reader's cotangent at `s` is a hypothesis, satisfiable only where its one-position
   cotangent does not read the position coordinate), a second position axis, ops that mix positions (refused:
   `compile_positionLocal`), and the joint law over positions (`slices_law`). -/
import TensorEngine.Proofs.Core.NetsorStream
import TensorEngine.Proofs.Core.NetsorSlices

noncomputable section

namespace TensorEngine.Core.Netsor.Stream

open TensorEngine.Rules Cert TensorEngine.Programs
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor labelOf)

variable {c : Cert} {p : Prog} {d : Depth} {n : ℕ} {μ : Model} {sl : Slice} {g : GOp}

/-! ### Environments agreeing on every read -/

/-- A term's values read an environment only at its nodes' label coordinates. -/
theorem values_congr {t : Valued} {e e' : Env ℝ} (hx : e.ext = e'.ext)
    (hi : ∀ m < t.term.nodes.size, ∀ i ls, t.nd m = .input i ls → ∀ x : Coord,
      e.input i (ls.map x) = e'.input i (ls.map x))
    (hl : ∀ m < t.term.nodes.size, ∀ ls, t.nd m = .leaf ls → ∀ x : Coord,
      e.leaf m (ls.map x) = e'.leaf m (ls.map x))
    (hd : ∀ m < t.term.nodes.size, ∀ ls, t.nd m = .draw ls → ∀ x : Coord,
      e.draw m (ls.map x) = e'.draw m (ls.map x)) :
    t.values e = t.values e' := by
  unfold Valued.values Valued.valuesWith
  refine List.foldl_ext _ _ _ fun vs m hm => ?_
  have hm := List.mem_range.1 hm
  congr 1
  unfold Valued.step
  split
  next i ls h => exact funext fun x => hi m hm i ls h x
  next ls h =>
    split
    · rfl
    · exact funext fun x => hl m hm ls h x
  next ls h => exact funext fun x => hd m hm ls h x
  all_goals simp only [hx]

/-! ### The network on positions -/

/-- Values on positions: a key's width coordinate at a position. -/
abbrev PosValues (n : ℕ) := Key → Fin n → ℕ → ℝ

/-- Op `a`'s position label: the first label of its output that is a position label, not a literal singleton, and of
    unit role. -/
def posOf (c : Cert) (a : GOp) (t : Valued) : Option ℕ :=
  (t.labelsOf t.term.root).find? fun l =>
    (labelOf t.term l).sort == .position && (labelOf t.term l).extent != .lit 1 &&
      axAt (inputCut c).body a t l == some .unit

/-- The position an input of labels `ls` at coordinates `xs` is read at: its position label's coordinate, or the
    output's position `s` if it has none. -/
def posIn (c : Cert) (a : GOp) (t : Valued) (ls xs : List ℕ) (s : ℕ) : ℕ := match posOf c a t with
  | some l => if l ∈ ls then Coord.put (fun _ => 0) ls xs l else s
  | none => s

/-- Coordinate `x` at position `s` of op `a`'s position label. -/
def atPos (c : Cert) (a : GOp) (t : Valued) (x : Coord) (s : ℕ) : Coord := match posOf c a t with
  | some l => x.set l s
  | none => x

variable (y : ℕ → ℝ) (W : Draw c p d μ n)

/-- Op `a`'s environment on `T` positions, read at output position `s`: its position label has extent `T`; an input
    is its producer's value, or the feature `fs`, at the input's position (`posIn`). Parameters are `env`'s. -/
def envT (T : ℕ) (fs : ℕ → String → Feature) (F : PosValues n) (a : GOp) (k : ℕ) (t : Valued) (s : ℕ) :
    Env ℝ :=
  let e := env y W 0 a k t
  { e with
    ext := match posOf c a t with
      | some l => Function.update e.ext l T
      | none => e.ext
    input := fun j xs =>
      let s' := posIn c a t (inLabels t j) xs s
      match a.ins[j]? with
      | some u => if produced c u then
          coord (fun i => F (source c d a k u) i s') (coordWith (axAt (inputCut c).body a t) Ax.width (inLabels t j) xs)
        else (fs s' u).value (coordWith (axAt (inputCut c).body a t) Ax.fixed (inLabels t j) xs)
      | none => 0 }

/-- `forward` on `T` positions, with external inputs `fs` per position. -/
def forwardT (T : ℕ) (fs : ℕ → String → Feature) (ports : PosValues n) : ℕ → PosValues n
  | 0 => 0
  | h + 1 => fun (u, k) i s =>
    match c.ops.find? (·.out == u) with
    | some a =>
      if a.stream.isSome then ports (u, k) i s else
        match decoded a with
        | some t => t.eval (envT y W T fs (forwardT T fs ports h) a k t s)
            (atPos c a t (outCoord (inputCut c).body a t i) s)
        | none => 0
    | none => 0

/-- Pinning a label of another role does not move the coordinate of role `r`. -/
private theorem coordWith_set {ax : ℕ → Option Ax} {r : Ax} {l : ℕ} (h : ax l ≠ some r) (s : ℕ) (x : Coord) :
    ∀ ls : List ℕ, coordWith ax r ls (ls.map (x.set l s)) = coordWith ax r ls (ls.map x)
  | [] => rfl
  | a :: ls => by
    by_cases ha : ax a = some r
    · have hal : a ≠ l := by
        rintro rfl
        exact h ha
      simp [coordWith, ha, Term.Coord.set_ne _ _ hal]
    · simpa [coordWith, List.find?_cons, ha] using coordWith_set h s x ls

/-- Pinning a unit-role label leaves the role-carrying coordinates unchanged. -/
private theorem filter_set {ax : ℕ → Option Ax} {l : ℕ} (h : ax l = some .unit) (s : ℕ) (x : Coord) :
    ∀ ls : List ℕ, (ls.zip (ls.map (x.set l s))).filter (ax ·.1 != some .unit) =
      (ls.zip (ls.map x)).filter (ax ·.1 != some .unit)
  | [] => rfl
  | a :: ls => by
    by_cases ha : a = l
    · subst ha
      simp [h, filter_set h s x ls]
    · simp only [List.map_cons, List.zip_cons_cons, List.filter_cons, Term.Coord.set_ne _ _ ha, filter_set h s x ls]

/-- A parameter does not read a unit-role label's coordinate. -/
private theorem paramAt_set {V : Idx (p.matrices μ) n → ℝ} {y : ℕ → ℝ} {t : Valued} {l : ℕ}
    (h : axAt (inputCut c).body g t l = some .unit) (s : ℕ) (x : Coord) (ls : List ℕ) :
    paramAt (inputCut c).body p μ y V g t ls (ls.map (x.set l s)) =
      paramAt (inputCut c).body p μ y V g t ls (ls.map x) := by
  simp only [paramAt, filter_set h]

/-- Op `g`'s position label is a non-singleton position label of its output. -/
private theorem posOf_spec {t : Valued} {l : ℕ} (hp : posOf c g t = some l) :
    l ∈ t.labelsOf t.term.root ∧ (labelOf t.term l).sort = .position ∧ (labelOf t.term l).extent ≠ .lit 1 := by
  have hpred := List.find?_some hp
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at hpred
  obtain ⟨⟨hsort, h1⟩, -⟩ := hpred
  refine ⟨List.mem_of_find?_eq_some hp, ?_, h1⟩
  revert hsort
  cases (labelOf t.term l).sort <;> intro hsort <;> first | rfl | exact absurd hsort (by decide)

/-- Op `g` on `T` positions read at `s` is `env` on the position-`s` values. -/
private theorem envT_eval (hc : compile c = .ok p) {t : Valued} (hg : g ∈ (inputCut c).body.ops)
    (ht : termOf g = some t) (T : ℕ) {fs : ℕ → String → Feature} {s : ℕ} (hs : fs s = μ.feature)
    (F : PosValues n)
    (k : ℕ) (x : Coord) :
    t.eval (envT y W T fs F g k t s) (atPos c g t x s) = t.eval (env y W (fun key j => F key j s) g k t) x := by
  unfold atPos
  cases hp : posOf c g t with
  | none =>
    congr 1
    simp only [envT, env, posIn, hp, hs]
    congr 1
  | some l =>
    obtain ⟨hr, hkind, h1⟩ := posOf_spec hp
    have hunit := (Bool.and_eq_true _ _ ▸ List.find?_some hp).2
    simp only [beq_iff_eq] at hunit
    obtain ⟨hev, -⟩ := compile_bodyNodes hc hg ht
    rw [(compile_positions hc hg ht (Or.inr hkind) h1 hr _ s).1 x]
    unfold Valued.eval
    rw [values_congr (e' := env y W (fun key j => F key j s) g k t) ?_ ?_ ?_ ?_]
    · have h1 : (env y W 0 g k t).ext l = 1 := by
        simp [env, envOf, hunit]
      simp only [withExt, pinEnv, envT, hp, Function.update_idem]
      rw [← h1]
      exact Function.update_eq_self _ _
    · intro m hm j ls hnd x
      have hnod : ls.Nodup := by simpa [Valued.labelsOf, hnd, Term.Node.labels] using (t.evaluable_node hev hm).2.2
      have hpos : posIn c g t ls (ls.map (x.set l s)) s = s := by
        simp only [posIn, hp]
        split_ifs with hl
        · rw [Term.Coord.put_map _ _ hnod hl, Term.Coord.set_same]
        · rfl
      simp only [withExt, pinEnv, envT, env, inLabels_eq hev hm hnd, pinAt_map hnod, hpos, hs]
      rw [coordWith_set (by simp [hunit]), coordWith_set (by simp [hunit])]
      cases g.ins[j]? <;> rfl
    · intro m hm ls hnd x
      have hnod : ls.Nodup := by simpa [Valued.labelsOf, hnd, Term.Node.labels] using (t.evaluable_node hev hm).2.2
      have hlab : t.labelsOf m = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
      simp only [withExt, pinEnv, envT, env, envOf, hlab, pinAt_map hnod]
      split
      · exact paramAt_set hunit s x ls
      all_goals rfl
    · intro m hm ls hnd x
      rfl

/-- **Rows at every position.** At a successful compile, on any number `T` of positions, a closed slice's forward row
    read at a position `s` whose external inputs are the model's features is the program's row at that model. -/
theorem forwardT_row (hc : compile c = .ok p) (h : Closed c p sl) (hn : 0 < n) {fuel i : ℕ}
    (hi : c.ops[i]? = some g) (ht : i < fuel) (hf : sl.read g.out = true) (hr : HasRow p g.out)
    (k l : ℕ) (hl : Same c g.out k l) (T : ℕ) (fs : ℕ → String → Feature) (ports : PosValues n) {s : ℕ}
    (hs : fs s = μ.feature) :
    (fun x => forwardT y W T fs ports fuel (g.out, k) x s) =
      p.val p.zeroVec (modelAt c p μ y n) (view W l) g.out false := by
  induction fuel generalizing i g k l with
  | zero => omega
  | succ fuel ih =>
    have hg := List.mem_of_getElem? hi
    funext x
    obtain ⟨t, ht', he⟩ := compile_forward hc μ y hn (view W l) hg x hr
    have hst := ((h.atOp hg).2 hf).1
    have hd : decoded g = some t := by
      unfold termOf at ht'
      cases hd : decoded g with
      | none => simp [hd] at ht'
      | some a =>
        simp only [hd, Option.bind_some, iteration, hst, Option.isSome_none, Bool.false_and,
          Bool.false_eq_true, ite_false] at ht'
        split at ht' <;> first | contradiction | exact ht'
    refine Eq.trans ?_ he.symm
    simp only [forwardT, producer hc hi, hst, Option.isSome_none, Bool.false_eq_true, ite_false, hd]
    have henv := env_eq y W hc h hg hf (fun key j => forwardT y W T fs ports fuel key j s) k l hl t (by
      intro u hu hp hfu hru a ha
      obtain ⟨j, hj, b, hb, rfl⟩ := topological hc hi hu hp
      exact ih hb (by omega) hfu hru a l ha)
    rw [envT_eval y W hc (compile_row_body hc hg hr) ht' T hs, henv]


/-! ### Gradient rows on positions -/

/-- A term's cotangents read the environment only through its values and extents. -/
theorem cotangents_congr {t : Valued} {e e' : Env ℝ} (hx : e.ext = e'.ext) (hv : t.values e = t.values e')
    (dy : Tensor ℝ) : t.cotangents e dy = t.cotangents e' dy := by
  unfold Valued.cotangents Valued.cotangentsWith
  have hv' : t.valuesWith e (fun _ => 0) (fun _ f => f) (fun _ f => f) =
      t.valuesWith e' (fun _ => 0) (fun _ f => f) (fun _ f => f) := hv
  simp only [hv']
  unfold Valued.send
  simp only [hx]

theorem vjpInput_congr {t : Valued} {e e' : Env ℝ} (hx : e.ext = e'.ext) (hv : t.values e = t.values e')
    (dy : Tensor ℝ) (k : ℕ) (xs : List ℕ) : t.vjpInput e dy k xs = t.vjpInput e' dy k xs := by
  unfold Valued.vjpInput
  rw [cotangents_congr hx hv]

variable (c μ) in
/-- Op `a`'s environment on `T` positions in the width-body frame, read at output position `s`: its position label
    has extent `T`; input `j` at position `s'` is `X s' j` (`posIn`); parameters and factors are `envOf`'s, shared. -/
def envTb (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) (X : ℕ → ℕ → List ℕ → ℝ) (a : GOp) (t : Valued) (s : ℕ) :
    Env ℝ :=
  let e := envOf (inputCut c).body p μ y V a t
  { e with
    ext := match posOf c a t with
      | some l => Function.update e.ext l T
      | none => e.ext
    input := fun j xs => X (posIn c a t (inLabels t j) xs s) j xs }

/-- The position a cotangent coordinate `x` of op `a`'s output is at: its position label's coordinate, else `s`. -/
def posAt (c : Cert) (a : GOp) (t : Valued) (x : Coord) (s : ℕ) : ℕ := match posOf c a t with
  | some l => x l
  | none => s

/-- Input coordinates `xs` of labels `ls` moved to position `s` of op `a`'s position label. -/
def pinPos (c : Cert) (a : GOp) (t : Valued) (ls xs : List ℕ) (s : ℕ) : List ℕ := match posOf c a t with
  | some l => pinAt ls l s xs
  | none => xs

/-- The one-position input reads do not read the position coordinate. -/
private theorem envOf_input_set {V : Idx (p.matrices μ) n → ℝ} {t : Valued} {l : ℕ}
    (h : axAt (inputCut c).body g t l = some .unit) (s j : ℕ) (x : Coord) {ls : List ℕ} (hls : inLabels t j = ls) :
    (envOf (inputCut c).body p μ y V g t).input j (ls.map (x.set l s)) =
      (envOf (inputCut c).body p μ y V g t).input j (ls.map x) := by
  have hb : axAt (inputCut c).body g t l ≠ some .band := by simp [h]
  have hw : axAt (inputCut c).body g t l ≠ some .width := by simp [h]
  have hf : axAt (inputCut c).body g t l ≠ some .fixed := by simp [h]
  dsimp only [envOf]
  rw [hls]
  split
  · split
    · split <;> first | rw [coordWith_set hb] | rw [coordWith_set hw]
    · rw [coordWith_set hf]
  · rfl

/-- Op `g`'s environment on positions, pinned at position `s` of its position label `l` and read at extent 1, has the
    one-position extents and values when its inputs at `s` are the one-position inputs. -/
private theorem envTb_pin (hc : compile c = .ok p) {t : Valued} (hg : g ∈ (inputCut c).body.ops)
    (ht : termOf g = some t) (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) {X : ℕ → ℕ → List ℕ → ℝ} {s l : ℕ}
    (hX : X s = (envOf (inputCut c).body p μ y V g t).input) (hp : posOf c g t = some l) :
    (withExt (pinEnv t (envTb c μ y V T X g t s) l s) l 1).ext = (envOf (inputCut c).body p μ y V g t).ext ∧
      t.values (withExt (pinEnv t (envTb c μ y V T X g t s) l s) l 1) =
        t.values (envOf (inputCut c).body p μ y V g t) := by
  have hunit := (Bool.and_eq_true _ _ ▸ List.find?_some hp).2
  simp only [beq_iff_eq] at hunit
  obtain ⟨hev, -⟩ := compile_bodyNodes hc hg ht
  have hx : (withExt (pinEnv t (envTb c μ y V T X g t s) l s) l 1).ext =
      (envOf (inputCut c).body p μ y V g t).ext := by
    have h1 : (envOf (inputCut c).body p μ y V g t).ext l = 1 := by
      simp [envOf, hunit]
    simp only [withExt, pinEnv, envTb, hp, Function.update_idem]
    rw [← h1]
    exact Function.update_eq_self _ _
  refine ⟨hx, values_congr hx ?_ ?_ ?_⟩
  · intro m hm j ls hnd x
    have hnod : ls.Nodup := by
      simpa [Valued.labelsOf, hnd, Term.Node.labels] using (t.evaluable_node hev hm).2.2
    have hpos : posIn c g t ls (ls.map (x.set l s)) s = s := by
      simp only [posIn, hp]
      split_ifs with hl
      · rw [Term.Coord.put_map _ _ hnod hl, Term.Coord.set_same]
      · rfl
    simp only [withExt, pinEnv, envTb, inLabels_eq hev hm hnd, pinAt_map hnod, hpos, hX]
    exact envOf_input_set y hunit s j x (inLabels_eq hev hm hnd)
  · intro m hm ls hnd x
    have hnod : ls.Nodup := by
      simpa [Valued.labelsOf, hnd, Term.Node.labels] using (t.evaluable_node hev hm).2.2
    have hlab : t.labelsOf m = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
    simp only [withExt, pinEnv, envTb, envOf, hlab, pinAt_map hnod]
    split
    · exact paramAt_set hunit s x ls
    all_goals rfl
  · intro m hm ls hnd x
    rfl

/-- **One op on positions.** At a successful compile, a width-body op on `T` positions read at position `s` is the
    op at one position when its inputs at `s` are the one-position inputs (other positions arbitrary). -/
theorem evalT_eval (hc : compile c = .ok p) {t : Valued} (hg : g ∈ (inputCut c).body.ops) (ht : termOf g = some t)
    (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) {X : ℕ → ℕ → List ℕ → ℝ} {s : ℕ}
    (hX : X s = (envOf (inputCut c).body p μ y V g t).input) (x : Coord) :
    t.eval (envTb c μ y V T X g t s) (atPos c g t x s) = t.eval (envOf (inputCut c).body p μ y V g t) x := by
  unfold atPos
  cases hp : posOf c g t with
  | none => simp only [envTb, posIn, hp, hX]
  | some l =>
    obtain ⟨hr, hkind, h1⟩ := posOf_spec hp
    rw [(compile_positions hc hg ht (Or.inr hkind) h1 hr _ s).1 x]
    unfold Valued.eval
    rw [(envTb_pin y hc hg ht V T hX hp).2]

/-- **One reader's VJP on positions.** At a successful compile, a width-body op's input VJP on `T` positions, read
    at position `s`, is its one-position VJP when its inputs and output cotangent at `s` are the one-position ones
    (other positions arbitrary). -/
theorem vjpT_eval (hc : compile c = .ok p) {t : Valued} (hg : g ∈ (inputCut c).body.ops) (ht : termOf g = some t)
    (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) {X : ℕ → ℕ → List ℕ → ℝ} {s : ℕ}
    (hX : X s = (envOf (inputCut c).body p μ y V g t).input) {D : ℕ → Tensor ℝ} {dy : Tensor ℝ}
    (hD : ∀ x, D s (atPos c g t x s) = dy x) (k : ℕ) (xs : List ℕ) :
    t.vjpInput (envTb c μ y V T X g t s) (fun x => D (posAt c g t x s) x) k (pinPos c g t (inLabels t k) xs s) =
      t.vjpInput (envOf (inputCut c).body p μ y V g t) dy k xs := by
  unfold pinPos
  cases hp : posOf c g t with
  | none =>
    have hdy : (fun x => D (posAt c g t x s) x) = dy := by
      funext x
      have := hD x
      simp only [atPos, hp] at this
      simp only [posAt, hp, this]
    have he : envTb c μ y V T X g t s = envOf (inputCut c).body p μ y V g t := by
      simp only [envTb, posIn, hp, hX]
    rw [hdy, he]
  | some l =>
    obtain ⟨hr, hkind, h1⟩ := posOf_spec hp
    rw [(compile_positions hc hg ht (Or.inr hkind) h1 hr _ s).2]
    have hdy : (fun x => (fun x => D (posAt c g t x s) x) (x.set l s)) = dy := by
      funext x
      have := hD x
      simp only [atPos, hp] at this
      simp only [posAt, hp, Term.Coord.set_same, this]
    obtain ⟨hx, hv⟩ := envTb_pin y hc hg ht V T hX hp
    rw [hdy]
    exact vjpInput_congr hx hv dy k xs

variable (c μ) in
/-- The loss seed on `T` positions at a readout-role op `a`'s output: n^-ρ times the loss gradient `L s'` of position
    `s'` at the op's outputs there (`dyOf`'s readout branch per position). -/
def seedT (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) (X : ℕ → ℕ → List ℕ → ℝ)
    (L : ℕ → (Fin μ.dOut → ℝ) → Fin μ.dOut → ℝ) (ρ : ℚ) (a : GOp) (t : Valued) (s' : ℕ) : Tensor ℝ := fun x =>
  (n : ℝ) ^ (-(ρ : ℝ)) * coord (L s' fun r => t.eval (envTb c μ y V T X a t s')
    (atPos c a t (fixedAt (inputCut c).body a t r) s'))
    (x (labelWith (axAt (inputCut c).body a t) Ax.fixed (t.labelsOf t.term.root)))

/-- **The loss seed on positions.** At a successful compile, a readout-role body op's loss seed on `T` positions at
    position `s` is its one-position cotangent (`dyOf`) when its inputs and loss gradient at `s` are the one-position
    ones. -/
theorem seedT_eval (hc : compile c = .ok p) {t : Valued} (hg : g ∈ (inputCut c).body.ops) (ht : termOf g = some t)
    (hf : rootFixed (inputCut c).body g t = true) (V : Idx (p.matrices μ) n → ℝ) (T : ℕ)
    {X : ℕ → ℕ → List ℕ → ℝ} {L : ℕ → (Fin μ.dOut → ℝ) → Fin μ.dOut → ℝ} {s : ℕ}
    (hX : X s = (envOf (inputCut c).body p μ y V g t).input) (hL : L s = μ.loss) (ρ : ℚ) (x : Coord) :
    seedT c μ y V T X L ρ g t s (atPos c g t x s) = dyOf (inputCut c).body p μ y V g t ρ x := by
  have hy : (fun r : Fin μ.dOut => t.eval (envTb c μ y V T X g t s)
      (atPos c g t (fixedAt (inputCut c).body g t r) s)) = yOf (inputCut c).body p μ y V g t :=
    funext fun r => evalT_eval y hc hg ht V T hX _
  have hlf : atPos c g t x s (labelWith (axAt (inputCut c).body g t) Ax.fixed (t.labelsOf t.term.root)) =
      x (labelWith (axAt (inputCut c).body g t) Ax.fixed (t.labelsOf t.term.root)) := by
    unfold atPos
    cases hp : posOf c g t with
    | none => rfl
    | some l =>
      have hunit := (Bool.and_eq_true _ _ ▸ List.find?_some hp).2
      simp only [beq_iff_eq] at hunit
      obtain ⟨w, hw⟩ : ∃ w, (t.labelsOf t.term.root).find? (axAt (inputCut c).body g t · == some Ax.fixed) =
          some w := by
        have h := (List.find?_isSome (p := (axAt (inputCut c).body g t · == some Ax.fixed))).2
          (by simpa [rootFixed] using hf)
        simpa [Option.isSome_iff_exists] using h
      have hwf := List.find?_some hw
      simp only [beq_iff_eq] at hwf
      have hwl : w ≠ l := by
        rintro rfl
        rw [hunit] at hwf
        exact absurd hwf (by decide)
      simp only [labelWith, hw, Option.getD_some, Term.Coord.set_ne _ _ hwl]
  simp only [seedT, dyOf, hf, ite_true, hy, hL, hlf]

variable (c μ) in
/-- Op `a`'s VJP into tensor `u` on `T` positions read at width coordinate `i`, finite coordinate `r` and position
    `s`, with inputs `X` and output cotangent `D t` (`t` its term) per position (`vjpOf` on positions). -/
def vjpT (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) (X : ℕ → ℕ → List ℕ → ℝ) (D : Valued → ℕ → Tensor ℝ) (a : GOp)
    (u : String) (i r s : ℕ) : ℝ := match termOf a with
  | none => 0
  | some t => (((List.range a.ins.length).filter (a.ins[·]? == some u)).map fun k =>
      t.vjpInput (envTb c μ y V T X a t s) (fun x => D t (posAt c a t x s) x) k
        (pinPos c a t (inLabels t k) ((inLabels t k).map fun l =>
          if axAt (inputCut c).body a t l = some Ax.width then i
          else if axAt (inputCut c).body a t l = some Ax.band then r else 0) s)).sum

variable (c μ) in
/-- A reader's output cotangent on `T` positions: the loss seed (`seedT`) at a readout-role op, else `D`'s. -/
def cotT (V : Idx (p.matrices μ) n → ℝ) (T : ℕ) (X : ℕ → ℕ → List ℕ → ℝ)
    (L : ℕ → (Fin μ.dOut → ℝ) → Fin μ.dOut → ℝ) (D : Valued → ℕ → Tensor ℝ) (a : GOp) (t : Valued) :
    ℕ → Tensor ℝ :=
  if rootFixed (inputCut c).body a t then seedT c μ y V T X L readoutGauge a t else D t

/-- **Gradient rows on positions.** At a successful compile, on any number `T` of positions, a tensor's gradient row
    at position `s` is the sum over its readers of their VJPs on `T` positions read at `s`, each seeded by the loss at
    a readout-role reader (`seedT`) and by `D` elsewhere, when every reader's inputs and loss gradient at `s` are the
    one-position ones and each other reader's cotangent `D` at `s` is its one-position cotangent (other positions
    arbitrary). One backward step: `D` is a hypothesis, not the readers' own gradient rows on positions. -/
theorem backwardT_row (hc : compile c = .ok p) (hn : 0 < n) (V : Idx (p.matrices μ) n → ℝ) {u : String}
    (hu : (p.rows.any fun r => r.tensor == u && r.backward) = true) (T : ℕ) (X : GOp → ℕ → ℕ → List ℕ → ℝ)
    (L : ℕ → (Fin μ.dOut → ℝ) → Fin μ.dOut → ℝ) (D : GOp → Valued → ℕ → Tensor ℝ) {s : ℕ} (hL : L s = μ.loss)
    (hX : ∀ a ∈ (inputCut c).body.ops, u ∈ a.ins → ∀ t, termOf a = some t →
      X a s = (envOf (inputCut c).body p μ y V a t).input)
    (hD : ∀ a ∈ (inputCut c).body.ops, u ∈ a.ins → ∀ t, termOf a = some t →
      rootFixed (inputCut c).body a t = false →
        ∀ x, D a t s (atPos c a t x s) = dyOf (inputCut c).body p μ y V a t readoutGauge x)
    (i : Fin n) :
    p.val p.zeroVec (modelAt (inputCut c).body p μ y n) V u true i =
      (((inputCut c).body.ops.filter (·.ins.contains u)).map fun a =>
        vjpT c μ y V T (X a) (cotT c μ y V T (X a) L (D a) a) a u i 0 s).sum := by
  obtain ⟨-, g₀, q₀, -, hg₀, -, -, -, -, hbw⟩ := ((compile_sound hc).passes μ) y n hn V
  have hρ : gaugeAt (inputCut c).body g₀ q₀ = readoutGauge := by
    simp only [gaugeAt, hg₀]
    rfl
  rw [(hbw u hu).2 i, hρ]
  refine congrArg List.sum (List.map_congr_left fun a ha => ?_)
  obtain ⟨hga, hin⟩ := List.mem_filter.1 ha
  have hin : u ∈ a.ins := by simpa using hin
  unfold vjpOf vjpT
  cases ht : termOf a with
  | none => rfl
  | some t =>
    have hXa := hX a hga hin t ht
    have hDa : ∀ x, cotT c μ y V T (X a) L (D a) a t s (atPos c a t x s) =
        dyOf (inputCut c).body p μ y V a t readoutGauge x := by
      intro x
      unfold cotT
      cases hf : rootFixed (inputCut c).body a t
      · exact hD a hga hin t ht hf x
      · exact seedT_eval y hc hga ht hf V T hXa hL readoutGauge x
    refine congrArg List.sum (List.map_congr_left fun k _ => ?_)
    exact (vjpT_eval y hc hga ht V T hXa hDa k _).symm

end TensorEngine.Core.Netsor.Stream
