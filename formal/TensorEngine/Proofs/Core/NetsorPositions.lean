/- The decoded network on `T` positions of one position axis (`forwardT`): each op's term at extent `T` (any `T`) of
   its output's first non-singleton position label, its inputs read at their own position coordinate, its parameters
   `envOf`'s, shared by every position by construction. At a successful compile, the forward row of an op in a closed
   slice (every produced input in its cone a row: no fixed-side or band output), read at any position `s` whose
   external inputs are the model's features, is the program's row (`forwardT_row`): `compile_positions` composed
   through the forward pass. Not covered: VJPs, gradient rows, the readout, a second position axis, and the joint law
   over positions (`slices_law`). -/
import TensorEngine.Proofs.Core.NetsorStream
import TensorEngine.Proofs.Core.NetsorSlices

noncomputable section

namespace TensorEngine.Core.Netsor.Stream

open TensorEngine.Rules Cert TensorEngine.Programs
open _root_.TensorEngine.Core.Term (Valued Env Coord labelOf)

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
    have hr : l ∈ t.labelsOf t.term.root := List.mem_of_find?_eq_some hp
    have hpred := List.find?_some hp
    simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at hpred
    obtain ⟨⟨hsort, h1⟩, hunit⟩ := hpred
    have hkind : (labelOf t.term l).sort = .position := by
      revert hsort
      cases (labelOf t.term l).sort <;> intro hsort <;> first | rfl | exact absurd hsort (by decide)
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

end TensorEngine.Core.Netsor.Stream
