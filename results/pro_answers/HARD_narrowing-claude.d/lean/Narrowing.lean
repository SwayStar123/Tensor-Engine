/- Per-coefficient narrowing: soundness over the solver's LP model (`LexMaxS`, Proofs/Solver/Check.lean).

A world is a `Uniqueness` (only its rows and disjunctions enter `FeasibleS` / `LexMaxS`). A premise's admissible
alternatives give a family of worlds `W i`. If a witness `x i` is, in every world, a lexicographic maximum of the first
`K` objectives (`LexMaxS (W i) fixed (order.take K) (x i)`: feasibility plus one upper bound per stage), then every
lexicographic maximum of the full order in world `i` has `x i`'s values on those objectives, so a readout of them that
is constant along `i ↦ x i` is the same in every world (`readout_invariant`). The stage bounds come from the solver's
own certificate objects: a nonnegative row combination whose shape (`shapeOk`) does not read a right-hand side, plus
tightness at the witness (`shape_tight_sound`; `boundOk` is exactly shape and tightness, `boundOk_iff`).
`corner_prefix` is the nested-box corner test. Instances: MLP-Adam solve 0 with row 16's right-hand side free
(`MlpAdam.row16_*`), and the coupling example `x ≤ a, x + y ≤ 1, y ≤ 1` (`Coupling.*`). -/
import TensorEngine.Proofs.Solver

namespace TensorEngine.Solver.Narrowing

open TensorEngine.Solver

/-! ### Lexicographic maxima: prefixes and agreement -/

/-- A lexicographic maximum of an order is one of each prefix of it. -/
lemma lexMaxS_take {u : Uniqueness} {fixed order : List ℕ} {y : ℕ → ℝ} (hy : LexMaxS u fixed order y) (K : ℕ) :
    LexMaxS u fixed (order.take K) y := by
  refine ⟨hy.1, fun k hk x hx hag => ?_⟩
  have hk' : k < K ∧ k < order.length := by simpa using hk
  have := hy.2 k hk'.2 x hx (fun j hj => hag j (by
    rw [List.take_take, Nat.min_eq_left hk'.1.le]
    exact hj))
  simpa using this

/-- Feasibility and one upper bound per stage (the earlier stages held at the witness) make the witness a
lexicographic maximum of the first `K` objectives. -/
lemma lexMaxS_take_of_bounds {u : Uniqueness} {fixed order : List ℕ} {K : ℕ} {x : ℕ → ℝ} (hx : FeasibleS u x)
    (hub : ∀ (k : ℕ) (hk : k < order.length), k < K → ∀ y : ℕ → ℝ, FeasibleS u y →
      (∀ j ∈ fixed ++ order.take k, y j = x j) → y order[k] ≤ x order[k]) :
    LexMaxS u fixed (order.take K) x := by
  refine ⟨hx, fun k hk y hy hag => ?_⟩
  have hk' : k < K ∧ k < order.length := by simpa using hk
  have := hub k hk'.2 hk'.1 y hy (fun j hj => hag j (by
    rw [List.take_take, Nat.min_eq_left hk'.1.le]
    exact hj))
  simpa using this

/-- Two lexicographic maxima of the same order that agree on the fixed variables agree on every objective. -/
lemma lexMaxS_agree {u : Uniqueness} {fixed order : List ℕ} {x y : ℕ → ℝ} (hx : LexMaxS u fixed order x)
    (hy : LexMaxS u fixed order y) (hfix : ∀ j ∈ fixed, y j = x j) : ∀ t ∈ order, y t = x t := by
  have key : ∀ (k : ℕ) (hk : k < order.length), y order[k] = x order[k] := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk
      have hag : ∀ j ∈ fixed ++ order.take k, y j = x j := by
        intro j hj
        rcases List.mem_append.mp hj with hj | hj
        · exact hfix j hj
        · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hj
          have hik : i < k := (by simpa using hi : i < k ∧ _).1
          simpa using ih i hik (lt_trans hik hk)
      exact le_antisymm (hx.2 k hk y hy.1 hag) (hy.2 k hk x hx.1 fun j hj => (hag j hj).symm)
  intro t ht
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp ht
  exact key k hk

/-- The prefix values of every lexicographic maximum: a witness that is a lexicographic maximum of the first `K`
objectives fixes them on every lexicographic maximum of the full order (ties included). -/
theorem lexMaxS_prefix_eq {u : Uniqueness} {fixed order : List ℕ} {K : ℕ} {x y : ℕ → ℝ}
    (hx : LexMaxS u fixed (order.take K) x) (hy : LexMaxS u fixed order y) (hfix : ∀ j ∈ fixed, y j = x j) :
    ∀ t ∈ order.take K, y t = x t :=
  lexMaxS_agree hx (lexMaxS_take hy K) hfix

/-! ### T1: a readout is the same in every world of a certified family -/

/-- **Parametric invariance.** Worlds `W i`; in each, a feasible witness `x i` and, for each of the first `K` stages, an
upper bound over the points of the world that agree with the witness on the fixed variables and the earlier stages.
A readout `r` of the first `K` objectives that is constant along the witnesses takes that value at EVERY
lexicographic maximum of EVERY world (given the witness's values on the fixed variables), and each witness is a
lexicographic maximum of the first `K` objectives of its world. -/
theorem readout_invariant {ι : Type*} (W : ι → Uniqueness) (fixed order : List ℕ) (K : ℕ) (x : ι → ℕ → ℝ)
    (hx : ∀ i, FeasibleS (W i) (x i))
    (hub : ∀ i (k : ℕ) (hk : k < order.length), k < K → ∀ y : ℕ → ℝ, FeasibleS (W i) y →
      (∀ j ∈ fixed ++ order.take k, y j = x i j) → y order[k] ≤ x i order[k])
    (r : (ℕ → ℝ) → ℝ) (hr : ∀ a b : ℕ → ℝ, (∀ t ∈ order.take K, a t = b t) → r a = r b)
    (i₀ : ι) (hconst : ∀ i, r (x i) = r (x i₀)) :
    (∀ i, LexMaxS (W i) fixed (order.take K) (x i)) ∧
      ∀ i (y : ℕ → ℝ), LexMaxS (W i) fixed order y → (∀ j ∈ fixed, y j = x i j) → r y = r (x i₀) := by
  have hmax : ∀ i, LexMaxS (W i) fixed (order.take K) (x i) := fun i => lexMaxS_take_of_bounds (hx i) (hub i)
  exact ⟨hmax, fun i y hy hfix => (hr y (x i) (lexMaxS_prefix_eq (hmax i) hy hfix)).trans (hconst i)⟩

/-! ### Stage bounds from row combinations: shape (no right-hand side) and tightness (at the witness) -/

/-- The part of `boundOk` that reads no right-hand side and no point: nonnegative multipliers, and
`Σ y_r row_r - form` vanishing off `fixed`. -/
def shapeOk (rows : List Row) (fixed : List ℕ) (b : Bound) : Bool :=
  let f := normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2))
  b.dual.all (fun d => decide (0 ≤ d.2)) && f.all (fun e => fixed.contains e.1 || e.2 == 0)

/-- Every row the multipliers use is tight at `x`, in aggregate: `Σ y_r b_r ≤ Σ y_r row_r · x`. -/
def Tight (rows : List Row) (dual : List (ℕ × ℚ)) (x : ℕ → ℝ) : Prop :=
  ((dualBound rows dual : ℚ) : ℝ) ≤ evalR (combine rows dual) x

lemma evalR_agree (f : Form) (fixed : List ℕ) (x y : ℕ → ℝ) (hf : ∀ e ∈ f, e.1 ∈ fixed ∨ e.2 = 0)
    (h : ∀ j ∈ fixed, y j = x j) : evalR f y = evalR f x := by
  induction f with
  | nil => rfl
  | cons e f ih =>
    rw [evalR_cons, evalR_cons, ih fun d hd => hf d (List.mem_cons_of_mem e hd)]
    rcases hf e List.mem_cons_self with he | he
    · rw [h _ he]
    · simp [he]

/-- Weak duality at a real witness: over the points of the rows that agree with `x` on `fixed`, the form is at most
its value at `x`. `x` itself need not satisfy the rows. -/
lemma shape_tight_sound (rows : List Row) (fixed : List ℕ) (b : Bound) (h : shapeOk rows fixed b = true)
    (x y : ℕ → ℝ) (ht : Tight rows b.dual x) (hy : Feasible rows y) (hag : ∀ j ∈ fixed, y j = x j) :
    evalR b.form y ≤ evalR b.form x := by
  simp only [shapeOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    List.contains_iff_mem, beq_iff_eq] at h
  obtain ⟨hd, hf⟩ := h
  set f := normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2)) with hfdef
  have h1 : ∀ z : ℕ → ℝ, evalR f z = evalR (combine rows b.dual) z - evalR b.form z := by
    intro z
    rw [hfdef, evalR_normalize, evalR_append, evalR_neg]
    ring
  have h2 := evalR_agree f fixed x y hf hag
  have h3 := combine_le rows y hy b.dual hd
  have h4 := h1 x
  have h5 := h1 y
  unfold Tight at ht
  linarith

/-- The shipped checker's `boundOk` is the shape, plus tightness at its rational point. -/
lemma boundOk_iff (rows : List Row) (fixed : List ℕ) (q : ℕ → ℚ) (b : Bound) :
    boundOk rows fixed q b = true ↔
      shapeOk rows fixed b = true ∧ Tight rows b.dual (fun i => ((q i : ℚ) : ℝ)) := by
  have key : (((dualBound rows b.dual -
      eval (normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2))) q : ℚ) : ℝ) ≤
        ((eval b.form q : ℚ) : ℝ)) ↔ Tight rows b.dual (fun i => ((q i : ℚ) : ℝ)) := by
    unfold Tight
    rw [evalR_cast]
    have h1 : ((eval (normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2))) q : ℚ) : ℝ) =
        ((eval (combine rows b.dual) q : ℚ) : ℝ) - ((eval b.form q : ℚ) : ℝ) := by
      rw [← evalR_cast, ← evalR_cast, ← evalR_cast, evalR_normalize, evalR_append, evalR_neg]
      ring
    push_cast
    rw [h1]
    constructor <;> intro h <;> linarith
  simp only [boundOk, shapeOk, Bool.and_eq_true, decide_eq_true_eq]
  rw [← key]
  constructor
  · rintro ⟨hs, hb⟩
    exact ⟨hs, by exact_mod_cast hb⟩
  · rintro ⟨hs, hb⟩
    exact ⟨hs, by exact_mod_cast hb⟩

/-- A row's normal, read from the list of normals. -/
lemma row_form (rows : List Row) (r : ℕ) : (row rows r).form = (rows.map (·.form)).getD r [] := by
  unfold row
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases rows[r]? <;> rfl

/-- The shape reads the rows' normals only: it is the same in every world with the same normals. -/
lemma shapeOk_congr {rows rows' : List Row} (h : rows.map (·.form) = rows'.map (·.form)) (fixed : List ℕ)
    (b : Bound) : shapeOk rows fixed b = shapeOk rows' fixed b := by
  have hc : combine rows b.dual = combine rows' b.dual := by
    unfold combine
    simp only [row_form, h]
  unfold shapeOk
  rw [hc]

/-- `emptyOk` at a real witness: the multipliers' combination vanishes off `fixed` and exceeds its bound at `x`, so
no point of the rows agrees with `x` on `fixed`. -/
def EmptyR (rows : List Row) (fixed : List ℕ) (x : ℕ → ℝ) (dual : List (ℕ × ℚ)) : Prop :=
  (∀ d ∈ dual, 0 ≤ d.2) ∧ (∀ e ∈ normalize (combine rows dual), e.1 ∈ fixed ∨ e.2 = 0) ∧
    ((dualBound rows dual : ℚ) : ℝ) < evalR (combine rows dual) x

lemma emptyR_sound (rows : List Row) (fixed : List ℕ) (x y : ℕ → ℝ) (dual : List (ℕ × ℚ))
    (h : EmptyR rows fixed x dual) (hy : Feasible rows y) (hag : ∀ j ∈ fixed, y j = x j) : False := by
  obtain ⟨hd, hf, hlt⟩ := h
  have h2 := evalR_agree _ fixed x y hf hag
  rw [evalR_normalize, evalR_normalize] at h2
  have h3 := combine_le rows y hy dual hd
  linarith

/-- `proofOk` at a real witness `x` (the solver's bound proofs: multipliers at a leaf, an empty case, a split over a
disjunction's alternatives): shape at the leaves, tightness at `x`. -/
def ProofOkR (ds : List (List Row)) (x : ℕ → ℝ) (fixed : List ℕ) (form : Form) : ℕ → List Row → Proof → Prop
  | 0, _, _ => False
  | _ + 1, rows, .leaf dual => shapeOk rows fixed ⟨form, dual⟩ = true ∧ Tight rows dual x
  | _ + 1, rows, .empty dual => EmptyR rows fixed x dual
  | fuel + 1, rows, .split d children =>
    ∃ alts, ds[d]? = some alts ∧ children.length = alts.length ∧
      ∀ (i : ℕ) (hi : i < alts.length) (hc : i < children.length),
        ProofOkR ds x fixed form fuel (rows ++ [alts[i]]) children[i]

/-- A bound proof at a real witness is sound over the union. -/
lemma proofOkR_sound (ds : List (List Row)) (x : ℕ → ℝ) (fixed : List ℕ) (form : Form) :
    ∀ (fuel : ℕ) (rows : List Row) (proof : Proof), ProofOkR ds x fixed form fuel rows proof →
      ∀ y : ℕ → ℝ, Feasible rows y → DisjOk ds y → (∀ j ∈ fixed, y j = x j) → evalR form y ≤ evalR form x := by
  intro fuel
  induction fuel with
  | zero => intro rows proof h; exact h.elim
  | succ fuel ih =>
    intro rows proof h y hy hd hag
    cases proof with
    | leaf dual => exact shape_tight_sound rows fixed ⟨form, dual⟩ h.1 x y h.2 hy hag
    | empty dual => exact (emptyR_sound rows fixed x y dual h hy hag).elim
    | split d children =>
      obtain ⟨alts, hds, hlen, hall⟩ := h
      obtain ⟨r, hr, hry⟩ := hd alts (List.mem_of_getElem? hds)
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
      refine ih (rows ++ [alts[i]]) children[i] (hall i hi (hlen ▸ hi)) y ?_ hd hag
      intro r' hr'
      rcases List.mem_append.mp hr' with h' | h'
      · exact hy r' h'
      · rw [List.mem_singleton.mp h']
        exact hry

/-- A proof the shipped checker accepts at its rational point is one at that point as a real witness. -/
lemma proofOkR_of_proofOk (ds : List (List Row)) (q : ℕ → ℚ) (fixed : List ℕ) (form : Form) :
    ∀ (fuel : ℕ) (rows : List Row) (proof : Proof), proofOk ds q fixed form fuel rows proof = true →
      ProofOkR ds (fun i => ((q i : ℚ) : ℝ)) fixed form fuel rows proof := by
  intro fuel
  induction fuel with
  | zero => intro rows proof h; simp [proofOk] at h
  | succ fuel ih =>
    intro rows proof h
    cases proof with
    | leaf dual => exact (boundOk_iff rows fixed q ⟨form, dual⟩).mp h
    | empty dual =>
      simp only [proofOk, emptyOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
        List.contains_iff_mem, beq_iff_eq] at h
      obtain ⟨⟨hd, hf⟩, hb⟩ := h
      refine ⟨hd, hf, ?_⟩
      have h4 : ((dualBound rows dual - eval (normalize (combine rows dual)) q : ℚ) : ℝ) < 0 := by exact_mod_cast hb
      rw [Rat.cast_sub, ← evalR_cast, evalR_normalize] at h4
      linarith
    | split d children =>
      simp only [proofOk] at h
      cases hds : ds[d]? with
      | none => rw [hds] at h; simp at h
      | some alts =>
        rw [hds] at h
        simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
        refine ⟨alts, hds, h.1, fun i hi hc => ih _ _ ?_⟩
        have hi' := h.2 i hi
        rwa [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hc] at hi'

/-- **Parametric invariance from the solver's bound proofs.** In each world: a feasible witness and, per stage
`k < K`, a bound proof for the stage's objective that checks at the witness with the fixed variables and the earlier
stages held (`ProofOkR`: what `lexOk` checks per objective, at a real witness). Then the conclusions of
`readout_invariant` hold. The proofs may change from world to world (one set per cell). -/
theorem readout_invariant_of_proofs {ι : Type*} (W : ι → Uniqueness) (fixed order : List ℕ) (K : ℕ)
    (x : ι → ℕ → ℝ) (proof : ι → ℕ → Proof) (fuel : ι → ℕ)
    (hx : ∀ i, FeasibleS (W i) (x i))
    (hproof : ∀ i (k : ℕ) (hk : k < order.length), k < K →
      ProofOkR (W i).disjunctions (x i) (fixed ++ order.take k) [(order[k], 1)] (fuel i) (W i).lp.rows (proof i k))
    (r : (ℕ → ℝ) → ℝ) (hr : ∀ a b : ℕ → ℝ, (∀ t ∈ order.take K, a t = b t) → r a = r b)
    (i₀ : ι) (hconst : ∀ i, r (x i) = r (x i₀)) :
    (∀ i, LexMaxS (W i) fixed (order.take K) (x i)) ∧
      ∀ i (y : ℕ → ℝ), LexMaxS (W i) fixed order y → (∀ j ∈ fixed, y j = x i j) → r y = r (x i₀) := by
  refine readout_invariant W fixed order K x hx (fun i k hk hkK y hy hag => ?_) r hr i₀ hconst
  have := proofOkR_sound (W i).disjunctions (x i) (fixed ++ order.take k) [(order[k], 1)] (fuel i) (W i).lp.rows
    (proof i k) (hproof i k hk hkK) y hy.1 hy.2 hag
  simpa [evalR] using this

/-- The special case of row multipliers over the common rows (bounds valid on every leaf): per stage, a shape that
reads no right-hand side, and tightness at the witness. -/
theorem readout_invariant_of_duals {ι : Type*} (W : ι → Uniqueness) (fixed order : List ℕ) (K : ℕ)
    (x : ι → ℕ → ℝ) (dual : ι → ℕ → List (ℕ × ℚ))
    (hx : ∀ i, FeasibleS (W i) (x i))
    (hshape : ∀ i (k : ℕ) (hk : k < order.length), k < K →
      shapeOk (W i).lp.rows (fixed ++ order.take k) ⟨[(order[k], 1)], dual i k⟩ = true)
    (htight : ∀ i (k : ℕ), k < order.length → k < K → Tight (W i).lp.rows (dual i k) (x i))
    (r : (ℕ → ℝ) → ℝ) (hr : ∀ a b : ℕ → ℝ, (∀ t ∈ order.take K, a t = b t) → r a = r b)
    (i₀ : ι) (hconst : ∀ i, r (x i) = r (x i₀)) :
    (∀ i, LexMaxS (W i) fixed (order.take K) (x i)) ∧
      ∀ i (y : ℕ → ℝ), LexMaxS (W i) fixed order y → (∀ j ∈ fixed, y j = x i j) → r y = r (x i₀) :=
  readout_invariant_of_proofs W fixed order K x (fun i k => Proof.leaf (dual i k)) (fun _ => 1) hx
    (fun i k hk hkK => ⟨hshape i k hk hkK, htight i k hk hkK⟩) r hr i₀ hconst

/-- The shipped certificate is the nominal member's certificate: what `lexOk` accepts is, per objective, a
`ProofOkR` at the engine's point. -/
lemma proofOkR_of_lexOk (u : Uniqueness) (h : lexOk u = true) (k : ℕ) (hk : k < u.lp.order.length)
    (hk' : k < u.lex.length) :
    ProofOkR u.disjunctions (fun i => ((u.lp.at i : ℚ) : ℝ)) (u.lp.pins ++ u.lp.order.take k)
      [(u.lp.order[k], 1)] (u.disjunctions.length + 2) u.lp.rows u.lex[k].proof := by
  simp only [lexOk, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
  have hh := h.2 k hk'
  rw [List.getElem?_eq_getElem hk', List.getElem?_eq_getElem hk] at hh
  simp only [Bool.and_eq_true, beq_iff_eq] at hh
  obtain ⟨⟨hform, hextra⟩, hb⟩ := hh
  unfold bndOk at hb
  rw [hform, hextra] at hb
  exact proofOkR_of_proofOk _ _ _ _ _ _ _ hb

/-- A linear form over the first `K` objectives is a readout (a coordinate, a difference `mu - sigma`, ...). -/
lemma evalR_readout (f : Form) (vars : List ℕ) (hf : f.all (fun e => vars.contains e.1) = true) (a b : ℕ → ℝ)
    (h : ∀ t ∈ vars, a t = b t) : evalR f a = evalR f b := by
  refine evalR_agree f vars b a (fun e he => Or.inl ?_) h
  simpa using List.all_eq_true.mp hf e he

/-! ### Finite families: an executable check built from the shipped checker -/

/-- Every listed world carries a certified solve (`lexOk` and feasibility of its point, as in `uniqueOk`), and the
readout `f`, a form over that world's objectives, has the value `v` at its point. -/
def narrowOk (worlds : List Uniqueness) (f : Form) (v : ℚ) : Bool :=
  worlds.all fun u => u.lp.rows.all (holdsAt · u.lp.at) && disjOk u.disjunctions u.lp.at && lexOk u &&
    f.all (fun e => u.lp.order.contains e.1) && decide (eval f u.lp.at = v)

/-- **Soundness of the finite check.** In every listed world, every lexicographic maximum (pins at the world's solved
values) has readout `v`. The worlds need share nothing (normals, order and pins may differ). -/
theorem narrowOk_sound (worlds : List Uniqueness) (f : Form) (v : ℚ) (h : narrowOk worlds f v = true)
    (u : Uniqueness) (hu : u ∈ worlds) (y : ℕ → ℝ) (hy : LexMaxS u u.lp.pins u.lp.order y)
    (hpins : ∀ j ∈ u.lp.pins, y j = ((u.lp.at j : ℚ) : ℝ)) : evalR f y = (v : ℝ) := by
  have h' := List.all_eq_true.mp h u hu
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h'
  obtain ⟨⟨⟨⟨hrows, hdisj⟩, hlex⟩, hf⟩, hv⟩ := h'
  have hmax := lexMaxS_of_lexOk u hlex ⟨fun r hr => holdsAt_sound r _ (hrows r hr), disjOk_sound _ _ hdisj⟩
  rw [evalR_readout f u.lp.order (List.all_eq_true.mpr hf) y _ (lexMaxS_agree hmax hy hpins), evalR_cast, hv]

/-! ### T2: the corner test on a nested box -/

/-- **Corner lemma.** Feasible sets nested `l ⊆ z ⊆ u`; a point `xl` feasible at the tight corner `l` that has, on the
fixed variables and the first `K` objectives, the values of a lexicographic maximum `xu` of those objectives at the
loose corner `u`. Then `xl` is such a maximum at `z`, and every lexicographic maximum of the full order at `z` has
that prefix. -/
theorem corner_prefix {ul uz uu : Uniqueness} {fixed order : List ℕ} {K : ℕ} {xl xu : ℕ → ℝ}
    (hlz : ∀ x, FeasibleS ul x → FeasibleS uz x) (hzu : ∀ x, FeasibleS uz x → FeasibleS uu x)
    (hl : FeasibleS ul xl) (hu : LexMaxS uu fixed (order.take K) xu)
    (hag : ∀ j ∈ fixed ++ order.take K, xl j = xu j) :
    LexMaxS uz fixed (order.take K) xl ∧
      ∀ y : ℕ → ℝ, LexMaxS uz fixed order y → (∀ j ∈ fixed, y j = xu j) → ∀ t ∈ order.take K, y t = xu t := by
  have hmax : LexMaxS uz fixed (order.take K) xl := by
    refine ⟨hlz xl hl, fun k hk x hx hfix => ?_⟩
    have hmem : (order.take K)[k] ∈ fixed ++ order.take K := List.mem_append_right _ (List.getElem_mem hk)
    rw [hag _ hmem]
    refine hu.2 k hk x (hzu x hx) fun j hj => ?_
    rw [hfix j hj]
    refine hag j ?_
    rcases List.mem_append.mp hj with hj | hj
    · exact List.mem_append_left _ hj
    · exact List.mem_append_right _ (List.mem_of_mem_take hj)
  refine ⟨hmax, fun y hy hfix t ht => ?_⟩
  rw [← hag t (List.mem_append_right _ ht)]
  exact lexMaxS_prefix_eq hmax hy (fun j hj => by rw [hfix j hj, hag j (List.mem_append_left _ hj)]) t ht

/-- The corner lemma in P166's form: lexicographic maxima at both corners with equal prefixes. -/
theorem corner_prefix_of_lexMax {ul uz uu : Uniqueness} {fixed order : List ℕ} {K : ℕ} {xl xu : ℕ → ℝ}
    (hlz : ∀ x, FeasibleS ul x → FeasibleS uz x) (hzu : ∀ x, FeasibleS uz x → FeasibleS uu x)
    (hl : LexMaxS ul fixed order xl) (hu : LexMaxS uu fixed order xu)
    (hag : ∀ j ∈ fixed ++ order.take K, xl j = xu j) (y : ℕ → ℝ) (hy : LexMaxS uz fixed order y)
    (hfix : ∀ j ∈ fixed, y j = xu j) : ∀ t ∈ order.take K, y t = xu t :=
  (corner_prefix hlz hzu hl.1 (lexMaxS_take hu K) hag).2 y hy hfix

/-- Same normals, right-hand sides pointwise below. -/
def RowsLE (a b : List Row) : Prop := List.Forall₂ (fun r s => r.form = s.form ∧ r.bound ≤ s.bound) a b

/-- The same for every alternative of every disjunction. -/
def DisjLE (a b : List (List Row)) : Prop := List.Forall₂ RowsLE a b

/-- `u`'s world is `v`'s with some right-hand sides lowered. -/
def WorldLE (u v : Uniqueness) : Prop := RowsLE u.lp.rows v.lp.rows ∧ DisjLE u.disjunctions v.disjunctions

lemma feasible_mono {a b : List Row} (h : RowsLE a b) (x : ℕ → ℝ) (hx : Feasible a x) : Feasible b x := by
  induction h with
  | nil => intro r hr; simp at hr
  | cons hrs _ ih =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | hs
    · have := hx _ List.mem_cons_self
      have hb := (Rat.cast_le (K := ℝ)).mpr hrs.2
      rw [← hrs.1]
      exact le_trans this hb
    · exact ih (fun r hr => hx r (List.mem_cons_of_mem _ hr)) s hs

lemma exists_mono {a b : List Row} (h : RowsLE a b) (x : ℕ → ℝ)
    (hx : ∃ r ∈ a, evalR r.form x ≤ (r.bound : ℝ)) : ∃ s ∈ b, evalR s.form x ≤ (s.bound : ℝ) := by
  induction h with
  | nil => simp at hx
  | @cons r s a' b' hrs _ ih =>
    obtain ⟨r', hr', hr'x⟩ := hx
    rcases List.mem_cons.mp hr' with rfl | hr'
    · refine ⟨s, List.mem_cons_self, ?_⟩
      have hb : (r'.bound : ℝ) ≤ (s.bound : ℝ) := by exact_mod_cast hrs.2
      rw [← hrs.1]
      exact le_trans hr'x hb
    · obtain ⟨s', hs', hs'x⟩ := ih ⟨r', hr', hr'x⟩
      exact ⟨s', List.mem_cons_of_mem _ hs', hs'x⟩

lemma disjOk_mono {a b : List (List Row)} (h : DisjLE a b) (x : ℕ → ℝ) (hx : DisjOk a x) : DisjOk b x := by
  induction h with
  | nil => intro d hd; simp at hd
  | cons hd _ ih =>
    intro d' hd'
    rcases List.mem_cons.mp hd' with rfl | hd'
    · exact exists_mono hd x (hx _ List.mem_cons_self)
    · exact ih (fun d hdm => hx d (List.mem_cons_of_mem _ hdm)) d' hd'

/-- Nested feasible sets from nested right-hand sides. -/
theorem feasibleS_mono {u v : Uniqueness} (h : WorldLE u v) (x : ℕ → ℝ) (hx : FeasibleS u x) : FeasibleS v x :=
  ⟨feasible_mono h.1 x hx.1, disjOk_mono h.2 x hx.2⟩

/-- The corner test for a fixed-normal right-hand-side box `l ≤ z ≤ u`. -/
theorem corner_prefix_box {ul uz uu : Uniqueness} {fixed order : List ℕ} {K : ℕ} {xl xu : ℕ → ℝ}
    (hlz : WorldLE ul uz) (hzu : WorldLE uz uu)
    (hl : FeasibleS ul xl) (hu : LexMaxS uu fixed (order.take K) xu)
    (hag : ∀ j ∈ fixed ++ order.take K, xl j = xu j) :
    LexMaxS uz fixed (order.take K) xl ∧
      ∀ y : ℕ → ℝ, LexMaxS uz fixed order y → (∀ j ∈ fixed, y j = xu j) → ∀ t ∈ order.take K, y t = xu t :=
  corner_prefix (feasibleS_mono hlz) (feasibleS_mono hzu) hl hu hag

/-! ### Translation (P305): a shift of the right-hand sides by `A d` shifts every lexicographic maximum by `d` -/

/-- If `x ↦ x + d` maps `u`'s feasible set onto `u'`'s, it maps lexicographic maxima to lexicographic maxima. -/
theorem lexMaxS_translate {u u' : Uniqueness} (d : ℕ → ℝ)
    (h : ∀ x : ℕ → ℝ, FeasibleS u' (fun i => x i + d i) ↔ FeasibleS u x) (fixed order : List ℕ) (y : ℕ → ℝ) :
    LexMaxS u' fixed order (fun i => y i + d i) ↔ LexMaxS u fixed order y := by
  constructor
  · rintro ⟨hy, hmax⟩
    refine ⟨(h y).mp hy, fun k hk x hx hag => ?_⟩
    have := hmax k hk (fun i => x i + d i) ((h x).mpr hx) (fun j hj => by simp only [hag j hj])
    linarith
  · rintro ⟨hy, hmax⟩
    refine ⟨(h y).mpr hy, fun k hk x hx hag => ?_⟩
    have hx' : FeasibleS u (fun i => x i - d i) := by
      rw [← h]
      simpa using hx
    have := hmax k hk (fun i => x i - d i) hx' (fun j hj => by simp only [hag j hj]; ring)
    linarith

/-- The rows with right-hand side `b + A d`. -/
def shiftRows (d : ℕ → ℚ) (rows : List Row) : List Row := rows.map fun r => ⟨r.form, r.bound + eval r.form d⟩

lemma shiftRow_iff (d : ℕ → ℚ) (r : Row) (x : ℕ → ℝ) :
    evalR r.form (fun i => x i + (d i : ℝ)) ≤ ((r.bound + eval r.form d : ℚ) : ℝ) ↔ evalR r.form x ≤ (r.bound : ℝ) := by
  have h := evalR_lin r.form x (fun i => (d i : ℝ)) 1
  simp only [one_mul] at h
  rw [h, evalR_cast, Rat.cast_add]
  constructor <;> intro h' <;> linarith

/-- `u` with every right-hand side (rows and disjunction alternatives) shifted by its normal at `d`. -/
def shiftWorld (d : ℕ → ℚ) (u : Uniqueness) : Uniqueness :=
  { u with lp := { u.lp with rows := shiftRows d u.lp.rows }, disjunctions := u.disjunctions.map (shiftRows d) }

lemma feasibleS_shift (d : ℕ → ℚ) (u : Uniqueness) (x : ℕ → ℝ) :
    FeasibleS (shiftWorld d u) (fun i => x i + (d i : ℝ)) ↔ FeasibleS u x := by
  simp only [FeasibleS, Feasible, DisjOk, shiftWorld, shiftRows, List.mem_map, forall_exists_index, and_imp,
    forall_apply_eq_imp_iff₂, exists_exists_and_eq_and, shiftRow_iff]

/-- **Translation lemma.** With `b' = b + A d` on every row and every disjunction alternative, `y + d` is a
lexicographic maximum of the shifted world iff `y` is one of the original (fixed variables held at the shifted
values). -/
theorem lexMaxS_shiftWorld (d : ℕ → ℚ) (u : Uniqueness) (fixed order : List ℕ) (y : ℕ → ℝ) :
    LexMaxS (shiftWorld d u) fixed order (fun i => y i + (d i : ℝ)) ↔ LexMaxS u fixed order y :=
  lexMaxS_translate (fun i => (d i : ℝ)) (feasibleS_shift d u) fixed order y

/-! ### Worlds that differ in one right-hand side -/

/-- The world with row `r`'s right-hand side replaced by `z` (same normal). -/
def setBound (u : Uniqueness) (r : ℕ) (z : ℚ) : Uniqueness :=
  { u with lp := { u.lp with rows := u.lp.rows.set r ⟨(row u.lp.rows r).form, z⟩ } }

lemma evalR_update (f : Form) (j : ℕ) (hf : f.all (fun e => e.1 != j) = true) (x : ℕ → ℝ) (v : ℝ) :
    evalR f (Function.update x j v) = evalR f x := by
  refine evalR_agree f (f.map (·.1)) x _ (fun e he => Or.inl (List.mem_map_of_mem he)) fun t ht => ?_
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp ht
  have := List.all_eq_true.mp hf e he
  exact Function.update_of_ne (by simpa using this) v x

lemma rowsLE_set (l : List Row) (r : ℕ) (f : Form) {z z' : ℚ} (h : z ≤ z') :
    RowsLE (l.set r ⟨f, z⟩) (l.set r ⟨f, z'⟩) := by
  induction l generalizing r with
  | nil => exact List.Forall₂.nil
  | cons a l ih =>
    cases r with
    | zero => exact List.Forall₂.cons ⟨rfl, h⟩ (List.forall₂_same.mpr fun _ _ => ⟨rfl, le_rfl⟩)
    | succ r => exact List.Forall₂.cons ⟨rfl, le_rfl⟩ (ih r)

/-- Raising one right-hand side enlarges the world. -/
lemma worldLE_setBound (u : Uniqueness) (r : ℕ) {z z' : ℚ} (h : z ≤ z') :
    WorldLE (setBound u r z) (setBound u r z') :=
  ⟨rowsLE_set _ r _ h, List.forall₂_same.mpr fun _ _ => List.forall₂_same.mpr fun _ _ => ⟨rfl, le_rfl⟩⟩

/-! ### T3a: MLP-Adam solve 0 with row 16's right-hand side free

Row 16 is `-Dshared[W_h1] + F[h0] + mu[W_h1] ≤ -1` (a term of Dshared[W_h1]); the shipped world is `z = -1`.
Variables: 28 sigma[W_in], 22 mu[W_in], 25 mu[b_in], 27 sigma[W_h1], 21 mu[W_h1], 24 mu[b_h1], 29 sigma[W_out],
23 mu[W_out], 26 mu[b_out]. -/

namespace Row16

/-- The shipped uniqueness data of solve 0 of `derive_for(mlp(), ADAM)`. -/
abbrev U0 : Uniqueness := TensorEngine.Solver.MlpAdam.u0

/-- Solve 0 with row 16's right-hand side `z`. -/
def W (z : ℚ) : Uniqueness := setBound U0 16 z

/-- The engine's objective order of solve 0. -/
def ord : List ℕ := [28, 22, 25, 27, 21, 24, 29, 23, 26]

lemma ord_eq : U0.lp.order = ord := rfl

lemma pins_eq : U0.lp.pins = [] := rfl

/-- The shipped world is the member `z = -1` of the family. -/
lemma W_nominal : W (-1) = U0 := rfl

lemma W_forms (z : ℚ) : (W z).lp.rows.map (·.form) = U0.lp.rows.map (·.form) := rfl

/-- The witness: the shipped point `x*` with mu[W_h1] (variable 21) at `min z (-1)`. -/
noncomputable def wit (z : ℚ) : ℕ → ℝ :=
  Function.update (fun i => ((U0.lp.at i : ℚ) : ℝ)) 21 ((min z (-1) : ℚ) : ℝ)

@[simp] lemma wit_21 (z : ℚ) : wit z 21 = ((min z (-1) : ℚ) : ℝ) := by simp [wit]

lemma wit_of_ne (z : ℚ) (i : ℕ) (q : ℚ) (hi : i ≠ 21) (h : U0.lp.at i = q) : wit z i = (q : ℝ) := by
  simp [wit, Function.update_of_ne hi, h]

lemma wit_0 (z : ℚ) : wit z 0 = ((0 : ℚ) : ℝ) := wit_of_ne z 0 _ (by decide) (by decide +kernel)
lemma wit_1 (z : ℚ) : wit z 1 = ((0 : ℚ) : ℝ) := wit_of_ne z 1 _ (by decide) (by decide +kernel)
lemma wit_2 (z : ℚ) : wit z 2 = ((0 : ℚ) : ℝ) := wit_of_ne z 2 _ (by decide) (by decide +kernel)
lemma wit_3 (z : ℚ) : wit z 3 = ((0 : ℚ) : ℝ) := wit_of_ne z 3 _ (by decide) (by decide +kernel)
lemma wit_4 (z : ℚ) : wit z 4 = ((0 : ℚ) : ℝ) := wit_of_ne z 4 _ (by decide) (by decide +kernel)
lemma wit_5 (z : ℚ) : wit z 5 = ((0 : ℚ) : ℝ) := wit_of_ne z 5 _ (by decide) (by decide +kernel)
lemma wit_6 (z : ℚ) : wit z 6 = ((0 : ℚ) : ℝ) := wit_of_ne z 6 _ (by decide) (by decide +kernel)
lemma wit_7 (z : ℚ) : wit z 7 = ((0 : ℚ) : ℝ) := wit_of_ne z 7 _ (by decide) (by decide +kernel)
lemma wit_8 (z : ℚ) : wit z 8 = ((0 : ℚ) : ℝ) := wit_of_ne z 8 _ (by decide) (by decide +kernel)
lemma wit_9 (z : ℚ) : wit z 9 = ((0 : ℚ) : ℝ) := wit_of_ne z 9 _ (by decide) (by decide +kernel)
lemma wit_10 (z : ℚ) : wit z 10 = ((0 : ℚ) : ℝ) := wit_of_ne z 10 _ (by decide) (by decide +kernel)
lemma wit_11 (z : ℚ) : wit z 11 = ((0 : ℚ) : ℝ) := wit_of_ne z 11 _ (by decide) (by decide +kernel)
lemma wit_12 (z : ℚ) : wit z 12 = ((0 : ℚ) : ℝ) := wit_of_ne z 12 _ (by decide) (by decide +kernel)
lemma wit_13 (z : ℚ) : wit z 13 = ((0 : ℚ) : ℝ) := wit_of_ne z 13 _ (by decide) (by decide +kernel)
lemma wit_14 (z : ℚ) : wit z 14 = ((0 : ℚ) : ℝ) := wit_of_ne z 14 _ (by decide) (by decide +kernel)
lemma wit_15 (z : ℚ) : wit z 15 = ((-1/2 : ℚ) : ℝ) := wit_of_ne z 15 _ (by decide) (by decide +kernel)
lemma wit_16 (z : ℚ) : wit z 16 = ((0 : ℚ) : ℝ) := wit_of_ne z 16 _ (by decide) (by decide +kernel)
lemma wit_17 (z : ℚ) : wit z 17 = ((0 : ℚ) : ℝ) := wit_of_ne z 17 _ (by decide) (by decide +kernel)
lemma wit_18 (z : ℚ) : wit z 18 = ((0 : ℚ) : ℝ) := wit_of_ne z 18 _ (by decide) (by decide +kernel)
lemma wit_19 (z : ℚ) : wit z 19 = ((0 : ℚ) : ℝ) := wit_of_ne z 19 _ (by decide) (by decide +kernel)
lemma wit_20 (z : ℚ) : wit z 20 = ((0 : ℚ) : ℝ) := wit_of_ne z 20 _ (by decide) (by decide +kernel)
lemma wit_22 (z : ℚ) : wit z 22 = ((0 : ℚ) : ℝ) := wit_of_ne z 22 _ (by decide) (by decide +kernel)
lemma wit_23 (z : ℚ) : wit z 23 = ((-1 : ℚ) : ℝ) := wit_of_ne z 23 _ (by decide) (by decide +kernel)
lemma wit_24 (z : ℚ) : wit z 24 = ((0 : ℚ) : ℝ) := wit_of_ne z 24 _ (by decide) (by decide +kernel)
lemma wit_25 (z : ℚ) : wit z 25 = ((0 : ℚ) : ℝ) := wit_of_ne z 25 _ (by decide) (by decide +kernel)
lemma wit_26 (z : ℚ) : wit z 26 = ((0 : ℚ) : ℝ) := wit_of_ne z 26 _ (by decide) (by decide +kernel)
lemma wit_27 (z : ℚ) : wit z 27 = ((-1/2 : ℚ) : ℝ) := wit_of_ne z 27 _ (by decide) (by decide +kernel)
lemma wit_28 (z : ℚ) : wit z 28 = ((0 : ℚ) : ℝ) := wit_of_ne z 28 _ (by decide) (by decide +kernel)
lemma wit_29 (z : ℚ) : wit z 29 = ((-1 : ℚ) : ℝ) := wit_of_ne z 29 _ (by decide) (by decide +kernel)

lemma row_0 (z : ℚ) : row (W z).lp.rows 0 = ⟨[(14, (-1)), (28, 1)], 0⟩ := rfl
lemma row_2 (z : ℚ) : row (W z).lp.rows 2 = ⟨[(6, (-1)), (22, 1)], 0⟩ := rfl
lemma row_3 (z : ℚ) : row (W z).lp.rows 3 = ⟨[(6, 1)], 0⟩ := rfl
lemma row_4 (z : ℚ) : row (W z).lp.rows 4 = ⟨[(14, 1), (17, (-1))], 0⟩ := rfl
lemma row_5 (z : ℚ) : row (W z).lp.rows 5 = ⟨[(17, (-1)), (25, 1)], 0⟩ := rfl
lemma row_8 (z : ℚ) : row (W z).lp.rows 8 = ⟨[(9, (-1)), (25, 1)], 0⟩ := rfl
lemma row_9 (z : ℚ) : row (W z).lp.rows 9 = ⟨[(9, 1)], 0⟩ := rfl
lemma row_10 (z : ℚ) : row (W z).lp.rows 10 = ⟨[(17, 1), (19, (-1))], 0⟩ := rfl
lemma row_12 (z : ℚ) : row (W z).lp.rows 12 = ⟨[(9, 1), (11, (-1))], 0⟩ := rfl
lemma row_14 (z : ℚ) : row (W z).lp.rows 14 = ⟨[(13, (-1)), (19, 1), (27, 1)], (-1/2)⟩ := rfl
lemma row_15 (z : ℚ) : row (W z).lp.rows 15 = ⟨[(13, 1)], 0⟩ := rfl
lemma row_16 (z : ℚ) : row (W z).lp.rows 16 = ⟨[(5, (-1)), (19, 1), (21, 1)], z⟩ := rfl
lemma row_17 (z : ℚ) : row (W z).lp.rows 17 = ⟨[(5, (-1)), (11, 1), (21, 1)], (-1)⟩ := rfl
lemma row_18 (z : ℚ) : row (W z).lp.rows 18 = ⟨[(5, 1)], 0⟩ := rfl
lemma row_19 (z : ℚ) : row (W z).lp.rows 19 = ⟨[(0, (-1)), (11, 1), (27, 1)], (-1/2)⟩ := rfl
lemma row_25 (z : ℚ) : row (W z).lp.rows 25 = ⟨[(8, (-1)), (24, 1)], 0⟩ := rfl
lemma row_26 (z : ℚ) : row (W z).lp.rows 26 = ⟨[(8, 1)], 0⟩ := rfl
lemma row_27 (z : ℚ) : row (W z).lp.rows 27 = ⟨[(0, 1), (2, (-1))], 0⟩ := rfl
lemma row_31 (z : ℚ) : row (W z).lp.rows 31 = ⟨[(8, 1), (12, (-1))], 0⟩ := rfl
lemma row_33 (z : ℚ) : row (W z).lp.rows 33 = ⟨[(2, 1), (4, (-1))], 0⟩ := rfl
lemma row_41 (z : ℚ) : row (W z).lp.rows 41 = ⟨[(1, (-1)), (4, 1), (23, 1)], (-1)⟩ := rfl
lemma row_42 (z : ℚ) : row (W z).lp.rows 42 = ⟨[(1, (-1)), (12, 1), (29, 1)], (-1)⟩ := rfl
lemma row_43 (z : ℚ) : row (W z).lp.rows 43 = ⟨[(1, 1)], 0⟩ := rfl
lemma row_48 (z : ℚ) : row (W z).lp.rows 48 = ⟨[(10, (-1)), (26, 1)], 0⟩ := rfl
lemma row_49 (z : ℚ) : row (W z).lp.rows 49 = ⟨[(10, 1)], 0⟩ := rfl
lemma row_52 (z : ℚ) : row (W z).lp.rows 52 = ⟨[(22, (-1)), (28, 1)], 0⟩ := rfl

/-- The witness is in the union: every row but 16 and 17 does not read variable 21; disjunction 2's third arm (and an
arm of every other disjunction) does not read it either. -/
lemma wit_feasible (z : ℚ) : FeasibleS (W z) (wit z) := by
  have hrows : U0.lp.rows.all (fun r => (r.form.all (fun e => e.1 != 21) && holdsAt r U0.lp.at) ||
      (r == ⟨[(5, -1), (19, 1), (21, 1)], -1⟩ || r == ⟨[(5, -1), (11, 1), (21, 1)], -1⟩)) = true := by
    decide +kernel
  have hdisj : U0.disjunctions.all (fun d => d.any (fun r => r.form.all (fun e => e.1 != 21) &&
      holdsAt r U0.lp.at)) = true := by
    decide +kernel
  have hm : min (z : ℝ) (-1) ≤ -1 := min_le_right _ _
  have hz : min (z : ℝ) (-1) ≤ (z : ℝ) := min_le_left _ _
  constructor
  · intro r hr
    have hf16 : (row U0.lp.rows 16).form = [(5, -1), (19, 1), (21, 1)] := rfl
    rcases List.mem_or_eq_of_mem_set hr with hr | rfl
    · have h := List.all_eq_true.mp hrows r hr
      simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
      rcases h with ⟨h21, hq⟩ | rfl | rfl
      · unfold wit
        rw [evalR_update r.form 21 h21]
        exact holdsAt_sound r _ hq
      · simp only [evalR_cons, evalR_nil, wit_5, wit_19, wit_21]
        push_cast
        linarith
      · simp only [evalR_cons, evalR_nil, wit_5, wit_11, wit_21]
        push_cast
        linarith
    · rw [hf16]
      simp only [evalR_cons, evalR_nil, wit_5, wit_19, wit_21]
      push_cast
      linarith
  · intro d hd
    obtain ⟨r, hr, h⟩ := List.any_eq_true.mp (List.all_eq_true.mp hdisj d hd)
    simp only [Bool.and_eq_true] at h
    refine ⟨r, hr, ?_⟩
    unfold wit
    rw [evalR_update r.form 21 h.1]
    exact holdsAt_sound r _ h.2

/-- Stage multipliers. Stages 0-3 and 5-8, and stage 4 for `z ≥ -1`, are the shipped `u0.lex` leaves; stage 4 for
`z < -1` uses row 16 itself (rows 5, 10, 16, 18). -/
def dual (z : ℚ) : ℕ → List (ℕ × ℚ)
  | 0 => [(2, 1), (3, 1), (52, 1)]
  | 1 => [(2, 1), (3, 1)]
  | 2 => [(8, 1), (9, 1)]
  | 3 => [(0, 1), (4, 1), (10, 1), (14, 1), (15, 1)]
  | 4 => if z < -1 then [(5, 1), (10, 1), (16, 1), (18, 1)] else [(8, 1), (12, 1), (17, 1), (18, 1)]
  | 5 => [(25, 1), (26, 1)]
  | 6 => [(25, 1), (31, 1), (42, 1), (43, 1)]
  | 7 => [(8, 1), (12, 1), (19, 1), (27, 1), (33, 1), (41, 1), (43, 1)]
  | 8 => [(48, 1), (49, 1)]
  | _ => []

/-- For `z ≥ -1` the multipliers are the shipped ones (`u0.lex`, all leaves). -/
lemma dual_shipped (z : ℚ) (hz : -1 ≤ z) :
    U0.lex.map (·.proof) = (List.range 9).map fun k => Proof.leaf (dual z k) := by
  have h : ¬ z < -1 := not_lt.mpr hz
  simp [List.range_succ, dual, h]
  rfl

lemma dual_shape (z : ℚ) (k : ℕ) (hk : k < ord.length) :
    shapeOk (W z).lp.rows ([] ++ ord.take k) ⟨[(ord[k], 1)], dual z k⟩ = true := by
  rw [shapeOk_congr (W_forms z), ← getD_of_lt ord 0 hk]
  have hk' : k < 9 := hk
  clear hk
  interval_cases k
  case «4» =>
    by_cases h : z < -1
    · simp only [dual, h, ite_true]
      decide +kernel
    · simp only [dual, h, ite_false]
      decide +kernel
  all_goals
    simp only [dual]
    decide +kernel

set_option linter.unusedSimpArgs false in
lemma dual_tight (z : ℚ) (k : ℕ) (hk : k < 9) : Tight (W z).lp.rows (dual z k) (wit z) := by
  interval_cases k
  case «4» =>
    by_cases h : z < -1
    · have hm : min z (-1) = z := min_eq_left h.le
      simp only [dual, h, ite_true, Tight, dualBound, combine, List.flatMap_cons, List.flatMap_nil, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, List.append_nil, evalR_append, evalR_cons, evalR_nil, row_0, row_2, row_3, row_4, row_5, row_8, row_9, row_10, row_12, row_14, row_15, row_16, row_17, row_18, row_19, row_25, row_26, row_27, row_31, row_33, row_41, row_42, row_43, row_48, row_49, row_52,
        wit_0, wit_1, wit_2, wit_3, wit_4, wit_5, wit_6, wit_7, wit_8, wit_9, wit_10, wit_11, wit_12, wit_13, wit_14, wit_15, wit_16, wit_17, wit_18, wit_19, wit_20, wit_22, wit_23, wit_24, wit_25, wit_26, wit_27, wit_28, wit_29, wit_21, hm]
      push_cast
      linarith
    · have hm : min z (-1) = -1 := min_eq_right (not_lt.mp h)
      simp only [dual, h, ite_false, Tight, dualBound, combine, List.flatMap_cons, List.flatMap_nil, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, List.append_nil, evalR_append, evalR_cons, evalR_nil, row_0, row_2, row_3, row_4, row_5, row_8, row_9, row_10, row_12, row_14, row_15, row_16, row_17, row_18, row_19, row_25, row_26, row_27, row_31, row_33, row_41, row_42, row_43, row_48, row_49, row_52,
        wit_0, wit_1, wit_2, wit_3, wit_4, wit_5, wit_6, wit_7, wit_8, wit_9, wit_10, wit_11, wit_12, wit_13, wit_14, wit_15, wit_16, wit_17, wit_18, wit_19, wit_20, wit_22, wit_23, wit_24, wit_25, wit_26, wit_27, wit_28, wit_29, wit_21, hm]
      push_cast
      linarith
  all_goals
    simp only [dual, Tight, dualBound, combine, List.flatMap_cons, List.flatMap_nil, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, List.append_nil, evalR_append, evalR_cons, evalR_nil, row_0, row_2, row_3, row_4, row_5, row_8, row_9, row_10, row_12, row_14, row_15, row_16, row_17, row_18, row_19, row_25, row_26, row_27, row_31, row_33, row_41, row_42, row_43, row_48, row_49, row_52,
      wit_0, wit_1, wit_2, wit_3, wit_4, wit_5, wit_6, wit_7, wit_8, wit_9, wit_10, wit_11, wit_12, wit_13, wit_14, wit_15, wit_16, wit_17, wit_18, wit_19, wit_20, wit_22, wit_23, wit_24, wit_25, wit_26, wit_27, wit_28, wit_29]
    push_cast
    linarith

/-- `readout_invariant_of_duals` on the family `z ↦ W z` (all nine stages), for any readout of the objectives that
is constant along the witnesses. -/
theorem row16_readout (r : (ℕ → ℝ) → ℝ) (hr : ∀ a b : ℕ → ℝ, (∀ t ∈ ord, a t = b t) → r a = r b)
    (hconst : ∀ z, r (wit z) = r (wit (-1))) :
    (∀ z, LexMaxS (W z) [] ord (wit z)) ∧
      ∀ (z : ℚ) (y : ℕ → ℝ), LexMaxS (W z) [] ord y → r y = r (wit (-1)) := by
  have h := readout_invariant_of_duals W [] ord 9 wit dual wit_feasible
    (fun z k hk _ => dual_shape z k hk) (fun z k _ hk => dual_tight z k hk) r hr (-1) hconst
  exact ⟨h.1, fun z y hy => h.2 z y hy (by simp)⟩

/-- Non-vacuity: in every world the witness is a lexicographic maximum of the engine's full order. -/
theorem row16_lexMax (z : ℚ) : LexMaxS (W z) U0.lp.pins U0.lp.order (wit z) :=
  (row16_readout (fun _ => 0) (fun _ _ _ => rfl) (fun _ => rfl)).1 z

/-- **Row-16 instance (P166).** For every `z`, every lexicographic maximum of solve 0 with row 16's right-hand side
`z` has the shipped values on all nine objectives, except mu[W_h1] = min(z, -1). -/
theorem row16_solution (z : ℚ) (y : ℕ → ℝ) (hy : LexMaxS (W z) U0.lp.pins U0.lp.order y) :
    y 28 = 0 ∧ y 22 = 0 ∧ y 25 = 0 ∧ y 27 = -1 / 2 ∧ y 21 = ((min z (-1) : ℚ) : ℝ) ∧ y 24 = 0 ∧ y 29 = -1 ∧
      y 23 = -1 ∧ y 26 = 0 := by
  have h := lexMaxS_agree (row16_lexMax z) hy (by simp [pins_eq])
  rw [ord_eq] at h
  have e := fun t (ht : t ∈ ord) => h t ht
  simp only [ord, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, wit_28, wit_22, wit_25, wit_27, wit_24, wit_29, wit_23, wit_26, wit_21] at e
  obtain ⟨e28, e22, e25, e27, e21, e24, e29, e23, e26⟩ := e
  refine ⟨?_, ?_, ?_, ?_, e21, ?_, ?_, ?_, ?_⟩ <;> first | assumption | (simp only [*]; norm_num)

/-- **Positive instance.** sigma[W_in], sigma[W_h1] (and their difference from any other invariant objective) do not
depend on row 16's right-hand side: the same at every lexicographic maximum of every world `z`. -/
theorem row16_sigma_invariant (z : ℚ) (y : ℕ → ℝ) (hy : LexMaxS (W z) U0.lp.pins U0.lp.order y) :
    y 28 = 0 ∧ y 27 = -1 / 2 := by
  have h28 := (row16_readout (fun a => a 28) (fun a b h => h 28 (by simp [ord])) (fun z => by rw [wit_28, wit_28])).2 z y hy
  have h27 := (row16_readout (fun a => a 27) (fun a b h => h 27 (by simp [ord])) (fun z => by rw [wit_27, wit_27])).2 z y hy
  rw [wit_28] at h28
  rw [wit_27] at h27
  exact ⟨by simpa using h28, by rw [h27]; norm_num⟩

/-- **Negative control.** At `z = -2` a lexicographic maximum exists and every one has mu[W_h1] = -2, while the shipped
world has -1: row 16's premise cannot be dropped from mu[W_h1] under a family that allows this tightening. -/
theorem row16_mu_moves :
    (∃ y, LexMaxS (W (-2)) U0.lp.pins U0.lp.order y) ∧
      (∀ y, LexMaxS (W (-2)) U0.lp.pins U0.lp.order y → y 21 = -2) ∧
      (∃ y, LexMaxS U0 U0.lp.pins U0.lp.order y) ∧
      (∀ y, LexMaxS U0 U0.lp.pins U0.lp.order y → y 21 = -1) := by
  refine ⟨⟨_, row16_lexMax (-2)⟩, fun y hy => ?_, ⟨_, row16_lexMax (-1)⟩, fun y hy => ?_⟩
  · have := (row16_solution (-2) y hy).2.2.2.2.1
    rw [this]
    norm_num
  · have := (row16_solution (-1) y hy).2.2.2.2.1
    rw [this]
    norm_num

/-- For weakenings (`z ≥ -1`) mu[W_h1] does not move either: the dependence is one-sided. -/
theorem row16_mu_weakening (z : ℚ) (hz : -1 ≤ z) (y : ℕ → ℝ) (hy : LexMaxS (W z) U0.lp.pins U0.lp.order y) :
    y 21 = -1 := by
  rw [(row16_solution z y hy).2.2.2.2.1, min_eq_right hz]
  norm_num

/-- The corner test on the box `-1 ≤ z ≤ u`: the tight corner is the shipped certified solve
(`Solver.MlpAdam.lex_max`), the loose corner is `row16_lexMax u`; the whole prefix is constant. -/
theorem row16_corner (z u : ℚ) (hz : -1 ≤ z) (hu : z ≤ u) (y : ℕ → ℝ)
    (hy : LexMaxS (W z) U0.lp.pins U0.lp.order y) : ∀ t ∈ U0.lp.order, y t = ((U0.lp.at t : ℚ) : ℝ) := by
  have hl : LexMaxS (W (-1)) U0.lp.pins U0.lp.order (fun i => ((U0.lp.at i : ℚ) : ℝ)) :=
    Solver.MlpAdam.lex_max U0 (by simp [TensorEngine.Solver.MlpAdam.uniqueness])
  have hm : min u (-1) = -1 := min_eq_right (hz.trans hu)
  have hag : ∀ j ∈ U0.lp.pins ++ U0.lp.order.take 9, ((U0.lp.at j : ℚ) : ℝ) = wit u j := by
    intro j hj
    by_cases h21 : j = 21
    · subst h21
      have h : U0.lp.at 21 = -1 := by decide +kernel
      rw [wit_21, hm, h]
    · exact (wit_of_ne u j _ h21 rfl).symm
  have := corner_prefix_of_lexMax (K := 9) (feasibleS_mono (worldLE_setBound U0 16 hz))
    (feasibleS_mono (worldLE_setBound U0 16 hu)) hl (row16_lexMax u) hag y hy (by simp [pins_eq])
  intro t ht
  have ht' : t ∈ U0.lp.order.take 9 := by simpa [ord_eq, ord] using ht
  rw [this t ht', ← hag t (List.mem_append_right _ ht')]

/-- The finite check accepts sigma[W_h1] = -1/2 on the two worlds `z = -1` (shipped) and `z = 0` (row 16 weakened:
the shipped point and proofs still check), and rejects a wrong value. -/
theorem narrowOk_accepts : narrowOk [U0, W 0] [(27, 1)] (-1 / 2) = true := by
  decide +kernel

theorem narrowOk_rejects : narrowOk [U0, W 0] [(27, 1)] (-1) = false := by decide +kernel

end Row16

/-! ### T3b: the coupling example `x ≤ a, x + y ≤ 1, y ≤ 1` (P153): a dual support is not a support -/

namespace Coupling

/-- A world from its rows and disjunctions (the other fields do not enter `LexMaxS`). -/
def world (rows : List Row) (ds : List (List Row)) : Uniqueness where
  lp := { names := [], rows := rows, baseRowCount := 0, pins := [], point := [], steps := [] }
  disjunctions := ds
  lex := []
  pivots := []
  bounds := []
  gauge := []
  tradeoffs := []
  face := []

/-- `x ≤ a` (row 0), `x + y ≤ 1` (row 1), `y ≤ 1` (row 2); `x` is variable 0, `y` variable 1, order `[x, y]`. -/
def C (a : ℚ) : Uniqueness := world [⟨[(0, 1)], a⟩, ⟨[(0, 1), (1, 1)], 1⟩, ⟨[(1, 1)], 1⟩] []

noncomputable def wit (a : ℚ) : ℕ → ℝ := fun i => if i = 0 then (a : ℝ) else if i = 1 then min 1 (1 - (a : ℝ)) else 0

lemma feasible_iff (a : ℚ) (y : ℕ → ℝ) : FeasibleS (C a) y ↔ y 0 ≤ a ∧ y 0 + y 1 ≤ 1 ∧ y 1 ≤ 1 := by
  simp [FeasibleS, Feasible, DisjOk, C, world, evalR]

lemma wit_lexMax (a : ℚ) : LexMaxS (C a) [] [0, 1] (wit a) := by
  refine ⟨(feasible_iff a _).mpr ?_, fun k hk y hy hag => ?_⟩
  · simp only [wit, ite_true, one_ne_zero, ite_false]
    refine ⟨le_rfl, ?_, min_le_left _ _⟩
    have := min_le_right (1 : ℝ) (1 - (a : ℝ))
    linarith
  · obtain ⟨h0, h1, h2⟩ := (feasible_iff a y).mp hy
    have hk' : k < 2 := hk
    interval_cases k
    · simpa [wit] using h0
    · have hy0 : y 0 = (a : ℝ) := by simpa [wit] using hag 0 (by simp)
      have : y 1 ≤ min 1 (1 - (a : ℝ)) := le_min h2 (by linarith)
      simpa [wit] using this

/-- The lexicographic solution in every world: `x = a`, `y = min(1, 1 - a)`. -/
theorem solution (a : ℚ) (y : ℕ → ℝ) (hy : LexMaxS (C a) [] [0, 1] y) :
    y 0 = a ∧ y 1 = min 1 (1 - (a : ℝ)) := by
  have h := lexMaxS_agree (wit_lexMax a) hy (by simp)
  exact ⟨by simpa [wit] using h 0 (by simp), by simpa [wit] using h 1 (by simp)⟩

/-- `y ≤ 1` is certified in EVERY world by row 2 alone (no earlier stage held): its dual support is `{row 2}`. -/
theorem y_bound_shape (a : ℚ) : shapeOk (C a).lp.rows [] ⟨[(1, 1)], [(2, 1)]⟩ = true := by
  rw [shapeOk_congr (rows := (C a).lp.rows) (rows' := (C 0).lp.rows) rfl]
  decide +kernel

/-- **Negative control.** Weakening row 0 from `x ≤ 0` to `x ≤ 1` moves `y` from 1 to 0 at every lexicographic
maximum (one exists in both worlds), although row 0 is outside `y`'s dual support: the bound survives, attainment
does not. -/
theorem dual_support_is_not_a_support :
    (∃ y, LexMaxS (C 0) [] [0, 1] y) ∧ (∀ y, LexMaxS (C 0) [] [0, 1] y → y 1 = 1) ∧
      (∃ y, LexMaxS (C 1) [] [0, 1] y) ∧ (∀ y, LexMaxS (C 1) [] [0, 1] y → y 1 = 0) := by
  refine ⟨⟨_, wit_lexMax 0⟩, fun y hy => ?_, ⟨_, wit_lexMax 1⟩, fun y hy => ?_⟩
  · rw [(solution 0 y hy).2]
    norm_num
  · rw [(solution 1 y hy).2]
    norm_num

/-- **Positive instance past a moving stage.** On the family `a ≤ 0` the first objective moves (`x = a`), so the
corner test certifies nothing about `y`; `readout_invariant_of_duals` (stage multipliers: row 0, then row 2) gives
`y = 1` at every lexicographic maximum of every world of the family. -/
theorem y_invariant_on_tightenings (a : {a : ℚ // a ≤ 0}) (y : ℕ → ℝ) (hy : LexMaxS (C a.1) [] [0, 1] y) :
    y 1 = 1 := by
  have hw : ∀ b : {a : ℚ // a ≤ 0}, wit b.1 1 = 1 := by
    intro b
    have hb : ((b.1 : ℚ) : ℝ) ≤ 0 := by exact_mod_cast b.2
    simp only [wit, one_ne_zero, ite_false, ite_true]
    exact min_eq_left (by linarith)
  have h := readout_invariant_of_duals (fun b : {a : ℚ // a ≤ 0} => C b.1) [] [0, 1] 2 (fun b => wit b.1)
    (fun _ k => if k = 0 then [(0, 1)] else [(2, 1)]) (fun b => (wit_lexMax b.1).1)
    (fun b k hk _ => by
      rw [shapeOk_congr (rows := (C b.1).lp.rows) (rows' := (C 0).lp.rows) rfl, ← getD_of_lt [0, 1] 0 hk]
      have hk' : k < 2 := hk
      clear hk
      interval_cases k <;> decide +kernel)
    (fun b k hk _ => by
      have hb : ((b.1 : ℚ) : ℝ) ≤ 0 := by exact_mod_cast b.2
      have hm : min (1 : ℝ) (1 - (b.1 : ℝ)) = 1 := min_eq_left (by linarith)
      have hk' : k < 2 := hk
      interval_cases k <;> simp [Tight, dualBound, combine, row, C, world, evalR, wit, hm])
    (fun y => y 1) (fun a b h => h 1 (by simp)) ⟨0, le_rfl⟩ (fun b => by rw [hw b, hw ⟨0, le_rfl⟩])
  have := h.2 a y hy (by simp)
  rw [this, hw ⟨0, le_rfl⟩]

end Coupling

end TensorEngine.Solver.Narrowing

/-! ### Axioms -/

#print axioms TensorEngine.Solver.Narrowing.lexMaxS_prefix_eq
#print axioms TensorEngine.Solver.Narrowing.readout_invariant
#print axioms TensorEngine.Solver.Narrowing.readout_invariant_of_proofs
#print axioms TensorEngine.Solver.Narrowing.readout_invariant_of_duals
#print axioms TensorEngine.Solver.Narrowing.boundOk_iff
#print axioms TensorEngine.Solver.Narrowing.proofOkR_of_lexOk
#print axioms TensorEngine.Solver.Narrowing.narrowOk_sound
#print axioms TensorEngine.Solver.Narrowing.corner_prefix
#print axioms TensorEngine.Solver.Narrowing.corner_prefix_of_lexMax
#print axioms TensorEngine.Solver.Narrowing.corner_prefix_box
#print axioms TensorEngine.Solver.Narrowing.lexMaxS_shiftWorld
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_readout
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_lexMax
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_solution
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_sigma_invariant
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_mu_moves
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_mu_weakening
#print axioms TensorEngine.Solver.Narrowing.Row16.row16_corner
#print axioms TensorEngine.Solver.Narrowing.Coupling.solution
#print axioms TensorEngine.Solver.Narrowing.Coupling.dual_support_is_not_a_support
#print axioms TensorEngine.Solver.Narrowing.Coupling.y_invariant_on_tightenings
