/- The term compiler's forward pass (`Core/NetsorTermCompile.lean`, read in its check, `Entries.lookup`) is its ops'
   terms' values: each node compiled to a row, a constant or the readout is, at every LP point `y`, n to its exponent
   (moved by its weight times its op's factor's move) times its `Expr` in the program at `modelAt` (`nodes_inv`, one
   induction over the term's nodes as `Valued.values` folds `step`). -/
import TensorEngine.Proofs.Core.NetsorTermSound
import TensorEngine.Proofs.Core.TimePoly

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert TensorEngine.Programs TensorEngine.Solver
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor Fn boxSum prodList)


/-! ### The check's monad -/

theorem liftE_except {α : Type} (x : Except Refusal α) : liftE (m := Except Refusal) x = x := by
  cases x <;> rfl

@[simp] theorem throw_ne_ok {α : Type} (e : Refusal) (a : α) : (throw e : Except Refusal α) ≠ .ok a := by
  simp [throw, throwThe, MonadExceptOf.throw]

@[simp] theorem pure_ok_iff {α : Type} (a b : α) : (pure a : Except Refusal α) = .ok b ↔ a = b := by
  simp [pure, Except.pure]

/-- Closes a goal whose hypothesis `h` says a refusal succeeded. -/
macro "refuse " h:ident : tactic =>
  `(tactic| first
    | exact absurd $h (throw_ne_ok _ _)
    | (simp only [throw, throwThe, MonadExceptOf.throw, bind, Except.bind, reduceCtorEq] at $h:ident; done))

theorem mapError_ok {α : Type} {x : Except Refusal α} {f : Refusal → Refusal} {a : α} :
    x.mapError f = .ok a ↔ x = .ok a := by
  cases x <;> simp [Except.mapError]

theorem idxIn_ok {α : Type} [DecidableEq α] {l : List α} {x : α} {i : Nat} (h : idxIn l x = .ok i) :
    l[i]? = some x ∧ ∀ j < i, l[j]? ≠ some x := by
  unfold idxIn at h
  split at h
  · rename_i k hk
    cases h
    obtain ⟨hlt, hx, hj⟩ := List.findIdx?_eq_some_iff_getElem.1 hk
    refine ⟨by simpa [List.getElem?_eq_getElem hlt] using hx, fun j hj' h' => ?_⟩
    obtain ⟨hjl, hjx⟩ := List.getElem?_eq_some_iff.1 h'
    exact hj j hj' (by simpa using hjx)
  · cases h

theorem idxIn_idxOf {α : Type} [DecidableEq α] {l : List α} {x : α} {i : Nat} (h : idxIn l x = .ok i) :
    l.idxOf x = i ∧ x ∈ l := by
  obtain ⟨hi, hj⟩ := idxIn_ok h
  refine ⟨?_, List.mem_of_getElem? hi⟩
  obtain ⟨hlt, hx⟩ := List.getElem?_eq_some_iff.1 hi
  unfold List.idxOf
  refine (List.findIdx_eq hlt).2 ⟨by simp [hx], fun j hj' => ?_⟩
  have := hj j hj'
  simp only [beq_eq_false_iff_ne, ne_eq]
  exact fun hjx => this (by rw [List.getElem?_eq_getElem (by omega), hjx])

/-- A node-order push fold that succeeds: each entry is its step at the prefix before it. -/
theorem foldlM_push_ok {β : Type} (F : Array β → Nat → Except Refusal β) (d : β) {N : Nat} {res : Array β}
    (h : (List.range N).foldlM (fun cs n => do pure (cs.push (← F cs n))) #[] = .ok res) :
    res.size = N ∧ ∀ k < N, ∃ pre : Array β, pre.size = k ∧ (∀ a < k, pre.getD a d = res.getD a d) ∧
      F pre k = .ok (res.getD k d) := by
  induction N generalizing res with
  | zero =>
    simp only [List.range_zero, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | succ N ih =>
    rw [List.range_succ, List.foldlM_append] at h
    rw [Time.bind_ok] at h
    obtain ⟨pre, hpre, h⟩ := h
    obtain ⟨hs, hk⟩ := ih hpre
    simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind] at h
    cases hF : F pre N with
    | error e => simp [hF, bind, Except.bind] at h
    | ok b =>
      simp only [hF, pure, Except.pure, Except.ok.injEq] at h
      subst h
      refine ⟨by simp [hs], fun k hk' => ?_⟩
      have hget : ∀ a < N, (pre.push b).getD a d = pre.getD a d := fun a ha => by
        simp [Array.getD_eq_getD_getElem?, Array.getElem?_push, hs, show a ≠ N by omega]
      rcases Nat.lt_succ_iff_lt_or_eq.1 hk' with hk' | rfl
      · obtain ⟨q, hq, hqa, hqF⟩ := hk k hk'
        exact ⟨q, hq, fun a ha => (hqa a ha).trans (hget a (by omega)).symm, by rw [hqF, hget k hk']⟩
      · exact ⟨pre, hs, fun a ha => (hget a (by omega)).symm, by
          rw [hF, ← hs]
          simp [Array.getD_eq_getD_getElem?]⟩

/-- `weights`' fold, as `foldlM_push_ok`. -/
theorem weights_ok {t : Valued} {ws : Array Int} (h : weights t = some ws) :
    ws.size = t.term.nodes.size ∧ ∀ k < t.term.nodes.size, ∃ pre : Array Int, pre.size = k ∧
      (∀ a < k, pre.getD a 0 = ws.getD a 0) ∧ weightOf t pre k = some (ws.getD k 0) := by
  unfold weights at h
  generalize t.term.nodes.size = N at h ⊢
  induction N generalizing ws with
  | zero =>
    simp only [List.range_zero, List.foldlM_nil, pure, Option.some.injEq] at h
    subst h
    exact ⟨rfl, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | succ N ih =>
    rw [List.range_succ, List.foldlM_append] at h
    simp only [List.foldlM_cons, List.foldlM_nil] at h
    cases hpre : (List.range N).foldlM (fun ws m => ws.push <$> weightOf t ws m) #[] with
    | none =>
      have : (List.range N).foldlM (fun ws m => Option.map ws.push (weightOf t ws m)) #[] = none := hpre
      simp [this] at h
    | some pre =>
      obtain ⟨hs, hk⟩ := ih hpre
      rw [hpre] at h
      cases hF : weightOf t pre N with
      | none => simp [hF] at h
      | some b =>
        simp only [hF, Option.bind_eq_bind, Option.bind_some, Option.map_eq_map, Option.map_some,
          Functor.map, pure, Option.some.injEq] at h
        subst h
        refine ⟨by simp [hs], fun k hk' => ?_⟩
        have hget : ∀ a < N, (pre.push b).getD a 0 = pre.getD a 0 := fun a ha => by
          simp [Array.getD_eq_getD_getElem?, Array.getElem?_push, hs, show a ≠ N by omega]
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk' with hk' | rfl
        · obtain ⟨q, hq, hqa, hqF⟩ := hk k hk'
          exact ⟨q, hq, fun a ha => (hqa a ha).trans (hget a (by omega)).symm, by rw [hqF, hget k hk']⟩
        · exact ⟨pre, hs, fun a ha => (hget a (by omega)).symm, by
            rw [hF, ← hs]
            simp [Array.getD_eq_getD_getElem?]⟩

/-! ### Rows -/

section Ev

variable (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

theorem Prog.ev_lit (q : ℚ) (i : Fin n) : p.ev p.zeroVec μ W (.lit q) i = q := rfl

theorem Expr.isLit_eq {q : ℚ} {e : Expr} (h : e.isLit q = true) : e = .lit q := by
  cases e <;> simp_all [Expr.isLit]

theorem Prog.ev_plus (a b : Expr) (i : Fin n) : p.ev p.zeroVec μ W (a.plus b) i = p.ev p.zeroVec μ W a i + p.ev p.zeroVec μ W b i := by
  unfold Expr.plus
  split_ifs with hb ha
  · rw [Expr.isLit_eq hb, Prog.ev_lit]
    simp
  · rw [Expr.isLit_eq ha, Prog.ev_lit]
    simp
  · rfl

theorem Prog.ev_times (a b : Expr) (i : Fin n) : p.ev p.zeroVec μ W (a.times b) i = p.ev p.zeroVec μ W a i * p.ev p.zeroVec μ W b i := by
  unfold Expr.times
  split_ifs with hb ha
  · rw [Expr.isLit_eq hb, Prog.ev_lit]
    simp
  · rw [Expr.isLit_eq ha, Prog.ev_lit]
    simp
  · rfl

theorem Expr.sqLike_nonneg : ∀ {e : Expr}, e.sqLike = true → ∀ i : Fin n, 0 ≤ p.ev p.zeroVec μ W e i
  | .mul a b, h, i => by
    obtain rfl : a = b := by simpa [Expr.sqLike, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold] using h
    exact mul_self_nonneg _
  | .add a b, h, i => by
    simp only [Expr.sqLike, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold, Bool.and_eq_true] at h
    exact add_nonneg (Expr.sqLike_nonneg h.1 i) (Expr.sqLike_nonneg h.2 i)
  | .lit q, h, i => by
    have : (0 : ℚ) ≤ q := by simpa [Expr.sqLike, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold] using h
    rw [Prog.ev_lit]
    exact_mod_cast this
  | .g _, h, _ | .v _, h, _ | .c _, h, _ | .act _ _, h, _ | .vjp _ _ _, h, _ | .seed, h, _ | .mom _, h, _
  | .map _ _, h, _ => by simp [Expr.sqLike, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold] at h

theorem Expr.nonneg_ev (hwf : p.Wf) : ∀ {e : Expr}, e.nonneg p.instrs = true → ∀ i : Fin n, 0 ≤ p.ev p.zeroVec μ W e i
  | .mom b, h, i => by
    simp only [Expr.nonneg, Expr.nonnegRule, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold] at h
    cases hb : p.instrs[b]? with
    | none => simp [hb] at h
    | some ins =>
      simp only [hb, Option.map_some, Option.getD_some, Bool.and_eq_true] at h
      obtain ⟨i', hi', hbe, -⟩ := hwf.instr b (List.getElem?_eq_some_iff.1 hb).1
      rw [hb] at hi'
      obtain rfl := Option.some.inj hi'
      have hm : p.instrs[b]? = some (Instr.moment ins.input) := by
        rw [hb]
        exact congrArg some (of_decide_eq_true h.1)
      rw [Prog.ev_mom (z := p.zeroVec) p μ W hwf hm hbe]
      exact div_nonneg (Finset.sum_nonneg fun j _ => Expr.sqLike_nonneg p μ W h.2 j) (Nat.cast_nonneg n)
  | .add a b, h, i => by
    simp only [Expr.nonneg, Expr.nonnegRule, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold, Bool.and_eq_true] at h
    exact add_nonneg (Expr.nonneg_ev hwf h.1 i) (Expr.nonneg_ev hwf h.2 i)
  | .mul a b, h, i => Expr.sqLike_nonneg p μ W (e := .mul a b) h i
  | .lit q, h, i => Expr.sqLike_nonneg p μ W (e := .lit q) h i
  | .g _, h, _ | .v _, h, _ | .c _, h, _ | .act _ _, h, _ | .vjp _ _ _, h, _ | .seed, h, _
  | .map _ _, h, _ => by simp [Expr.nonneg, Expr.nonnegRule, Expr.sqRule, Expr.checkFold, Dag.sqStep, Expr.fold] at h

end Ev

section EvAt

/-! The row lemmas at `modelAt`, whose draw is typed at `μ`. -/

variable {c : Cert} {p : Prog} {μ : Model} {y : ℕ → ℝ} {n : ℕ} {W : Idx (p.matrices μ) n → ℝ}

theorem evAt_lit (q : ℚ) (i : Fin n) : p.ev p.zeroVec (modelAt c p μ y n) W (.lit q) i = q := rfl

theorem evAt_c (k : ℕ) (i : Fin n) : p.ev p.zeroVec (modelAt c p μ y n) W (.c k) i = (modelAt c p μ y n).κ k := rfl

theorem evAt_mulc (k : ℕ) (e : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.mul (.c k) e) i = (modelAt c p μ y n).κ k * p.ev p.zeroVec (modelAt c p μ y n) W e i := rfl

theorem evAt_mul (a b : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.mul a b) i = p.ev p.zeroVec (modelAt c p μ y n) W a i * p.ev p.zeroVec (modelAt c p μ y n) W b i := rfl

theorem evAt_v (j : ℕ) (i : Fin n) : p.ev p.zeroVec (modelAt c p μ y n) W (.v j) i = coord (p.exec p.zeroVec (modelAt c p μ y n) W i) j :=
  rfl

theorem evAt_add (a b : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.add a b) i = p.ev p.zeroVec (modelAt c p μ y n) W a i + p.ev p.zeroVec (modelAt c p μ y n) W b i := rfl

theorem evAt_act (k : Kernel) (e : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.act k e) i = k.fn (p.ev p.zeroVec (modelAt c p μ y n) W e i) := rfl

theorem evAt_map (f : ScalarMap) (e : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.map f e) i = f.fn (p.ev p.zeroVec (modelAt c p μ y n) W e i) := rfl

theorem evAt_plus (a b : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (a.plus b) i = p.ev p.zeroVec (modelAt c p μ y n) W a i + p.ev p.zeroVec (modelAt c p μ y n) W b i :=
  Prog.ev_plus p (modelAt c p μ y n) W a b i

theorem evAt_times (a b : Expr) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (a.times b) i = p.ev p.zeroVec (modelAt c p μ y n) W a i * p.ev p.zeroVec (modelAt c p μ y n) W b i :=
  Prog.ev_times p (modelAt c p μ y n) W a b i

end EvAt

/-! ### Label roles -/

theorem oneOf_mem {ax : Nat → Option Ax} {r : Ax} {ls : List Nat} {w : Nat} (h : oneOf ax r ls = some w) :
    w ∈ ls ∧ ax w = some r ∧ ∀ l ∈ ls, ax l ≠ some Ax.unit → l = w := by
  unfold oneOf at h
  split at h
  · rename_i v hv
    split_ifs at h with hr
    cases h
    have hmem : w ∈ ls.filter (ax · != some Ax.unit) := by rw [hv]; exact List.mem_singleton_self w
    refine ⟨(List.mem_filter.1 hmem).1, by simpa using hr, fun l hl hu => ?_⟩
    have : l ∈ ls.filter (ax · != some Ax.unit) := List.mem_filter.2 ⟨hl, by simpa using hu⟩
    rw [hv] at this
    exact List.mem_singleton.1 this
  · cases h

theorem oneOf_unique {ax : Nat → Option Ax} {r : Ax} (hr : r ≠ Ax.unit) {ls : List Nat} {w l : Nat}
    (h : oneOf ax r ls = some w) (hl : l ∈ ls) (hax : ax l = some r) : l = w :=
  (oneOf_mem h).2.2 l hl (by rw [hax]; simpa using hr)

theorem units_mem {ax : Nat → Option Ax} {ls : List Nat} (h : units ax ls = true) {l : Nat} (hl : l ∈ ls) :
    ax l = some Ax.unit := by
  simpa [units] using List.all_eq_true.1 h l hl

theorem zip_map_self (ls : List Nat) (c : Coord) : ls.zip (ls.map c) = ls.map fun l => (l, c l) := by
  induction ls with
  | nil => rfl
  | cons l ls ih => simp [ih]

theorem coordWith_map {ax : Nat → Option Ax} {r : Ax} (hr : r ≠ Ax.unit) {ls : List Nat} {w : Nat}
    (h : oneOf ax r ls = some w) (c : Coord) : coordWith ax r ls (ls.map c) = c w := by
  obtain ⟨hw, hax, -⟩ := oneOf_mem h
  unfold coordWith
  rw [zip_map_self, List.find?_map]
  simp only [Function.comp_def]
  cases hf : ls.find? (fun l => ax l == some r) with
  | none => exact absurd hax (by simpa using List.find?_eq_none.1 hf w hw)
  | some l =>
    have hl := List.find?_some hf
    obtain rfl := oneOf_unique hr h (List.mem_of_find?_eq_some hf) (by simpa using hl)
    rfl

theorem bandRow_spec {ax : Nat → Option Ax} {ls : List Nat} {o w : Nat} (h : bandRow ax ls = some (o, w)) :
    o ∈ ls ∧ w ∈ ls ∧ ax o = some Ax.band ∧ ax w = some Ax.width ∧
      ∀ l ∈ ls, ax l ≠ some Ax.unit → l = o ∨ l = w := by
  unfold bandRow at h
  split at h
  · rename_i a b hab
    have key : ∀ l ∈ ls, ax l ≠ some Ax.unit → l = a ∨ l = b := fun l hl hu => by
      have hl' : l ∈ ls.filter (ax · != some Ax.unit) := List.mem_filter.2 ⟨hl, by simpa using hu⟩
      rw [hab] at hl'
      simpa using hl'
    have ha : a ∈ ls.filter (ax · != some Ax.unit) := by rw [hab]; simp
    have hb : b ∈ ls.filter (ax · != some Ax.unit) := by rw [hab]; simp
    have ha' := (List.mem_filter.1 ha).1
    have hb' := (List.mem_filter.1 hb).1
    by_cases h1 : (ax a == some Ax.band && ax b == some Ax.width) = true
    · rw [if_pos h1] at h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      simp only [Bool.and_eq_true, beq_iff_eq] at h1
      exact ⟨ha', hb', h1.1, h1.2, key⟩
    rw [if_neg h1] at h
    by_cases h2 : (ax a == some Ax.width && ax b == some Ax.band) = true
    · rw [if_pos h2] at h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      simp only [Bool.and_eq_true, beq_iff_eq] at h2
      exact ⟨hb', ha', h2.2, h2.1, fun l hl hu => (key l hl hu).symm⟩
    rw [if_neg h2] at h
    cases h
  · cases h

/-- One non-unit label leaves no room for a band and a width. -/
theorem bandRow_oneOf {ax : Nat → Option Ax} {r : Ax} {ls : List Nat} {v : Nat} (h : oneOf ax r ls = some v) :
    bandRow ax ls = none := by
  cases hb : bandRow ax ls with
  | none => rfl
  | some ow =>
    obtain ⟨o, w⟩ := ow
    obtain ⟨ho, hw, hao, haw, -⟩ := bandRow_spec hb
    have h1 := (oneOf_mem h).2.2 o ho (by rw [hao]; decide)
    have h2 := (oneOf_mem h).2.2 w hw (by rw [haw]; decide)
    rw [← h2] at h1
    subst h1
    rw [hao] at haw
    cases haw

theorem blockFans_spec {ax : Nat → Option Ax} {ls : List Nat} {o b a : Nat} (h : blockFans ax ls = some (o, b, a)) :
    (ls.filter (ax · != some Ax.unit) = [o, b, a] ∨ ls.filter (ax · != some Ax.unit) = [b, o, a] ∨
      ls.filter (ax · != some Ax.unit) = [b, a, o]) ∧
    ax o = some Ax.band ∧ ax b = some Ax.width ∧ ax a = some Ax.width := by
  unfold blockFans at h
  split at h
  · rename_i x y z hxyz
    rw [hxyz]
    by_cases h1 : (ax x == some Ax.band && ax y == some Ax.width && ax z == some Ax.width) = true
    · rw [if_pos h1] at h
      obtain ⟨rfl, rfl, rfl⟩ : x = o ∧ y = b ∧ z = a := by simpa using h
      simp only [Bool.and_eq_true, beq_iff_eq] at h1
      exact ⟨Or.inl rfl, h1.1.1, h1.1.2, h1.2⟩
    rw [if_neg h1] at h
    by_cases h2 : (ax x == some Ax.width && ax y == some Ax.band && ax z == some Ax.width) = true
    · rw [if_pos h2] at h
      obtain ⟨rfl, rfl, rfl⟩ : y = o ∧ x = b ∧ z = a := by simpa using h
      simp only [Bool.and_eq_true, beq_iff_eq] at h2
      exact ⟨Or.inr (Or.inl rfl), h2.1.2, h2.1.1, h2.2⟩
    rw [if_neg h2] at h
    by_cases h3 : (ax x == some Ax.width && ax y == some Ax.width && ax z == some Ax.band) = true
    · rw [if_pos h3] at h
      obtain ⟨rfl, rfl, rfl⟩ : z = o ∧ x = b ∧ y = a := by simpa using h
      simp only [Bool.and_eq_true, beq_iff_eq] at h3
      exact ⟨Or.inr (Or.inr rfl), h3.2, h3.1.1, h3.1.2⟩
    rw [if_neg h3] at h
    cases h
  · cases h

theorem blockFans_mem {ax : Nat → Option Ax} {ls : List Nat} {o b a : Nat} (h : blockFans ax ls = some (o, b, a)) :
    o ∈ ls ∧ b ∈ ls ∧ a ∈ ls ∧ ∀ l ∈ ls, ax l ≠ some Ax.unit → l = o ∨ l = b ∨ l = a := by
  obtain ⟨hf, -⟩ := blockFans_spec h
  have hmem : ∀ l, l ∈ ls.filter (ax · != some Ax.unit) ↔ l = o ∨ l = b ∨ l = a := by
    intro l
    rcases hf with hf | hf | hf <;> rw [hf] <;> simp <;> tauto
  refine ⟨(List.mem_filter.1 ((hmem o).2 (by simp))).1, (List.mem_filter.1 ((hmem b).2 (by simp))).1,
    (List.mem_filter.1 ((hmem a).2 (by simp))).1,
    fun l hl hu => (hmem l).1 (List.mem_filter.2 ⟨hl, by simpa using hu⟩)⟩

theorem coordOf_map {ls : List Nat} {l : Nat} (hl : l ∈ ls) (cc : Coord) : coordOf ls (ls.map cc) l = cc l := by
  unfold coordOf
  rw [zip_map_self]
  induction ls with
  | nil => cases hl
  | cons x xs ih =>
    by_cases hx : l = x
    · subst hx
      simp [List.lookup]
    · simp only [List.map_cons, List.lookup, beq_false_of_ne hx]
      exact ih ((List.mem_cons.1 hl).resolve_left hx)

theorem coordWith_unique {ax : Nat → Option Ax} {r : Ax} {ls : List Nat} {l : Nat} (hl : l ∈ ls)
    (hax : ax l = some r) (hu : ∀ l' ∈ ls, ax l' = some r → l' = l) (c : Coord) :
    coordWith ax r ls (ls.map c) = c l := by
  unfold coordWith
  rw [zip_map_self, List.find?_map]
  simp only [Function.comp_def]
  cases hf : ls.find? (fun l => ax l == some r) with
  | none => exact absurd hax (by simpa using List.find?_eq_none.1 hf l hl)
  | some l' =>
    obtain rfl := hu l' (List.mem_of_find?_eq_some hf) (by simpa using List.find?_some hf)
    rfl

theorem coordWith_band {ax : Nat → Option Ax} {ls : List Nat} {o w : Nat} (h : bandRow ax ls = some (o, w))
    (c : Coord) : coordWith ax .band ls (ls.map c) = c o := by
  obtain ⟨ho, -, hox, hwx, hu⟩ := bandRow_spec h
  refine coordWith_unique ho hox (fun l hl hl' => ?_) c
  rcases hu l hl (by rw [hl']; decide) with rfl | rfl
  · rfl
  · rw [hwx] at hl'
    cases hl'

theorem coordWith_width {ax : Nat → Option Ax} {ls : List Nat} {o w : Nat} (h : bandRow ax ls = some (o, w))
    (c : Coord) : coordWith ax .width ls (ls.map c) = c w := by
  obtain ⟨-, hw, hox, hwx, hu⟩ := bandRow_spec h
  refine coordWith_unique hw hwx (fun l hl hl' => ?_) c
  rcases hu l hl (by rw [hl']; decide) with rfl | rfl
  · rw [hox] at hl'
    cases hl'
  · rfl

/-! ### Box sums over a row's labels -/

section Box

open _root_.TensorEngine.Core.Term (Coord.set Coord.set_same Coord.set_apply boxSum_cons)

variable (ext : Nat → Nat)

/-- A box sum over labels of extent one, of a tensor that is `K` wherever `P` holds, which those labels' resets keep. -/
theorem boxSum_ones {ls : List Nat} (h1 : ∀ l ∈ ls, ext l = 1) {f : Tensor ℝ} {K : ℝ} {P : Coord → Prop}
    (hf : ∀ c', P c' → f c' = K) (hP : ∀ c' l, l ∈ ls → P c' → P (c'.set l 0)) (cc : Coord) (hc : P cc) :
    boxSum ext ls f cc = K := by
  induction ls generalizing cc with
  | nil => exact hf cc hc
  | cons l ls ih =>
    rw [boxSum_cons, h1 l List.mem_cons_self, Finset.sum_range_one]
    exact ih (fun l' hl' => h1 l' (List.mem_cons_of_mem _ hl')) (fun c' l' hl' => hP c' l' (List.mem_cons_of_mem _ hl'))
      _ (hP cc l List.mem_cons_self hc)

/-- A box sum over a row's width label `w` (extent n) and labels of extent one, of a tensor that reads `w` wherever
    `P` holds, which those labels' resets keep. -/
theorem boxSum_row {over : List Nat} (hnd : over.Nodup) {w n : Nat} (hw : w ∈ over) (hext : ext w = n)
    (h1 : ∀ l ∈ over, l ≠ w → ext l = 1) {f : Tensor ℝ} {G : Fin n → ℝ} {P : Coord → Prop}
    (hf : ∀ c', P c' → ∀ h : c' w < n, f c' = G ⟨c' w, h⟩) (hP : ∀ c' l k, l ∈ over → P c' → P (c'.set l k))
    (cc : Coord) (hc : P cc) : boxSum ext over f cc = ∑ j, G j := by
  induction over generalizing cc with
  | nil => simp at hw
  | cons l ls ih =>
    rw [List.nodup_cons] at hnd
    rw [boxSum_cons]
    by_cases hl : l = w
    · subst hl
      rw [hext, ← Fin.sum_univ_eq_sum_range (fun k => boxSum ext ls f (cc.set l k))]
      refine Finset.sum_congr rfl fun j _ => ?_
      refine boxSum_ones ext (fun l' hl' => h1 l' (List.mem_cons_of_mem _ hl') (fun h => hnd.1 (h ▸ hl')))
        (P := fun c' => P c' ∧ c' l = j) (fun c' hc' => by rw [hf c' hc'.1 (by rw [hc'.2]; exact j.2)]; simp [hc'.2])
        (fun c' l' hl' hc' => ⟨hP c' l' 0 (List.mem_cons_of_mem _ hl') hc'.1,
          by rw [Coord.set_apply, if_neg (fun h : l = l' => hnd.1 (by rw [h]; exact hl')), hc'.2]⟩) _
        ⟨hP cc l j List.mem_cons_self hc, Coord.set_same _ _ _⟩
    · rw [h1 l List.mem_cons_self hl, Finset.sum_range_one]
      exact ih hnd.2 ((List.mem_cons.1 hw).resolve_left (Ne.symm hl)) (fun l' hl' => h1 l' (List.mem_cons_of_mem _ hl'))
        (fun c' l' k hl' => hP c' l' k (List.mem_cons_of_mem _ hl')) _ (hP cc l 0 List.mem_cons_self hc)

/-- A box sum over a band label `o` (extent d), a width label `w` (extent n) and labels of extent one. -/
theorem boxSum_band_row {over : List Nat} (hnd : over.Nodup) {o w d n : Nat} (ho : o ∈ over) (hw : w ∈ over)
    (how : o ≠ w) (hexo : ext o = d) (hexw : ext w = n) (h1 : ∀ l ∈ over, l ≠ o → l ≠ w → ext l = 1)
    {f : Tensor ℝ} {G : Fin d → Fin n → ℝ} {P : Coord → Prop}
    (hf : ∀ c', P c' → ∀ (h : c' o < d) (h' : c' w < n), f c' = G ⟨c' o, h⟩ ⟨c' w, h'⟩)
    (hP : ∀ c' l k, l ∈ over → P c' → P (c'.set l k)) (cc : Coord) (hc : P cc) :
    boxSum ext over f cc = ∑ r, ∑ j, G r j := by
  induction over generalizing cc with
  | nil => simp at ho
  | cons l ls ih =>
    rw [List.nodup_cons] at hnd
    rw [boxSum_cons]
    by_cases hlo : l = o
    · subst hlo
      have hw' : w ∈ ls := (List.mem_cons.1 hw).resolve_left (Ne.symm how)
      rw [hexo, ← Fin.sum_univ_eq_sum_range (fun k => boxSum ext ls f (cc.set l k))]
      refine Finset.sum_congr rfl fun r _ => ?_
      refine boxSum_row ext hnd.2 hw' hexw (fun l' hl' hne => h1 l' (List.mem_cons_of_mem _ hl')
          (fun h => hnd.1 (h ▸ hl')) hne) (G := fun j => G r j) (P := fun c' => P c' ∧ c' l = r)
        (fun c' hc' h' => by rw [hf c' hc'.1 (by rw [hc'.2]; exact r.2) h']; simp [hc'.2])
        (fun c' l' k hl' hc' => ⟨hP c' l' k (List.mem_cons_of_mem _ hl') hc'.1,
          by rw [Coord.set_apply, if_neg (fun h : l = l' => hnd.1 (by rw [h]; exact hl')), hc'.2]⟩) _
        ⟨hP cc l r List.mem_cons_self hc, Coord.set_same _ _ _⟩
    by_cases hlw : l = w
    · subst hlw
      have ho' : o ∈ ls := (List.mem_cons.1 ho).resolve_left (fun h => hlo h.symm)
      rw [hexw, ← Fin.sum_univ_eq_sum_range (fun k => boxSum ext ls f (cc.set l k)), Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      refine boxSum_row ext hnd.2 ho' hexo (fun l' hl' hne => h1 l' (List.mem_cons_of_mem _ hl') hne
          (fun h => hnd.1 (h ▸ hl'))) (G := fun r => G r j) (P := fun c' => P c' ∧ c' l = j)
        (fun c' hc' h => by rw [hf c' hc'.1 h (by rw [hc'.2]; exact j.2)]; simp [hc'.2])
        (fun c' l' k hl' hc' => ⟨hP c' l' k (List.mem_cons_of_mem _ hl') hc'.1,
          by rw [Coord.set_apply, if_neg (fun h : l = l' => hnd.1 (by rw [h]; exact hl')), hc'.2]⟩) _
        ⟨hP cc l j List.mem_cons_self hc, Coord.set_same _ _ _⟩
    · rw [h1 l List.mem_cons_self hlo hlw, Finset.sum_range_one]
      exact ih hnd.2 ((List.mem_cons.1 ho).resolve_left (Ne.symm hlo)) ((List.mem_cons.1 hw).resolve_left (Ne.symm hlw))
        (fun l' hl' => h1 l' (List.mem_cons_of_mem _ hl')) (fun c' l' k hl' => hP c' l' k (List.mem_cons_of_mem _ hl'))
        _ (hP cc l 0 List.mem_cons_self hc)

end Box

/-! ### The move off x* -/

section Move

variable (c : Cert) (y : ℕ → ℝ) (g : GOp) (t : Valued)

/-- The move at `y` of op `g`'s factor exponent from x* (zero unless the factor is free). -/
def factorMove : ℝ := factorAt c y g - (((factor c g).toOption.getD 0 : ℚ) : ℝ)

/-- Node `k`'s weight (`weights`), 0 where there is none. -/
def wt (k : Nat) : ℤ := ((weights t).getD #[]).getD k 0

/-- Node `k`'s exponent move at `y`: its weight times the factor's move. -/
def nodeMove (k : Nat) : ℝ := factorMove c y g * (wt t k : ℝ)

theorem factorMove_fixed (hf : g.factor ≠ some none) : factorMove c y g = 0 := by
  unfold factorMove factorAt fixedFactor factor
  rcases hfac : g.factor with _ | _ | e
  · simp [pure, Except.pure, Except.toOption]
  · exact absurd hfac hf
  · cases hal : along c e <;> simp [hal, Option.elim, throw, throwThe, MonadExceptOf.throw, Except.toOption, pure,
      Except.pure]

theorem weightOf_congr {ws ws' : Array Int} {k : Nat} (h : ∀ a ∈ (t.nd k).operands, ws.getD a 0 = ws'.getD a 0) :
    weightOf t ws k = weightOf t ws' k := by
  have hm : ∀ l : List Nat, (∀ a ∈ l, ws.getD a 0 = ws'.getD a 0) → l.map (ws.getD · 0) = l.map (ws'.getD · 0) :=
    fun l hl => List.map_congr_left hl
  unfold weightOf
  rcases hn : t.nd k with _ | _ | _ | _ | ⟨_, args⟩ | ⟨_, fn, args⟩ | ⟨_, _, a, _⟩ | _ | _ | _ | _ | _ | _ | ⟨_, a⟩ | _ |
    _ | _ <;> simp only [hn, Term.Node.operands] at h ⊢
  all_goals first | rfl | simp only [hm args h] | simp only [h a (by simp)]

/-- Where the move is not zero, every node has its weight, read from the others'. -/
theorem move_cases (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) :
    factorMove c y g = 0 ∨ ∃ ws : Array Int, (∀ j, wt t j = ws.getD j 0) ∧ weightOf t ws k = some (ws.getD k 0) := by
  refine H.imp id fun hs => ?_
  obtain ⟨ws, hws⟩ := Option.isSome_iff_exists.1 hs
  obtain ⟨-, hpre⟩ := weights_ok hws
  obtain ⟨pre, hsz, hpa, hpk⟩ := hpre k hk
  refine ⟨ws, fun j => by simp [wt, hws], ?_⟩
  rw [← hpk]
  exact (weightOf_congr t fun a ha => hpa a ((t.evaluable_node ht hk).2.1 a ha)).symm

variable {c y g t}

theorem nodeMove_zero (h : factorMove c y g = 0) (k : Nat) : nodeMove c y g t k = 0 := by
  simp [nodeMove, h]

theorem move_of (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) {P : (Nat → ℝ) → Prop} (h0 : factorMove c y g = 0 → P fun _ => 0)
    (hw : ∀ ws : Array Int, weightOf t ws k = some (ws.getD k 0) →
      P fun j => factorMove c y g * (ws.getD j 0 : ℝ)) : P (nodeMove c y g t) := by
  rcases move_cases c y g t ht H hk with h | ⟨ws, hws, hk'⟩
  · have : nodeMove c y g t = fun _ => 0 := funext (nodeMove_zero h)
    rw [this]
    exact h0 h
  · have : nodeMove c y g t = fun j => factorMove c y g * (ws.getD j 0 : ℝ) := funext fun j => by
      simp [nodeMove, hws]
    rw [this]
    exact hw ws hk'

theorem move_input (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) {i : Nat} {ls : List Nat} (hnd : t.nd k = .input i ls) : nodeMove c y g t k = 0 :=
  move_of ht H hk (P := fun δ => δ k = 0) (fun _ => rfl) fun ws hw => by
    simp only [weightOf, hnd, Option.some.injEq] at hw
    simp [← hw]

theorem move_leaf (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) {ls : List Nat} (hnd : t.nd k = .leaf ls) :
    (t.val k = .param → nodeMove c y g t k = factorMove c y g) ∧
      (t.val k = .factor → nodeMove c y g t k = -factorMove c y g) ∧
      (∀ q, t.val k = .lit q → nodeMove c y g t k = 0) :=
  move_of ht H hk (P := fun δ => (t.val k = .param → δ k = factorMove c y g) ∧
      (t.val k = .factor → δ k = -factorMove c y g) ∧ (∀ q, t.val k = .lit q → δ k = 0))
    (fun h0 => ⟨fun _ => h0.symm, fun _ => by simp [h0], fun _ _ => rfl⟩) fun ws hw => by
    refine ⟨fun hv => ?_, fun hv => ?_, fun q hv => ?_⟩ <;>
    · simp only [weightOf, hnd, hv, Option.some.injEq] at hw
      simp [← hw]

theorem move_one (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) {a : Nat}
    (hnd : (∃ ls, t.nd k = .stop ls a) ∨ ∃ ls over b, t.nd k = .red ls over a b) :
    nodeMove c y g t k = nodeMove c y g t a :=
  move_of ht H hk (P := fun δ => δ k = δ a) (fun _ => rfl) fun ws hw => by
    rcases hnd with ⟨ls, hnd⟩ | ⟨ls, over, b, hnd⟩ <;>
    · simp only [weightOf, hnd, Option.some.injEq] at hw
      simp [← hw]

theorem move_ein (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) {ls args : List Nat} (hnd : t.nd k = .ein ls args) :
    nodeMove c y g t k = (args.map (nodeMove c y g t)).sum :=
  move_of ht H hk (P := fun δ => δ k = (args.map δ).sum) (fun _ => by simp) fun ws hw => by
    simp only [weightOf, hnd, Option.some.injEq] at hw
    beta_reduce
    rw [← hw]
    push_cast
    rw [List.sum_map_mul_left, List.map_map]
    rfl

theorem move_co (ht : t.evaluable) (H : factorMove c y g = 0 ∨ (weights t).isSome) {k : Nat}
    (hk : k < t.term.nodes.size) {ls : List Nat} {fn : String} {args : List Nat} (hnd : t.nd k = .co ls fn args)
    {f : Fn} (hf : Fn.ofName fn = some f) :
    (f = .mul → ∀ a b, args = [a, b] → nodeMove c y g t k = nodeMove c y g t a + nodeMove c y g t b) ∧
    (f = .sq → ∀ a, args = [a] → nodeMove c y g t k = 2 * nodeMove c y g t a) ∧
    (f = .add ∨ f = .sub → ∀ a b, args = [a, b] →
      nodeMove c y g t a = nodeMove c y g t k ∧ nodeMove c y g t b = nodeMove c y g t k) ∧
    (f = .neg ∨ f = .identity → ∀ a, args = [a] → nodeMove c y g t k = nodeMove c y g t a) ∧
    (f = .relu ∨ f = .tanh ∨ f = .silu ∨ f = .rsqrt ∨ f = .sigmoid → ∀ a, args = [a] →
      nodeMove c y g t k = 0 ∧ nodeMove c y g t a = 0) := by
  refine move_of ht H hk (P := fun δ =>
      (f = .mul → ∀ a b, args = [a, b] → δ k = δ a + δ b) ∧ (f = .sq → ∀ a, args = [a] → δ k = 2 * δ a) ∧
      (f = .add ∨ f = .sub → ∀ a b, args = [a, b] → δ a = δ k ∧ δ b = δ k) ∧
      (f = .neg ∨ f = .identity → ∀ a, args = [a] → δ k = δ a) ∧
      (f = .relu ∨ f = .tanh ∨ f = .silu ∨ f = .rsqrt ∨ f = .sigmoid → ∀ a, args = [a] → δ k = 0 ∧ δ a = 0))
    (fun _ => by simp) fun ws hw => ?_
  simp only [weightOf, hnd, hf] at hw
  beta_reduce
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro rfl a b rfl
    simp only [List.map_cons, List.map_nil, Option.some.injEq] at hw
    rw [← hw]
    push_cast
    ring
  · rintro rfl a rfl
    simp only [List.map_cons, List.map_nil, Option.some.injEq] at hw
    rw [← hw]
    push_cast
    ring
  · rintro (rfl | rfl) a b rfl <;>
    · simp only [List.map_cons, List.map_nil] at hw
      split_ifs at hw with hab
      · simp only [Option.some.injEq] at hw
        simp only [beq_iff_eq] at hab
        rw [← hw, ← hab]
        exact ⟨rfl, rfl⟩
  · rintro (rfl | rfl) a rfl <;>
    · simp only [List.map_cons, List.map_nil, Option.some.injEq] at hw
      rw [← hw]
  · rintro (rfl | rfl | rfl | rfl | rfl) a rfl <;>
    · simp only [List.map_cons, List.map_nil, List.all_cons, List.all_nil, Bool.and_true, beq_iff_eq] at hw
      split_ifs at hw with ha
      simp only [Option.some.injEq] at hw
      rw [← hw, ha]
      simp

end Move

/-! ### A parameter's scale at `y` -/

/-- Where the compiler reads parameter `q`'s gauge at its op `g` (`gauge`), `gaugeForm` exists and is that gauge at `x*`
    less its fixed factor's constant. -/
theorem gaugeForm_gauge {c : Cert} {q : String} {g : GOp} {a : ℚ} (hg : c.ops.find? (·.param == some q) = some g)
    (ha : gauge c g q = .ok a) : ∃ f, gaugeForm c q = some f ∧ (a : ℝ) = evalR f (solved c) + fixedFactor c g := by
  simp only [gaugeForm, gaugeFrom, hg, Option.bind_eq_bind, Option.bind_some]
  simp only [gauge] at ha
  cases hs : varOf c "sigma" q with
  | none => simp [hs] at ha
  | some s =>
    simp only [hs, Option.bind_some] at ha ⊢
    unfold factor at ha
    unfold fixedFactor
    rcases hfac : g.factor with _ | _ | e
    · simp only [hfac] at ha ⊢
      cases ha
      simp [evalR, solved]
    · simp only [hfac] at ha ⊢
      cases hal : varOf c "alpha" g.out with
      | none => simp [hal, Functor.map, Except.map, throw, throwThe, MonadExceptOf.throw] at ha
      | some al =>
        simp only [hal] at ha ⊢
        cases ha
        simp [evalR, solved]
    · simp only [hfac] at ha ⊢
      cases hal : along c e with
      | none => simp [hal, Option.elim, throw, throwThe, MonadExceptOf.throw] at ha
      | some v =>
        simp only [hal, Option.elim] at ha
        cases ha
        simp [evalR, solved]

/-- With distinct parameters, parameter `q`'s first op is the one op reading it. -/
theorem find?_param {l : List GOp} (hl : (l.filterMap (·.param)).Nodup) {g : GOp} (hg : g ∈ l) {q : String}
    (hq : g.param = some q) : l.find? (·.param == some q) = some g := by
  induction l with
  | nil => cases hg
  | cons x l ih =>
    rcases List.mem_cons.1 hg with rfl | hg
    · simp [hq]
    cases hx : x.param with
    | none =>
      simp only [List.filterMap_cons, hx] at hl
      rw [List.find?_cons_of_neg (by simp [hx])]
      exact ih hl hg
    | some b =>
      simp only [List.filterMap_cons, hx] at hl
      have hb : b ≠ q := fun h => (List.nodup_cons.1 hl).1 (h ▸ List.mem_filterMap.2 ⟨g, hg, hq⟩)
      rw [List.find?_cons_of_neg (by simpa [hx] using hb)]
      exact ih (List.nodup_cons.1 hl).2 hg

theorem evalR_single (s : ℕ) (y : ℕ → ℝ) : evalR [(s, 1)] y = y s := by simp [evalR]

theorem evalR_pair (s a : ℕ) (y : ℕ → ℝ) : evalR [(s, 1), (a, 1)] y = y s + y a := by simp [evalR]

/-- The gauge form carries σ and the variable part of the op's multiplier. -/
theorem gaugeForm_eval {c : Cert} {g : GOp} {q : String} {f : Form}
    (hfind : c.ops.find? (·.param == some q) = some g) (hf : gaugeForm c q = some f) (y : ℕ → ℝ) :
    evalR f y = sigmaAt c y q + (factorAt c y g - fixedFactor c g) := by
  simp only [gaugeForm, gaugeFrom, hfind, Option.bind_eq_bind, Option.bind_some] at hf
  cases hs : varOf c "sigma" q with
  | none => simp [hs] at hf
  | some sv =>
    simp only [hs, Option.bind_some] at hf
    unfold sigmaAt factorAt
    rw [hs]
    rcases hfac : g.factor with _ | _ | e
    · simp [hfac] at hf
      rw [← hf]
      simp [evalR_single, fixedFactor, hfac]
    · cases ha : varOf c "alpha" g.out with
      | none => simp [hfac, ha] at hf
      | some a =>
        simp [hfac, ha] at hf
        rw [← hf]
        simp [evalR_pair, fixedFactor, hfac]
    · simp [hfac] at hf
      rw [← hf]
      simp [evalR_single, fixedFactor, hfac]

/-- At `y`, parameter `q`'s base constant times n^σ is the moved base constant (`modelAt`) times n to its exponent at
    x* less the factor's move: the program carries the parameter's gauge move in the base constant. -/
theorem param_scale {c : Cert} {p : Prog} {μ : Model} {y : ℕ → ℝ} {n : ℕ} (hn : 0 < n) {g : GOp} {q : String}
    (hg : g ∈ c.ops) (hsh : sharedParam c = false) (hq : g.param = some q) {s : ℚ} (hs : sigma c g q = .ok s)
    (hmem : q ∈ p.params) :
    μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q =
      (modelAt c p μ y n).κ (p.params.idxOf q) * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) := by
  unfold sigma at hs
  split at hs
  · rename_i sv fa hsv hfa
    cases hs
    have hga : gauge c g q = .ok (c.lp.at sv + fa) := by
      simp [gauge, hsv, hfa, bind, Except.bind, pure, Except.pure]
    have hfind := find?_param (by simpa [sharedParam] using hsh) hg hq
    obtain ⟨f, hf, hfa'⟩ := gaugeForm_gauge hfind hga
    have hgo : gaugeOf c p (p.params.idxOf q) = f := by
      simp [gaugeOf, List.getElem?_idxOf hmem, hf]
    have hfm : factorMove c y g = factorAt c y g - fa := by simp [factorMove, hfa, Except.toOption]
    have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
    unfold modelAt Model.scaleκ Model.rescale gaugeGain
    simp only
    rw [hgo, max_eq_left (Nat.one_le_iff_ne_zero.2 hn.ne'), mul_comm _ (μ.κ _), mul_assoc, ← Real.rpow_add hn', hfm]
    congr 2
    push_cast at hfa' ⊢
    rw [gaugeForm_eval hfind hf y]
    linarith
  · cases hs
  · cases hs

/-! ### The op's environment -/

section Env

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (g : GOp) (t : Valued)

theorem envOf_ext_width {l : Nat} (h : axAt c g t l = some Ax.width) : (envOf c p μ y W g t).ext l = n := by
  simp [envOf, h]

theorem envOf_ext_unit {l : Nat} (h : axAt c g t l = some Ax.unit) : (envOf c p μ y W g t).ext l = 1 := by
  simp [envOf, h]

theorem envOf_ext_fixed {l : Nat} (h : axAt c g t l = some Ax.fixed) (hr : rootFixed c g t = false) :
    (envOf c p μ y W g t).ext l = (featureOf c μ g).dim := by
  simp [envOf, h, hr]

theorem envOf_ext_fixed_root {l : Nat} (h : axAt c g t l = some Ax.fixed) (hr : rootFixed c g t = true) :
    (envOf c p μ y W g t).ext l = μ.dOut := by
  simp [envOf, h, hr]

end Env

theorem ofRat_real (q : ℚ) : (Term.ofRat q : ℝ) = q := by
  rw [Rat.cast_def]
  unfold Term.ofRat
  simp only [Ops.ofNat_real]
  split_ifs with h
  · have : (q.num.natAbs : ℝ) = -(q.num : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs, abs_of_neg (by exact_mod_cast h)]
    rw [this]
    ring
  · have : (q.num.natAbs : ℝ) = (q.num : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs, abs_of_nonneg (by exact_mod_cast not_lt.1 h)]
    rw [this]

/-! ### The node invariant -/

section Inv

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (g : GOp) (t : Valued)

/-- What node `k`'s class says of its value at `y`: a row or constant is n to its exponent (less its move) times its
    `Expr` in the program at `modelAt`; the fixed input keeps its coordinates; the readout is that power times its base constant
    times the mean over the width of its rows times its `Expr`. -/
def FInv (k : Nat) : Cls → Prop
  | .row w e x => oneOf (axAt c g t) .width (t.labelsOf k) = some w ∧ ∀ (cc : Coord) (h : cc w < n),
      t.v (envOf c p μ y W g t) k cc =
        (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W e ⟨cc w, h⟩
  | .scal e x => units (axAt c g t) (t.labelsOf k) = true ∧ ∀ (cc : Coord) (i : Fin n),
      t.v (envOf c p μ y W g t) k cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W e i
  | .band o es x => oneOf (axAt c g t) .band (t.labelsOf k) = some o ∧ es.size = countOf t o ∧
      ∀ (cc : Coord), cc o < es.size → ∀ i : Fin n,
        t.v (envOf c p μ y W g t) k cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t k) *
          p.ev p.zeroVec (modelAt c p μ y n) W (es.getD (cc o) (.lit 0)) i
  | .rows o w es x => bandRow (axAt c g t) (t.labelsOf k) = some (o, w) ∧ es.size = countOf t o ∧
      ∀ (cc : Coord) (h : cc w < n), cc o < es.size →
        t.v (envOf c p μ y W g t) k cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t k) *
          p.ev p.zeroVec (modelAt c p μ y n) W (es.getD (cc o) (.lit 0)) ⟨cc w, h⟩
  | .param => (∃ ls, t.nd k = .leaf ls) ∧ t.val k = .param
  | .sel f => oneOf (axAt c g t) .fixed (t.labelsOf k) = some f ∧ (∃ i ls, t.nd k = .input i ls) ∧
      ∀ cc, t.v (envOf c p μ y W g t) k cc = (featureOf c μ g).value (cc f)
  | .ro o kk e x => oneOf (axAt c g t) .fixed (t.labelsOf k) = some o ∧ ∀ (cc : Coord) (h : cc o < μ.dOut),
      t.v (envOf c p μ y W g t) k cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t k) *
        ((modelAt c p μ y n).κ kk * ((∑ j, p.readRows p.zeroVec μ W ⟨cc o, h⟩ j * p.ev p.zeroVec (modelAt c p μ y n) W e j) / n))

/-- What the node lemmas assume of the op: a positive width, a well-formed program, a term in the value semantics
    whose op is the certificate's, with distinct parameters and a move its weights carry. -/
structure Setup (n : ℕ) (D : String) : Prop where
  pos : 0 < n
  wf : p.Wf
  mem : g ∈ c.ops
  sh : sharedParam c = false
  wd : widthAxis c = some D
  ev : t.evaluable
  move : factorMove c y g = 0 ∨ (weights t).isSome

/-- The forward rows the node lemmas read: each a produced tensor's row in the program. -/
def FwOk (fw : Wires) : Prop :=
  ∀ u port, fw.lookup u = some port → produced c u = true ∧ (wires c p false).lookup u = some port ∧
    (∀ es, port = .band es → es.all Expr.scalar = true) ∧
    ∀ e, port = .row e → ∀ i, p.val p.zeroVec (modelAt c p μ y n) W u false i = p.ev p.zeroVec (modelAt c p μ y n) W e i

/-- A contraction of row `a` (width `w`): with a Gaussian matrix leaf `lf` (packed labels `[b, w]`) over `w` alone, a G-var
    (`b` the node's width) or the readout (`b` its fixed label). -/
def EinW (ls args : List Nat) (a w : Nat) : Prop :=
  ∃ lf b q, (args = [a, lf] ∨ args = [lf, a]) ∧ (∃ ls', t.nd lf = .leaf ls') ∧ t.val lf = .param ∧
    (t.labelsOf lf).filter (axAt c g t · != some Ax.unit) = [b, w] ∧
    (∀ l ∈ t.summed ls args, l ∈ t.labelsOf a) ∧ g.param = some q ∧
    Protocol.str g.fields "law" "-" = "gaussian" ∧
    ∃ r, oneOf (axAt c g t) r ls = some b

def Cls.lane : Cls → Option Nat
  | .row w .. | .band w .. => some w
  | _ => none

/-- What the backward sweep reads of node `k`'s forward compile, its operands' classes `cls`: a contraction's shape;
    a reduction's kind (no max) and labels (a row's width and units, units, or a band of rows' band and units). A
    row contracted with a block of square matrices has a band of rows as output. -/
def Wit (cls : Nat → Cls) (k : Nat) : Prop :=
  (∀ ls args, t.nd k = .ein ls args → ∀ a ∈ args, ∀ w, (cls a).lane = some w →
    EinW c g t ls args a w ∨ ∃ o b, bandRow (axAt c g t) ls = some (o, b)) ∧
  (∀ ls over a b, t.nd k = .red ls over a b → t.val k ≠ .how .max ∧
    (∀ w e x, cls a = .row w e x → w ∈ over ∧ units (axAt c g t) (over.erase w) = true) ∧
    (∀ e x, cls a = .scal e x → units (axAt c g t) over = true) ∧
    (∀ o w es x, cls a = .rows o w es x → o ∈ over ∧ units (axAt c g t) (over.erase o) = true))

variable {c p μ y W g t}

theorem axAt_eq {D : String} (hD : widthAxis c = some D) : axAt c g t = axOf c g D t := by
  simp [axAt, hD]

theorem inLabels_eq (ht : t.evaluable) {k i : Nat} {ls : List Nat} (hk : k < t.term.nodes.size)
    (h : t.nd k = .input i ls) : inLabels t i = ls := by
  unfold inLabels
  have hk' : (match t.nd k with
      | .input j ls => if j = i then some ls else none
      | _ => none) = some ls := by simp [h]
  cases hf : (List.range t.term.nodes.size).findSome? (fun m => match t.nd m with
      | .input j ls => if j = i then some ls else none
      | _ => none) with
  | none =>
    rw [List.findSome?_eq_none_iff.1 hf k (List.mem_range.2 hk)] at hk'
    cases hk'
  | some ls' =>
    obtain ⟨m, hm, hfm⟩ := List.exists_of_findSome?_eq_some hf
    split at hfm
    · rename_i j ls'' hnd
      split_ifs at hfm with hj
      cases hfm
      subst hj
      obtain rfl := t.evaluable_inputsOnce ht m (List.mem_range.1 hm) k hk j ls' ls hnd h
      simpa [Option.getD] using (Term.Node.input.inj (hnd.symm.trans h)).2
    · cases hfm

theorem prodList_pair (u v : ℝ) : prodList [u, v] = u * v := by simp [prodList]

theorem v_leaf {env : Env ℝ} (ht : t.evaluable) {k : Nat} (hk : k < t.term.nodes.size) {ls : List Nat}
    (hnd : t.nd k = .leaf ls) (hv : t.val k = .param ∨ t.val k = .factor) (cc : Coord) :
    t.v env k cc = env.leaf k (ls.map cc) := by
  rw [t.v_fix ht env hk]
  unfold Valued.step
  rw [hnd]
  rcases hv with hv | hv <;> simp [hv]

theorem v_lit {env : Env ℝ} (ht : t.evaluable) {k : Nat} (hk : k < t.term.nodes.size) {ls : List Nat}
    (hnd : t.nd k = .leaf ls) {q : ℚ} (hv : t.val k = .lit q) (cc : Coord) : t.v env k cc = q := by
  rw [t.v_fix ht env hk]
  unfold Valued.step
  rw [hnd]
  simp only [hv]
  exact ofRat_real q

theorem param_ok {C : Ctx} {q : String} (h : C.param = .ok q) : C.g.param = some q := by
  unfold Ctx.param at h
  cases hq : C.g.param <;> simp_all [Option.elim, throw, throwThe, MonadExceptOf.throw, pure, Except.pure]

theorem shaped_ok {C : Ctx} {ls : List Nat} {w : Option Nat} {e : Expr} {x : ℚ} {cl : Cls}
    (h : C.shaped ls w e x = .ok cl) :
    (∃ v, w = some v ∧ oneOf C.ax .width ls = some v ∧ cl = .row v e x) ∨
      (w = none ∧ units C.ax ls = true ∧ cl = .scal e x) := by
  unfold Ctx.shaped at h
  cases w with
  | some v =>
    dsimp only at h
    by_cases hw : (oneOf C.ax .width ls == some v) = true
    · rw [if_pos hw] at h
      exact Or.inl ⟨v, rfl, by simpa using hw, ((pure_ok_iff _ _).1 h).symm⟩
    · rw [if_neg hw] at h
      refuse h
  | none =>
    by_cases hu : units C.ax ls = true
    · rw [if_pos hu] at h
      exact Or.inr ⟨rfl, hu, ((pure_ok_iff _ _).1 h).symm⟩
    · rw [if_neg hu] at h
      refuse h

variable {D : String}

theorem labelsOf_input {k i : Nat} {ls : List Nat} (h : t.nd k = .input i ls) : t.labelsOf k = ls := by
  simp [Valued.labelsOf, h, Term.Node.labels]

theorem source_external {u : String} (h : source c g = some u) : produced c u = false := by
  simpa using List.find?_some (show g.ins.find? (!produced c ·) = some u from h)

theorem Expr.scalar_eval {e : Expr} (he : e.scalar = true) (i j : Fin n) :
    p.ev p.zeroVec μ W e i = p.ev p.zeroVec μ W e j := by
  induction e <;> simp only [Expr.scalar, Expr.fold, Expr.scalarStep, Bool.and_eq_true] at he
  all_goals try contradiction
  all_goals try rfl
  case act k a ih => exact congrArg k.fn (ih he.1)
  case map f a ih => exact congrArg f.fn (ih he.1)
  case vjp k d a ih₁ ih₂ => exact congrArg₂ k.vjp (ih₁ he.1) (ih₂ he.2)
  case add a b ih₁ ih₂ => rw [Prog.ev_add, Prog.ev_add, ih₁ he.1, ih₂ he.2]
  case mul a b ih₁ ih₂ => rw [Prog.ev_mul, Prog.ev_mul, ih₁ he.1, ih₂ he.2]

theorem bandValue_eq {es : Array Expr} (h : es.all Expr.scalar = true) {r : Nat} (hr : r < es.size) (i : Fin n) :
    bandValue c p μ y W es r = p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) i := by
  unfold bandValue coord
  rw [dif_pos (show 0 < n from Nat.zero_lt_of_lt i.isLt)]
  apply Expr.scalar_eval
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hr]
  exact Array.all_eq_true.1 h r hr

theorem inv_input (S : Setup c p y g t n D) {fw : Wires} (hfw : FwOk c p μ y W fw)
    {pre : Array Cls} {k i : Nat} {ls : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .input i ls)
    {cl : Cls} (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : FInv c p μ y W g t k cl := by
  have hδ := move_input S.ev S.move hk hnd
  have hv : ∀ cc, t.v (envOf c p μ y W g t) k cc = (envOf c p μ y W g t).input i (ls.map cc) := fun cc => by
    rw [t.v_fix S.ev _ hk]
    unfold Valued.step
    rw [hnd]
  have hls := labelsOf_input hnd
  have hin := inLabels_eq S.ev hk hnd
  unfold Ctx.node at h
  simp only [Ctx.read_eq, ctxOf, hnd, ← axAt_eq S.wd, Thunk.get] at h
  cases hu : g.ins[i]? with
  | none => simp [hu] at h
  | some u =>
    simp only [hu] at h
    rcases he : fw.lookup u with _ | (e | es | es)
    · cases hf : oneOf (axAt c g t) .fixed (t.labelsOf k) with
      | none => cases hw : oneOf (axAt c g t) .width (t.labelsOf k) <;> simp [he, hw, hf] at h
      | some f =>
        simp only [he, hf] at h
        change (if source c g == some u then pure (.sel f) else
          throw s!"{g.out}: no single external input direction" : Except Refusal Cls) = .ok cl at h
        split at h
        · rename_i hsel
          obtain rfl := ((pure_ok_iff _ _).1 h).symm
          refine ⟨hf, ⟨i, ls, hnd⟩, fun cc => ?_⟩
          have hs := beq_iff_eq.mp hsel
          rw [hv]
          simp only [envOf, hu, source_external hs, Bool.false_eq_true, ite_false, hin, featureOf, hs,
            Option.getD_some]
          rw [← hls, coordWith_map (by decide) hf]
        · refuse h
    · cases hw : oneOf (axAt c g t) .width (t.labelsOf k) with
      | none => cases hf : oneOf (axAt c g t) .fixed (t.labelsOf k) <;> simp [he, hw, hf] at h
      | some w =>
        simp only [he, hw] at h
        obtain rfl := ((pure_ok_iff _ _).1 h).symm
        obtain ⟨hprod, hp, -, hval⟩ := hfw u _ he
        refine ⟨hw, fun cc hc => ?_⟩
        rw [hv, hδ]
        simp only [envOf, hu, hprod, ite_true, hin, hp]
        rw [← hls, coordWith_map (by decide) hw, coord, dif_pos hc, hval e rfl]
        simp
    · simp only [he] at h
      split at h
      next o ho =>
        split at h
        next hs =>
          obtain rfl := ((pure_ok_iff _ _).1 h).symm
          obtain ⟨hp, hw, hsc, -⟩ := hfw _ _ he
          simp only [beq_iff_eq] at hs
          refine ⟨ho, hs, fun cc hc i => ?_⟩
          rw [hv, hδ]
          simp only [envOf, hu, hp, ite_true, hin, hw]
          rw [← hls, coordWith_map (by decide) ho, bandValue_eq (hsc _ rfl) hc i]
          simp
        · refuse h
      · refuse h
    · simp only [he] at h
      split at h
      next o w hb =>
        split at h
        next hs =>
          obtain rfl := ((pure_ok_iff _ _).1 h).symm
          obtain ⟨hp, hw, -, -⟩ := hfw _ _ he
          simp only [beq_iff_eq] at hs
          refine ⟨hb, hs, fun cc hc hr => ?_⟩
          rw [hv, hδ]
          simp only [envOf, hu, hp, ite_true, hin, hw]
          rw [← hls, coordWith_band hb, coordWith_width hb, rowsValue, dif_pos hc]
          simp
        · refuse h
      · refuse h


/-! ### Parameter leaves -/

theorem nonunits_map (ax : Nat → Option Ax) (ls : List Nat) (cc : Coord) :
    ((ls.zip (ls.map cc)).filter (fun x => ax x.1 != some Ax.unit)).map (fun x => (ax x.1, x.2)) =
      (ls.filter (ax · != some Ax.unit)).map fun l => (ax l, cc l) := by
  rw [zip_map_self, List.filter_map, List.map_map]
  rfl

theorem filter_oneOf {ax : Nat → Option Ax} {r : Ax} {ls : List Nat} {v : Nat} (h : oneOf ax r ls = some v) :
    ls.filter (ax · != some Ax.unit) = [v] := by
  unfold oneOf at h
  split at h
  · rename_i w hw
    split_ifs at h
    cases h
    exact hw
  · cases h

theorem filter_units {ax : Nat → Option Ax} {ls : List Nat} (h : units ax ls = true) :
    ls.filter (ax · != some Ax.unit) = [] := by
  rw [List.filter_eq_nil_iff]
  intro l hl
  simp [units_mem h hl]

/-- A parameter leaf's value: zero, its base constant times n^σ, or that times its vector at the leaf's row. -/
theorem paramAt_leaf {q : String} (hq : g.param = some q) {ls : List Nat} (cc : Coord) :
    paramAt c p μ y W g t ls (ls.map cc) =
      match Protocol.str g.fields "law" "-", (ls.filter (axAt c g t · != some Ax.unit)).map
          fun l => (axAt c g t l, cc l) with
      | "const", _ => μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q
      | "gaussian", [_, _, _] => match blockFans (axAt c g t) ls with
        | some (o, b, a) => μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q *
            p.blockAt μ W q (coordOf ls (ls.map cc) o) (coordOf ls (ls.map cc) b) (coordOf ls (ls.map cc) a)
        | none => 0
      | "gaussian", [(some Ax.width, i)] =>
        μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q * coord (p.vector p.zeroVec μ W q) i
      | "gaussian", [(some Ax.width, i), (some Ax.fixed, j)] =>
        μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q *
          (featureOf c μ g).row (μ.table q i) (coord (p.vector p.zeroVec μ W q) i) j
      | "gaussian", [(some Ax.band, r), (some Ax.width, i)]
      | "gaussian", [(some Ax.width, i), (some Ax.band, r)] =>
        μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q * coord (p.column μ W q r) i
      | "gaussian", [(some Ax.width, i), (some Ax.width, j)] =>
        μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q * if h : i < n ∧ j < n then p.square μ W q ⟨i, h.1⟩ ⟨j, h.2⟩ else 0
      | "gaussian", [(some Ax.fixed, r), (some Ax.width, j)] =>
        μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q *
          if h : r < μ.dOut ∧ j < n then p.readRows p.zeroVec μ W ⟨r, h.1⟩ ⟨j, h.2⟩ else 0
      | _, _ => 0 := by
  unfold paramAt
  rw [hq, Option.getD_some, ← nonunits_map]
  rfl

/-- The exponent-0 rows the move keeps: the program reads a vector at `modelAt` as at `μ`. -/
theorem Prog.ev_col {j : Nat} (hj : j < p.vecs.length) (kk : Nat) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.mul (.c kk) (.v j)) i = (modelAt c p μ y n).κ kk * coord (p.exec p.zeroVec μ W i) j := by
  rw [evAt_mulc, evAt_v]
  congr 1
  exact Prog.exec_v_resc0 _ _ W (Prog.vecs_lt_vectors hj) i

theorem vector_eq {q : String} {j : Nat} (h : idxIn p.vecs q = .ok j) (i : Fin n) :
    p.vector p.zeroVec μ W q i = coord (p.exec p.zeroVec μ W i) j := by
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf h
  simp [Prog.vector, hmem, hidx]

theorem vecs_lt {q : String} {j : Nat} (h : idxIn p.vecs q = .ok j) : j < p.vecs.length :=
  (List.getElem?_eq_some_iff.1 (idxIn_ok h).1).1

/-- The check's vector lookup: the vector's index, and the program starts it at zero as the op's law says. -/
theorem lookup_vec {q out : String} {z : Bool} {j : Nat} (h : (Entries.lookup p).vec q out z = .ok j) :
    idxIn p.vecs q = .ok j ∧ p.zvecs.contains q = z := by
  simp only [Entries.lookup] at h
  split_ifs at h with hz
  exact ⟨h, by simpa using hz⟩

theorem zeroVec_idx {q : String} {j : Nat} (h : idxIn p.vecs q = .ok j) : p.zeroVec j = p.zvecs.contains q := by
  simp [Prog.zeroVec, (idxIn_ok h).1]

theorem inv_leafParam (S : Setup c p y g t n D) {k : Nat} {ls : List Nat} (hk : k < t.term.nodes.size)
    (hnd : t.nd k = .leaf ls) (hv : t.val k = .param) {cl : Cls}
    (h : (ctxOf c g t D).leafParam (Entries.lookup p) ls = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hδ := (move_leaf S.ev S.move hk hnd).1 hv
  have hval : ∀ cc, t.v (envOf c p μ y W g t) k cc = paramAt c p μ y W g t ls (ls.map cc) := fun cc => by
    rw [v_leaf S.ev hk hnd (Or.inl hv)]
    simp [envOf, hv, hls]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  unfold Ctx.leafParam at h
  simp only [ctxOf, liftE_except, ← axAt_eq S.wd, Ctx.law] at h
  rw [Time.bind_ok] at h
  obtain ⟨q, hq, h⟩ := h
  have hq' : g.param = some q := param_ok hq
  split_ifs at h with hsh hz hw hc hgs hnone
  · -- zero, a width vector: the column of its zero stage
    simp only [beq_iff_eq] at hz
    obtain ⟨v, hv1⟩ := Option.isSome_iff_exists.1 hw
    rw [hv1] at h
    rw [Time.bind_ok] at h
    obtain ⟨kk, -, h⟩ := h
    rw [Time.bind_ok] at h
    obtain ⟨jv, hjv, h⟩ := h
    obtain ⟨hjv, hzq⟩ := lookup_vec hjv
    have hzj : p.zeroVec jv = true := (zeroVec_idx hjv).trans hzq
    have h0 : ∀ i : Fin n, coord (p.exec p.zeroVec (modelAt c p μ y n) W i) jv = 0 := fun i =>
      Prog.exec_zero p (modelAt c p μ y n) W ((p.zeroVec_lt hzj).trans_le (Nat.le_add_right _ _)) hzj i
    rcases shaped_ok h with ⟨v', hvv, -, rfl⟩ | ⟨h', -, -⟩
    · obtain rfl := Option.some.inj hvv
      refine ⟨by rwa [hls], fun cc hc' => ?_⟩
      rw [hval, paramAt_leaf hq', filter_oneOf hv1, hz]
      simp [evAt_mulc, evAt_v, h0]
    · cases h'
  · -- zero, a constant
    simp only [beq_iff_eq] at hz
    rcases shaped_ok h with ⟨v, hv, -, rfl⟩ | ⟨-, hu, rfl⟩
    · simp [hv] at hw
    · refine ⟨by rwa [hls], fun cc i => ?_⟩
      rw [hval, paramAt_leaf hq', filter_units hu, hz]
      simp [evAt_lit]
  · -- const
    simp only [beq_iff_eq] at hc
    rw [Time.bind_ok] at h
    obtain ⟨kk, hkk, h⟩ := h
    rw [Time.bind_ok] at h
    obtain ⟨s, hs, h⟩ := h
    obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
    have hsc := param_scale S.pos S.mem S.sh hq' hs hmem (μ := μ) (y := y)
    rw [hidx] at hsc
    rcases shaped_ok h with ⟨v, -, hv1, rfl⟩ | ⟨-, hu, rfl⟩
    · refine ⟨by rwa [hls], fun cc hc' => ?_⟩
      rw [hval, paramAt_leaf hq', hc, hidx, hsc, hδ]
      simp [evAt_c, mul_comm]
    · refine ⟨by rwa [hls], fun cc i => ?_⟩
      rw [hval, paramAt_leaf hq', hc, hidx, hsc, hδ]
      simp [evAt_c, mul_comm]
  · -- gaussian
    simp only [Bool.and_eq_true, beq_iff_eq] at hgs
    obtain ⟨v, hv1⟩ := Option.isSome_iff_exists.1 (by simpa using hgs.2)
    rw [hv1] at h
    rw [Time.bind_ok] at h
    obtain ⟨kk, hkk, h⟩ := h
    rw [Time.bind_ok] at h
    obtain ⟨jv, hjv, h⟩ := h
    obtain ⟨hjv, -⟩ := lookup_vec hjv
    rw [Time.bind_ok] at h
    obtain ⟨s, hs, h⟩ := h
    obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
    have hsc := param_scale S.pos S.mem S.sh hq' hs hmem (μ := μ) (y := y)
    rw [hidx] at hsc
    rcases shaped_ok h with ⟨v', hvv, hv2, rfl⟩ | ⟨h', -, -⟩
    · obtain rfl := Option.some.inj hvv
      refine ⟨by rwa [hls], fun cc hc' => ?_⟩
      rw [hval, paramAt_leaf hq', filter_oneOf hv1]
      simp only [List.map_cons, List.map_nil, (oneOf_mem hv1).2.1, hgs.1]
      rw [hidx, hsc, hδ, Prog.ev_col (vecs_lt hjv), coord, dif_pos hc', vector_eq hjv]
      ring
    · cases h'
  all_goals first
    | refuse h
    | (simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
       subst h
       exact ⟨⟨ls, hnd⟩, hv⟩)
    | simp [bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

theorem inv_leaf (S : Setup c p y g t n D) {fw : Wires} {pre : Array Cls} {k : Nat} {ls : List Nat}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .leaf ls) {cl : Cls}
    (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨-, hδf, hδl⟩ := move_leaf S.ev S.move hk hnd
  unfold Ctx.node at h
  simp only [ctxOf, hnd, liftE_except, hls] at h
  split at h
  · rename_i q hv
    rcases shaped_ok h with ⟨v, hv', -, -⟩ | ⟨-, hu, rfl⟩
    · cases hv'
    · refine ⟨by rw [hls, axAt_eq S.wd]; exact hu, fun cc i => ?_⟩
      rw [v_lit S.ev hk hnd hv, hδl q hv, evAt_lit]
      simp
  · rename_i hv
    rw [Time.bind_ok] at h
    obtain ⟨x, hx, h⟩ := h
    rcases shaped_ok h with ⟨v, hv', -, -⟩ | ⟨-, hu, rfl⟩
    · cases hv'
    · refine ⟨by rw [hls, axAt_eq S.wd]; exact hu, fun cc i => ?_⟩
      rw [v_leaf S.ev hk hnd (Or.inr hv), hδf hv, evAt_lit]
      simp only [envOf, hv, Rat.cast_one, mul_one]
      congr 1
      simp [factorMove, hx, Except.toOption]
  · rename_i hv
    exact inv_leafParam S hk hnd hv h
  · refuse h

theorem inv_stop (S : Setup c p y g t n D) {fw : Wires} {pre : Array Cls} {k a : Nat}
    {ls : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .stop ls a)
    (ha : FInv c p μ y W g t a (pre.getD a default)) {cl : Cls}
    (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hδ := move_one S.ev S.move hk (Or.inl ⟨ls, hnd⟩)
  have hv : t.v (envOf c p μ y W g t) k = t.v (envOf c p μ y W g t) a := by
    rw [t.v_fix S.ev _ hk]
    unfold Valued.step
    rw [hnd]
  unfold Ctx.node at h
  simp only [ctxOf, hnd, liftE_except, hls] at h
  split at h
  · rename_i w e x hcl
    rw [hcl] at ha
    rcases shaped_ok h with ⟨v, hvv, hv1, rfl⟩ | ⟨h', -, -⟩
    · obtain rfl := Option.some.inj hvv
      exact ⟨by rw [hls, axAt_eq S.wd]; exact hv1, fun cc hc => by rw [hv, ha.2 cc hc, hδ]⟩
    · cases h'
  · rename_i e x hcl
    rw [hcl] at ha
    rcases shaped_ok h with ⟨v, hvv, -, -⟩ | ⟨-, hu, rfl⟩
    · cases hvv
    · exact ⟨by rw [hls, axAt_eq S.wd]; exact hu, fun cc i => by rw [hv, ha.2 cc i, hδ]⟩
  · refuse h

/-! ### Contractions -/

theorem gvar_alg (hn : 0 < n) (x s δa Δ K : ℝ) (E Wt : Fin n → ℝ) :
    ∑ j, (n : ℝ) ^ (x - δa) * E j * (K * (n : ℝ) ^ (s - Δ) * Wt j) =
      (n : ℝ) ^ ((x + s + 1 / 2) - (δa + Δ)) * ((∑ j, Wt j * E j) * (K * (1 / Real.sqrt n))) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h1 : (n : ℝ) ^ ((x + s + 1 / 2) - (δa + Δ)) = (n : ℝ) ^ (x - δa) * (n : ℝ) ^ (s - Δ) * Real.sqrt n := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_add hn', ← Real.rpow_add hn']
    ring_nf
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 hn').ne'
  rw [h1, Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  field_simp

theorem rpow_pair (hn : 0 < n) (x y a b : ℝ) :
    (n : ℝ) ^ (x - a) * (n : ℝ) ^ (y - b) = (n : ℝ) ^ ((x + y) - (a + b)) := by
  rw [← Real.rpow_add (Nat.cast_pos.2 hn)]
  ring_nf

theorem ro_alg (hn : 0 < n) (x s δa Δ K : ℝ) (E R : Fin n → ℝ) :
    ∑ j, (n : ℝ) ^ (x - δa) * E j * (K * (n : ℝ) ^ (s - Δ) * R j) =
      (n : ℝ) ^ ((x + s + 1) - (δa + Δ)) * (K * ((∑ j, R j * E j) / n)) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h1 : (n : ℝ) ^ ((x + s + 1) - (δa + Δ)) = (n : ℝ) ^ (x - δa) * (n : ℝ) ^ (s - Δ) * n := by
    rw [← Real.rpow_add hn', ← Real.rpow_add_one hn'.ne']
    congr 1
    ring
  rw [h1, Finset.sum_div, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  field_simp

/-- A two-operand contraction over one label `w` of extent `N'`. -/
theorem v_ein_pair (S : Setup c p y g t n D) {k a lf w N' : Nat} {ls args : List Nat}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hsum : t.summed ls args = [w]) (hext : (envOf c p μ y W g t).ext w = N') (cc : Coord) :
    t.v (envOf c p μ y W g t) k cc = ∑ j ∈ Finset.range N',
      t.v (envOf c p μ y W g t) a (cc.set w j) * t.v (envOf c p μ y W g t) lf (cc.set w j) := by
  rw [t.v_fix S.ev _ hk]
  unfold Valued.step
  rw [hnd]
  simp only
  rw [hsum]
  rw [Term.boxSum_cons, hext]
  refine Finset.sum_congr rfl fun j _ => ?_
  rcases hargs with rfl | rfl <;> simp [prodList_pair, mul_comm]

theorem v_param {k : Nat} (S : Setup c p y g t n D) (hk : k < t.term.nodes.size)
    (h : FInv c p μ y W g t k .param) (cc : Coord) :
    t.v (envOf c p μ y W g t) k cc = paramAt c p μ y W g t (t.labelsOf k) ((t.labelsOf k).map cc) := by
  obtain ⟨⟨ls, hnd⟩, hv⟩ := h
  rw [v_leaf S.ev hk hnd (Or.inl hv)]
  simp [envOf, hv, Valued.labelsOf, hnd, Term.Node.labels]

/-- Summing over the entire input bundle, in the canonical layout. The fixed digits have
    extent one and neither factor depends on their coordinates. -/
theorem v_ein_bundle (S : Setup c p y g t n D) {k a lf w b : Nat} {ls args : List Nat} {e : Expr} {x : ℚ}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hlfk : lf < k) (ha : FInv c p μ y W g t a (.row w e x)) (hlf : FInv c p μ y W g t lf .param)
    (hs : oneOf (axAt c g t) .width (t.summed ls args) = some w)
    (hm : (t.labelsOf lf).filter (axAt c g t · != some Ax.unit) = [b, w])
    {q : String} (hq : g.param = some q) (hb : b ∈ ls) (cc : Coord) :
    t.v (envOf c p μ y W g t) k cc = ∑ j ∈ Finset.range n,
      t.v (envOf c p μ y W g t) a (cc.set w j) * t.v (envOf c p μ y W g t) lf (cc.set w j) := by
  obtain ⟨hw, hax, hu⟩ := oneOf_mem hs
  have hbw : b ≠ w := fun h => (t.mem_summed.mp hw).2 (h ▸ hb)
  have hn : (t.summed ls args).Nodup := (Term.nodup_eraseDups _).filter _
  rw [t.v_fix S.ev _ hk]
  unfold Valued.step
  rw [hnd, ← Fin.sum_univ_eq_sum_range]
  refine boxSum_row _ hn hw (envOf_ext_width c p μ y W g t hax)
    (fun l hl hne => envOf_ext_unit _ _ _ _ _ _ _ (Classical.byContradiction fun h => hne (hu l hl h)))
    (P := fun z => z b = cc b) ?_ ?_ cc rfl
  · intro z hz hj
    have hr : t.v (envOf c p μ y W g t) a z = t.v (envOf c p μ y W g t) a (cc.set w (z w)) := by
      rw [ha.2 _ hj, ha.2 _ (by simpa using hj)]
      simp
    have hp : t.v (envOf c p μ y W g t) lf z = t.v (envOf c p μ y W g t) lf (cc.set w (z w)) := by
      rw [v_param S (hlfk.trans hk) hlf, v_param S (hlfk.trans hk) hlf, paramAt_leaf hq, paramAt_leaf hq, hm]
      simp only [List.map_cons, List.map_nil, Term.Coord.set_ne _ _ hbw, Term.Coord.set_same, hz]
    rcases hargs with rfl | rfl <;> simp only [List.map_cons, List.map_nil, prodList_pair, hr, hp, mul_comm]
  · intro z l j hl hz
    rw [Term.Coord.set_ne _ _ (fun h : b = l => (t.mem_summed.mp hl).2 (h ▸ hb)), hz]

theorem envOf_ext_band {o : Nat} (ho : axAt c g t o = some Ax.band) :
    (envOf c p μ y W g t).ext o = countOf t o := by simp [envOf, ho]

/-- The block occupies distinct initial-vector slots under its own parameter;
    none of these slots reads a zero-start vector. -/
theorem lookup_block {q out : String} {d j : Nat} (h : (Entries.lookup p).block q out d = .ok j) :
    j = p.vecs.idxOf q ∧ ∀ r < d, p.vecs[j + r]? = some q ∧ p.zeroVec (j + r) = false := by
  simp only [Entries.lookup, blockReader, firstSlot_eq, members_fun] at h
  split at h
  next i hi =>
    split at h
    next hc =>
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, List.mem_range,
        List.getElem?_toArray, beq_iff_eq] at hc
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      rw [List.idxOf?, List.findIdx?_eq_some_iff_findIdx_eq] at hi
      refine ⟨hi.2.symm, fun r hr => ?_⟩
      have hs := hc.2 r hr
      exact ⟨hs, by simpa [Prog.zeroVec, hs] using hc.1⟩
    · refuse h
  · refuse h

theorem ev_column {q out : String} {d j : Nat} (h : (Entries.lookup p).block q out d = .ok j)
    {r : Nat} (hr : r < d) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.v (j + r)) i = p.column μ W q r i := by
  obtain ⟨rfl, hslot⟩ := lookup_block h
  have := (List.getElem?_eq_some_iff.1 (hslot _ hr).1).1
  rw [evAt_v, Prog.column, if_pos (hslot _ hr).1]
  exact Prog.exec_v_resc0 _ _ W (by unfold Prog.vectors; omega) i

theorem mapM_idx {α β : Type} {xs : List α} {ys : List β} {f : α → Except Refusal β}
    (h : xs.mapM f = .ok ys) : ys.length = xs.length ∧
      ∀ (j : Nat) x, xs[j]? = some x → ∃ y, ys[j]? = some y ∧ f x = .ok y := by
  induction xs generalizing ys with
  | nil =>
    simp only [List.mapM_nil, pure_ok_iff] at h
    subst ys
    simp
  | cons a xs ih =>
    rw [List.mapM_cons, Time.bind_ok] at h
    obtain ⟨b, hb, h⟩ := h
    rw [Time.bind_ok] at h
    obtain ⟨bs, hs, h⟩ := h
    obtain rfl := ((pure_ok_iff _ _).1 h).symm
    obtain ⟨hl, hi⟩ := ih hs
    refine ⟨by simp [hl], ?_⟩
    rintro (_|j) x hx
    · simp at hx
      exact ⟨b, rfl, hx ▸ hb⟩
    · exact hi j x hx

/-- Each slot is the empirical moment of the corresponding Gaussian row and the operand.
    The same identity computes the cotangent sent by a contraction over the finite axis. -/
theorem analyse_eq {q out : String} {d j k : Nat} {e : Expr} {es : Array Expr} (hwf : p.Wf)
    (hj : (Entries.lookup p).block q out d = .ok j)
    (h : Ctx.analyse (Entries.lookup p) d j k e = .ok es) :
    es.size = d ∧ ∀ r < d, ∀ i : Fin n,
      p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) i =
        (modelAt c p μ y n).κ k * ((∑ z, p.column μ W q r z * p.ev p.zeroVec (modelAt c p μ y n) W e z) / n) := by
  unfold Ctx.analyse at h
  rw [Time.bind_ok] at h
  obtain ⟨xs, hxs, h⟩ := h
  obtain rfl := ((pure_ok_iff _ _).1 h).symm
  obtain ⟨hl, hi⟩ := mapM_idx hxs
  refine ⟨by simpa using hl, fun r hr i => ?_⟩
  obtain ⟨x, hx, h⟩ := hi r r (by simp [hr])
  rw [Time.bind_ok] at h
  obtain ⟨b, hb, hx'⟩ := h
  obtain rfl := ((pure_ok_iff _ _).1 hx').symm
  have hins := (idxIn_ok hb).1
  obtain ⟨ins, hins', hbe, -⟩ := hwf.instr b (List.getElem?_eq_some_iff.1 hins).1
  obtain rfl := Option.some.inj (hins'.symm.trans hins)
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, hx, Option.getD_some, evAt_mulc,
    Prog.ev_mom p (modelAt c p μ y n) W hwf hins hbe]
  simp only [evAt_mul, ev_column (μ := μ) (W := W) (c := c) (y := y) hj hr]

theorem list_sum_range (N : Nat) (f : Nat → ℝ) : ((List.range N).map f).sum = ∑ k ∈ Finset.range N, f k := by
  induction N with
  | zero => simp
  | succ N ih => simp [List.range_succ, Finset.sum_range_succ, ih]

/-- A contraction over a finite feature label uses the transpose of the same block. -/
theorem synthesise_eq {q out : String} {j : Nat} {es : Array Expr}
    (hj : (Entries.lookup p).block q out es.size = .ok j) (k : Nat) (i : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (Ctx.synthesise j k es) i =
      (modelAt c p μ y n).κ k * ∑ r : Fin es.size,
        p.column μ W q r i * p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) i := by
  unfold Ctx.synthesise
  rw [evAt_mulc]
  congr 1
  have aux : ∀ l : List (Fin es.size),
      p.ev p.zeroVec (modelAt c p μ y n) W (l.foldr
        (fun r acc => .add (.mul (.v (j + r.val)) es[r]) acc) (.lit 0)) i =
      (l.map fun (r : Fin es.size) =>
        p.column μ W q r i * p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) i).sum := by
    intro l
    induction l with
    | nil => simp [evAt_lit]
    | cons r rs ih =>
      rw [List.foldr_cons, evAt_add, evAt_mul, ev_column hj r.isLt, ih]
      simp [Array.getD_eq_getD_getElem?]
  rw [aux, Fin.sum_univ_def]

/-! ### Bands of rows -/

theorem lookup_mats {q : String} {d mt : Nat} (h : (Entries.lookup p).mats q d = .ok mt) :
    mt = p.mats.idxOf q ∧ ∀ r < d, p.mats[mt + r]? = some q := by
  simp only [Entries.lookup, matsReader, firstSlot_eq] at h
  split at h
  next i hi =>
    split at h
    next hc =>
      simp only [List.all_eq_true, List.mem_range, List.getElem?_toArray, beq_iff_eq] at hc
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      rw [List.idxOf?, List.findIdx?_eq_some_iff_findIdx_eq] at hi
      exact ⟨hi.2.symm, hc⟩
    · refuse h
  · refuse h

theorem blockAt_eq {q : String} {d mt r : Nat} (h : (Entries.lookup p).mats q d = .ok mt) (hr : r < d)
    (hm : mt + r < p.matrices μ) (i j : Fin n) : p.blockAt μ W q r i j = W (⟨mt + r, hm⟩, i, j) := by
  obtain ⟨rfl, hs⟩ := lookup_mats h
  rw [Prog.blockAt, dif_pos ⟨i.2, j.2, hm, hs r hr⟩]

/-- A block of square matrices' entry: its base constant times n^σ times its block's draw. -/
theorem paramAt_block {q : String} (hq : g.param = some q) (hlaw : Protocol.str g.fields "law" "-" = "gaussian")
    {ls : List Nat} {o b a : Nat} (hf : blockFans (axAt c g t) ls = some (o, b, a)) (cc : Coord) :
    paramAt c p μ y W g t ls (ls.map cc) =
      μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q * p.blockAt μ W q (cc o) (cc b) (cc a) := by
  obtain ⟨hl, -⟩ := blockFans_spec hf
  obtain ⟨ho, hb, ha, -⟩ := blockFans_mem hf
  rw [paramAt_leaf hq, hlaw]
  rcases hl with hl | hl | hl <;> simp only [hl, List.map_cons, List.map_nil, hf, coordOf_map ho cc,
    coordOf_map hb cc, coordOf_map ha cc]

theorem emitBlocks_ok {d mt k : Nat} {tr : Bool} {f : Nat → Expr} {js : Array Nat}
    (h : Ctx.emitBlocks (Entries.lookup p) d mt k tr f = .ok js) :
    js.size = d ∧ ∀ r < d, p.instrs[js.getD r 0]? = some (Instr.mk (mt + r) tr k (f r) false) := by
  unfold Ctx.emitBlocks at h
  obtain ⟨hs, hstep⟩ := foldlM_push_ok (fun _ r => (Entries.lookup p).emit (Instr.mk (mt + r) tr k (f r) false)) 0 h
  refine ⟨hs, fun r hr => ?_⟩
  obtain ⟨-, -, -, he⟩ := hstep r hr
  exact (idxIn_ok he).1

/-- A matrix instruction's G-var: its block (transposed if `tr`) applied to its input at its base constant. -/
theorem ev_gvar (hwf : p.Wf) {j m kk : Nat} {tr : Bool} {e : Expr}
    (hj : p.instrs[j]? = some (Instr.mk m tr kk e false)) :
    ∃ hm : m < p.matrices μ, tr = decide (p.forward ≤ j) ∧ ∀ i : Fin n,
      p.ev p.zeroVec (modelAt c p μ y n) W (.g j) i = (∑ l, (if tr then W (⟨m, hm⟩, l, i) else W (⟨m, hm⟩, i, l)) *
        p.ev p.zeroVec (modelAt c p μ y n) W e l) * ((modelAt c p μ y n).κ kk * (1 / Real.sqrt n)) := by
  obtain ⟨ins, hins', hbe, htr⟩ := hwf.instr j (List.getElem?_eq_some_iff.1 hj).1
  rw [hj] at hins'
  obtain rfl := Option.some.inj hins'
  obtain ⟨htr, hmlt⟩ := htr rfl
  dsimp only at htr hmlt hbe
  have hm : m < p.matrices μ := by
    simp only [Prog.matrices, Prog.tape] at hmlt ⊢
    omega
  refine ⟨hm, htr, fun i => ?_⟩
  subst htr
  rw [Prog.ev_g (z := p.zeroVec) p (modelAt c p μ y n) W hwf hj hm hbe]
  by_cases hF : p.forward ≤ j
  · simp only [hF, decide_true, ite_true, Ops.linearT_apply, blk]
    congr 1
    exact Finset.sum_congr rfl fun l _ => mul_comm _ _
  · simp only [hF, decide_false, ite_false, Bool.false_eq_true, Ops.linear_apply, blk]

theorem block_ok {C : Ctx} {ls args : List Nat} {a lf w : Nat} {band : Bool} {q : String} {o b : Nat}
    (h : C.block ls args a lf w band = .ok (q, o, b)) :
    C.g.param = some q ∧ Protocol.str C.g.fields "law" "-" = "gaussian" ∧ (args = [a, lf] ∨ args = [lf, a]) ∧
      (∃ ls', C.t.nd lf = .leaf ls') ∧ C.t.val lf = .param ∧
      (∀ i ∈ args, ∀ l ∈ C.t.summed ls args, l ∈ C.t.labelsOf i) ∧
      blockFans C.ax (C.t.labelsOf lf) = some (o, b, w) ∧
      (band = true → bandRow C.ax (C.t.summed ls args) = some (o, w) ∧ oneOf C.ax .width ls = some b) ∧
      (band = false → oneOf C.ax .width (C.t.summed ls args) = some w ∧ bandRow C.ax ls = some (o, b)) := by
  unfold Ctx.block at h
  rw [Time.bind_ok] at h
  obtain ⟨q', hq, h⟩ := h
  by_cases h1 : (Ctx.law C != "gaussian") = true
  · rw [if_pos h1] at h
    refuse h
  rw [if_neg h1] at h
  by_cases h2 : (!(args == [a, lf] || args == [lf, a]) || !(match C.t.nd lf, C.t.val lf with
      | .leaf _, .param => true
      | _, _ => false)) = true
  · rw [if_pos h2] at h
    refuse h
  rw [if_neg h2] at h
  by_cases h3 : (!(args.all fun i => Ctx.joined (C.t.summed ls args) (C.t.labelsOf i))) = true
  · rw [if_pos h3] at h
    refuse h
  rw [if_neg h3] at h
  by_cases h4 : (!(C.t.labelsOf lf).all (fun l => (labelOf C.t.term l).sort == .feature)) = true
  · rw [if_pos h4] at h
    refuse h
  rw [if_neg h4] at h
  split at h
  next o' b' a' hf =>
    by_cases h5 : (a' != w) = true
    · rw [if_pos h5] at h
      refuse h
    rw [if_neg h5] at h
    split at h
    · refuse h
    next h6 =>
      obtain ⟨rfl, rfl, rfl⟩ : q' = q ∧ o' = o ∧ b' = b := by simpa using h
      simp only [bne_iff_ne, ne_eq, not_not] at h5
      subst h5
      simp only [Ctx.law, bne_iff_ne, ne_eq, not_not] at h1
      simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.not_eq_false, not_or, Bool.eq_false_iff, ne_eq,
        Bool.not_eq_false', beq_iff_eq] at h2
      obtain ⟨hargs, hM⟩ := h2
      simp only [Bool.not_eq_true', Bool.eq_false_iff, ne_eq, Bool.not_eq_false, Ctx.joined, List.all_eq_true,
        List.contains_iff_mem] at h3
      have hleaf : (∃ ls', C.t.nd lf = .leaf ls') ∧ C.t.val lf = .param := by
        split at hM
        · rename_i ls' hnd hv
          exact ⟨⟨ls', hnd⟩, hv⟩
        · cases hM
      simp only [Bool.not_eq_true', Bool.eq_false_iff, ne_eq, Bool.not_eq_false] at h6
      refine ⟨param_ok hq, h1, by simpa using hargs, hleaf.1, hleaf.2, h3, hf, fun hb => ?_, fun hb => ?_⟩
      · subst hb
        simpa using h6
      · subst hb
        simpa using h6
  next => refuse h

theorem other_eq {args : List Nat} {a lf : Nat} (h : args = [a, lf] ∨ args = [lf, a]) : Ctx.other args lf = a := by
  rcases h with rfl | rfl
  · by_cases hal : a = lf
    · subst hal
      simp [Ctx.other]
    · simp [Ctx.other, List.erase_cons, beq_false_of_ne hal]
  · simp [Ctx.other]

theorem getD_map_g {js : Array Nat} {r : Nat} (hr : r < js.size) : (js.map Expr.g).getD r (.lit 0) = .g (js.getD r 0) := by
  simp [Array.getD_eq_getD_getElem?, hr]

theorem ev_exprSum (l : List Expr) (i : Fin n) :
    p.ev p.zeroVec μ W (Expr.sum l) i = (l.map (p.ev p.zeroVec μ W · i)).sum := by
  induction l with
  | nil => simp [Expr.sum, Prog.ev_lit]
  | cons e l ih =>
    cases l with
    | nil => simp [Expr.sum]
    | cons e' l' =>
      rw [show Expr.sum (e :: e' :: l') = .add e (Expr.sum (e' :: l')) from rfl, Prog.ev_add, ih]
      simp

theorem array_sum {α : Type} (js : Array α) (d : α) (F : α → ℝ) :
    (js.toList.map F).sum = ∑ r ∈ Finset.range js.size, F (js.getD r d) := by
  rw [← list_sum_range]
  congr 1
  apply List.ext_getElem
  · simp
  · intro r h1 h2
    simp [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by simpa using h1)]

/-- The sum of one G-var per row of a band, as the program reads it. -/
theorem ev_sum_gvars {js : Array Nat} (i : Fin n) {F : Nat → ℝ}
    (hF : ∀ r < js.size, p.ev p.zeroVec (modelAt c p μ y n) W (.g (js.getD r 0)) i = F r) :
    p.ev p.zeroVec (modelAt c p μ y n) W (Expr.sum (js.toList.map Expr.g)) i = ∑ r ∈ Finset.range js.size, F r := by
  rw [ev_exprSum, List.map_map, array_sum js 0]
  exact Finset.sum_congr rfl fun r hr => hF r (Finset.mem_range.1 hr)

/-- A contraction's value: the box sum over its summed labels of its operands' product. -/
theorem v_ein (S : Setup c p y g t n D) {k : Nat} {ls args : List Nat} (hk : k < t.term.nodes.size)
    (hnd : t.nd k = .ein ls args) (cc : Coord) :
    t.v (envOf c p μ y W g t) k cc = boxSum (envOf c p μ y W g t).ext (t.summed ls args)
      (fun z => prodList (args.map (t.v (envOf c p μ y W g t) · z))) cc := by
  rw [t.v_fix S.ev _ hk]
  unfold Valued.step
  rw [hnd]

theorem prodList_args {args : List Nat} {a lf : Nat} (h : args = [a, lf] ∨ args = [lf, a]) (v : Nat → ℝ) :
    prodList (args.map v) = v a * v lf := by
  rcases h with rfl | rfl <;> simp [prodList_pair, mul_comm]

theorem inv_einBlock (S : Setup c p y g t n D) {k a lf w : Nat} {ls args : List Nat} {e : Expr} {x : ℚ}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (ha : FInv c p μ y W g t a (.row w e x)) {cl : Cls}
    (h : (ctxOf c g t D).einBlock (Entries.lookup p) ls args lf w e x = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  unfold Ctx.einBlock at h
  simp only [liftE_except] at h
  rw [Time.bind_ok] at h
  obtain ⟨⟨q, o, b⟩, hblk, h⟩ := h
  obtain ⟨hq, hlaw, -, ⟨ls', hlf⟩, hlfv, -, hfan, -, hshape⟩ := block_ok hblk
  obtain ⟨hsw, hbr⟩ := hshape rfl
  simp only [ctxOf, ← axAt_eq S.wd] at hq hlaw hlf hlfv hfan hsw hbr h
  by_cases hd : (countOf t o == 0) = true
  · rw [if_pos hd] at h
    refuse h
  rw [if_neg hd] at h
  rw [Time.bind_ok] at h
  obtain ⟨kk, hkk, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨mt, hmt, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨s, hs, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨js, hjs, h⟩ := h
  obtain rfl := ((pure_ok_iff _ _).1 h).symm
  obtain ⟨hjsz, hins⟩ := emitBlocks_ok hjs
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
  have hsc := param_scale S.pos S.mem S.sh hq hs hmem (μ := μ) (y := y)
  rw [hidx] at hsc
  obtain ⟨hbo, hbb, hbxo, hbxb, -⟩ := bandRow_spec hbr
  obtain ⟨hws, hwx, hwu⟩ := oneOf_mem hsw
  have hδ := move_ein S.ev S.move hk hnd
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf).1 hlfv
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [hδ]
    rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
  have hn : (t.summed ls args).Nodup := (Term.nodup_eraseDups _).filter _
  refine ⟨by rw [hls]; exact hbr, by simp [hjsz], fun cc hc hr => ?_⟩
  rw [Array.size_map, hjsz] at hr
  obtain ⟨hm, htr, hg⟩ := ev_gvar (μ := μ) (W := W) (c := c) (y := y) S.wf (hins (cc o) hr)
  have hF : ¬ p.forward ≤ js.getD (cc o) 0 := by simpa using htr.symm
  have hblock : ∀ z : Coord, z o = cc o → z b = cc b → ∀ hz : z w < n,
      t.v (envOf c p μ y W g t) lf z = (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) *
        W (⟨mt + cc o, hm⟩, ⟨cc b, hc⟩, ⟨z w, hz⟩) := fun z hzo hzb hz => by
    rw [v_param S (hlfk.trans hk) ⟨⟨ls', hlf⟩, hlfv⟩, paramAt_block hq hlaw hfan, hidx, hsc, hzo, hzb,
      blockAt_eq hmt hr hm ⟨cc b, hc⟩ ⟨z w, hz⟩]
  rw [v_ein S hk hnd, getD_map_g (by rw [hjsz]; exact hr), hg, hδk]
  rw [boxSum_row _ hn hws (envOf_ext_width c p μ y W g t hwx)
    (fun l hl hne => envOf_ext_unit _ _ _ _ _ _ _ (Classical.byContradiction fun h => hne (hwu l hl h)))
    (G := fun j => (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) * p.ev p.zeroVec (modelAt c p μ y n) W e j *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) * W (⟨mt + cc o, hm⟩, ⟨cc b, hc⟩, j)))
    (P := fun z => z o = cc o ∧ z b = cc b) (fun z hz hzw => by
      rw [prodList_args hargs, ha.2 z hzw, hblock z hz.1 hz.2 hzw])
    (fun z l j hl hz => by
      have hl' := (t.mem_summed.mp hl).2
      exact ⟨by rw [Term.Coord.set_ne _ _ (fun h => hl' (h ▸ hbo)), hz.1],
        by rw [Term.Coord.set_ne _ _ (fun h => hl' (h ▸ hbb)), hz.2]⟩) cc ⟨rfl, rfl⟩]
  rw [gvar_alg S.pos]
  simp only [hF, if_false, Bool.false_eq_true, decide_false]
  push_cast
  ring_nf

theorem inv_einRows (S : Setup c p y g t n D) {k a lf o w : Nat} {ls args : List Nat} {es : Array Expr} {x : ℚ}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (ha : FInv c p μ y W g t a (.rows o w es x)) {cl : Cls}
    (h : (ctxOf c g t D).einRows (Entries.lookup p) ls args lf o w es x = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  unfold Ctx.einRows at h
  simp only [liftE_except] at h
  rw [Time.bind_ok] at h
  obtain ⟨⟨q, o', b⟩, hblk, h⟩ := h
  obtain ⟨hq, hlaw, -, ⟨ls', hlf⟩, hlfv, -, hfan, hshape, -⟩ := block_ok hblk
  obtain ⟨hsb, hbw⟩ := hshape rfl
  simp only [ctxOf, ← axAt_eq S.wd] at hq hlaw hlf hlfv hfan hsb hbw h
  by_cases ho : (o' != o) = true
  · rw [if_pos ho] at h
    refuse h
  rw [if_neg ho] at h
  simp only [bne_iff_ne, ne_eq, not_not] at ho
  subst ho
  rw [Time.bind_ok] at h
  obtain ⟨kk, hkk, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨mt, hmt, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨s, hs, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨js, hjs, h⟩ := h
  obtain rfl := ((pure_ok_iff _ _).1 h).symm
  obtain ⟨hjsz, hins⟩ := emitBlocks_ok hjs
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
  have hsc := param_scale S.pos S.mem S.sh hq hs hmem (μ := μ) (y := y)
  rw [hidx] at hsc
  obtain ⟨hos, hws, hox, hwx, hsu⟩ := bandRow_spec hsb
  obtain ⟨hbl, hbx, hbu⟩ := oneOf_mem hbw
  have hδ := move_ein S.ev S.move hk hnd
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf).1 hlfv
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [hδ]
    rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
  have hn : (t.summed ls args).Nodup := (Term.nodup_eraseDups _).filter _
  have how : o ≠ w := fun h => by rw [h, hwx] at hox; cases hox
  have hsize : es.size = countOf t o' := ha.2.1
  refine ⟨by rw [hls]; exact hbw, fun cc hc => ?_⟩
  have hgv : ∀ r < es.size, ∀ i : Fin n,
      p.ev p.zeroVec (modelAt c p μ y n) W (.g (js.getD r 0)) i = (∑ l, p.blockAt μ W q r i l *
        p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) l) * ((modelAt c p μ y n).κ kk * (1 / Real.sqrt n)) := by
    intro r hr i
    obtain ⟨hm, htr, hg⟩ := ev_gvar (μ := μ) (W := W) (c := c) (y := y) S.wf (hins r hr)
    have hF : ¬ p.forward ≤ js.getD r 0 := by simpa using htr.symm
    rw [hg i]
    simp only [hF, decide_false, Bool.false_eq_true, ite_false, blockAt_eq hmt hr hm]
  have hblock : ∀ z : Coord, z b = cc b → ∀ hz : z w < n,
      t.v (envOf c p μ y W g t) lf z = (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) *
        p.blockAt μ W q (z o') (cc b) (z w) := fun z hzb hz => by
    rw [v_param S (hlfk.trans hk) ⟨⟨ls', hlf⟩, hlfv⟩, paramAt_block hq hlaw hfan, hidx, hsc, hzb]
  rw [v_ein S hk hnd, ev_sum_gvars ⟨cc b, hc⟩ (fun r hr => hgv r (hjsz ▸ hr) ⟨cc b, hc⟩), hjsz, hδk]
  rw [boxSum_band_row _ hn hos hws how ((envOf_ext_band c p μ y W g t hox).trans hsize.symm)
    (envOf_ext_width c p μ y W g t hwx)
    (fun l hl hno hnw => envOf_ext_unit _ _ _ _ _ _ _ (Classical.byContradiction fun h =>
      (hsu l hl h).elim hno hnw))
    (G := fun r j => (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
      p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) j *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) * p.blockAt μ W q r (cc b) j))
    (P := fun z => z b = cc b) (fun z hz hzo hzw => by
      rw [prodList_args hargs, ha.2.2 z hzw hzo, hblock z hz hzw])
    (fun z l j hl hz => by
      rw [Term.Coord.set_ne _ _ (fun h => (t.mem_summed.mp hl).2 (h ▸ hbl)), hz]) cc rfl]
  rw [Fin.sum_univ_eq_sum_range (fun r => ∑ j : Fin n, (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
      p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) j *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) * p.blockAt μ W q r (cc b) j)),
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [gvar_alg S.pos]
  push_cast
  ring_nf

theorem inv_einRow (S : Setup c p y g t n D) {k a lf w : Nat} {ls args : List Nat} {e : Expr} {x : ℚ}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hak : a < k) (hlfk : lf < k) (ha : FInv c p μ y W g t a (.row w e x)) (hlf : FInv c p μ y W g t lf .param)
    {cl : Cls} (h : (ctxOf c g t D).einRow (Entries.lookup p) ls args lf w e x = .ok cl) :
    FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  have hδ := move_ein S.ev S.move hk hnd
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf.1.choose_spec).1 hlf.2
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [hδ]
    rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
  have haxw := (oneOf_mem ha.1).2.1
  have hlfnd := (t.evaluable_node S.ev (hlfk.trans hk)).2.2
  unfold Ctx.einRow at h
  simp only [ctxOf, liftE_except, ← axAt_eq S.wd, Ctx.law] at h
  rw [Time.bind_ok] at h
  obtain ⟨q, hq, h⟩ := h
  have hq' : g.param = some q := param_ok hq
  by_cases hlaw : (Protocol.str g.fields "law" "-" != "gaussian") = true
  · rw [if_pos hlaw] at h
    refuse h
  rw [if_neg hlaw] at h
  by_cases hsum : (oneOf (axAt c g t) .width (t.summed ls args) != some w ||
      !(args.all fun i => Ctx.joined (t.summed ls args) (t.labelsOf i))) = true
  · rw [if_pos hsum] at h
    refuse h
  rw [if_neg hsum] at h
  simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.not_eq_false, bne_iff_ne, not_or, not_not,
    Ctx.joined, List.all_eq_true, List.contains_iff_mem] at hsum
  simp only [bne_iff_ne, not_not] at hlaw
  split at h
  · refuse h
  split at h
  next b a' hlb =>
    have hnd' := hlfnd.filter (axAt c g t · != some Ax.unit)
    rw [hlb] at hnd'
    by_cases ha' : (a' != w) = true
    · rw [if_pos ha'] at h
      refuse h
    rw [if_neg ha'] at h
    simp only [bne_iff_ne, ne_eq, not_not] at ha'
    subst ha'
    have hbw : b ≠ a' := by simpa using hnd'
    by_cases hb1 : (axAt c g t b == some Ax.width && oneOf (axAt c g t) Ax.width ls == some b) = true
    · rw [if_pos hb1] at h
      simp only [Bool.and_eq_true, beq_iff_eq] at hb1
      obtain ⟨hbx, hbo⟩ := hb1
      rw [Time.bind_ok] at h
      obtain ⟨kk, hkk, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨mt, hmt, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨s, hs, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨j', hj', h⟩ := h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
      obtain ⟨hmidx, hmmem⟩ := idxIn_idxOf hmt
      have hsc := param_scale S.pos S.mem S.sh hq' hs hmem (μ := μ) (y := y)
      rw [hidx] at hsc
      have hins := (idxIn_ok hj').1
      obtain ⟨ins, hins', hbe, htr⟩ := S.wf.instr j' (List.getElem?_eq_some_iff.1 hins).1
      rw [hins] at hins'
      obtain rfl := Option.some.inj hins'
      obtain ⟨htr, hmlt⟩ := htr rfl
      have hF : ¬ p.forward ≤ j' := by simpa using htr.symm
      have hmlt' : mt < p.matrices (modelAt c p μ y n) := by
        simp only [Prog.matrices, Prog.tape] at hmlt ⊢
        omega
      have hv := v_ein_bundle S hk hnd hargs hlfk ha hlf hsum.1 hlb hq' (oneOf_mem hbo).1
      refine ⟨by rw [hls]; exact hbo, fun cc hc => ?_⟩
      rw [hv, hδk]
      rw [Prog.ev_g (z := p.zeroVec) p (modelAt c p μ y n) W S.wf (k := j') (m := mt) (sc := kk) (e := e) (hins.trans (by simp [hF]))
        hmlt' hbe, if_neg hF, Ops.linear_apply]
      rw [← Fin.sum_univ_eq_sum_range]
      have hrow : ∀ j : Fin n, t.v (envOf c p μ y W g t) a (cc.set a' j) = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
          p.ev p.zeroVec (modelAt c p μ y n) W e j := fun j => by
        rw [ha.2 _ (by simp)]
        simp
      have hpar : ∀ j : Fin n, t.v (envOf c p μ y W g t) lf (cc.set a' j) =
          (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) * W (⟨mt, hmlt'⟩, ⟨cc b, hc⟩, j) := fun j => by
        rw [v_param S (hlfk.trans hk) hlf, paramAt_leaf hq', hlb]
        simp only [List.map_cons, List.map_nil, hbx, haxw, hlaw, Term.Coord.set_apply, if_neg hbw, ite_true]
        rw [dif_pos ⟨hc, j.2⟩, hidx, hsc]
        have hmlt0 : mt < p.matrices μ := hmlt'
        simp [Prog.square, hmmem, hmidx, hmlt0]
      simp only [hrow, hpar]
      rw [gvar_alg S.pos]
      push_cast
      simp only [blk]
      rfl
    rw [if_neg hb1] at h
    by_cases hb2 : (axAt c g t b == some Ax.fixed && oneOf (axAt c g t) Ax.fixed ls == some b) = true
    · rw [if_pos hb2] at h
      simp only [Bool.and_eq_true, beq_iff_eq] at hb2
      obtain ⟨hbx, hbo⟩ := hb2
      rw [Time.bind_ok] at h
      obtain ⟨kk, hkk, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨s, hs, h⟩ := h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
      have hsc := param_scale S.pos S.mem S.sh hq' hs hmem (μ := μ) (y := y)
      rw [hidx] at hsc
      have hv := v_ein_bundle S hk hnd hargs hlfk ha hlf hsum.1 hlb hq' (oneOf_mem hbo).1
      refine ⟨by rw [hls]; exact hbo, fun cc hc => ?_⟩
      rw [hv, hδk, ← Fin.sum_univ_eq_sum_range]
      have hrow : ∀ j : Fin n, t.v (envOf c p μ y W g t) a (cc.set a' j) = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
          p.ev p.zeroVec (modelAt c p μ y n) W e j := fun j => by
        rw [ha.2 _ (by simp)]
        simp
      have hpar : ∀ j : Fin n, t.v (envOf c p μ y W g t) lf (cc.set a' j) =
          (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) * p.readRows p.zeroVec μ W ⟨cc b, hc⟩ j := fun j => by
        rw [v_param S (hlfk.trans hk) hlf, paramAt_leaf hq', hlb]
        simp only [List.map_cons, List.map_nil, hbx, haxw, hlaw, Term.Coord.set_apply, if_neg hbw, ite_true]
        rw [dif_pos ⟨hc, j.2⟩, hidx, hsc]
      simp only [hrow, hpar]
      rw [ro_alg S.pos]
      push_cast
      ring_nf
    rw [if_neg hb2] at h
    split at h
    next hb =>
      simp only [Bool.and_eq_true, beq_iff_eq] at hb
      split at h
      · refuse h
      rw [Time.bind_ok] at h
      obtain ⟨s, hs, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨j, hj, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨kk, hkk, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨es, hes, h⟩ := h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
      have hsc := param_scale S.pos S.mem S.sh hq' hs hmem (μ := μ) (y := y)
      rw [hidx] at hsc
      obtain ⟨hsize, he⟩ := analyse_eq (μ := μ) (W := W) (c := c) (y := y) S.wf hj hes
      have hv := v_ein_bundle S hk hnd hargs hlfk ha hlf hsum.1 hlb hq' (oneOf_mem hb.2).1
      refine ⟨by rw [hls]; exact hb.2, hsize, fun cc hc i => ?_⟩
      rw [hv, hδk, ← Fin.sum_univ_eq_sum_range, he _ (hsize ▸ hc)]
      have hrow : ∀ z : Fin n, t.v (envOf c p μ y W g t) a (cc.set a' z) = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
          p.ev p.zeroVec (modelAt c p μ y n) W e z := fun z => by
        rw [ha.2 _ (by simp)]
        simp
      have hpar : ∀ z : Fin n, t.v (envOf c p μ y W g t) lf (cc.set a' z) =
          (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) * p.column μ W q (cc b) z := fun z => by
        rw [v_param S (hlfk.trans hk) hlf, paramAt_leaf hq', hlb]
        simp only [List.map_cons, List.map_nil, hb.1, haxw, hlaw, Term.Coord.set_apply, if_neg hbw, ite_true]
        rw [hidx, hsc, coord, dif_pos z.2]
      simp only [hrow, hpar]
      rw [ro_alg S.pos]
      push_cast
      ring_nf
    · refuse h
  next =>
    rw [axAt_eq S.wd] at h
    exact inv_einBlock S hk hnd hargs ha h
  next => refuse h

theorem inv_einSel (S : Setup c p y g t n D) {k a lf f : Nat} {ls args : List Nat}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hak : a < k) (hlfk : lf < k) (ha : FInv c p μ y W g t a (.sel f)) (hlf : FInv c p μ y W g t lf .param)
    (hrf : rootFixed c g t = false)
    {cl : Cls} (h : (ctxOf c g t D).einSel (Entries.lookup p) ls args lf f = .ok cl) :
    FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hδ := move_ein S.ev S.move hk hnd
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf.1.choose_spec).1 hlf.2
  obtain ⟨i0, ls0, hand⟩ := ha.2.1
  have hδa := move_input S.ev S.move (hak.trans hk) hand
  have hδk : nodeMove c y g t k = factorMove c y g := by
    rw [hδ]
    rcases hargs with rfl | rfl <;> simp [hδlf, hδa]
  have haxf := (oneOf_mem ha.1).2.1
  have hlfnd := (t.evaluable_node S.ev (hlfk.trans hk)).2.2
  unfold Ctx.einSel at h
  simp only [ctxOf, liftE_except, ← axAt_eq S.wd, Ctx.law] at h
  rw [Time.bind_ok] at h
  obtain ⟨q, hq, h⟩ := h
  have hq' : g.param = some q := param_ok hq
  by_cases hlaw : (Protocol.str g.fields "law" "-" != "gaussian") = true
  · rw [if_pos hlaw] at h
    refuse h
  rw [if_neg hlaw] at h
  by_cases hsum : (t.summed ls args != [f]) = true
  · rw [if_pos hsum] at h
    refuse h
  rw [if_neg hsum] at h
  simp only [ne_eq, Bool.not_eq_true, bne_eq_false_iff_eq] at hlaw hsum
  have hv := v_ein_pair S hk hnd hargs hsum (envOf_ext_fixed c p μ y W g t haxf hrf)
  split at h
  · rename_i b a' w hlb hw
    split_ifs at h with hab
    · refuse h
    simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at hab
    obtain ⟨rfl, rfl⟩ := hab
    rw [hlb] at hlfnd
    have hbw : b ≠ a' := by simpa using hlfnd
    have haxb := (oneOf_mem hw).2.1
    rw [Time.bind_ok] at h
    obtain ⟨kk, hkk, h⟩ := h
    rw [Time.bind_ok] at h
    obtain ⟨jv, hjv, h⟩ := h
    obtain ⟨hjv, -⟩ := lookup_vec hjv
    rw [Time.bind_ok] at h
    obtain ⟨s, hs, h⟩ := h
    obtain rfl := ((pure_ok_iff _ _).1 h).symm
    obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
    have hsc := param_scale S.pos S.mem S.sh hq' hs hmem (μ := μ) (y := y)
    rw [hidx] at hsc
    refine ⟨by rw [hls]; exact hw, fun cc hc => ?_⟩
    rw [hv, hδk, Prog.ev_col (vecs_lt hjv)]
    have hpar (j : ℕ) : t.v (envOf c p μ y W g t) lf (cc.set a' j) =
        (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((s : ℝ) - factorMove c y g) *
          (featureOf c μ g).row (μ.table q (cc b)) (coord (p.exec p.zeroVec μ W ⟨cc b, hc⟩) jv) j := by
      rw [v_param S (hlfk.trans hk) hlf, hlb, paramAt_leaf hq']
      simp only [List.map_cons, List.map_nil, Term.Coord.set_apply, if_neg hbw, ite_true]
      rw [List.filter_cons_of_pos (by simp [haxb]), List.filter_cons_of_pos (by simp [haxf]), List.filter_nil]
      simp only [List.map_cons, List.map_nil, haxb, haxf, hlaw, Term.Coord.set_apply, if_neg hbw, ite_true]
      rw [hidx, hsc, coord, dif_pos hc, vector_eq hjv]
    simp only [ha.2.2, hpar, Term.Coord.set_apply, ite_true]
    simp_rw [mul_left_comm ((featureOf c μ g).value _)]
    rw [← Finset.mul_sum, Feature.project]
    ring
  · refuse h

/-! ### Maps -/

/-- A class `shaped` gives meets the invariant where the node's value is n^X times `E` at every row coordinate. -/
theorem inv_shaped (S : Setup c p y g t n D) {k : Nat} {ls : List Nat} (hls : t.labelsOf k = ls) {w : Option Nat}
    {E : Expr} {X : ℚ} {cl : Cls} (h : (ctxOf c g t D).shaped ls w E X = .ok cl)
    (hval : ∀ (cc : Coord) (i : Fin n), (∀ v, w = some v → cc v = i) →
      t.v (envOf c p μ y W g t) k cc = (n : ℝ) ^ ((X : ℝ) - nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W E i) :
    FInv c p μ y W g t k cl := by
  rcases shaped_ok h with ⟨v, rfl, hv, rfl⟩ | ⟨rfl, hu, rfl⟩
  · exact ⟨by rw [hls, axAt_eq S.wd]; exact hv, fun cc hc => hval cc ⟨cc v, hc⟩ fun v' hv' => by cases hv'; rfl⟩
  · exact ⟨by rw [hls, axAt_eq S.wd]; exact hu, fun cc i => hval cc i fun v hv => by cases hv⟩

theorem shapeOf_ok : ∀ {cls : List Cls} {w : Option Nat} {es : List (Expr × ℚ)}, Ctx.shapeOf cls = .ok (w, es) →
    List.Forall₂ (fun cl e => (∃ v, cl = .row v e.1 e.2 ∧ w = some v) ∨ cl = .scal e.1 e.2) cls es
  | [], w, es, h => by
    simp only [Ctx.shapeOf, pure_ok_iff, Prod.mk.injEq] at h
    obtain ⟨-, rfl⟩ := h
    exact .nil
  | .row v e x :: cls, w, es, h => by
    simp only [Ctx.shapeOf] at h
    rw [Time.bind_ok] at h
    obtain ⟨⟨w', es'⟩, h1, h⟩ := h
    split_ifs at h with hw
    · refuse h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj ((pure_ok_iff _ _).1 h)
    have ih := shapeOf_ok h1
    refine .cons (Or.inl ⟨v, rfl, rfl⟩) (ih.imp fun cl e he => he.imp_left fun ⟨v', hv', hw'⟩ => ⟨v', hv', ?_⟩)
    subst hw'
    simp only [Option.any_some, bne_iff_ne, ne_eq, decide_not, Bool.not_eq_true', decide_eq_false_iff_not,
      not_not] at hw
    rw [hw]
  | .scal e x :: cls, w, es, h => by
    simp only [Ctx.shapeOf] at h
    rw [Time.bind_ok] at h
    obtain ⟨⟨w', es'⟩, h1, h⟩ := h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj ((pure_ok_iff _ _).1 h)
    exact .cons (Or.inr rfl) (shapeOf_ok h1)
  | .param :: _, _, _, h | .sel _ :: _, _, _, h | .ro .. :: _, _, _, h | .band .. :: _, _, _, h
  | .rows .. :: _, _, _, h => by
    simp [Ctx.shapeOf] at h

/-- A map's operands at a row coordinate `i` of its shape. -/
theorem co_args (S : Setup c p y g t n D) {pre : Array Cls} {args : List Nat}
    (hfi : ∀ a ∈ args, FInv c p μ y W g t a (pre.getD a default)) {w : Option Nat} {es : List (Expr × ℚ)}
    (h : List.Forall₂ (fun cl e => (∃ v, cl = .row v e.1 e.2 ∧ w = some v) ∨ cl = .scal e.1 e.2)
      (args.map (pre.getD · default)) es) (cc : Coord) (i : Fin n) (hi : ∀ v, w = some v → cc v = i) :
    List.Forall₂ (fun a (e : Expr × ℚ) => t.v (envOf c p μ y W g t) a cc =
      (n : ℝ) ^ ((e.2 : ℝ) - nodeMove c y g t a) * p.ev p.zeroVec (modelAt c p μ y n) W e.1 i) args es := by
  induction args generalizing es with
  | nil => cases h; exact .nil
  | cons a args ih =>
    cases h with
    | cons h1 h2 =>
      refine .cons ?_ (ih (fun a' ha' => hfi a' (List.mem_cons_of_mem _ ha')) h2)
      have ha := hfi a List.mem_cons_self
      rcases h1 with ⟨v, hv, hw⟩ | hv <;> simp only at hv
      · rw [hv] at ha
        obtain ⟨iv, hiv⟩ := i
        obtain rfl : cc v = iv := hi v hw
        exact ha.2 cc hiv
      · rw [hv] at ha
        exact ha.2 cc i

theorem Fn.apply_real_add (a b : ℝ) : Fn.apply .add [a, b] = a + b := rfl
theorem Fn.apply_real_sub (a b : ℝ) : Fn.apply .sub [a, b] = a - b := rfl
theorem Fn.apply_real_mul (a b : ℝ) : Fn.apply .mul [a, b] = a * b := rfl
theorem Fn.apply_real_neg (a : ℝ) : Fn.apply .neg [a] = -a := rfl
theorem Fn.apply_real_sq (a : ℝ) : Fn.apply .sq [a] = a * a := rfl
theorem Fn.apply_real_identity (a : ℝ) : Fn.apply .identity [a] = a := rfl
theorem Fn.apply_real_rsqrt (a : ℝ) : Fn.apply .rsqrt [a] = 1 / Real.sqrt a := rfl

theorem v_co (S : Setup c p y g t n D) {k : Nat} {ls : List Nat} {fn : String} {args : List Nat}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {f : Fn} (hf : Fn.ofName fn = some f) (cc : Coord) :
    t.v (envOf c p μ y W g t) k cc = f.apply (args.map (t.v (envOf c p μ y W g t) · cc)) := by
  rw [t.v_fix S.ev _ hk]
  unfold Valued.step
  rw [hnd]
  simp [hf]

/-- An `rsqrt` operand the check accepts: `s + q`, `q` a positive literal, `s` a non-negative exponent-0 row or constant. -/
theorem rsqrtArg_ok {C : Ctx} {cs : Array Cls} {ins : List Instr} {a : Nat} {e : Expr} {sm : ScalarMap}
    (h : C.rsqrtArg (m := Except Refusal) cs (fun x => pure (x.nonneg ins)) a = .ok (e, sm)) :
    ∃ ls s l ls' q hq, C.t.nd a = .co ls "add" [s, l] ∧ C.t.nd l = .leaf ls' ∧ C.t.val l = .lit q ∧
      sm = .rsqrt q hq ∧ ((∃ w, cs.getD s default = .row w e 0) ∨ cs.getD s default = .scal e 0) ∧
      e.nonneg ins = true := by
  unfold Ctx.rsqrtArg at h
  split at h
  next ls s l hnd =>
    split at h
    next ls' hl =>
      split at h
      next q hq =>
        split at h
        next hpos =>
          simp only at h
          split at h
          next w e0 x hcs =>
            by_cases hx : (x == 0) = true
            · rw [if_pos hx] at h
              simp only [pure_bind] at h
              by_cases hnn : e0.nonneg ins = true
              · rw [if_pos hnn] at h
                obtain ⟨rfl, rfl⟩ := Prod.mk.inj ((pure_ok_iff _ _).1 h)
                rw [beq_iff_eq.1 hx] at hcs
                exact ⟨ls, s, l, ls', q, hpos, hnd, hl, hq, rfl, Or.inl ⟨w, hcs⟩, hnn⟩
              · rw [if_neg hnn] at h
                refuse h
            · rw [if_neg hx] at h
              refuse h
          next e0 x hcs =>
            by_cases hx : (x == 0) = true
            · rw [if_pos hx] at h
              simp only [pure_bind] at h
              by_cases hnn : e0.nonneg ins = true
              · rw [if_pos hnn] at h
                obtain ⟨rfl, rfl⟩ := Prod.mk.inj ((pure_ok_iff _ _).1 h)
                rw [beq_iff_eq.1 hx] at hcs
                exact ⟨ls, s, l, ls', q, hpos, hnd, hl, hq, rfl, Or.inr hcs, hnn⟩
              · rw [if_neg hnn] at h
                refuse h
            · rw [if_neg hx] at h
              refuse h
          next => refuse h
        next => refuse h
      next => refuse h
    next => refuse h
  next => refuse h

theorem two_of_forall₂ {α β : Type} {R : α → β → Prop} {a₁ a₂ : α} {b₁ b₂ : β}
    (h : List.Forall₂ R [a₁, a₂] [b₁, b₂]) : R a₁ b₁ ∧ R a₂ b₂ := by
  rcases h with _ | ⟨h₁, h⟩
  rcases h with _ | ⟨h₂, -⟩
  exact ⟨h₁, h₂⟩

theorem one_of_forall₂ {α β : Type} {R : α → β → Prop} {a : α} {b : β} (h : List.Forall₂ R [a] [b]) : R a b := by
  rcases h with _ | ⟨h₁, -⟩
  exact h₁

theorem two_of_length {α : Type} : ∀ {l : List α}, l.length = 2 → ∃ a₁ a₂, l = [a₁, a₂]
  | [a₁, a₂], _ => ⟨a₁, a₂, rfl⟩

theorem one_of_length {α : Type} : ∀ {l : List α}, l.length = 1 → ∃ a, l = [a]
  | [a], _ => ⟨a, rfl⟩

/-- A kernel of an exponent-0 operand. -/
theorem inv_act (S : Setup c p y g t n D) {k a : Nat} {ls : List Nat} (hls : t.labelsOf k = ls) {w : Option Nat}
    {K : Kernel} {e : Expr} {x : ℚ} {cl : Cls}
    (h : (ctxOf c g t D).act (m := Except Refusal) ls w K e x = .ok cl)
    (hval : ∀ cc, t.v (envOf c p μ y W g t) k cc = K.fn (t.v (envOf c p μ y W g t) a cc))
    (hδ : nodeMove c y g t k = 0 ∧ nodeMove c y g t a = 0)
    (H : ∀ (cc : Coord) (i : Fin n), (∀ v, w = some v → cc v = i) →
      t.v (envOf c p μ y W g t) a cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) * p.ev p.zeroVec (modelAt c p μ y n) W e i) :
    FInv c p μ y W g t k cl := by
  unfold Ctx.act at h
  by_cases hx : (x == 0) = true
  · rw [if_pos hx, liftE_except] at h
    obtain rfl := beq_iff_eq.1 hx
    refine inv_shaped S hls h fun cc i hi => ?_
    rw [hval, H cc i hi, evAt_act, hδ.1, hδ.2]
    simp
  · rw [if_neg hx] at h
    refuse h

/-- A map of rows and constants. -/
theorem inv_coRow (S : Setup c p y g t n D) {pre : Array Cls} {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) (hls : t.labelsOf k = ls)
    (hfi : ∀ a < k, FInv c p μ y W g t a (pre.getD a default)) {f : Fn} (hf : Fn.ofName fn = some f) {cl : Cls}
    (h : (ctxOf c g t D).coRow (Entries.lookup p) pre ls f args = .ok cl) : FInv c p μ y W g t k cl := by
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hargs : ∀ a ∈ args, FInv c p μ y W g t a (pre.getD a default) := fun a ha => hfi a (hops a ha)
  have hmv := move_co S.ev S.move hk hnd hf
  have hv := v_co (μ := μ) (W := W) S hk hnd hf
  unfold Ctx.coRow at h
  simp only [liftE_except] at h
  rw [Time.bind_ok] at h
  obtain ⟨⟨w, es⟩, hsh, h⟩ := h
  have hF := shapeOf_ok (mapError_ok.1 hsh)
  have hlen : args.length = es.length := by simpa using hF.length_eq
  have hA := fun cc i hi => co_args S hargs hF cc i hi
  simp only at h
  split at h
  next a x b x' =>
    obtain ⟨a₁, a₂, rfl⟩ := two_of_length hlen
    obtain ⟨hδa, hδb⟩ := hmv.2.2.1 (Or.inl rfl) a₁ a₂ rfl
    have H := fun cc i hi => two_of_forall₂ (hA cc i hi)
    have hval : ∀ cc, t.v (envOf c p μ y W g t) k cc =
        t.v (envOf c p μ y W g t) a₁ cc + t.v (envOf c p μ y W g t) a₂ cc := fun cc => by
      rw [hv]
      rfl
    by_cases hb : b.isLit 0 = true
    · rw [if_pos hb] at h
      obtain rfl := Expr.isLit_eq hb
      refine inv_shaped S hls h fun cc i hi => ?_
      rw [hval, (H cc i hi).1, (H cc i hi).2, evAt_lit, hδa]
      push_cast
      ring
    rw [if_neg hb] at h
    by_cases ha : a.isLit 0 = true
    · rw [if_pos ha] at h
      obtain rfl := Expr.isLit_eq ha
      refine inv_shaped S hls h fun cc i hi => ?_
      rw [hval, (H cc i hi).1, (H cc i hi).2, evAt_lit, hδb]
      push_cast
      ring
    rw [if_neg ha] at h
    by_cases hxy : (x == x') = true
    · rw [if_pos hxy] at h
      obtain rfl := beq_iff_eq.1 hxy
      refine inv_shaped S hls h fun cc i hi => ?_
      rw [hval, (H cc i hi).1, (H cc i hi).2, evAt_add, hδa, hδb]
      ring
    · rw [if_neg hxy] at h
      refuse h
  next a x b x' =>
    obtain ⟨a₁, a₂, rfl⟩ := two_of_length hlen
    obtain ⟨hδa, hδb⟩ := hmv.2.2.1 (Or.inr rfl) a₁ a₂ rfl
    by_cases hxy : (x == x') = true
    · rw [if_pos hxy] at h
      obtain rfl := beq_iff_eq.1 hxy
      refine inv_shaped S hls h fun cc i hi => ?_
      obtain ⟨h₁, h₂⟩ := two_of_forall₂ (hA cc i hi)
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_sub]
      rw [h₁, h₂, evAt_add, evAt_mul, evAt_lit, hδa, hδb]
      push_cast
      ring
    · rw [if_neg hxy] at h
      refuse h
  next a x b x' =>
    obtain ⟨a₁, a₂, rfl⟩ := two_of_length hlen
    refine inv_shaped S hls h fun cc i hi => ?_
    obtain ⟨h₁, h₂⟩ := two_of_forall₂ (hA cc i hi)
    rw [hv]
    simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
    rw [h₁, h₂, evAt_times, hmv.1 rfl a₁ a₂ rfl]
    push_cast
    rw [← rpow_pair S.pos]
    ring
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    refine inv_shaped S hls h fun cc i hi => ?_
    rw [hv]
    simp only [List.map_cons, List.map_nil, Fn.apply_real_neg]
    rw [one_of_forall₂ (hA cc i hi), evAt_mul, evAt_lit, hmv.2.2.2.1 (Or.inl rfl) a₁ rfl]
    push_cast
    ring
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    refine inv_shaped S hls h fun cc i hi => ?_
    rw [hv]
    simp only [List.map_cons, List.map_nil, Fn.apply_real_sq]
    rw [one_of_forall₂ (hA cc i hi), evAt_mul, hmv.2.1 rfl a₁ rfl]
    push_cast
    rw [show (2 : ℝ) * nodeMove c y g t a₁ = nodeMove c y g t a₁ + nodeMove c y g t a₁ by ring, ← rpow_pair S.pos]
    ring
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    refine inv_shaped S hls h fun cc i hi => ?_
    rw [hv]
    simp only [List.map_cons, List.map_nil, Fn.apply_real_identity]
    rw [one_of_forall₂ (hA cc i hi), hmv.2.2.2.1 (Or.inr rfl) a₁ rfl]
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    have H := fun cc i hi => one_of_forall₂ (hA cc i hi)
    exact inv_act S hls h (fun cc => by rw [hv]; rfl) (hmv.2.2.2.2 (Or.inl rfl) a₁ rfl) H
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    have H := fun cc i hi => one_of_forall₂ (hA cc i hi)
    exact inv_act S hls h (fun cc => by rw [hv]; rfl) (hmv.2.2.2.2 (Or.inr (Or.inl rfl)) a₁ rfl) H
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    have H := fun cc i hi => one_of_forall₂ (hA cc i hi)
    exact inv_act S hls h (fun cc => by rw [hv]; rfl) (hmv.2.2.2.2 (Or.inr (Or.inr (Or.inl rfl))) a₁ rfl) H
  next a x =>
    obtain ⟨a₁, rfl⟩ := one_of_length hlen
    obtain ⟨hk0, ha0⟩ := hmv.2.2.2.2 (Or.inr (Or.inr (Or.inr (Or.inl rfl)))) a₁ rfl
    by_cases hx : (x == 0) = true
    · rw [if_pos hx] at h
      obtain rfl := beq_iff_eq.1 hx
      simp only [Entries.lookup, List.headD_cons] at h
      rw [Time.bind_ok] at h
      obtain ⟨⟨e, sm⟩, hr, h⟩ := h
      obtain ⟨ls₁, s₁, l₁, ls', q, hq, hnd₁, hl, hlq, rfl, hcs, hnn⟩ := rsqrtArg_ok hr
      have ha₁k : a₁ < k := hops a₁ (by simp)
      have hk₁ : a₁ < t.term.nodes.size := ha₁k.trans hk
      have hops₁ : ∀ b ∈ [s₁, l₁], b < a₁ := fun b hb =>
        (t.evaluable_node S.ev hk₁).2.1 b (by simpa [Term.Node.operands, hnd₁] using hb)
      have hs₁ := hfi s₁ ((hops₁ s₁ (by simp)).trans ha₁k)
      have hmv₁ := move_co S.ev S.move hk₁ hnd₁ (f := Fn.add) rfl
      have hδs := (hmv₁.2.2.1 (Or.inl rfl) s₁ l₁ rfl).1
      have hv₁ := v_co (μ := μ) (W := W) S hk₁ hnd₁ (f := Fn.add) rfl
      have hl₁ := v_lit (env := envOf c p μ y W g t) S.ev ((hops₁ l₁ (by simp)).trans hk₁) hl hlq
      obtain ⟨-, -, -, hsub₁⟩ := t.co_ok (t.evaluable_node S.ev hk₁).1 hnd₁
      have hR := one_of_forall₂ hF
      have hA₁ := hargs a₁ (by simp)
      simp only at h
      refine inv_shaped S hls h fun cc ⟨iv, hiv⟩ hi => ?_
      have hsv : t.v (envOf c p μ y W g t) s₁ cc = p.ev p.zeroVec (modelAt c p μ y n) W e ⟨iv, hiv⟩ := by
        rcases hcs with ⟨w', hw'⟩ | hsc
        · rw [hw'] at hs₁
          have hw'₁ := oneOf_mem hs₁.1
          have hw'a : w' ∈ t.labelsOf a₁ := by
            simpa [Valued.labelsOf, hnd₁, Term.Node.labels] using hsub₁ s₁ (by simp) w' hw'₁.1
          rcases hR with ⟨v, hv', hwv⟩ | hsc'
          · simp only at hv'
            rw [hv'] at hA₁
            obtain rfl : w' = v := oneOf_unique (by decide) hA₁.1 hw'a hw'₁.2.1
            obtain rfl : cc w' = iv := hi w' hwv
            rw [hs₁.2 cc hiv, hδs, ha0]
            simp
          · simp only at hsc'
            rw [hsc'] at hA₁
            exact absurd (hw'₁.2.1.symm.trans (units_mem hA₁.1 hw'a)) (by decide)
        · rw [hsc] at hs₁
          rw [hs₁.2 cc ⟨iv, hiv⟩, hδs, ha0]
          simp
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_rsqrt]
      rw [hv₁]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_add]
      rw [hsv, hl₁, evAt_map, hk0]
      have h0 := Expr.nonneg_ev p (modelAt c p μ y n) W S.wf hnn ⟨iv, hiv⟩
      simp [ScalarMap.fn, max_eq_left h0]
    · rw [if_neg hx] at h
      refuse h
  all_goals refuse h

/-- Tie the finite pointwise compiler to the valued term's map catalogue. -/
theorem point_cases {fn : String} {f : Fn} {b : Ctx.Point} (hf : Fn.ofName fn = some f)
    (hb : Ctx.point fn = some b) :
    (f = .relu ∧ b = .kernel .relu) ∨ (f = .tanh ∧ b = .kernel .tanh) ∨
    (f = .silu ∧ b = .kernel .silu) ∨ (f = .sigmoid ∧ b = .sigmoid) := by
  cases h : Kernel.ofName fn with
  | none =>
    simp only [Ctx.point, h] at hb
    split at hb
    next hn =>
      obtain rfl := beq_iff_eq.mp hn
      simp_all [Fn.ofName]
    · contradiction
  | some k =>
    simp only [Ctx.point, h, Option.some.injEq] at hb
    subst b
    unfold Kernel.ofName at h
    split at h <;> simp_all [Fn.ofName]

theorem point_move {fn : String} {f : Fn} {b : Ctx.Point} (hf : Fn.ofName fn = some f)
    (hb : Ctx.point fn = some b) :
    f = .relu ∨ f = .tanh ∨ f = .silu ∨ f = .rsqrt ∨ f = .sigmoid := by
  rcases point_cases hf hb with ⟨rfl,_⟩ | ⟨rfl,_⟩ | ⟨rfl,_⟩ | ⟨rfl,_⟩ <;> simp

theorem ev_sigmoid (a : Expr) (i : Fin n) :
    p.ev p.zeroVec μ W (Ctx.Point.sigmoid.apply a) i = Ops.sigmoid (p.ev p.zeroVec μ W a i) := by
  rw [Ctx.Point.apply, Prog.ev_mul, Prog.ev_add, Prog.ev_act, Prog.ev_mul,
    Prog.ev_lit, Prog.ev_lit, Ops.sigmoid_real, ActLower.sigmoid_eq_tanh_half]
  simp only [Kernel.fn, Ops.tanhAct_real]
  push_cast
  ring_nf

theorem ev_point {fn : String} {f : Fn} {b : Ctx.Point} (hf : Fn.ofName fn = some f)
    (hb : Ctx.point fn = some b) (a : Expr) (i : Fin n) :
    p.ev p.zeroVec μ W (b.apply a) i = f.apply [p.ev p.zeroVec μ W a i] := by
  rcases point_cases hf hb with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  all_goals first | rfl | exact ev_sigmoid _ _

theorem inv_co (S : Setup c p y g t n D) {fw : Wires} {pre : Array Cls} {k : Nat} {ls : List Nat}
    {fn : String} {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args)
    (hfi : ∀ a < k, FInv c p μ y W g t a (pre.getD a default)) {cl : Cls}
    (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hargs : ∀ a ∈ args, FInv c p μ y W g t a (pre.getD a default) := fun a ha => hfi a (hops a ha)
  obtain ⟨f, hf, -, -⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have hmv := move_co S.ev S.move hk hnd hf
  have hv := v_co (μ := μ) (W := W) S hk hnd hf
  unfold Ctx.node at h
  simp only [ctxOf, hnd, hls] at h
  unfold Ctx.co at h
  simp only [hf] at h
  split at h
  next o kk e x b y hcl =>
    obtain ⟨a₁, a₂, rfl⟩ : ∃ a₁ a₂, args = [a₁, a₂] := List.length_eq_two.1 (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha₁ := hargs a₁ (by simp)
    have ha₂ := hargs a₂ (by simp)
    rw [hcl.1] at ha₁
    rw [hcl.2] at ha₂
    by_cases hc : (b.isLit 1 && oneOf (axOf c g D t) .fixed ls == some o) = true
    · rw [if_pos hc] at h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      obtain rfl := Expr.isLit_eq hc.1
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hc.2, fun cc hc' => ?_⟩
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
      rw [ha₁.2 cc hc', ha₂.2 cc ⟨0, S.pos⟩, hmv.1 rfl a₁ a₂ rfl, evAt_lit,
        show ((x + y : ℚ) : ℝ) = x + y by push_cast; ring, ← rpow_pair S.pos]
      push_cast
      ring
    · rw [if_neg hc] at h
      refuse h
  next b y o kk e x hcl =>
    obtain ⟨a₁, a₂, rfl⟩ : ∃ a₁ a₂, args = [a₁, a₂] := List.length_eq_two.1 (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha₁ := hargs a₁ (by simp)
    have ha₂ := hargs a₂ (by simp)
    rw [hcl.1] at ha₁
    rw [hcl.2] at ha₂
    by_cases hc : (b.isLit 1 && oneOf (axOf c g D t) .fixed ls == some o) = true
    · rw [if_pos hc] at h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      obtain rfl := Expr.isLit_eq hc.1
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hc.2, fun cc hc' => ?_⟩
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
      rw [ha₁.2 cc ⟨0, S.pos⟩, ha₂.2 cc hc', hmv.1 rfl a₁ a₂ rfl, evAt_lit,
        show ((x + y : ℚ) : ℝ) = y + x by push_cast; ring, ← rpow_pair S.pos]
      push_cast
      ring
    · rw [if_neg hc] at h
      refuse h
  next o e x b y hcl =>
    obtain ⟨a₁, a₂, rfl⟩ : ∃ a₁ a₂, args = [a₁, a₂] := List.length_eq_two.1 (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha₁ := hargs a₁ (by simp)
    have ha₂ := hargs a₂ (by simp)
    rw [hcl.1] at ha₁
    rw [hcl.2] at ha₂
    by_cases hc : (b.isLit 1 && oneOf (axOf c g D t) .band ls == some o) = true
    · rw [if_pos hc] at h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      obtain rfl := Expr.isLit_eq hc.1
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hc.2, ha₁.2.1, fun cc hc' i => ?_⟩
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
      rw [ha₁.2.2 cc hc' i, ha₂.2 cc ⟨0, S.pos⟩, hmv.1 rfl a₁ a₂ rfl, evAt_lit,
        show ((x + y : ℚ) : ℝ) = x + y by push_cast; ring, ← rpow_pair S.pos]
      push_cast
      ring
    · rw [if_neg hc] at h
      refuse h
  next b y o e x hcl =>
    obtain ⟨a₁, a₂, rfl⟩ : ∃ a₁ a₂, args = [a₁, a₂] := List.length_eq_two.1 (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha₁ := hargs a₁ (by simp)
    have ha₂ := hargs a₂ (by simp)
    rw [hcl.1] at ha₁
    rw [hcl.2] at ha₂
    by_cases hc : (b.isLit 1 && oneOf (axOf c g D t) .band ls == some o) = true
    · rw [if_pos hc] at h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      obtain rfl := Expr.isLit_eq hc.1
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hc.2, ha₂.2.1, fun cc hc' i => ?_⟩
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
      rw [ha₁.2 cc ⟨0, S.pos⟩, ha₂.2.2 cc hc' i, hmv.1 rfl a₁ a₂ rfl, evAt_lit,
        show ((x + y : ℚ) : ℝ) = y + x by push_cast; ring, ← rpow_pair S.pos]
      push_cast
      ring
    · rw [if_neg hc] at h
      refuse h
  next o es x hcl =>
    obtain ⟨a, rfl⟩ := one_of_length (l := args) (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha := hargs a (by simp)
    rw [hcl] at ha
    split at h
    next b hb =>
      split at h
      next hc =>
        obtain rfl := ((pure_ok_iff _ _).1 h).symm
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        obtain ⟨rfl, ho⟩ := hc
        obtain ⟨hk0,ha0⟩ := hmv.2.2.2.2 (point_move hf hb) a rfl
        refine ⟨by rw [hls, axAt_eq S.wd]; exact ho, by simp [ha.2.1], fun cc hr i => ?_⟩
        rw [Array.size_map] at hr
        rw [hv]
        simp only [List.map_cons, List.map_nil, ha.2.2 _ hr i, ha0, hk0, Rat.cast_zero, sub_zero, Real.rpow_zero,
          one_mul, Array.getD_eq_getD_getElem?, Array.getElem?_map, Array.getElem?_eq_getElem hr, Option.map_some,
          Option.getD_some]
        exact (ev_point (μ := modelAt c p μ y n) (p := p) (W := W) hf hb _ i).symm
      · refuse h
    · refuse h
  next o w es x b y hcl =>
    obtain ⟨a₁, a₂, rfl⟩ : ∃ a₁ a₂, args = [a₁, a₂] := List.length_eq_two.1 (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha₁ := hargs a₁ (by simp)
    have ha₂ := hargs a₂ (by simp)
    rw [hcl.1] at ha₁
    rw [hcl.2] at ha₂
    by_cases hc : (b.isLit 1 && bandRow (axOf c g D t) ls == some (o, w)) = true
    · rw [if_pos hc] at h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      obtain rfl := Expr.isLit_eq hc.1
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hc.2, ha₁.2.1, fun cc hc' hr => ?_⟩
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
      rw [ha₁.2.2 cc hc' hr, ha₂.2 cc ⟨0, S.pos⟩, hmv.1 rfl a₁ a₂ rfl, evAt_lit,
        show ((x + y : ℚ) : ℝ) = x + y by push_cast; ring, ← rpow_pair S.pos]
      push_cast
      ring
    · rw [if_neg hc] at h
      refuse h
  next b y o w es x hcl =>
    obtain ⟨a₁, a₂, rfl⟩ : ∃ a₁ a₂, args = [a₁, a₂] := List.length_eq_two.1 (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha₁ := hargs a₁ (by simp)
    have ha₂ := hargs a₂ (by simp)
    rw [hcl.1] at ha₁
    rw [hcl.2] at ha₂
    by_cases hc : (b.isLit 1 && bandRow (axOf c g D t) ls == some (o, w)) = true
    · rw [if_pos hc] at h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      obtain rfl := Expr.isLit_eq hc.1
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hc.2, ha₂.2.1, fun cc hc' hr => ?_⟩
      rw [hv]
      simp only [List.map_cons, List.map_nil, Fn.apply_real_mul]
      rw [ha₁.2 cc ⟨0, S.pos⟩, ha₂.2.2 cc hc' hr, hmv.1 rfl a₁ a₂ rfl, evAt_lit,
        show ((x + y : ℚ) : ℝ) = y + x by push_cast; ring, ← rpow_pair S.pos]
      push_cast
      ring
    · rw [if_neg hc] at h
      refuse h
  next o w es x hcl =>
    obtain ⟨a, rfl⟩ := one_of_length (l := args) (by simpa using congrArg List.length hcl)
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcl
    have ha := hargs a (by simp)
    rw [hcl] at ha
    split at h
    next b hb =>
      split at h
      next hc =>
        obtain rfl := ((pure_ok_iff _ _).1 h).symm
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        obtain ⟨rfl, ho⟩ := hc
        obtain ⟨hk0,ha0⟩ := hmv.2.2.2.2 (point_move hf hb) a rfl
        refine ⟨by rw [hls, axAt_eq S.wd]; exact ho, by simp [ha.2.1], fun cc hc' hr => ?_⟩
        rw [Array.size_map] at hr
        rw [hv]
        simp only [List.map_cons, List.map_nil, ha.2.2 _ hc' hr, ha0, hk0, Rat.cast_zero, sub_zero, Real.rpow_zero,
          one_mul, Array.getD_eq_getD_getElem?, Array.getElem?_map, Array.getElem?_eq_getElem hr, Option.map_some,
          Option.getD_some]
        exact (ev_point (μ := modelAt c p μ y n) (p := p) (W := W) hf hb _ _).symm
      · refuse h
    · refuse h
  next => exact inv_coRow S hk hnd hls hfi hf h

/-! ### Reductions -/

theorem count_ones (ext : Nat → Nat) {ls : List Nat} (h1 : ∀ l ∈ ls, ext l = 1) : Valued.count ext ls = 1 := by
  unfold Valued.count
  rw [List.map_congr_left h1, List.map_const', ← List.prod_eq_foldl]
  simp

theorem count_row (ext : Nat → Nat) {over : List Nat} (hnd : over.Nodup) {w n : Nat} (hw : w ∈ over)
    (hext : ext w = n) (h1 : ∀ l ∈ over, l ≠ w → ext l = 1) : Valued.count ext over = n := by
  unfold Valued.count
  rw [← List.prod_eq_foldl]
  induction over with
  | nil => simp at hw
  | cons l ls ih =>
    rw [List.nodup_cons] at hnd
    rw [List.map_cons, List.prod_cons]
    by_cases hl : l = w
    · subst hl
      have : ∀ l' ∈ ls, ext l' = 1 := fun l' hl' => h1 l' (List.mem_cons_of_mem _ hl') (fun h => hnd.1 (h ▸ hl'))
      rw [List.map_congr_left this, List.map_const', List.prod_replicate, one_pow, hext, mul_one]
    · rw [h1 l List.mem_cons_self hl, one_mul]
      exact ih hnd.2 ((List.mem_cons.1 hw).resolve_left (Ne.symm hl)) fun l' hl' => h1 l' (List.mem_cons_of_mem _ hl')

theorem inv_red (S : Setup c p y g t n D) {fw : Wires} {pre : Array Cls} {k a : Nat}
    {ls over : List Nat} {b : Bool} (hk : k < t.term.nodes.size) (hnd : t.nd k = .red ls over a b)
    (ha : FInv c p μ y W g t a (pre.getD a default)) {cl : Cls}
    (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : FInv c p μ y W g t k cl := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hδ := move_one S.ev S.move hk (Or.inr ⟨ls, over, b, hnd⟩)
  obtain ⟨hw, hvk, hnodup, -⟩ := t.red_ok (t.evaluable_node S.ev hk).1 hnd
  have hond : over.Nodup := hnodup.of_append_right
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  unfold Ctx.node at h
  simp only [ctxOf, hnd, liftE_except, hls] at h
  by_cases hmax : (ctxOf c g t D).isMax k = true
  · simp only [ctxOf] at hmax
    rw [if_pos hmax] at h
    refuse h
  simp only [ctxOf] at hmax
  rw [if_neg hmax] at h
  set env := envOf c p μ y W g t
  have hv : ∀ cc, t.v env k cc = if (ctxOf c g t D).isMean k then boxSum env.ext over (t.v env a) cc /
      (Valued.count env.ext over : ℝ) else boxSum env.ext over (t.v env a) cc := fun cc => by
    rw [t.v_fix S.ev _ hk]
    unfold Valued.step Ctx.isMean
    rw [hnd]
    simp only [ctxOf]
    rw [hvk]
    cases hw <;> simp_all [Ctx.isMax]
  split at h
  · rename_i w e x hcl
    rw [hcl] at ha
    by_cases hcond : (over.contains w && units (axOf c g D t) (over.erase w) && units (axOf c g D t) ls) = true
    · rw [if_pos hcond] at h
      simp only [Bool.and_eq_true, List.contains_iff_mem] at hcond
      obtain ⟨⟨hwo, hun⟩, hul⟩ := hcond
      rw [Time.bind_ok] at h
      obtain ⟨bb, hbb, h⟩ := h
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      have haxw := (oneOf_mem ha.1).2.1
      have h1 : ∀ l ∈ over, l ≠ w → env.ext l = 1 := fun l hl hlw =>
        envOf_ext_unit c p μ y W g t (by rw [axAt_eq S.wd]; exact units_mem hun (List.mem_erase_of_ne hlw |>.2 hl))
      have hsum := boxSum_row env.ext hond hwo (envOf_ext_width c p μ y W g t haxw) h1
        (G := fun j => (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) * p.ev p.zeroVec (modelAt c p μ y n) W e j)
        (P := fun _ => True) (fun c' _ hc' => ha.2 c' hc') (fun _ _ _ _ _ => trivial)
      have hcount := count_row env.ext hond hwo (envOf_ext_width c p μ y W g t haxw) h1
      have hins := (idxIn_ok hbb).1
      obtain ⟨ins, hins', hbe, -⟩ := S.wf.instr bb (List.getElem?_eq_some_iff.1 hins).1
      rw [hins] at hins'
      obtain rfl := Option.some.inj hins'
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hul, fun cc i => ?_⟩
      rw [hv, hsum _ trivial, hδ, Prog.ev_mom (z := p.zeroVec) p (modelAt c p μ y n) W S.wf hins hbe, ← Finset.mul_sum]
      by_cases hm : (ctxOf c g t D).isMean k = true
      · simp only [ctxOf] at hm
        simp only [hm, ite_true]
        rw [hcount]
        ring
      · simp only [ctxOf, Bool.not_eq_true] at hm
        simp only [hm, Bool.false_eq_true, ite_false]
        push_cast
        rw [show (x : ℝ) + 1 - nodeMove c y g t a = ((x : ℝ) - nodeMove c y g t a) + 1 by ring,
          Real.rpow_add_one hn'.ne']
        field_simp
    · rw [if_neg hcond] at h
      refuse h
  · rename_i e x hcl
    rw [hcl] at ha
    split_ifs at h with hun
    · refine inv_shaped S hls h fun cc i _ => ?_
      have h1 : ∀ l ∈ over, env.ext l = 1 := fun l hl =>
        envOf_ext_unit c p μ y W g t (by rw [axAt_eq S.wd]; exact units_mem hun hl)
      have hbox : boxSum env.ext over (t.v env a) cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
          p.ev p.zeroVec (modelAt c p μ y n) W e i :=
        boxSum_ones env.ext h1 (P := fun _ => True) (fun c' _ => ha.2 c' i) (fun _ _ _ _ => trivial) cc trivial
      rw [hv, hbox, hδ, count_ones env.ext h1]
      all_goals simp
    all_goals refuse h
  · refuse h
  · rename_i o w es x hcl
    rw [hcl] at ha
    by_cases hcond : (over.contains o && units (axOf c g D t) (over.erase o) &&
        oneOf (axOf c g D t) .width ls == some w) = true
    · rw [if_pos hcond] at h
      simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at hcond
      obtain ⟨⟨hoo, hun⟩, hwl⟩ := hcond
      obtain rfl := ((pure_ok_iff _ _).1 h).symm
      obtain ⟨-, -, haxo, -, -⟩ := bandRow_spec ha.1
      have h1 : ∀ l ∈ over, l ≠ o → env.ext l = 1 := fun l hl hlo =>
        envOf_ext_unit c p μ y W g t (by rw [axAt_eq S.wd]; exact units_mem hun ((List.mem_erase_of_ne hlo).2 hl))
      have hext : env.ext o = es.size := (envOf_ext_band c p μ y W g t haxo).trans ha.2.1.symm
      have hwo : w ∉ over := fun h' => List.disjoint_of_nodup_append hnodup (oneOf_mem hwl).1 h'
      refine ⟨by rw [hls, axAt_eq S.wd]; exact hwl, fun cc hc => ?_⟩
      have hsum := boxSum_row env.ext hond hoo hext h1
        (G := fun r : Fin es.size => (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
          p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) ⟨cc w, hc⟩)
        (P := fun z => z w = cc w) (fun z hz hzo => by
          rw [ha.2.2 z (hz ▸ hc) hzo]
          congr 2
          exact Fin.ext hz)
        (fun z l j hl hz => by rw [Term.Coord.set_ne _ _ (fun h' => hwo (h' ▸ hl)), hz]) cc rfl
      have hcount := count_row env.ext hond hoo hext h1
      have hes : p.ev p.zeroVec (modelAt c p μ y n) W (Expr.sum es.toList) ⟨cc w, hc⟩ =
          ∑ r ∈ Finset.range es.size, p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) ⟨cc w, hc⟩ := by
        rw [ev_exprSum, array_sum es (.lit 0)]
      rw [hv, hsum, hδ, Fin.sum_univ_eq_sum_range (fun r => (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t a) *
        p.ev p.zeroVec (modelAt c p μ y n) W (es.getD r (.lit 0)) ⟨cc w, hc⟩), ← Finset.mul_sum]
      by_cases hm : (ctxOf c g t D).isMean k = true
      · simp only [ctxOf] at hm
        simp only [hm, ite_true, evAt_mul, evAt_lit, hes, hcount]
        push_cast
        ring
      · simp only [ctxOf, Bool.not_eq_true] at hm
        simp only [hm, Bool.false_eq_true, ite_false, hes]
    · rw [if_neg hcond] at h
      refuse h
  all_goals refuse h

theorem einBand_ok {ls args : List Nat} {lf o : Nat} {es : Array Expr} {x : ℚ} {cl : Cls}
    (hD : widthAxis c = some D)
    (h : (ctxOf c g t D).einBand (Entries.lookup p) ls args lf o es x = .ok cl) :
    ∃ q w j k s, g.param = some q ∧ oneOf (axAt c g t) .width ls = some w ∧
      Protocol.str g.fields "law" "-" = "gaussian" ∧ t.labelsOf lf = [w,o] ∧ t.summed ls args = [o] ∧
      (Entries.lookup p).block q g.out es.size = .ok j ∧ idxIn p.params q = .ok k ∧ sigma c g q = .ok s ∧
      cl = .row w (Ctx.synthesise j k es) (x + s) := by
  unfold Ctx.einBand at h
  simp only [ctxOf, liftE_except, ← axAt_eq hD, Ctx.law] at h
  rw [Time.bind_ok] at h
  obtain ⟨q, hq, h⟩ := h
  split at h
  next w hw =>
    split at h
    · refuse h
    next hc =>
      simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at hc
      rw [Time.bind_ok] at h
      obtain ⟨j, hj, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨k, hk, h⟩ := h
      rw [Time.bind_ok] at h
      obtain ⟨sg, hs, h⟩ := h
      exact ⟨q,w,j,k,sg,param_ok hq,hw,hc.1.1,hc.1.2,hc.2,hj,hk,hs,((pure_ok_iff _ _).1 h).symm⟩
  · refuse h

theorem inv_einBand (S : Setup c p y g t n D) {k a lf o : Nat} {ls args : List Nat} {es : Array Expr} {x : ℚ}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hlfk : lf < k) (ha : FInv c p μ y W g t a (.band o es x)) (hlf : FInv c p μ y W g t lf .param)
    {cl : Cls} (h : (ctxOf c g t D).einBand (Entries.lookup p) ls args lf o es x = .ok cl) :
    FInv c p μ y W g t k cl := by
  obtain ⟨q,w,j,kk,s,hq,hw,hlaw,hlb,hsum,hj,hkk,hs,rfl⟩ := einBand_ok S.wd h
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf.1.choose_spec).1 hlf.2
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [move_ein S.ev S.move hk hnd]
    rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
  have haxo := (oneOf_mem ha.1).2.1
  have haxw := (oneOf_mem hw).2.1
  have hwo : w ≠ o := by
    rintro rfl
    rw [haxo] at haxw
    contradiction
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
  have hsc := param_scale S.pos S.mem S.sh hq hs hmem (μ := μ) (y := y)
  rw [hidx] at hsc
  refine ⟨by rw [hls]; exact hw, fun cc hc => ?_⟩
  have hext : (envOf c p μ y W g t).ext o = es.size := (envOf_ext_band haxo).trans ha.2.1.symm
  rw [v_ein_pair S hk hnd hargs hsum hext, ← Fin.sum_univ_eq_sum_range, synthesise_eq hj, hδk,
    Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [ha.2.2 _ (by simp) ⟨cc w, hc⟩, v_param S (hlfk.trans hk) hlf, hlb, paramAt_leaf hq]
  simp only [List.map_cons, List.map_nil, Term.Coord.set_apply, if_neg hwo, ite_true]
  rw [List.filter_cons_of_pos (by simp [haxw]), List.filter_cons_of_pos (by simp [haxo]), List.filter_nil]
  simp only [List.map_cons, List.map_nil, haxw, haxo, hlaw, Term.Coord.set_apply, if_neg hwo, ite_true]
  rw [hidx, hsc, coord, dif_pos hc]
  push_cast
  rw [← rpow_pair S.pos]
  ring

theorem inv_ein (S : Setup c p y g t n D) {fw : Wires} {pre : Array Cls} {k : Nat}
    {ls args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args)
    (hfi : ∀ a < k, FInv c p μ y W g t a (pre.getD a default))
    (hrf : ∀ a < k, ∀ f, pre.getD a default = .sel f → rootFixed c g t = false) {cl : Cls}
    (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : FInv c p μ y W g t k cl := by
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  unfold Ctx.node at h
  simp only [ctxOf, hnd, hls] at h
  generalize hA : args = A at h
  split at h
  next a lf w e x hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    have hlf := hfi lf (hops lf (by simp [hargs]))
    rw [hcl.1] at ha
    rw [hcl.2.1] at hlf
    exact inv_einRow S hk hnd (Or.inl hargs) (hops a (by simp [hargs])) (hops lf (by simp [hargs])) ha hlf h
  next lf a w e x hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    have hlf := hfi lf (hops lf (by simp [hargs]))
    rw [hcl.2.1] at ha
    rw [hcl.1] at hlf
    exact inv_einRow S hk hnd (Or.inr hargs) (hops a (by simp [hargs])) (hops lf (by simp [hargs])) ha hlf h
  next a lf f hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    have hlf := hfi lf (hops lf (by simp [hargs]))
    rw [hcl.1] at ha
    rw [hcl.2.1] at hlf
    exact inv_einSel S hk hnd (Or.inl hargs) (hops a (by simp [hargs])) (hops lf (by simp [hargs])) ha hlf
      (hrf a (hops a (by simp [hargs])) f hcl.1) h
  next lf a f hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    have hlf := hfi lf (hops lf (by simp [hargs]))
    rw [hcl.2.1] at ha
    rw [hcl.1] at hlf
    exact inv_einSel S hk hnd (Or.inr hargs) (hops a (by simp [hargs])) (hops lf (by simp [hargs])) ha hlf
      (hrf a (hops a (by simp [hargs])) f hcl.2.1) h
  next a lf w e x hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    have hlf := hfi lf (hops lf (by simp [hargs]))
    rw [hcl.1] at ha
    rw [hcl.2.1] at hlf
    exact inv_einBand S hk hnd (Or.inl hargs) (hops lf (by simp [hargs])) ha hlf h
  next lf a w e x hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    have hlf := hfi lf (hops lf (by simp [hargs]))
    rw [hcl.2.1] at ha
    rw [hcl.1] at hlf
    exact inv_einBand S hk hnd (Or.inr hargs) (hops lf (by simp [hargs])) ha hlf h
  next a lf o w es x hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    rw [hcl.1] at ha
    exact inv_einRows S hk hnd (Or.inl hargs) ha h
  next lf a o w es x hcl =>
    rw [← hA] at h
    have hargs := hA
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcl
    have ha := hfi a (hops a (by simp [hargs]))
    rw [hcl.2.1] at ha
    exact inv_einRows S hk hnd (Or.inr hargs) ha h
  · refuse h

theorem ein_wit (S : Setup c p y g t n D) {a lf w : Nat} {ls args : List Nat} {e : Expr} {x : ℚ} {cl : Cls}
    (h : (ctxOf c g t D).einRow (Entries.lookup p) ls args lf w e x = .ok cl)
    (hargs : args = [a, lf] ∨ args = [lf, a]) (hlf : FInv c p μ y W g t lf .param) :
    EinW c g t ls args a w ∨ ∃ o b, bandRow (axAt c g t) ls = some (o, b) := by
  unfold Ctx.einRow at h
  simp only [ctxOf, liftE_except, ← axAt_eq S.wd, Ctx.law] at h
  rw [Time.bind_ok] at h
  obtain ⟨q, hq, h⟩ := h
  by_cases hlaw : (Protocol.str g.fields "law" "-" != "gaussian") = true
  · rw [if_pos hlaw] at h
    refuse h
  rw [if_neg hlaw] at h
  by_cases hsum : (oneOf (axAt c g t) .width (t.summed ls args) != some w ||
      !(args.all fun i => Ctx.joined (t.summed ls args) (t.labelsOf i))) = true
  · rw [if_pos hsum] at h
    refuse h
  rw [if_neg hsum] at h
  simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.not_eq_false, bne_iff_ne, not_or, not_not,
    Ctx.joined, List.all_eq_true, List.contains_iff_mem] at hsum
  simp only [bne_iff_ne, not_not] at hlaw
  split at h
  · refuse h
  split at h
  next b a' hlb =>
    by_cases ha' : (a' != w) = true
    · rw [if_pos ha'] at h
      refuse h
    rw [if_neg ha'] at h
    simp only [bne_iff_ne, ne_eq, not_not] at ha'
    subst ha'
    by_cases hb1 : (axAt c g t b == some Ax.width && oneOf (axAt c g t) Ax.width ls == some b) = true
    · simp only [Bool.and_eq_true, beq_iff_eq] at hb1
      exact Or.inl ⟨lf, b, q, hargs, hlf.1, hlf.2, hlb, hsum.2 a (by rcases hargs with rfl | rfl <;> simp), param_ok hq, hlaw, .width, hb1.2⟩
    rw [if_neg hb1] at h
    by_cases hb2 : (axAt c g t b == some Ax.fixed && oneOf (axAt c g t) Ax.fixed ls == some b) = true
    · simp only [Bool.and_eq_true, beq_iff_eq] at hb2
      exact Or.inl ⟨lf, b, q, hargs, hlf.1, hlf.2, hlb, hsum.2 a (by rcases hargs with rfl | rfl <;> simp), param_ok hq, hlaw, .fixed, hb2.2⟩
    rw [if_neg hb2] at h
    split at h
    next hb =>
      simp only [Bool.and_eq_true, beq_iff_eq] at hb
      exact Or.inl ⟨lf, b, q, hargs, hlf.1, hlf.2, hlb, hsum.2 a (by rcases hargs with rfl | rfl <;> simp), param_ok hq, hlaw, .band, hb.2⟩
    · refuse h
  next =>
    rw [axAt_eq S.wd] at h
    unfold Ctx.einBlock at h
    simp only [liftE_except] at h
    rw [Time.bind_ok] at h
    obtain ⟨⟨q', o, b⟩, hblk, -⟩ := h
    obtain ⟨-, -, -, -, -, -, -, -, hshape⟩ := block_ok hblk
    exact Or.inr ⟨o, b, by rw [axAt_eq S.wd]; exact (hshape rfl).2⟩
  next => refuse h

theorem wit_node (S : Setup c p y g t n D) {fw : Wires} {pre : Array Cls} {k : Nat} {cl : Cls}
    (hk : k < t.term.nodes.size) (hfi : ∀ a < k, FInv c p μ y W g t a (pre.getD a default))
    (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : Wit c g t (pre.getD · default) k := by
  have hops : ∀ a ∈ (t.nd k).operands, a < k := (t.evaluable_node S.ev hk).2.1
  refine ⟨fun ls args hnd a ha w hcl => ?_, fun ls over a b hnd => ?_⟩
  · beta_reduce at hcl
    have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
    unfold Ctx.node at h
    simp only [ctxOf, hnd, hls] at h
    generalize hA : args = A at h
    split at h
    next a' lf w' e' x' hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      obtain rfl : a = a' := by
        rw [hargs] at ha
        rcases List.mem_pair.1 ha with rfl | rfl
        · rfl
        · rw [hcls.2.1] at hcl
          cases hcl
      rw [hcls.1] at hcl
      cases hcl
      have hlf := hfi lf (hops lf (by simp [hnd, Term.Node.operands, hargs]))
      rw [hcls.2.1] at hlf
      subst hargs
      exact ein_wit S h (Or.inl rfl) hlf
    next lf a' w' e' x' hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      obtain rfl : a = a' := by
        rw [hargs] at ha
        rcases List.mem_pair.1 ha with rfl | rfl
        · rw [hcls.1] at hcl
          cases hcl
        · rfl
      rw [hcls.2.1] at hcl
      cases hcl
      have hlf := hfi lf (hops lf (by simp [hnd, Term.Node.operands, hargs]))
      rw [hcls.1] at hlf
      subst hargs
      exact ein_wit S h (Or.inr rfl) hlf
    next a' lf f hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      rw [hargs] at ha
      rcases List.mem_pair.1 ha with rfl | rfl
      · rw [hcls.1] at hcl
        cases hcl
      · rw [hcls.2.1] at hcl
        cases hcl
    next lf a' f hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      rw [hargs] at ha
      rcases List.mem_pair.1 ha with rfl | rfl
      · rw [hcls.1] at hcl
        cases hcl
      · rw [hcls.2.1] at hcl
        cases hcl
    next a' lf w' e' x' hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      obtain rfl : a = a' := by
        rw [hargs] at ha
        rcases List.mem_pair.1 ha with rfl | rfl
        · rfl
        · rw [hcls.2.1] at hcl
          cases hcl
      rw [hcls.1] at hcl
      cases hcl
      have hlf := hfi lf (hops lf (by simp [hnd, Term.Node.operands, hargs]))
      rw [hcls.2.1] at hlf
      subst hargs
      obtain ⟨q,b,_,_,_,hq,hb,hlaw,hlb,hsum,-⟩ := einBand_ok S.wd h
      have hva := hfi a (hops a (by simp [hnd, Term.Node.operands]))
      rw [hcls.1] at hva
      obtain ⟨hm,hw,_⟩ := oneOf_mem hva.1
      refine Or.inl ⟨lf,b,q,Or.inl rfl,hlf.1,hlf.2,?_,?_,hq,hlaw,.width,hb⟩
      · simp [hlb, hw, (oneOf_mem hb).2.1]
      · simpa [hsum] using hm
    next lf a' w' e' x' hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      obtain rfl : a = a' := by
        rw [hargs] at ha
        rcases List.mem_pair.1 ha with rfl | rfl
        · rw [hcls.1] at hcl
          cases hcl
        · rfl
      rw [hcls.2.1] at hcl
      cases hcl
      have hlf := hfi lf (hops lf (by simp [hnd, Term.Node.operands, hargs]))
      rw [hcls.1] at hlf
      subst hargs
      obtain ⟨q,b,_,_,_,hq,hb,hlaw,hlb,hsum,-⟩ := einBand_ok S.wd h
      have hva := hfi a (hops a (by simp [hnd, Term.Node.operands]))
      rw [hcls.2.1] at hva
      obtain ⟨hm,hw,_⟩ := oneOf_mem hva.1
      refine Or.inl ⟨lf,b,q,Or.inr rfl,hlf.1,hlf.2,?_,?_,hq,hlaw,.width,hb⟩
      · simp [hlb, hw, (oneOf_mem hb).2.1]
      · simpa [hsum] using hm
    next a' lf o' w' es' x' hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      rw [hargs] at ha
      rcases List.mem_pair.1 ha with rfl | rfl
      · rw [hcls.1] at hcl
        cases hcl
      · rw [hcls.2.1] at hcl
        cases hcl
    next lf a' o' w' es' x' hcls =>
      rw [← hA] at h
      have hargs := hA
      simp only [List.map_cons, List.map_nil, List.cons.injEq] at hcls
      rw [hargs] at ha
      rcases List.mem_pair.1 ha with rfl | rfl
      · rw [hcls.1] at hcl
        cases hcl
      · rw [hcls.2.1] at hcl
        cases hcl
    · refuse h
  · have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
    unfold Ctx.node at h
    simp only [ctxOf, hnd, liftE_except, hls] at h
    by_cases hmax : (ctxOf c g t D).isMax k = true
    · simp only [ctxOf] at hmax
      rw [if_pos hmax] at h
      refuse h
    simp only [ctxOf] at hmax
    rw [if_neg hmax] at h
    refine ⟨fun hv => hmax (by simp [Ctx.isMax, hv]), fun w e x hcl => ?_, fun e x hcl => ?_,
      fun o w es x hcl => ?_⟩ <;> beta_reduce at hcl
    · rw [hcl] at h
      simp only at h
      by_cases hcond : (over.contains w && units (axOf c g D t) (over.erase w) && units (axOf c g D t) ls) = true
      · simp only [Bool.and_eq_true, List.contains_iff_mem] at hcond
        exact ⟨hcond.1.1, by rw [axAt_eq S.wd]; exact hcond.1.2⟩
      · rw [if_neg hcond] at h
        refuse h
    · rw [hcl] at h
      simp only at h
      by_cases hcond : units (axOf c g D t) over = true
      · rw [axAt_eq S.wd]
        exact hcond
      · rw [if_neg hcond] at h
        refuse h
    · rw [hcl] at h
      simp only at h
      by_cases hcond : (over.contains o && units (axOf c g D t) (over.erase o) &&
          oneOf (axOf c g D t) .width ls == some w) = true
      · simp only [Bool.and_eq_true, List.contains_iff_mem] at hcond
        exact ⟨hcond.1.1, by rw [axAt_eq S.wd]; exact hcond.1.2⟩
      · rw [if_neg hcond] at h
        refuse h

theorem nodes_finv (S : Setup c p y g t n D) {fw : Wires} (hfw : FwOk c p μ y W fw) {cs : Array Cls}
    (hsz : cs.size = t.term.nodes.size)
    (hstep : ∀ k < t.term.nodes.size, ∃ pre : Array Cls, pre.size = k ∧
      (∀ a < k, pre.getD a default = cs.getD a default) ∧
      (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok (cs.getD k default))
    (hrf : rootFixed c g t = true → ∀ a < t.term.nodes.size, ∀ f, cs.getD a default ≠ .sel f) :
    ∀ k < t.term.nodes.size, FInv c p μ y W g t k (cs.getD k default) := by
  intro k hk
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    obtain ⟨pre, -, hpre, hnode⟩ := hstep k hk
    have hfi : ∀ a < k, FInv c p μ y W g t a (pre.getD a default) := fun a ha => by
      rw [hpre a ha]
      exact ih a ha (ha.trans hk)
    have hrf' : ∀ a < k, ∀ f, pre.getD a default = .sel f → rootFixed c g t = false := fun a ha f hf => by
      cases hr : rootFixed c g t
      · rfl
      · exact absurd ((hpre a ha).symm.trans hf) (hrf hr a (ha.trans hk) f)
    have hops : ∀ a ∈ (t.nd k).operands, a < k := (t.evaluable_node S.ev hk).2.1
    cases hnd : t.nd k with
    | input i ls => exact inv_input S hfw hk hnd hnode
    | leaf ls => exact inv_leaf S hk hnd hnode
    | stop ls a => exact inv_stop S hk hnd (hfi a (hops a (by simp [hnd, Term.Node.operands]))) hnode
    | ein ls args => exact inv_ein S hk hnd hfi hrf' hnode
    | co ls fn args => exact inv_co S hk hnd hfi hnode
    | red ls over a b => exact inv_red S hk hnd (hfi a (hops a (by simp [hnd, Term.Node.operands]))) hnode
    | _ =>
      unfold Ctx.node at hnode
      simp [ctxOf, hnd] at hnode

/-- **The forward node invariant**: every node the check compiles meets `FInv`. -/
theorem nodes_inv (S : Setup c p y g t n D) {fw : Wires} (hfw : FwOk c p μ y W fw) {cs : Array Cls}
    (h : (ctxOf c g t D).nodes (Entries.lookup p) fw = .ok cs)
    (hrf : rootFixed c g t = true → ∀ a < t.term.nodes.size, ∀ f, cs.getD a default ≠ .sel f) :
    cs.size = t.term.nodes.size ∧ ∀ k < t.term.nodes.size, FInv c p μ y W g t k (cs.getD k default) ∧
      Wit c g t (cs.getD · default) k := by
  obtain ⟨hsz, hstep⟩ := foldlM_push_ok _ default h
  have hinv := nodes_finv S hfw hsz hstep hrf
  refine ⟨hsz, fun k hk => ⟨hinv k hk, ?_⟩⟩
  obtain ⟨pre, -, hpre, hnode⟩ := hstep k hk
  have hops : ∀ a ∈ (t.nd k).operands, a < k := (t.evaluable_node S.ev hk).2.1
  have hw := wit_node S hk (fun a ha => by rw [hpre a ha]; exact hinv a (ha.trans hk)) hnode
  refine ⟨fun ls args hnd a ha w hcl => hw.1 ls args hnd a ha w ?_, fun ls over a b hnd => ?_⟩
  · beta_reduce at hcl ⊢
    rw [hpre a (hops a (by simp [hnd, Term.Node.operands, ha]))]
    exact hcl
  · have := hpre a (hops a (by simp [hnd, Term.Node.operands]))
    simpa only [this] using hw.2 ls over a b hnd

end Inv

end TensorEngine.Core.Netsor
