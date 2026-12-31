/- On the checked suffix, the backward rules contribute one term per row. Its unknown part moves exactly as the
   compiled row's base constants (`bwdForm_eval`, `row_tie_gain`). -/
import TensorEngine.Proofs.Core.NetsorTermFwd
import TensorEngine.Proofs.Core.NetsorTermPasses
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Rules.Backward

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules TensorEngine.Solver TensorEngine.Core.Cert

/-! ### The rule form of a backward row -/

/-- Op `g`'s parameter scale and factor with its `sigma` and multiplier variables as unknowns; `mu` is dropped. -/
def ruleScales (c : Cert) (g : GOp) : Option ParamScales × Option Exp :=
  (g.param.map fun q => { sigma := (varOf c "sigma" q).map Exp.var, mu := none },
    match g.factor with
    | none => none
    | some (some e) => some e
    | some none => (varOf c "alpha" g.out).map Exp.var)

/-- Op `j`'s backward rule at every port at its `fieldsOf` fields and `ruleScales`, input sizes unit (the
    checked rules do not read them). -/
def ruleOutputs (c : Cert) (j : ℕ) (gr : Exp) : Option (List (Option Exp)) := do
  let (g, f, _) ← (fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩).toOption
  let op ← (Protocol.opInfo f).toOption
  let ctx ← (Protocol.context f).toOption
  let (p, factor) := ruleScales c g
  let (outs, _) ← ((Rules.backward op (op.inputSizes.map fun _ => Exp.one) gr p factor
    (c.withRanks (c.withStructures ctx.assumptions))).run {}).toOption
  pure outs

/-- The rule's result at each input slot. Keep repeated tensor names: two
    slots returning a term contribute twice. -/
def portTerms (t : String) : List String → List (Option Exp) → List Exp
  | x :: xs, g :: gs => (if x == t then g.toList else []) ++ portTerms t xs gs
  | _, _ => []

def contribution (c : Cert) (j : ℕ) (g : GOp) (t : String) (G : Exp) :=
  if g.ins.contains t then portTerms t g.ins ((ruleOutputs c j G).getD []) else []

/-- Every input slot of every reader, at the output's terms `F`. -/
def readers (c : Cert) (F : String → List Exp) (t : String) : List Exp :=
  (List.range c.ops.length).flatMap fun j =>
    match c.ops[j]? with
    | some g => (F g.out).flatMap (contribution c j g t)
    | none => []

/-- Tensor `t`'s gradient terms within `k` ops of the loss: a unit seed at the loss input plus `readers`. -/
def gradTerms (c : Cert) : ℕ → String → List Exp
  | 0, _ => []
  | k + 1, t => (if c.ops.any (fun g => g.loss && g.out == t) then [Exp.one] else []) ++ readers c (gradTerms c k) t

theorem gradTerms_succ (c : Cert) (k : ℕ) (t : String) : gradTerms c (k + 1) t =
    (if c.ops.any (fun g => g.loss && g.out == t) then [Exp.one] else []) ++ readers c (gradTerms c k) t := rfl

theorem flatMap_one {α β : Type} {l : List α} (hl : l.Nodup) {F : α → List β} {i : α} (hi : i ∈ l)
    (h : ∀ j ∈ l, j ≠ i → F j = []) : l.flatMap F = F i := by
  induction l with
  | nil => cases hi
  | cons a l ih =>
    rw [List.flatMap_cons]
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    by_cases hai : a = i
    · subst hai
      rw [List.flatMap_eq_nil_iff.2 fun j hj => h j (List.mem_cons_of_mem _ hj) fun e => ha (e ▸ hj), List.append_nil]
    · rw [h a List.mem_cons_self hai, List.nil_append]
      exact ih hl ((List.mem_cons.1 hi).resolve_left (Ne.symm hai)) fun j hj => h j (List.mem_cons_of_mem _ hj)

/-- The unknowns' part of `e` as a linear form; its axis coordinate is dropped. -/
def unknownForm (e : Exp) : Form := e.filterMap fun (k, q) => (Exp.unknownKey k).map (·, q)

/-- The engine's backward rule for `t`'s gradient, evaluated with its scales as the LP's unknowns: the unknowns' part
    of its one gradient term (`none` for several or none). -/
def bwdForm (c : Cert) (t : String) : Option Form :=
  match gradTerms c (c.ops.length + 1) t with
  | [e] => some (unknownForm e)
  | _ => none

/-- All possible edges, not just the ones selected by the decider. -/
def May (c : Cert) (j : ℕ) (g : GOp) (u : String) : Prop :=
  ∃ G, contribution c j g u G ≠ []

def Sole (c : Cert) (j : ℕ) (g : GOp) (u : String) : Prop :=
  ∀ v ∈ g.ins, May c j g v → u = v

/-- A path using edges satisfying `R`. -/
inductive Down (c : Cert) (R : ℕ → GOp → String → Prop) (t : String) : String → Prop
  | refl : Down c R t t
  | step {u : String} {j : ℕ} {g : GOp} : Down c R t u → c.ops[j]? = some g → u ∈ g.ins → R j g u → Down c R t g.out

theorem Down.trans {c : Cert} {R : ℕ → GOp → String → Prop} {a b u : String}
    (hab : Down c R a b) (hbu : Down c R b u) : Down c R a u := by
  induction hbu with
  | refl => exact hab
  | step _ hg hin hr ih => exact .step ih hg hin hr

/-- A contributing path reaching the same loss as a functional suffix either
    starts on the suffix or passes through its start. -/
theorem Down.comparable {c : Cert} (nd : (c.ops.map (·.out)).Nodup) {a b u : String}
    (ha : Down c (Sole c) a u) (hb : Down c (May c) b u) :
    Down c (Sole c) a b ∨ Down c (May c) b a := by
  induction ha with
  | refl => exact .inr hb
  | @step v j g h hg hin hr ih =>
    generalize he : g.out = t at hb
    cases hb with
    | refl => exact .inl (he ▸ Down.step h hg hin hr)
    | @step w k z hb hz hiz hp =>
      obtain rfl := out_idx_inj nd hg hz he
      obtain rfl := Option.some.inj (hg.symm.trans hz)
      exact ih ((hr w hiz hp).symm ▸ hb)

/-- With no live reader, `readers` gives no term. -/
theorem readers_nil {c : Cert} {F : String → List Exp} {t : String}
    (h : ∀ (j : ℕ) (y' : GOp), c.ops[j]? = some y' → t ∈ y'.ins → May c j y' t → F y'.out = []) : readers c F t = [] := by
  unfold readers
  refine List.flatMap_eq_nil_iff.2 fun j _ => ?_
  cases hy' : c.ops[j]? with
  | none => rfl
  | some y' =>
    refine List.flatMap_eq_nil_iff.mpr fun G hm => ?_
    by_contra hn
    have hi : t ∈ y'.ins := by
      by_contra h
      simp [contribution, h] at hn
    rw [h _ _ hy' hi ⟨G, hn⟩] at hm
    cases hm

/-- Unique producers, one loss, and the order checked by the compiler's forward fold. -/
structure RuleGraph (c : Cert) (ℓ : GOp) : Prop where
  nd : (c.ops.map (·.out)).Nodup
  loss : ∀ g ∈ c.ops, g.loss = true ↔ g = ℓ
  order : ∀ {i j : ℕ} {x y : GOp}, c.ops[i]? = some x → c.ops[j]? = some y → x.out ∈ y.ins → i < j

namespace RuleGraph

variable {c : Cert} {ℓ : GOp} (C : RuleGraph c ℓ)
include C

theorem no_return {R : ℕ → GOp → String → Prop} {j : ℕ} {g : GOp} {t : String} (hg : c.ops[j]? = some g) (hin : t ∈ g.ins) :
    ¬ Down c R g.out t := by
  intro hd
  suffices ∃ i x, c.ops[i]? = some x ∧ x.out = t ∧ j ≤ i by
    obtain ⟨i, x, hx, rfl, hle⟩ := this
    exact (C.order hx hg hin).not_ge hle
  clear hin
  induction hd with
  | refl => exact ⟨j, g, hg, rfl, le_rfl⟩
  | step _ hy hi _ ih =>
    obtain ⟨i, x, hx, rfl, hle⟩ := ih
    exact ⟨_, _, hy, rfl, hle.trans (C.order hx hy hi).le⟩

/-- No path to the loss means no term, regardless of fuel or whether a rule parses. -/
theorem dead (k : ℕ) {t : String} (h : ¬ Down c (May c) t ℓ.out) : gradTerms c k t = [] := by
  induction k generalizing t with
  | zero => rfl
  | succ k ih =>
    have hs : c.ops.any (fun g => g.loss && g.out == t) = false := by
      refine List.any_eq_false.2 fun g hg hl => h ?_
      simp only [Bool.and_eq_true, beq_iff_eq, C.loss g hg] at hl
      rw [← hl.2, hl.1]
      exact .refl
    rw [gradTerms_succ, hs, readers_nil fun _ _ hy hin hp =>
      ih (fun hd => h ((Down.step .refl hy hin hp).trans hd))]
    rfl

theorem seed {j : ℕ} (hj : c.ops[j]? = some ℓ) (k : ℕ) :
    gradTerms c (k + 1) ℓ.out = [Exp.one] := by
  have hm := List.mem_of_getElem? hj
  have hs : c.ops.any (fun g => g.loss && g.out == ℓ.out) = true :=
    List.any_eq_true.2 ⟨ℓ, hm, by simp [(C.loss ℓ hm).2 rfl]⟩
  rw [gradTerms_succ, hs, readers_nil fun _ _ hy hi _ => C.dead k (C.no_return hy hi)]
  rfl

/-- A functional edge on the loss path accounts for the complete expansion.
    Other inputs, even on multi-input readers, need not have a tied row. -/
theorem extend {j : ℕ} {g : GOp} {t : String} (hg : c.ops[j]? = some g) (hin : t ∈ g.ins)
    (hs : Sole c j g t) (hd : Down c (Sole c) g.out ℓ.out) (k : ℕ) :
    gradTerms c (k + 1) t = (gradTerms c k g.out).flatMap (contribution c j g t) := by
  have hn : c.ops.any (fun g => g.loss && g.out == t) = false := by
    refine List.any_eq_false.2 fun y hy hl => C.no_return hg hin (R := Sole c) ?_
    simp only [Bool.and_eq_true, beq_iff_eq, C.loss y hy] at hl
    rw [← hl.2, hl.1]
    exact hd
  rw [gradTerms_succ, hn]
  simp only [Bool.false_eq_true, ↓reduceIte, List.nil_append, readers]
  rw [flatMap_one List.nodup_range (List.mem_range.2 (List.getElem?_eq_some_iff.1 hg).1)]
  · simp [hg]
  intro i _ hij
  cases hy : c.ops[i]? with
  | none => rfl
  | some y =>
    refine List.flatMap_eq_nil_iff.mpr fun G hm => ?_
    by_contra hn
    have hi : t ∈ y.ins := by
      by_contra h
      simp [contribution, h] at hn
    have hp : Down c (May c) y.out ℓ.out := by
      by_contra h
      rw [C.dead _ h] at hm
      cases hm
    rcases Down.comparable C.nd hd hp with h | h
    · generalize he : y.out = u at h
      cases h with
      | refl => exact hij (out_idx_inj C.nd hy hg he)
      | @step v l z h hz _ hsole =>
        obtain rfl := out_idx_inj C.nd hy hz he
        obtain rfl := Option.some.inj (hy.symm.trans hz)
        exact C.no_return hg hin ((hsole _ hi ⟨G, hn⟩) ▸ h)
    · generalize he : g.out = u at h
      cases h with
      | refl => exact hij (out_idx_inj C.nd hy hg he.symm)
      | @step v l z h hz hm hp =>
        obtain rfl := out_idx_inj C.nd hg hz he
        obtain rfl := Option.some.inj (hg.symm.trans hz)
        exact C.no_return hy hi ((hs _ hm hp).symm ▸ h)

end RuleGraph

/-! ### Exponents at an LP point -/

/-- An exponent along the axis alone has no unknowns' part. -/
theorem lin_axis {c : Cert} (hax : Exp.unknownKey c.axis = none) {e : Exp} (h : ∀ p ∈ e, p.1 = c.axis)
    (y : ℕ → ℝ) : Exp.lin y e = 0 := by
  unfold Exp.lin
  refine Finset.sum_eq_zero fun k hk => ?_
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 hk)
  simp [Exp.keyValue, h p hp, hax]

theorem evalR_unknownForm (y : ℕ → ℝ) : ∀ e : Exp,
    evalR (unknownForm e) y = (e.map fun p => Exp.keyValue y p.1 * (p.2 : ℝ)).sum
  | [] => rfl
  | (k, q) :: e => by
    have ih := evalR_unknownForm y e
    unfold evalR at ih ⊢
    cases h : Exp.unknownKey k <;> simp_all [unknownForm, Exp.keyValue, mul_comm]

theorem sum_lin (y : ℕ → ℝ) : ∀ e : Exp, (e.map Prod.fst).Nodup →
    (e.map fun p => Exp.keyValue y p.1 * (p.2 : ℝ)).sum = Exp.lin y e
  | [] => fun _ => by simp [Exp.lin, Exp.axes]
  | (k, q) :: e => fun h => by
    simp only [List.map_cons, List.nodup_cons] at h
    rw [List.map_cons, List.sum_cons, sum_lin y e h.2]
    unfold Exp.lin
    rw [show Exp.axes ((k, q) :: e) = k :: Exp.axes e from rfl, List.toFinset_cons,
      Finset.sum_insert (by simpa [Exp.axes] using h.1), Exp.get_cons]
    simp only [↓reduceIte]
    congr 1
    refine Finset.sum_congr rfl fun x hx => ?_
    rw [Exp.get_cons]
    split_ifs with hk
    · subst hk
      exact absurd (by simpa [Exp.axes] using hx) h.1
    · rfl

/-- On a canonical exponent the unknowns' form is `Exp.lin`. -/
theorem evalR_canon {e : Exp} (h : Exp.Canon e) (y : ℕ → ℝ) : evalR (unknownForm e) y = Exp.lin y e := by
  rw [evalR_unknownForm, sum_lin y e]
  exact (List.pairwise_map.2 h.1).imp fun h' => ne_of_lt h'

/-! ### The rules on the compiled ops -/

theorem fieldsOf_fields {c : Cert} {k : ℕ} {call : Call} {g : GOp} {f : Protocol.Fields} {own : Own}
    (h : fieldsOf c k call = .ok (g, f, own)) : ∃ fac aa, f = callFields c g call fac aa := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (cases h; done)
    | (simp only [Except.ok.injEq, Prod.mk.injEq] at h
       obtain ⟨rfl, rfl, -⟩ := h
       exact ⟨_, _, rfl⟩)

theorem fieldsOf_op {c : Cert} {k : ℕ} {call : Call} {g : GOp} {f : Protocol.Fields} {own : Own}
    (h : fieldsOf c k call = .ok (g, f, own)) : c.ops[call.op]? = some g := by
  unfold fieldsOf at h
  cases hg : c.ops[call.op]? with
  | none => simp [hg, Option.elim, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
  | some g' =>
    simp only [hg, Option.elim, bind, Except.bind, pure, Except.pure] at h
    repeat' split at h
    all_goals first
      | (cases h; done)
      | (simp only [Except.ok.injEq, Prod.mk.injEq] at h
         rw [h.1])

theorem opInfo_fields {f : Protocol.Fields} {op : OpInfo} (h : Protocol.opInfo f = .ok op) :
    op.kind = Protocol.str f "kind" ∧ op.fn = Protocol.str f "fn" ∧ Protocol.mono f "pin" = .ok op.paramFanIn ∧
      Protocol.mono f "pout" = .ok op.paramFanOut := by
  unfold Protocol.opInfo at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (cases h; done)
    | (simp only [Except.ok.injEq] at h
       subst h
       simp_all)

/-- A call reads a field its op sets as the op's. -/
theorem callFields_lookup {c : Cert} {g : GOp} {call : Call} {fac aa k v : String} (hk : k ≠ "selects")
    (hr : k ≠ "read_share") (h : Protocol.lookupField g.fields k = some v) :
    Protocol.lookupField (callFields c g call fac aa) k = some v := by
  unfold Protocol.lookupField at h ⊢
  obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.1 h
  simp only [callFields, List.cons_append]
  rw [List.find?_cons_of_neg (by simpa using hk.symm)]
  cases c.readShare g with
  | none => simp only [Option.map_none, Option.toList_none, List.nil_append, List.find?_append, hp, Option.some_or,
      Option.map_some]
  | some e =>
    simp only [Option.map_some, Option.toList_some, List.cons_append]
    rw [List.find?_cons_of_neg (by simpa using hr.symm)]
    simp only [List.find?_append, List.find?_nil, Option.none_or, hp, Option.some_or, Option.map_some]

theorem lookup_of_str {fs : Protocol.Fields} {k d v : String} (h : Protocol.str fs k d = v) (hv : v ≠ d) :
    Protocol.lookupField fs k = some v := by
  unfold Protocol.str at h
  cases hl : Protocol.lookupField fs k with
  | none => simp [hl] at h; exact absurd h.symm hv
  | some w => simp_all

/-! ### Rows that are one term -/

/-- A gradient row with no fan-in sum on its chain: the readout's seed, a backward G-var on a chain, or a VJP of one
    (`Prog.bwdMarked`'s rows are). -/
inductive Chain (p : Prog) : Expr → Prop
  | seed (q : ℕ) : Chain p (.mul (.c q) .seed)
  | g {j : ℕ} {ins : Instr} : p.instrs[j]? = some ins → Chain p ins.input → Chain p (.g j)
  | vjp {k : Kernel} {dy x : Expr} : Chain p dy → Chain p (.vjp k dy x)

/-- A `bwdOk` instruction's G-var is a chain. -/
theorem bwdOk_chain {p : Prog} : ∀ j, p.bwdOk j = true → Chain p (.g j) := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro h
    rw [Prog.bwdOk] at h
    rcases hi : p.instrs[j]? with _ | ins
    · simp [hi] at h
    simp only [hi, Bool.and_eq_true] at h
    have hb : ∀ e, e.cotBase p.params.length (fun j' => if j' < j then p.bwdOk j' else false) = true → Chain p e := by
      intro e he
      cases e with
      | g j' =>
        simp only [Expr.cotBase] at he
        split_ifs at he with hj
        exact ih j' hj he
      | mul a b =>
        cases a <;> cases b <;> simp only [Expr.cotBase, Bool.false_eq_true] at he
        exact Chain.seed _
      | _ => simp [Expr.cotBase] at he
    refine Chain.g hi ?_
    have hc := h.2
    cases hin : ins.input with
    | vjp k dy x =>
      rw [hin] at hc
      simp only [Expr.cot, Bool.and_eq_true] at hc
      exact Chain.vjp (hb dy hc.1)
    | _ =>
      rw [hin] at hc
      exact hb _ hc

/-- Reading a term with only G-vars below `gb`, the atoms of G-vars from `gb` on are never read. -/
theorem atoms_below {f : ℕ → List ℕ} {gb vb : ℕ} {sd : Bool} :
    ∀ e : Expr, e.Below gb vb sd → e.atoms (fun i => if _ : i < gb then f i else []) = e.atoms f
  | .g j, h => by simp [Expr.atoms, show j < gb from h]
  | .act _ x, h => atoms_below x h
  | .vjp _ dy _, h => atoms_below dy h.1
  | .mul a b, h => by simp only [Expr.atoms, atoms_below a h.1, atoms_below b h.2]
  | .v _, _ | .c _, _ | .add _ _, _ | .seed, _ | .lit _, _ | .mom _, _ | .map .., _ => rfl

/-- The row test uses only the cotangent input of a VJP. Gaussian support
    of the argument is not a premise of the rule-form identity. -/
theorem chainRow_of {p : Prog} {ok : ℕ → Bool} (hok : ∀ j, ok j = true → Chain p (.g j))
    {e : Expr} (h : e.chainRow ok = true) : Chain p e := by
  induction e with
  | g j => exact hok j h
  | vjp k dy x ihdy _ => exact Chain.vjp (ihdy h)
  | mul a b _ _ =>
    cases a <;> cases b <;> simp only [Expr.chainRow, Bool.false_eq_true] at h
    exact Chain.seed _
  | _ => simp [Expr.chainRow] at h

theorem Prog.spine_chain (p : Prog) (j : ℕ) (h : p.spine j = true) : Chain p (.g j) := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    obtain ⟨i, hi⟩ := Prog.spine_present h
    rw [Prog.spine_eq hi] at h
    refine Chain.g hi (chainRow_of (fun k hk => ?_) (Bool.and_eq_true_iff.mp h).2)
    split_ifs at hk with hkj
    exact ih k hkj hk

theorem chainRow_sound {p : Prog} {e : Expr} (h : e.chainRow p.spine = true) : Chain p e :=
  chainRow_of p.spine_chain h

/-! ### `Prog.tie`'s soundness -/

/-- `compile`'s `lossLaw` leaves one loss op. -/
theorem compile_loss {c : Cert} {p : Prog} (hc : compile c = .ok p) : ∃ ℓ, c.ops.filter (·.loss) = [ℓ] := by
  obtain ⟨x, h⟩ := compile_lossLaw hc
  unfold lossLaw at h
  split at h
  · exact ⟨_, ‹_›⟩
  all_goals cases h

theorem rowOf_true (p : Prog) (t : String) :
    p.rowOf t true = (p.rows.find? fun r => r.tensor == t && r.backward).map (·.expr) := by
  simp [Prog.rowOf]


variable {c : Cert} {p : Prog}

/-- The earlier-producer check of every successful forward step precludes cycles
    even on edges whose backward rules are not read. -/
theorem compiled_graph (hc : compile c = .ok p) {ℓ : GOp} (hl : ℓ ∈ c.ops) (hloss : ℓ.loss = true) :
    RuleGraph c ℓ := by
  have hnd := (compile_spec hc).2.1
  obtain ⟨l, h⟩ := compile_loss hc
  have he : ∀ g ∈ c.ops, g.loss = true ↔ g = l := by
    intro g hg
    have := List.mem_filter (p := GOp.loss) (as := c.ops) (x := g)
    simpa [hg, h] using this.symm
  obtain rfl := (he ℓ hl).mp hloss
  refine ⟨hnd, he, ?_⟩
  intro i j x y hx hy hin
  exact compile_earlier hc hx hy hin

namespace Transfer

/-- All branch and scalar facts used by the local rule interpreter. -/
structure Valid (i : Info) (e : Env) : Prop where
  fn : e.op.fn = i.fn
  tr : e.op.transpose = i.tr
  grad : e.g.isSome
  sigma : i.sigma → ∃ s, e.p = some ⟨some s, none, none⟩
  factor : i.factor → e.ctx.factor.isSome
  pin : ∀ y : ℕ → ℝ, Exp.lin y e.op.paramFanIn = 0
  pout : ∀ y : ℕ → ℝ, Exp.lin y e.op.paramFanOut = 0

noncomputable def value (e : Env) (m : Move) (y : ℕ → ℝ) : ℝ :=
  m.grad * Exp.lin y (e.g.getD []) + m.sigma * Exp.lin y ((e.p.bind (·.sigma)).getD []) +
    m.factor * Exp.lin y (e.ctx.factor.getD [])

def Rep (e : Env) (m : Move) (a : Exp) : Prop :=
  ∀ y, Exp.lin y a = value e m y

variable {i : Info} {e : Env}

theorem cond_ok (v : Valid i e) : ∀ {c b}, condition i c = some b →
    (holds e c).run {} = .ok (b, {})
  := by
  intro c b h
  unfold condition at h
  split at h
  · cases h
    simp [holds, Env.flag, v.tr]
  · split at h
    · obtain ⟨s, hs⟩ := v.sigma (by assumption)
      cases h
      simp [holds, Rules.eval, Env.var, hs, need]
    · cases h
  · split at h
    · obtain ⟨s, hs⟩ := v.sigma (by assumption)
      cases h
      simp [holds, Rules.eval, Env.var, hs, need]
    · cases h
  · rename_i a
    obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp h
    have hh := cond_ok v (c := a) hx
    simp only [holds, StateT.run_bind]
    rw [hh]
    rfl
  · rename_i a d
    obtain ⟨x, hx, h⟩ := Option.bind_eq_some_iff.mp h
    have hh := cond_ok v (c := a) hx
    cases x
    · cases h
      simp only [holds, StateT.run_bind]
      rw [hh]
      rfl
    · simp only [holds, StateT.run_bind]
      rw [hh]
      exact cond_ok v (c := d) h
  · cases h

theorem atom_ok (v : Valid i e) : ∀ {a m}, atom i a = some m →
    ∃ x, (Rules.eval e a).run {} = .ok ([x], {}) ∧ Rep e m x
  := by
  intro a m h
  unfold atom at h
  split at h
  · cases h
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp v.grad
    exact ⟨x, by simp [Rules.eval, Env.var, hx, need], by simp [Rep, value, pass, hx]⟩
  · split at h
    · obtain ⟨x, hx⟩ := v.sigma (by assumption)
      cases h
      exact ⟨x, by simp [Rules.eval, Env.var, hx, need], by simp [Rep, value, hx]⟩
    · cases h
  · split at h
    · obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (v.factor (by assumption))
      cases h
      exact ⟨x, by simp [Rules.eval, Env.var, hx, need], by simp [Rep, value, hx]⟩
    · cases h
  · cases h
    exact ⟨_, rfl, by simpa [Rep, value] using v.pin⟩
  · cases h
    exact ⟨_, rfl, by simpa [Rep, value] using v.pout⟩
  · rename_i c a b
    obtain ⟨x, hx, he⟩ := Option.bind_eq_some_iff.mp h
    have hc := cond_ok v hx
    cases x
    · obtain ⟨u, hu, hr⟩ := atom_ok v (a := b) he
      refine ⟨u, ?_, hr⟩
      rw [Rules.eval, StateT.run_bind]
      rw [hc]
      exact hu
    · obtain ⟨u, hu, hr⟩ := atom_ok v (a := a) he
      refine ⟨u, ?_, hr⟩
      rw [Rules.eval, StateT.run_bind]
      rw [hc]
      exact hu
  · cases h

private theorem ok_bind {α β ε : Type} (x : α) (f : α → Except ε β) :
    (Except.ok x >>= f) = f x := rfl

private theorem both {α β} {R : α → β → Prop} {a b c d} (h : List.Forall₂ R a b)
    (h' : List.Forall₂ R c d) : List.Forall₂ R (a ++ c) (b ++ d) := by
  induction h with
  | nil => exact h'
  | cons h _ ih => exact .cons h ih

def ArgsRep (e : Env) (ms : List (String × Move)) (xs : List (String × Exp)) :=
  ∀ n m, ms.lookup n = some m → ∃ x, xs.find? (fun p => p.1 == n) = some (n,x) ∧ Rep e m x

theorem arguments_ok (v : Valid i e) : ∀ {args ms}, arguments i args = some ms →
    ∃ ys xs, (evalArgs e args).run {} = .ok (ys,{}) ∧ combinations ys = [xs] ∧ ArgsRep e ms xs
  | .nil, _, h => by
    cases h
    exact ⟨[], [], rfl, rfl, by simp [ArgsRep]⟩
  | .cons n a b, _, h => by
    obtain ⟨m, hm, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨ms, hms, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    obtain ⟨x, hx, hr⟩ := atom_ok v hm
    obtain ⟨ys, xs, hy, hc, hr'⟩ := arguments_ok v hms
    refine ⟨(n,[x])::ys, (n,x)::xs, ?_, by simp [combinations,hc], ?_⟩
    · simp only [evalArgs, StateT.run_bind, hx, hy, ok_bind]
      rfl
    · intro k a ha
      by_cases h : k = n
      · subst k
        simp at ha
        exact ⟨x, by simp, ha ▸ hr⟩
      · simpa [h, Ne.symm h] using hr' k a (by simpa [List.lookup, beq_eq_false_iff_ne.mpr h] using ha)

theorem term_ok {ms xs} (r : ArgsRep e ms xs) (c : Claim) {m n ts} (h : term ms m ts = some n)
    {x} (hx : Rep e m x) (hcan : Exp.Canon x) :
    ∃ y, ts.foldlM (fun (u : Exp) (p : String × ℚ) =>
      if p.2 == 0 then pure u
      else match xs.find? (fun q => q.1 == p.1) with
      | some (_, a) => pure (u.add (if p.2 == 1 then a else a.smul p.2))
      | none => throw s!"claim {c.name}: no value for input {p.1}") x = (Except.ok y : Except String Exp) ∧
      Rep e n y ∧ Exp.Canon y := by
  induction ts generalizing x m with
  | nil =>
    cases h
    exact ⟨x, rfl, hx, hcan⟩
  | cons p l ih =>
    obtain ⟨k,b⟩ := p
    obtain ⟨w, hw, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨u, hu, hr⟩ := r k w hw
    rw [List.foldlM_cons]
    by_cases hz : b = 0
    · subst b
      exact ih h (x := x) (by simpa [Rep, value, Move.add] using hx) hcan
    simp only [beq_eq_false_iff_ne.mpr hz, Bool.false_eq_true, ↓reduceIte, hu]
    refine ih h (x := x.add (if b == 1 then u else u.smul b)) ?_ (Exp.canon_build _ _)
    intro y
    rw [Exp.lin_add, hx]
    split
    · rename_i he
      obtain rfl := beq_iff_eq.mp he
      rw [hr]
      simp [value, Move.add]
      ring
    · rw [Exp.lin_smul, hr]
      simp [value, Move.add]
      ring

def Sound (e : Env) (m : Move) (a : Exp) :=
  Rep e m a ∧ (Exp.Canon (e.g.getD []) → Exp.Canon a)

def Tracks (e : Env) (ms : List Move) (p : RuleM (List Exp)) :=
  ∃ xs, p.run {} = .ok (xs,{}) ∧ List.Forall₂ (Sound e) ms xs

private theorem combinations_ne_nil : ∀ ys : List (String × List Exp), Rules.combinations ys ≠ []
  | [] => by simp [Rules.combinations]
  | (_, []) :: r => by simpa [Rules.combinations] using combinations_ne_nil r
  | (_, _ :: _) :: r => by
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (combinations_ne_nil r)
    exact List.ne_nil_of_mem (List.mem_flatMap.mpr ⟨_, List.mem_cons_self, List.mem_map_of_mem hx⟩)

/-- One combination of argument terms: no argument has several, so `refuseNegated` passes. -/
private theorem refuse_single (c : Claim) : ∀ {ys : List (String × List Exp)} {xs},
    Rules.combinations ys = [xs] → Rules.refuseNegated c ys = pure ()
  | [], _, _ => rfl
  | (_, []) :: r, _, h => by simpa [Rules.combinations] using refuse_single c (ys := r) h
  | (_, [_]) :: r, _, h => by
    simp only [Rules.combinations, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.map_eq_singleton_iff] at h
    obtain ⟨_, h, _⟩ := h
    simpa using refuse_single c h
  | (_, _ :: _ :: _) :: r, _, h => by
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (combinations_ne_nil r)
    have hl := congrArg List.length h
    simp only [Rules.combinations, List.flatMap_cons, List.length_append, List.length_map,
      List.length_singleton] at hl
    have := List.length_pos_of_mem hx
    omega

theorem claim_ok (v : Valid i e) {c : Claim} {a ts args m}
    (ht : c.terms = [ts]) (ha : arguments i a = some args) (hm : term args {} ts = some m) :
    Tracks e [m] (Rules.eval e (.claim c a false)) := by
  obtain ⟨ys, xs, hy, hc, hr⟩ := arguments_ok v ha
  obtain ⟨x, hx, hv, hcan⟩ := term_ok hr c hm (x := Exp.one)
    (by simp [Rep, value, Exp.lin_one]) ⟨List.Pairwise.nil, by simp [Exp.one]⟩
  have he : c.termValue xs ts = .ok x := hx
  refine ⟨[x], ?_, .cons ⟨hv, fun _ => hcan⟩ .nil⟩
  rw [Rules.eval, StateT.run_bind, hy]
  change (claimTerms c ys false).run {} = _
  simp [claimTerms, refuse_single c hc, hc, Claim.exponent, ht, he]

mutual
theorem action_ok (v : Valid i e) : ∀ {a ms}, action i a = some ms → Tracks e ms (Rules.eval e a) := by
  intro a ms h
  unfold action at h
  split at h
  · cases h
    exact ⟨[], rfl, .nil⟩
  · cases h
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp v.grad
    exact ⟨[x], by simp [Rules.eval, Env.var, hx, need],
      .cons ⟨by simp [Rep, value, pass, hx], by simp [hx]⟩ .nil⟩
  · split at h
    · rename_i ht
      obtain ⟨as, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨m, hm, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
      exact claim_ok v ht ha hm
    · cases h
  · obtain ⟨ma, ha, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨mb, hb, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    obtain ⟨a, ha, hra⟩ := action_ok v ha
    obtain ⟨b, hb, hrb⟩ := action_ok v hb
    refine ⟨a ++ b, ?_, both hra hrb⟩
    simp only [Rules.eval, StateT.run_bind, ha, hb, ok_bind]
    rfl
  · rename_i c a b
    obtain ⟨x, hx, he⟩ := Option.bind_eq_some_iff.mp h
    unfold Tracks
    rw [Rules.eval, StateT.run_bind, cond_ok v hx]
    cases x
    · exact action_ok v (a := b) he
    · exact action_ok v (a := a) he
  · rw [Rules.eval]
    exact branch_ok v h
  · cases h

theorem branch_ok (v : Valid i e) : ∀ {cs ms}, branch i cs = some ms → Tracks e ms (evalCase e e.op.fn cs)
  | .nil, _, h => by cases h
  | .cons values a rest, _, h => by
    rw [branch] at h
    rw [evalCase, v.fn]
    split at h
    · rw [ite_eq_left (by assumption)]
      exact action_ok v h
    · rw [ite_eq_right (by assumption), ← v.fn]
      exact branch_ok v h
end

def readPort (e : Env) (a : Rules.Expr) : RuleM (Option Exp) := do
  return Exp.maxList (← Rules.eval e a)

theorem ports_ok (v : Valid i e) {xs es ms} (h : ports i xs es = some ms) (hl : ms.length ≤ 1) :
    ∃ ys, (es.mapM (readPort e)).run {} = .ok (ys,{}) ∧
      ∀ t, List.Forall₂ (Sound e) (ms.filterMap fun x => if x.1 == t then some x.2 else none) (portTerms t xs ys) := by
  induction xs generalizing es ms with
  | nil =>
    cases es <;> cases h
    exact ⟨[], rfl, fun _ => .nil⟩
  | cons x xs ih =>
    cases es with
    | nil => cases h
    | cons a es =>
      obtain ⟨as, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨bs, hb, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
      simp only [List.length_append, List.length_map] at hl
      obtain ⟨ys, hy, hr⟩ := ih hb (by omega)
      obtain ⟨us, hu, hus⟩ := action_ok v ha
      refine ⟨Exp.maxList us :: ys, ?_, fun t => ?_⟩
      · simp only [List.mapM_cons, StateT.run_bind]
        have hrp : (readPort e a).run {} = .ok (Exp.maxList us, {}) := by
          unfold readPort
          rw [StateT.run_bind, hu]
          rfl
        simp only [hrp, hy, ok_bind]
        rfl
      · rw [List.filterMap_append, portTerms]
        refine both ?_ (hr t)
        cases hus with
        | nil => simp [Exp.maxList]
        | cons hsnd hs =>
          cases hs with
          | nil => by_cases he : x = t <;> simp [he, Exp.maxList, hsnd]
          | cons => simp at hl; omega

end Transfer

open Transfer

theorem tieFields_ok {j : ℕ} {g : GOp} (hj : c.ops[j]? = some g) :
    (fieldsOf c 0 ⟨j, "backward", [("channel","shared")]⟩).toOption.map (fun x => (x.1,x.2.1)) =
      (tieFields c (varOf c) (produced c) g).map (g, ·) := by
  unfold fieldsOf
  rw [hj]
  have hv : fieldVars "shared" = [] := by
    unfold fieldVars String.splitOn
    rw [ite_eq_right (by decide)]
    iterate 6
      rw [String.splitOnAux, ite_eq_right (by decide), ite_eq_right (by decide)]
    rw [String.splitOnAux, ite_eq_left (by decide)]
    rfl
  have hd : hasDollar "shared" = false := by rw [hasDollar, String.contains_char_eq]; decide
  simp only [Option.elim, bind, Except.bind, pure, Except.pure]
  rcases hf : g.factor with _ | _ | v <;>
    cases ha : c.assume.lookup "aa" <;> cases hs : varOf c "alpha" g.out <;>
    simp [hs, ha, tieFields, tieParts, TieContext.first, hf, hv, hd, callKeys, noiseChannels, callFields, Except.toOption, List.append_assoc,
      throw, throwThe, MonadExceptOf.throw] <;> rfl

def ruleInfo (c : Cert) (g : GOp) (op : OpInfo) :=
  Info.mk op.fn op.transpose (g.param.bind (varOf c "sigma")).isSome g.factor.isSome

def envAt (c : Cert) (g : GOp) (op : OpInfo) (a : Assumptions) (G : Exp) : Env :=
  { op, xs := op.inputSizes.map fun _ => Exp.one, g := some G, p := (ruleScales c g).1
    ctx := { assumptions := a, factor := (ruleScales c g).2 } }

theorem readsFrom_sound (hax : Exp.unknownKey c.axis = none) {j : ℕ} {g : GOp} {op : OpInfo}
    (hj : c.ops[j]? = some g) (ho : opInfoAt c (varOf c) (produced c) g = some op) :
    ∃ a : Assumptions, (∀ G, Valid (ruleInfo c g op) (envAt c g op a G)) ∧
      (∀ k, (ruleScales c g).2 = some k → g.factor ≠ some none → ∀ y : ℕ → ℝ, Exp.lin y k = 0) ∧
      ∀ G, ruleOutputs c j G = ((Rules.backward op (op.inputSizes.map fun _ => Exp.one) G
        (ruleScales c g).1 (ruleScales c g).2 a).run {}).toOption.map Prod.fst := by
  unfold opInfoAt at ho
  obtain ⟨f, hf, ho⟩ := Option.bind_eq_some_iff.mp ho
  obtain ⟨o, hop, ho⟩ := Option.bind_eq_some_iff.mp ho
  obtain ⟨ctx, hctx, ho⟩ := Option.bind_eq_some_iff.mp ho
  obtain ⟨_, hp, ho⟩ := Option.bind_eq_some_iff.mp ho
  obtain ⟨_, hfac, ho⟩ := Option.bind_eq_some_iff.mp ho
  cases ho
  have hm := tieFields_ok hj
  rw [hf, Option.map_some] at hm
  obtain ⟨⟨g', f', own⟩, hfields, he⟩ := Option.map_eq_some_iff.mp hm
  have hg : g' = g := (Prod.mk.inj he).1
  have he' : f' = f := (Prod.mk.inj he).2
  subst g' f'
  refine ⟨c.withRanks (c.withStructures ctx.assumptions), ?_, ?_, ?_⟩
  · intro G
    have hpin : (op.paramFanIn.all (·.1 == c.axis) && op.paramFanOut.all (·.1 == c.axis)) = true := by
      simpa [guard] using hp
    obtain ⟨hin,hout⟩ := Bool.and_eq_true_iff.mp hpin
    refine ⟨rfl, rfl, rfl, ?_, ?_, lin_axis hax (fun p h => beq_iff_eq.mp (List.all_eq_true.mp hin p h)),
      lin_axis hax (fun p h => beq_iff_eq.mp (List.all_eq_true.mp hout p h))⟩
    · cases h : g.param <;> simp [ruleInfo, envAt, ruleScales, h, Option.isSome_iff_exists]
    · rcases h : g.factor with _ | _ | f
      · simp [ruleInfo, h]
      · cases hv : varOf c "alpha" g.out with
        | none =>
          have hv' := tieFields_ok hj
          simp [hfields, tieFields, tieParts, h, hv] at hv'
        | some a => simp [envAt, ruleScales, h, hv]
      · simp [envAt, ruleScales, h]
  · intro k hk hn
    rcases h : g.factor with _ | _ | f
    · simp [ruleScales,h] at hk
    · exact absurd h hn
    · simp [ruleScales,h] at hk
      subst k
      apply lin_axis hax
      simp [guard, h] at hfac
      simpa using hfac
  · intro G
    simp [ruleOutputs, hfields, hop, hctx, bind, Option.bind, pure, Option.map]
    split <;> rename_i hh <;> rw [hh]

/-- A transfer has exactly one contributing input, even counting repeated slots.
    Its value agrees with the actual backward call for every incoming exponent. -/
theorem ruleGrad_linear (hax : Exp.unknownKey c.axis = none) {j : ℕ} {g : GOp} {t : String} {m : Move}
    (hj : c.ops[j]? = some g) (ht : transfer c (varOf c) (produced c) g = some (t,m)) :
    t ∈ g.ins ∧ Sole c j g t ∧ ∃ op a, opInfoAt c (varOf c) (produced c) g = some op ∧ (m = layer → (ruleInfo c g op).sigma = true ∧ (ruleInfo c g op).factor = true) ∧
      (∀ k, (ruleScales c g).2 = some k → g.factor ≠ some none → ∀ y : ℕ → ℝ, Exp.lin y k = 0) ∧
      ∀ G, ∃ E, contribution c j g t G = [E] ∧ Sound (envAt c g op a G) m E := by
  unfold transfer transferFrom at ht
  obtain ⟨op, ho, ht⟩ := Option.bind_eq_some_iff.mp ht
  obtain ⟨_, hb, ht⟩ := Option.bind_eq_some_iff.mp ht
  simp only [Option.guard_eq_some', Bool.and_eq_true, List.isEmpty_iff, Bool.not_eq_true'] at hb
  obtain ⟨rs, hrs, ht⟩ := Option.bind_eq_some_iff.mp ht
  split at ht
  · rename_i es hes
    obtain ⟨vs, hv, ht⟩ := Option.bind_eq_some_iff.mp ht
    split at ht
    · rename_i edge he
      obtain ⟨_, hguard, h⟩ := Option.bind_eq_some_iff.mp ht
      cases h
      obtain ⟨a, ha, hf, heval⟩ := readsFrom_sound hax hj ho
      have key (G : Exp) : ∃ E, Sound (envAt c g op a G) m E ∧
          ∀ u, portTerms u g.ins ((ruleOutputs c j G).getD []) = if t = u then [E] else [] := by
        obtain ⟨os, hos, hr⟩ := ports_ok (ha G) hv (by simp)
        have hout : ruleOutputs c j G = some os := by
          simp only [heval, Rules.backward_of_unbroadcast hb.1 hb.2, Rules.ruleBackward, hrs,
            RuleSet.runBackward, hes]
          change ((es.mapM (readPort (envAt c g op a G))).run {}).toOption.map Prod.fst = _
          rw [hos]
          rfl
        have h := hr t
        simp at h
        generalize hts : portTerms t g.ins os = vals at h
        cases h with
        | cons hsound rest =>
          cases rest
          rename_i E
          refine ⟨E, hsound, fun u => ?_⟩
          rw [hout, Option.getD_some]
          split_ifs with h
          · rwa [← h]
          · simpa [h] using hr u
      have mem : t ∈ g.ins := by
        obtain ⟨E, -, he⟩ := key Exp.one
        have ht := he t
        rw [ite_eq_left rfl] at ht
        generalize (ruleOutputs c j Exp.one).getD [] = l at ht
        generalize g.ins = xs at ht ⊢
        induction xs generalizing l with
        | nil => cases ht
        | cons x xs ih =>
          cases l with
          | nil => cases ht
          | cons a l =>
            by_cases h : x = t
            · simp [h]
            · simp [portTerms, h] at ht
              exact List.mem_cons_of_mem _ (ih l ht)
      refine ⟨mem, ?_, op, a, ho, ?_, hf, fun G => ?_⟩
      · rintro u _ ⟨G, hne⟩
        obtain ⟨_, -, he⟩ := key G
        by_contra h
        simp [contribution, he, h] at hne
      · intro hm
        simp [guard, hm] at hguard
        simpa [ruleInfo, Option.isSome_iff_ne_none] using hguard
      · obtain ⟨E, hs, he⟩ := key G
        exact ⟨E, by simp [contribution, mem, he], hs⟩
    · cases ht
  · cases ht

theorem gaugeOf_idx {q : String} (hq : q ∈ p.params) :
    gaugeOf c p (p.params.idxOf q) = (gaugeForm c q).getD [] := by
  simp [gaugeOf, List.getElem?_idxOf hq]

theorem layer_value {j : ℕ} {g : GOp} {q : String} {op : OpInfo}
    (hc : compile c = .ok p) (hj : c.ops[j]? = some g) (hq : g.param = some q)
    (hi : (ruleInfo c g op).sigma = true ∧ (ruleInfo c g op).factor = true)
    (hf : ∀ k, (ruleScales c g).2 = some k → g.factor ≠ some none → ∀ y : ℕ → ℝ, Exp.lin y k = 0)
    (ho : opInfoAt c (varOf c) (produced c) g = some op) (a : Assumptions) (G : Exp) (y : ℕ → ℝ) :
    value (envAt c g op a G) layer y = evalR ((gaugeForm c q).getD []) y + Exp.lin y G := by
  have sp : (c.ops.filterMap (·.param)).Nodup := by simpa [sharedParam] using (compile_spec hc).2.2.1
  have hfind := find?_param sp (List.mem_of_getElem? hj) hq
  simp [ruleInfo, hq, Option.isSome_iff_exists] at hi
  obtain ⟨⟨s, hs⟩, f, hfac⟩ := hi
  cases f with
  | none =>
    cases hal : varOf c "alpha" g.out with
    | none => simp [opInfoAt, tieFields, tieParts, hfac, hal] at ho
    | some al =>
      simp [value, envAt, layer, ruleScales, gaugeForm, gaugeFrom, hfind, hq, hs, hfac, hal, evalR, Exp.lin_var]
      ring
  | some e =>
    have hv := hf e (by simp [ruleScales,hfac]) (by simp [hfac]) y
    simp [value, envAt, layer, ruleScales, gaugeForm, gaugeFrom, hfind, hq, hs, hfac, hv, evalR, Exp.lin_var]
    ring

def Prog.matches (p : Prog) := matchesMove p.scale (fun q i => p.params.contains q && i == p.params.idxOf q)
  (p.mats[·]?) (p.instrs[·]?)

/-- A checked suffix on the unmasked rows. The first visible row must be
    the scaled seed. Prior to that, passes carry the loss term alone. -/
inductive Tie (c : Cert) (p : Prog) (ℓ : GOp) : String → Prop
  | loss : p.rowOf ℓ.out true = none → Tie c p ℓ ℓ.out
  | step {j : ℕ} {g : GOp} {t : String} {m : Move} : c.ops[j]? = some g → transfer c (varOf c) (produced c) g = some (t,m) →
      p.matches g m (p.rowOf t true) (p.rowOf g.out true) = true →
      Tie c p ℓ g.out → Tie c p ℓ t

theorem tie_sound (hc : compile c = .ok p) {t : String} (ht : t ∈ p.tie c) :
    Exp.unknownKey c.axis = none ∧ ∃ (j : ℕ) (ℓ : GOp), c.ops[j]? = some ℓ ∧ RuleGraph c ℓ ∧ Tie c p ℓ t := by
  have hm : members (c.ops.map (·.out)) = produced c := by
    funext u
    apply Bool.eq_iff_iff.mpr
    simp [produced, members_eq]
  have hr : (fun t => (p.findRow t true).map Row.expr) = fun t => p.rowOf t true := by
    funext u
    rw [Prog.findRow_true, rowOf_true]
  simp only [Prog.tie, hm, paramIndex_eq, List.getElem?_toArray, varIndex_eq, hr] at ht
  split at ht
  · cases ht
  rename_i hax
  refine ⟨?_, ?_⟩
  · unfold Exp.unknownKey
    cases hk : c.axis.toList with
    | nil => rfl
    | cons ch ds =>
      rw [hk] at hax
      have : ch ≠ '$' := fun e => hax (by rw [e]; rfl)
      split <;> simp_all
  split at ht
  · cases ht
  rename_i ℓ hl
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some hl)
  refine ⟨j, ℓ, hj, compiled_graph hc (List.mem_of_find?_eq_some hl) (List.find?_some hl), ?_⟩
  split at ht
  · cases ht
  rename_i hn
  have h0 : p.rowOf ℓ.out true = none := by
    rw [← congrFun hr ℓ.out]
    simp [show p.findRow ℓ.out true = none by simpa using hn]
  generalize he : c.ops = l at ht
  replace he : ∀ g ∈ l, g ∈ c.ops := by rw [he]; simp
  induction l generalizing t with
  | nil =>
    obtain rfl : t = ℓ.out := List.mem_singleton.mp ht
    exact .loss h0
  | cons g l ih =>
    obtain ⟨n, hg⟩ := List.mem_iff_getElem?.mp (he _ List.mem_cons_self)
    have prev {u : String}
        (hu : u ∈ l.foldr (tieStep (transfer c (varOf c) (produced c)) p.matches (fun x => p.rowOf x true)) [ℓ.out]) :=
      ih hu (fun x hx => he x (List.mem_cons_of_mem _ hx))
    rw [List.foldr_cons, tieStep] at ht
    split at ht
    · rename_i hhead
      split at ht
      · rename_i u m hu
        split at ht
        · rename_i hstep
          rcases List.mem_cons.mp ht with rfl | ht
          · exact .step hg hu hstep (prev (List.mem_of_mem_head? (by simpa only [Prog.matches, beq_iff_eq, Option.mem_def] using hhead)))
          · exact prev ht
        · exact prev ht
      · exact prev ht
    · exact prev ht

def atomsAt (p : Prog) (d : Option Expr) := (d.map (·.atoms p.gainAtoms)).getD []

theorem match_atoms (hc : compile c = .ok p) {j : ℕ} {g : GOp} {op : OpInfo} {a : Assumptions}
    {d dx : Option Expr} {m : Move} (hj : c.ops[j]? = some g)
    (ho : opInfoAt c (varOf c) (produced c) g = some op)
    (hi : m = layer → (ruleInfo c g op).sigma = true ∧ (ruleInfo c g op).factor = true)
    (hf : ∀ k, (ruleScales c g).2 = some k → g.factor ≠ some none → ∀ y : ℕ → ℝ, Exp.lin y k = 0)
    (h : p.matches g m d dx = true) (hch : ∀ e, d = some e → Chain p e) :
    (∀ e, dx = some e → Chain p e) ∧ ∀ G y,
      Exp.lin y G = ((atomsAt p dx).map fun q => evalR (gaugeOf c p q) y).sum →
      value (envAt c g op a G) m y = ((atomsAt p d).map fun q => evalR (gaugeOf c p q) y).sum := by
  unfold Prog.matches matchesMove at h
  split at h
  · rename_i hm
    subst m
    rcases (Bool.or_eq_true _ _).mp h with h | h
    · obtain rfl := of_decide_eq_true h
      exact ⟨hch, fun G y hy => by simpa [envAt, value, pass] using hy⟩
    split at h
    · obtain rfl := of_decide_eq_true h
      have h' := hch _ rfl
      cases h' with
      | vjp hv =>
        refine ⟨fun e he => Option.some.inj he ▸ hv, fun G y hy => ?_⟩
        simpa [envAt, value, pass, atomsAt, Expr.atoms] using hy
    · cases h
  · obtain ⟨hm,h⟩ := Bool.and_eq_true_iff.mp h
    obtain rfl := of_decide_eq_true hm
    obtain ⟨q,hq,hw⟩ := (Option.any_eq_true _ _).mp h
    have hval := layer_value hc hj hq (hi rfl) hf ho a
    split at hw
    · simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq, decide_eq_true_eq] at hw
      obtain ⟨⟨hp,he⟩,rfl⟩ := hw
      refine ⟨by simp, fun G y hy => ?_⟩
      rw [hval, hy]
      simp [atomsAt, Expr.atoms, he, gaugeOf_idx hp]
    · rename_i k e
      obtain ⟨i,hi,hs⟩ := (Option.any_eq_true _ _).mp hw
      simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq, decide_eq_true_eq] at hs
      obtain ⟨⟨⟨-, hp, he⟩, -⟩, rfl⟩ := hs
      have h' := hch _ rfl
      cases h' with
      | g hg hchain =>
        dsimp only at hi
        rw [hi] at hg
        cases hg
        refine ⟨fun e he => Option.some.inj he ▸ hchain, fun G y hy => ?_⟩
        obtain ⟨i',hi',hbel,-⟩ := (Prog.wf_sound (compile_spec hc).1).instr _ (List.getElem?_eq_some_iff.mp hi).1
        rw [hi] at hi'
        cases hi'
        rw [hval, hy]
        simp only [atomsAt, Option.map_some, Option.getD_some]
        rw [Expr.atoms, Prog.gainAtoms, hi, List.map_cons,
          List.sum_cons, atoms_below _ hbel, he, gaugeOf_idx hp]
    · cases hw

/-- A checked suffix gives the complete rule expansion: a single canonical term
    with the unknowns of the original compiled row, not just one path's summand. -/
theorem Tie.live (hc : compile c = .ok p) (hax : Exp.unknownKey c.axis = none)
    {j : ℕ} {ℓ : GOp} (C : RuleGraph c ℓ) (hl : c.ops[j]? = some ℓ) {t : String} (h : Tie c p ℓ t) :
    Down c (Sole c) t ℓ.out ∧ ∀ k : ℕ, 0 < k →
      (∀ j g, c.ops[j]? = some g → t ∈ g.ins → c.ops.length + 1 ≤ k + j) →
      (∀ e, p.rowOf t true = some e → Chain p e) →
      ∃ e, gradTerms c k t = [e] ∧ Exp.Canon e ∧
        ∀ y : ℕ → ℝ, Exp.lin y e = ((atomsAt p (p.rowOf t true)).map fun q => evalR (gaugeOf c p q) y).sum := by
  induction h with
  | loss hn =>
    refine ⟨.refl, ?_⟩
    rintro (_|k) hk _ _
    · omega
    exact ⟨Exp.one, C.seed hl k, ⟨List.Pairwise.nil, by simp [Exp.one]⟩, by simp [hn, atomsAt, Exp.lin_one]⟩
  | @step i g t m hg ht hw _ ih =>
    obtain ⟨hin, hs, op, a, ho, hi, hf, he⟩ := ruleGrad_linear hax hg ht
    refine ⟨(Down.step .refl hg hin hs).trans ih.1, ?_⟩
    rintro (_|k) hk hk' hch
    · omega
    specialize hk' i g hg hin
    have := (List.getElem?_eq_some_iff.mp hg).1
    obtain ⟨hprev, hv⟩ := match_atoms (a := a) hc hg ho hi hf hw hch
    obtain ⟨G, hG, hcan, hval⟩ := ih.2 k (by omega)
      (fun _ _ hz hin => by have := C.order hg hz hin; omega) hprev
    obtain ⟨E, hE, hrep, hcanon⟩ := he G
    refine ⟨E, ?_, hcanon hcan, fun y => (hrep y).trans (hv G y (hval y))⟩
    rw [C.extend hg hin hs ih.1, hG, List.flatMap_cons, hE]
    rfl

/-! ### The row tie -/

/-- A chain row's `bwdForm` is, at every point and up to its dropped axis constant, the sum of its base constants'
    gauge forms. -/
theorem bwdForm_eval {t : String} (hc : compile c = .ok p) (ht : t ∈ p.tie c) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧
      ∀ y, evalR f y = ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum := by
  obtain ⟨hax, j, ℓ, hl, C, h⟩ := tie_sound hc ht
  have hd : p.rowOf t true = some row.expr := by rw [rowOf_true, hrow]; rfl
  obtain ⟨e, he, hec, hev⟩ := (h.live hc hax C hl).2 (c.ops.length + 1) (by omega)
    (by intros; omega) (fun d h => Option.some.inj (hd.symm.trans h) ▸ hch)
  exact ⟨unknownForm e, by simp [bwdForm, he], fun y => by rw [evalR_canon hec, hev, hd]; rfl⟩

/-- **The row tie.** A chain row's `bwdForm` moves between LP points exactly as its base constants' gauges.
    The loss seed is `Exp.one` at every point (`RuleGraph.seed`): the open order-one-logit gap. -/
theorem row_tie {t : String} (hc : compile c = .ok p) (ht : t ∈ p.tie c) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧ ∀ y, evalR f y - evalR f (solved c) =
      ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c)).sum := by
  obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc ht hrow hch
  refine ⟨f, hf, fun y => ?_⟩
  rw [hfe, hfe]
  generalize row.expr.atoms p.gainAtoms = l
  induction l with
  | nil => simp
  | cons q l ih =>
    simp only [List.map_cons, List.sum_cons, ← ih]
    ring

/-- **The row tie as a gain.** n^(change of `bwdForm`) is the row's factor in the `gaugeGain` program `ub_lift`
    bounds. -/
theorem row_tie_gain {t : String} (hc : compile c = .ok p) (ht : t ∈ p.tie c) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) (y : ℕ → ℝ)
    (n : ℕ) : ∃ f, bwdForm c t = some f ∧ ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
      row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨f, hf, hΔ⟩ := row_tie hc ht hrow hch
  refine ⟨f, hf, ?_⟩
  rw [Expr.facK_atoms (gaugeGain c p y n) (Prog.gainK_atoms p _) row.expr, hΔ y]
  exact (prod_rpow (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _ _).symm

/-- **The row tie on the marked ops.** Each op `limitOps` marks backward has a chain row, so `row_tie_gain` applies. -/
theorem row_tie_marked {i : ℕ} (hc : compile c = .ok p) (hi : (limitOps c .backward)[i]? = some true)
    (hz : p.zvecs = []) (ht : ∀ g, c.ops[i]? = some g → ∀ t ∈ g.ins, t ∈ p.tie c) (y : ℕ → ℝ) (n : ℕ) :
    ∃ g t row f, c.ops[i]? = some g ∧ g.ins = [t] ∧
      p.rows.find? (fun r => r.tensor == t && r.backward) = some row ∧ bwdForm c t = some f ∧
      ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
        row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨-, -, -, -, -, g, t, row, hg, hin, hfind, hrow⟩ := bwdLimitOps_row hc hi
  rw [Prog.atInit_nil hz, Expr.init_id (p.zeroVec_nil hz)] at hrow
  have hch : Chain p row.expr := by
    rcases hrow with ⟨j, he, hj⟩ | ⟨k, he, -⟩
    · rw [he]
      exact bwdOk_chain j (Prog.bwdHom_ok hj)
    · rw [he]
      exact Chain.seed k
  obtain ⟨f, hf, h⟩ := row_tie_gain hc (ht g hg t (by simp [hin])) hfind hch y n
  exact ⟨g, t, row, f, hg, hin, hfind, hf, h⟩


end TensorEngine.Core.Netsor
