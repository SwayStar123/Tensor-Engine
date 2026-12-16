/- The row tie (O34): a marked tensor's backward row, read through the engine's backward rules (`Rules.backward` of
   each op's kind at its fields as `gradNode` reads them, its parameter scale and multiplier the LP's unknowns), moves
   across the LP's points exactly as its compiled row's gain (`row_tie`): the sum of its base constants' gauge changes,
   so n to that change is the row's factor in the program `ub_lift` lifts (`row_tie_gain`). -/
import TensorEngine.Proofs.Core.NetsorTie
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Proofs.RuleCheck.Exp
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Backward

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules TensorEngine.Solver TensorEngine.Core.Cert

/-! ### The rule form of a backward row -/

/-- LP variable `i` as an exponent: the unknown `$i` (`Exp.unknownKey`). -/
def varExp (i : ℕ) : Exp := [("$" ++ toString i, 1)]

/-- Op `g`'s parameter scales and factor as its backward rule reads them at an LP point: its `sigma` and multiplier
    variables as unknowns, a fixed factor as is, no grown part (the init backward). -/
def ruleScales (c : Cert) (g : GOp) : Option ParamScales × Option Exp :=
  (g.param.map fun q => { sigma := (varOf c "sigma" q).map varExp, mu := none },
    match g.factor with
    | none => none
    | some (some e) => some e
    | some none => (varOf c "alpha" g.out).map varExp)

/-- Op `j`'s backward rule into its first input (`Rules.backward`: `Gen.backwardRules` of its kind) at its fields as
    the update-attainment decision reads them (`fieldsOf`, `gradNode`), unit input scales, its scales the LP's
    unknowns (`ruleScales`) and its output's gradient `gr`. -/
def ruleGrad (c : Cert) (j : ℕ) (gr : Exp) : Option Exp := do
  let (g, f, _) ← (fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩).toOption
  let op ← (Protocol.opInfo f).toOption
  let ctx ← (Protocol.context f).toOption
  let (p, factor) := ruleScales c g
  let (outs, _) ← ((Rules.backward op (op.inputSizes.map fun _ => Exp.one) gr p factor
    (c.withRanks (c.withStructures ctx.assumptions))).run {}).toOption
  outs.head?.join

/-- The rule terms of tensor `t`'s gradient within `k` ops of the loss: a unit seed at the loss input, and through each
    op reading `t` alone its backward rule (`ruleGrad`) at each term of its output's (a rule that does not evaluate
    gives none). -/
def gradTerms (c : Cert) : ℕ → String → List Exp
  | 0, _ => []
  | k + 1, t =>
    (if c.ops.any (fun g => g.loss && g.out == t) then [Exp.one] else []) ++
      (List.range c.ops.length).flatMap fun j =>
        match c.ops[j]? with
        | some g => if g.ins == [t] then (gradTerms c k g.out).filterMap (ruleGrad c j) else []
        | none => []

/-- The terms tensor `t`'s readers pass back from `k` steps out (`gradTerms`' second part). -/
def readerTerms (c : Cert) (k : ℕ) (t : String) : List Exp :=
  (List.range c.ops.length).flatMap fun j =>
    match c.ops[j]? with
    | some g => if g.ins == [t] then (gradTerms c k g.out).filterMap (ruleGrad c j) else []
    | none => []

theorem gradTerms_succ (c : Cert) (k : ℕ) (t : String) : gradTerms c (k + 1) t =
    (if c.ops.any (fun g => g.loss && g.out == t) then [Exp.one] else []) ++ readerTerms c k t := rfl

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

/-- The reader terms of `t` with one live reader (op `i`) are that reader's rule at its output's terms. -/
theorem readerTerms_one {c : Cert} {k : ℕ} {t : String} {i : ℕ} {y : GOp} (hy : c.ops[i]? = some y)
    (hin : y.ins = [t]) (h : ∀ (j : ℕ) (y' : GOp), c.ops[j]? = some y' → y'.ins = [t] → j ≠ i → gradTerms c k y'.out = []) :
    readerTerms c k t = (gradTerms c k y.out).filterMap (ruleGrad c i) := by
  unfold readerTerms
  rw [flatMap_one List.nodup_range (List.mem_range.2 (List.getElem?_eq_some_iff.1 hy).1)]
  · simp [hy, hin]
  intro j _ hj
  cases hy' : c.ops[j]? with
  | none => rfl
  | some y' =>
    simp only
    split_ifs with hin'
    · rw [h j y' hy' (by simpa using hin') hj, List.filterMap_nil]
    · rfl

/-- The reader terms of `t` with no live reader are none. -/
theorem readerTerms_nil {c : Cert} {k : ℕ} {t : String}
    (h : ∀ (j : ℕ) (y' : GOp), c.ops[j]? = some y' → y'.ins = [t] → gradTerms c k y'.out = []) : readerTerms c k t = [] := by
  unfold readerTerms
  refine List.flatMap_eq_nil_iff.2 fun j _ => ?_
  cases hy' : c.ops[j]? with
  | none => rfl
  | some y' =>
    simp only
    split_ifs with hin'
    · rw [h j y' hy' (by simpa using hin'), List.filterMap_nil]
    · rfl

/-- The unknowns' part of `e` as a linear form (`Exp.lin`'s reading of its `$i` keys). -/
def unknownForm (e : Exp) : Form := e.filterMap fun (k, q) => (Exp.unknownKey k).map (·, q)

/-- The rule form of tensor `t`'s whole backward row: the unknowns' part of its one gradient term, within one step per
    op and the seed's (`none`: its fan-out gives it several terms, or none). -/
def bwdForm (c : Cert) (t : String) : Option Form :=
  match gradTerms c (c.ops.length + 1) t with
  | [e] => some (unknownForm e)
  | _ => none

/-- Every op's backward call reads its fields as `gradNode`'s does, every linear op has a factor (its backward rule
    reads one), and the axis is no unknown `$i` (the LP's rows would read that key as the axis): where an op's call does
    not read, its edges are never attained, so no premise is read there. -/
def Reads (c : Cert) : Prop :=
  Exp.unknownKey c.axis = none ∧ ∀ j g, c.ops[j]? = some g → ∃ f own op ctx,
    fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩ = .ok (g, f, own) ∧ Protocol.opInfo f = .ok op ∧
      Protocol.context f = .ok ctx ∧ (Protocol.str g.fields "kind" "" = "linear" → g.factor.isSome)

/-! ### Exponents at an LP point -/

/-- A key's value at the LP point `y`: `y i` for the unknown `$i`, 0 for any other key (`Exp.keyValue`). -/
def rate (y : ℕ → ℝ) (k : String) : ℝ := ((Exp.unknownKey k).map y).getD 0

/-- The unknowns' part of `e` at `y` (`Exp.lin` over the reals). -/
noncomputable def valAt (y : ℕ → ℝ) (e : Exp) : ℝ := Exp.val e.axes.toFinset (rate y) e

theorem val_eq_valAt {A : Finset String} {y : ℕ → ℝ} {e : Exp} (h : ∀ x ∉ A, e.get x = 0) :
    Exp.val A (rate y) e = valAt y e := by
  unfold valAt Exp.val
  have hA : ∑ a ∈ A, (e.get a : ℝ) * rate y a = ∑ a ∈ A ∪ e.axes.toFinset, (e.get a : ℝ) * rate y a :=
    Finset.sum_subset Finset.subset_union_left fun x hx hxA => by
      rcases Finset.mem_union.1 hx with h' | h'
      · exact absurd h' hxA
      · simp [h x hxA]
  have hB : ∑ a ∈ e.axes.toFinset, (e.get a : ℝ) * rate y a =
      ∑ a ∈ A ∪ e.axes.toFinset, (e.get a : ℝ) * rate y a :=
    Finset.sum_subset Finset.subset_union_right fun x _ hx => by
      simp [Exp.get_eq_zero_of_not_mem e x (by simpa using hx)]
  rw [hA, hB]

theorem valAt_add (y : ℕ → ℝ) (a b : Exp) : valAt y (a.add b) = valAt y a + valAt y b := by
  set A := a.axes.toFinset ∪ b.axes.toFinset
  have ha : ∀ x ∉ A, a.get x = 0 := fun x hx =>
    Exp.get_eq_zero_of_not_mem a x fun h => hx (Finset.mem_union_left _ (List.mem_toFinset.2 h))
  have hb : ∀ x ∉ A, b.get x = 0 := fun x hx =>
    Exp.get_eq_zero_of_not_mem b x fun h => hx (Finset.mem_union_right _ (List.mem_toFinset.2 h))
  rw [← val_eq_valAt (A := A) fun x hx => by rw [Exp.get_add, ha x hx, hb x hx, add_zero], Exp.val_add,
    val_eq_valAt ha, val_eq_valAt hb]

theorem valAt_smul (y : ℕ → ℝ) (q : ℚ) (e : Exp) : valAt y (e.smul q) = q * valAt y e := by
  have he : ∀ x ∉ e.axes.toFinset, e.get x = 0 := fun x hx =>
    Exp.get_eq_zero_of_not_mem e x fun h => hx (List.mem_toFinset.2 h)
  rw [← val_eq_valAt (A := e.axes.toFinset) fun x hx => by simp [Exp.get_smul, he x hx], Exp.val_smul]
  rfl

theorem valAt_one (y : ℕ → ℝ) : valAt y Exp.one = 0 := by simp [valAt, Exp.one, Exp.val, Exp.axes]

theorem foldl_digits (n a : ℕ) :
    (Nat.toDigits 10 n).foldl (fun acc c => acc.bind fun n =>
      if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some a) =
      some (a * 10 ^ (Nat.toDigits 10 n).length + n) := by
  induction n using Nat.strong_induction_on generalizing a with
  | _ n ih =>
    have hd : ∀ d b : ℕ, d < 10 → [Nat.digitChar d].foldl (fun acc c => acc.bind fun n =>
        if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some b) = some (10 * b + d) := by
      intro d b hd
      interval_cases d <;> simp [Nat.digitChar]
    by_cases h : n < 10
    · rw [Nat.toDigits_of_lt_base h, hd n a h]
      simp [mul_comm]
    · have hsplit : Nat.toDigits 10 n = Nat.toDigits 10 (n / 10) ++ [Nat.digitChar (n % 10)] := by
        rw [← Nat.toDigits_of_lt_base (Nat.mod_lt n (by norm_num)),
          Nat.toDigits_append_toDigits (by norm_num) (by omega) (Nat.mod_lt n (by norm_num)), Nat.div_add_mod]
      rw [hsplit, List.foldl_append, ih (n / 10) (by omega) a, hd _ _ (Nat.mod_lt n (by norm_num))]
      simp only [List.length_append, List.length_singleton, pow_succ, Option.some.injEq]
      have := Nat.div_add_mod n 10
      nlinarith

/-- `varExp i`'s key is the unknown `i`. -/
theorem unknownKey_var (i : ℕ) : Exp.unknownKey ("$" ++ toString i) = some i := by
  have h : ("$" ++ toString i).toList = '$' :: Nat.toDigits 10 i := by
    simp [Nat.toString_eq_repr, Nat.repr]
  unfold Exp.unknownKey
  rw [h]
  obtain ⟨c, cs, hc⟩ := List.exists_cons_of_ne_nil (Nat.toDigits_ne_nil (b := 10) (n := i))
  simp only [parseNatChars, hc]
  rw [← hc, foldl_digits]
  simp

theorem valAt_varExp (y : ℕ → ℝ) (i : ℕ) : valAt y (varExp i) = y i := by
  have h := unknownKey_var i
  simp only [Nat.toString_eq_repr] at h
  simp [valAt, varExp, Exp.val, Exp.axes, Exp.get, rate, h]

/-- An exponent along the axis alone has no unknowns' part. -/
theorem valAt_axis {c : Cert} (hax : Exp.unknownKey c.axis = none) {e : Exp} (h : ∀ p ∈ e, p.1 = c.axis)
    (y : ℕ → ℝ) : valAt y e = 0 := by
  unfold valAt Exp.val
  refine Finset.sum_eq_zero fun k hk => ?_
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 hk)
  simp [rate, h p hp, hax]

theorem evalR_unknownForm (y : ℕ → ℝ) : ∀ e : Exp,
    evalR (unknownForm e) y = (e.map fun p => (p.2 : ℝ) * rate y p.1).sum
  | [] => rfl
  | (k, q) :: e => by
    have ih := evalR_unknownForm y e
    unfold evalR at ih ⊢
    cases h : Exp.unknownKey k <;> simp_all [unknownForm, rate]

theorem sum_valAt (y : ℕ → ℝ) : ∀ e : Exp, (e.map Prod.fst).Nodup →
    (e.map fun p => (p.2 : ℝ) * rate y p.1).sum = valAt y e
  | [] => fun _ => by simp [valAt, Exp.val, Exp.axes, Exp.get]
  | (k, q) :: e => fun h => by
    simp only [List.map_cons, List.nodup_cons] at h
    rw [List.map_cons, List.sum_cons, sum_valAt y e h.2]
    unfold valAt Exp.val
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

/-- On a canonical exponent the unknowns' form reads `valAt`. -/
theorem evalR_canon {e : Exp} (h : Exp.Canon e) (y : ℕ → ℝ) : evalR (unknownForm e) y = valAt y e := by
  rw [evalR_unknownForm, sum_valAt y e]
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
    (h : Protocol.lookupField g.fields k = some v) : Protocol.lookupField (callFields c g call fac aa) k = some v := by
  unfold Protocol.lookupField at h ⊢
  obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.1 h
  simp only [callFields, List.cons_append]
  rw [List.find?_cons_of_neg (by simpa using hk.symm)]
  simp only [List.find?_append, hp, Option.some_or, Option.map_some]

theorem lookup_of_str {fs : Protocol.Fields} {k d v : String} (h : Protocol.str fs k d = v) (hv : v ≠ d) :
    Protocol.lookupField fs k = some v := by
  unfold Protocol.str at h
  cases hl : Protocol.lookupField fs k with
  | none => simp [hl] at h; exact absurd h.symm hv
  | some w => simp_all

/-- The fields op `j`'s backward call reads (`Reads`). -/
structure Call.Read (c : Cert) (j : ℕ) (g : GOp) (f : Protocol.Fields) (op : OpInfo) (ctx : Ctx) : Prop where
  fields : ∃ own, fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩ = .ok (g, f, own)
  op : Protocol.opInfo f = .ok op
  ctx : Protocol.context f = .ok ctx

theorem Call.Read.lookup {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Ctx}
    (h : Call.Read c j g f op ctx) {k v : String} (hk : k ≠ "selects") (hv : Protocol.lookupField g.fields k = some v) :
    Protocol.lookupField f k = some v := by
  obtain ⟨own, hf⟩ := h.fields
  obtain ⟨fac, aa, rfl⟩ := fieldsOf_fields hf
  exact callFields_lookup hk hv

theorem Call.Read.kind {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Ctx}
    (h : Call.Read c j g f op ctx) {k : String} (hk : Protocol.str g.fields "kind" "" = k) (hne : k ≠ "") :
    op.kind = k := by
  rw [(opInfo_fields h.op).1, Protocol.str, h.lookup (by decide) (lookup_of_str hk hne)]
  rfl

/-- `"_"` has no separator but `_`. -/
theorem split_bar (sep : String) (hs : String.Pos.Raw.get sep 0 ≠ '_') : "_".splitOn sep = ["_"] := by
  have h1 : String.Pos.Raw.atEnd "_" 0 = false := by decide
  have h2 : String.Pos.Raw.get "_" 0 = '_' := by decide
  have h3 : String.Pos.Raw.next "_" 0 = ⟨1⟩ := by decide
  have h4 : String.Pos.Raw.atEnd "_" ⟨1⟩ = true := by decide
  have h5 : String.Pos.Raw.extract "_" 0 ⟨1⟩ = "_" := by decide
  simp only [String.splitOn]
  split
  · rfl
  rw [String.splitOnAux]
  simp only [h1, h2, Bool.false_eq_true, ↓reduceIte, h3]
  have hb : ('_' == String.Pos.Raw.get sep 0) = false := beq_false_of_ne (Ne.symm hs)
  have h6 : String.Pos.Raw.unoffsetBy (0 : String.Pos.Raw) 0 = 0 := by decide
  rw [hb, h6, h3]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [String.splitOnAux]
  simp [h4, h5]

/-- An absent size (`str`'s default `_`) does not parse. -/
theorem parseMono_bar : (Protocol.parseMono "_").toOption = none := by
  have hc : "_".splitOn "," = ["_"] := split_bar "," (by decide)
  have hd : "_".splitOn ":" = ["_"] := split_bar ":" (by decide)
  simp [Protocol.parseMono, hc, hd, throw, throwThe, MonadExceptOf.throw]
  rfl

/-- A size the compiler read along the axis is the call's, and is along the axis alone. -/
theorem Call.Read.sizeAxis {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Ctx}
    (h : Call.Read c j g f op ctx) {key : String} (hkey : key ≠ "selects") {v : ℚ} (hs : Netsor.size c g key = .ok v) :
    ∃ e, Protocol.mono f key = .ok e ∧ ∀ p ∈ e, p.1 = c.axis := by
  unfold Netsor.size at hs
  cases hp : Protocol.parseMono (Protocol.str g.fields key "_") with
  | error err => simp [hp, Except.mapError, bind, Except.bind] at hs
  | ok e =>
    simp only [hp, Except.mapError, bind, Except.bind] at hs
    cases ha : along c e with
    | none => simp [ha, Option.elim, throw, throwThe, MonadExceptOf.throw] at hs
    | some w =>
      have hall : ∀ p ∈ e, p.1 = c.axis := by
        unfold along at ha
        split at ha
        · rename_i hal
          intro p hp
          simpa using List.all_eq_true.1 hal p hp
        · cases ha
      have hne : Protocol.str g.fields key "_" ≠ "_" := fun h' => by
        have h0 := parseMono_bar
        rw [← h', hp] at h0
        cases h0
      refine ⟨e, ?_, hall⟩
      rw [Protocol.mono, h.lookup hkey (lookup_of_str rfl hne)]
      exact hp

/-- Each op's backward call reads (`Reads`). -/
theorem Reads.read {c : Cert} (hr : Reads c) {j : ℕ} {g : GOp} (hg : c.ops[j]? = some g) :
    ∃ f op ctx, Call.Read c j g f op ctx ∧ (Protocol.str g.fields "kind" "" = "linear" → g.factor.isSome) := by
  obtain ⟨f, own, op, ctx, hf, ho, hx, hl⟩ := hr.2 j g hg
  exact ⟨f, op, ctx, ⟨⟨own, hf⟩, ho, hx⟩, hl⟩

theorem ruleGrad_of {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Ctx}
    (h : Call.Read c j g f op ctx) {G T : Exp}
    (hb : ∀ a, (Rules.backward op (op.inputSizes.map fun _ => Exp.one) G (ruleScales c g).1 (ruleScales c g).2
      a).run {} = .ok ([some T], {})) : ruleGrad c j G = some T := by
  obtain ⟨own, hf⟩ := h.fields
  have hb' := hb (c.withRanks (c.withStructures ctx.assumptions))
  simp only [List.map_const'] at hb'
  simp [ruleGrad, hf, h.op, h.ctx, Except.toOption, hb']

/-- An activation in the catalogue or a bias passes its output's gradient term (`act_backward`, `add_backward`). -/
theorem ruleGrad_pass {c : Cert} (hr : Reads c) {j : ℕ} {g : GOp} (hg : c.ops[j]? = some g)
    (hk : (Protocol.str g.fields "kind" "" = "act" ∧ (Kernel.ofName (Protocol.str g.fields "fn" "")).isSome) ∨
      Protocol.str g.fields "kind" "" = "bias") (G : Exp) : ruleGrad c j G = some (Exp.one.add G) := by
  obtain ⟨f, op, ctx, h, -⟩ := hr.read hg
  refine ruleGrad_of h fun a => ?_
  rcases hk with ⟨hk, hfn⟩ | hk
  · have hkind := h.kind hk (by decide)
    have hfn' : op.fn = "relu" ∨ op.fn = "tanh" ∨ op.fn = "silu" := by
      have hv : Protocol.str g.fields "fn" "" = "relu" ∨ Protocol.str g.fields "fn" "" = "tanh" ∨
          Protocol.str g.fields "fn" "" = "silu" := by
        unfold Kernel.ofName at hfn
        split at hfn <;> simp_all
      rw [(opInfo_fields h.op).2.1, Protocol.str]
      rcases hv with hv | hv | hv <;>
        · rw [h.lookup (by decide) (lookup_of_str hv (by decide))]
          simp
    rcases hfn' with hfn' | hfn' | hfn' <;>
      simp [Rules.backward, hkind, hfn', Rules.need, Claims.ACT_BACKWARD, Claim.exponent, Claim.termValue, Exp.maxList] <;>
      rfl
  · have hkind := h.kind hk (by decide)
    simp [Rules.backward, hkind, Rules.need, Claims.ADD_BACKWARD, Claim.exponent, Claim.termValue, Exp.maxList]
    rfl


theorem canon_add (a b : Exp) : Exp.Canon (a.add b) := Exp.canon_build _ _

/-- A linear op reading parameter `q` at a gauge (`compile`'s `gauge`) and two sizes along the axis moves its output's
    gradient term by `q`'s gauge form (`linear_backward_random`: σ + fan_out/2 + g + factor). -/
theorem ruleGrad_linear {c : Cert} (hr : Reads c) (hsp : (c.ops.filterMap (·.param)).Nodup) {j : ℕ} {g : GOp}
    (hg : c.ops[j]? = some g) (hk : Protocol.str g.fields "kind" "" = "linear") {q : String} (hq : g.param = some q)
    {a : ℚ} (ha : gauge c g q = .ok a) {v w : ℚ} (hin : Netsor.size c g "pin" = .ok v)
    (hout : Netsor.size c g "pout" = .ok w) (G : Exp) :
    ∃ T, ruleGrad c j G = some T ∧ Exp.Canon T ∧
      ∀ y, valAt y T = evalR ((gaugeForm c q).getD []) y + valAt y G := by
  obtain ⟨f, op, ctx, h, hfac⟩ := hr.read hg
  have hkind := h.kind hk (by decide)
  obtain ⟨ei, hei, hia⟩ := h.sizeAxis (by decide) hin
  obtain ⟨eo, heo, hoa⟩ := h.sizeAxis (by decide) hout
  obtain ⟨-, -, hpin, hpout⟩ := opInfo_fields h.op
  obtain rfl : op.paramFanIn = ei := Except.ok.inj (hpin.symm.trans hei)
  obtain rfl : op.paramFanOut = eo := Except.ok.inj (hpout.symm.trans heo)
  have hfo : ∀ y, valAt y (fans op).2 = 0 := fun y => by
    refine valAt_axis hr.1 ?_ y
    unfold fans
    cases op.transpose <;> cases op.selects <;> simpa using fun a b hab => ‹∀ p ∈ _, p.1 = c.axis› (a, b) hab
  have hgf : c.ops.find? (·.param == some q) = some g := find?_param hsp (List.mem_of_getElem? hg) hq
  unfold gauge at ha
  cases hs : varOf c "sigma" q with
  | none => simp [hs, throw, throwThe, MonadExceptOf.throw] at ha
  | some s =>
  simp only [hs] at ha
  have hb : ∀ k : Exp, (ruleScales c g).1 = some {sigma := some (varExp s), mu := none} → (ruleScales c g).2 = some k →
      ruleGrad c j G = some ((((Exp.one.add (varExp s)).add ((fans op).2.smul (1/2))).add G).add k) := by
    intro k h1 h2
    refine ruleGrad_of h fun _ => ?_
    rw [h1, h2]
    simp [Rules.backward, hkind, Rules.need, Claims.LINEAR_BACKWARD_RANDOM, Claim.exponent, Claim.termValue,
      Exp.maxList]
    rfl
  have h1 : (ruleScales c g).1 = some {sigma := some (varExp s), mu := none} := by simp [ruleScales, hq, hs]
  have hv : ∀ k y, valAt y ((((Exp.one.add (varExp s)).add ((fans op).2.smul (1/2))).add G).add k) =
      y s + valAt y G + valAt y k := fun k y => by
    simp only [valAt_add, valAt_one, valAt_varExp, valAt_smul, hfo]
    ring
  rcases hf : g.factor with _ | _ | e
  · exact absurd (hfac hk) (by simp [hf])
  · cases hal : varOf c "alpha" g.out with
    | none => simp [factor, hf, hal, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at ha
    | some al =>
      refine ⟨_, hb (varExp al) h1 (by simp [ruleScales, hf, hal]), canon_add _ _, fun y => ?_⟩
      rw [hv]
      simp [gaugeForm, hgf, hs, hf, hal, evalR, valAt_varExp]
      ring
  · cases hal : along c e with
    | none => simp [factor, hf, hal, bind, Except.bind, Option.elim, throw, throwThe, MonadExceptOf.throw] at ha
    | some u =>
      have he : ∀ p ∈ e, p.1 = c.axis := fun p hp => by
        unfold along at hal
        split at hal
        · rename_i hall
          simpa using List.all_eq_true.1 hall p hp
        · cases hal
      refine ⟨_, hb e h1 (by simp [ruleScales, hf]), canon_add _ _, fun y => ?_⟩
      rw [hv, valAt_axis hr.1 he]
      simp [gaugeForm, hgf, hs, hf, evalR]

/-! ### Rows that are one term -/

/-- A gradient row with no fan-in sum on its chain: the readout's seed, a backward G-var on a chain, or a VJP of one
    (`Prog.bwdMarked`'s rows are). -/
inductive Chain (p : Prog) : Expr → Prop
  | seed (q : ℕ) : Chain p (.mul (.c q) .seed)
  | g {j : ℕ} {ins : Instr} : p.instrs[j]? = some ins → Chain p ins.input → Chain p (.g j)
  | vjp {k : Kernel} {dy x : Expr} : Chain p dy → Chain p (.vjp k dy x)

theorem Chain.not_add {p : Prog} {d : Expr} (h : Chain p d) (a b : Expr) : d ≠ .add a b := by
  cases h <;> simp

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
  | .mul a b, _ => by cases a <;> cases b <;> rfl
  | .v _, _ | .c _, _ | .add _ _, _ | .seed, _ => rfl

/-- The gradient rows `rowsOf` lists are the backward lookups. -/
theorem find?_rowsOf (s : State) (t : String) :
    (rowsOf s).find? (fun r => r.tensor == t && r.backward) = (s.bw.lookup t).map (Row.mk t true) := by
  unfold rowsOf
  rw [List.find?_append, List.find?_eq_none.2 fun x hx => by
    obtain ⟨⟨u, e⟩, -, rfl⟩ := List.mem_map.1 hx
    simp, Option.none_or]
  induction s.bw with
  | nil => rfl
  | cons a l ih =>
    obtain ⟨u, e⟩ := a
    by_cases hu : t = u
    · subst hu
      simp [List.lookup]
    · have : (t == u) = false := by simpa using hu
      simp [List.lookup, Ne.symm hu, ih, this]

/-! ### The compiled pass -/

theorem compile_loss {c : Cert} {p : Prog} (hc : compile c = .ok p) : ∃ ℓ, c.ops.filter (·.loss) = [ℓ] := by
  have hl : ∃ x, lossLaw c = .ok x := by
    unfold compile at hc
    cases h : lossLaw c with
    | ok x => exact ⟨x, rfl⟩
    | error e =>
      simp only [h, bind, Except.bind] at hc
      split_ifs at hc
  obtain ⟨x, h⟩ := hl
  unfold lossLaw at h
  split at h
  · exact ⟨_, ‹_›⟩
  all_goals cases h

/-- What `compile` left: the forward pass's final state `sF`, the backward pass's `s`, the readout `g₀` (op `r`, input
    `t0`) and the one loss op `ℓ`. -/
structure Compiled (c : Cert) (p : Prog) where
  sF : State
  s : State
  r : ℕ
  t0 : String
  g₀ : GOp
  ℓ : GOp
  nd : (c.ops.map (·.out)).Nodup
  sp : (c.ops.filterMap (·.param)).Nodup
  f : InvF c c.ops.length sF
  ro : sF.readout = some (r, t0)
  B : InvB c (Wts.zero 0) sF r t0 0 s
  hp : p = { s.prog with rows := rowsOf s }
  g0 : c.ops[r]? = some g₀
  rd : RdDone c r sF g₀
  loss : c.ops.filter (·.loss) = [ℓ]
  lossAt : LossAt c r

theorem compiled {c : Cert} {p : Prog} (hc : compile c = .ok p) : Nonempty (Compiled c p) := by
  obtain ⟨hnd, hsp, sF, r, t0, s, hf, hro, -, hlat, hB, hp⟩ := compile_spec hc
  obtain ⟨g₀, hg₀, -, hrd⟩ := hf.readout r t0 hro
  obtain ⟨ℓ, hℓ⟩ := compile_loss hc
  exact ⟨⟨sF, s, r, t0, g₀, ℓ, hnd, hsp, hf, hro, hB (Wts.zero 0), hp, hg₀, hrd, hℓ, hlat⟩⟩

theorem produced_out {c : Cert} {x : GOp} (hx : x ∈ c.ops) : produced c x.out = true := by
  simp only [produced, List.any_eq_true, beq_iff_eq]
  exact ⟨x, hx, rfl⟩

namespace Compiled

variable {c : Cert} {p : Prog} (C : Compiled c p)

theorem eq_of_out (C : Compiled c p) {x y : GOp} (hx : x ∈ c.ops) (hy : y ∈ c.ops) (h : x.out = y.out) : x = y :=
  List.inj_on_of_nodup_map C.nd hx hy h

theorem g0_mem : C.g₀ ∈ c.ops := List.mem_of_getElem? C.g0

theorem r_lt : C.r < c.ops.length := (List.getElem?_eq_some_iff.1 C.g0).1

theorem g0_ins : C.g₀.ins = [C.t0] := by
  obtain ⟨q, t, e, -, h2, -, -, -, -, -, -, -, h10, -⟩ := C.rd
  rw [C.ro] at h10
  obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj h10)
  exact h2

theorem fw_g0 : C.sF.fw.lookup C.g₀.out = none := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, h9, -⟩ := C.rd
  exact h9

theorem fw_t0 : ∃ e, C.sF.fw.lookup C.t0 = some e := by
  obtain ⟨q, t, e, -, -, -, -, -, -, -, h8, -, h10, -⟩ := C.rd
  rw [C.ro] at h10
  obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj h10)
  exact ⟨e, h8⟩

theorem t0_ne : C.t0 ≠ C.g₀.out := fun h => by
  obtain ⟨e, he⟩ := C.fw_t0
  rw [h, C.fw_g0] at he
  cases he

/-- An op reading the readout's output has no forward row. -/
theorem fw_reader {j : ℕ} {x : GOp} (hx : c.ops[j]? = some x) (hin : x.ins = [C.g₀.out]) :
    C.sF.fw.lookup x.out = none := by
  have ht : ∀ {t}, x.ins = [t] → t = C.g₀.out := fun h => (List.cons.inj (h.symm.trans hin)).1
  cases C.f.done j x (List.getElem?_eq_some_iff.1 hx).1 hx with
  | act h1 _ _ _ h5 => rw [ht h1, C.fw_g0] at h5; cases h5
  | biasOut _ _ h3 => exact h3
  | biasZero _ h2 _ _ _ h6 => rw [ht h2, C.fw_g0] at h6; cases h6
  | biasDrawn _ h2 _ _ _ _ _ _ h9 => rw [ht h2, C.fw_g0] at h9; cases h9
  | input _ h2 _ _ _ h6 => rw [ht h2, produced_out C.g0_mem] at h6; cases h6
  | square _ h2 _ _ _ _ _ h8 => rw [ht h2, C.fw_g0] at h8; cases h8
  | readout h =>
    obtain ⟨-, -, -, -, -, -, -, -, -, -, -, h9, -⟩ := h
    exact h9

theorem loss_iff {x : GOp} (hx : x ∈ c.ops) : x.loss = true ↔ x = C.ℓ := by
  have h := C.loss
  constructor
  · intro hl
    have : x ∈ c.ops.filter (·.loss) := List.mem_filter.2 ⟨hx, hl⟩
    rw [h] at this
    exact List.mem_singleton.1 this
  · rintro rfl
    have : C.ℓ ∈ c.ops.filter (·.loss) := by rw [h]; exact List.mem_singleton_self _
    exact (List.mem_filter.1 this).2

theorem ℓ_mem : C.ℓ ∈ c.ops := by
  have : C.ℓ ∈ c.ops.filter (·.loss) := by rw [C.loss]; exact List.mem_singleton_self _
  exact (List.mem_filter.1 this).1

theorem ℓ_cases : C.ℓ = C.g₀ ∨ C.ℓ.ins = [C.g₀.out] := by
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 C.ℓ_mem
  rcases C.lossAt j C.ℓ hj ((C.loss_iff C.ℓ_mem).2 rfl) with rfl | ⟨g, hg, hin⟩
  · exact Or.inl (Option.some.inj (hj.symm.trans C.g0))
  · rw [C.g0] at hg
    cases hg
    exact Or.inr hin

theorem fw_ℓ : C.sF.fw.lookup C.ℓ.out = none := by
  rcases C.ℓ_cases with h | h
  · rw [h]
    exact C.fw_g0
  · obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 C.ℓ_mem
    exact C.fw_reader hj h

/-- No op reads its own output in a compiled pass's tie to the readout. -/
theorem ℓ_not_self : C.ℓ.ins ≠ [C.ℓ.out] := fun h => by
  rcases C.ℓ_cases with h' | h'
  · rw [h', C.g0_ins] at h
    exact C.t0_ne (List.cons.inj h).1
  · have := (List.cons.inj (h'.symm.trans h)).1
    have e := C.eq_of_out C.g0_mem C.ℓ_mem this
    rw [← e, C.g0_ins] at h'
    exact C.t0_ne (List.cons.inj h').1

/-- A gradient row's tensor is the output of an op before the readout, with a forward row. -/
theorem bw_op {t : String} {d : Expr} (h : C.s.bw.lookup t = some d) :
    ∃ i x, c.ops[i]? = some x ∧ x.out = t ∧ i < C.r := by
  obtain ⟨i, hi, hio⟩ := C.B.keys2 _ _ (lookup_mem h)
  cases hx : c.ops[i]? with
  | none => simp [hx] at hio
  | some x =>
    simp only [hx, Option.map_some, Option.some.injEq] at hio
    exact ⟨i, x, hx, hio, hi⟩

theorem bw_fw {t : String} {d : Expr} (h : C.s.bw.lookup t = some d) : (C.sF.fw.lookup t).isSome := by
  obtain ⟨e, he⟩ := C.B.keys _ _ (lookup_mem h)
  simp [he]

theorem bw_none {t : String} (h : C.sF.fw.lookup t = none) : C.s.bw.lookup t = none := by
  cases hb : C.s.bw.lookup t with
  | none => rfl
  | some d => simpa [h] using C.bw_fw hb

/-- An op whose output has a gradient row is before the readout. -/
theorem lt_r {i : ℕ} {x : GOp} (hx : c.ops[i]? = some x) {d : Expr} (h : C.s.bw.lookup x.out = some d) : i < C.r := by
  obtain ⟨i', x', hx', ho, hi'⟩ := C.bw_op h
  have := out_inj C.nd (u := x.out) (j := i) (by simp [hx]) (k := i') (by simp [hx', ho])
  omega

/-- An op reading a produced tensor with no gradient row has none. -/
theorem bw_reader {j : ℕ} {y : GOp} (hy : c.ops[j]? = some y) {t : String} (hin : y.ins = [t])
    (ht : produced c t = true) (hb : C.s.bw.lookup t = none) : C.s.bw.lookup y.out = none := by
  cases hd : C.s.bw.lookup y.out with
  | none => rfl
  | some d =>
    obtain ⟨d', hd'⟩ := C.B.contrib y (proc_mem (Nat.zero_le j) (C.lt_r hy hd) hy) t hin ht ⟨d, hd⟩
    rw [hb] at hd'
    cases hd'

/-- Off the loss and the readout's outputs, a produced tensor with no gradient row has no rule term. -/
theorem dead : ∀ k t, produced c t = true → C.s.bw.lookup t = none → t ≠ C.g₀.out → C.ℓ.out ≠ t →
    gradTerms c k t = []
  | 0, _, _, _, _, _ => rfl
  | k + 1, t, ht, hb, hg, hl => by
    have hs : c.ops.any (fun g => g.loss && g.out == t) = false := by
      refine List.any_eq_false.2 fun x hx h => hl ?_
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      rw [← (C.loss_iff hx).1 h.1, h.2]
    rw [gradTerms_succ, hs, readerTerms_nil fun j y hy hin => ?_]
    · rfl
    have hym := List.mem_of_getElem? hy
    refine dead k y.out (produced_out hym) (C.bw_reader hy hin ht hb) (fun h => ?_) (fun h => ?_)
    · have := C.eq_of_out hym C.g0_mem h
      rw [this, C.g0_ins] at hin
      obtain ⟨d, hd⟩ := C.B.key0
      rw [(List.cons.inj hin).1, hb] at hd
      cases hd
    · have := C.eq_of_out C.ℓ_mem hym h
      rcases C.ℓ_cases with h' | h'
      · rw [← this, h', C.g0_ins] at hin
        obtain ⟨d, hd⟩ := C.B.key0
        rw [(List.cons.inj hin).1, hb] at hd
        cases hd
      · rw [← this, h'] at hin
        exact hg (List.cons.inj hin).1.symm

/-- The loss op's output has the unit seed alone. -/
theorem out_ℓ (k : ℕ) : gradTerms c (k + 1) C.ℓ.out = [Exp.one] := by
  have hs : c.ops.any (fun g => g.loss && g.out == C.ℓ.out) = true :=
    List.any_eq_true.2 ⟨C.ℓ, C.ℓ_mem, by simp [(C.loss_iff C.ℓ_mem).2 rfl]⟩
  rw [gradTerms_succ, hs, readerTerms_nil fun j y hy hin => ?_]
  · rfl
  have hym := List.mem_of_getElem? hy
  have hb := C.bw_none C.fw_ℓ
  refine C.dead k y.out (produced_out hym) (C.bw_reader hy hin (produced_out C.ℓ_mem) hb) (fun h => ?_)
    (fun h => ?_)
  · rw [C.eq_of_out hym C.g0_mem h, C.g0_ins] at hin
    obtain ⟨e, he⟩ := C.fw_t0
    rw [(List.cons.inj hin).1, C.fw_ℓ] at he
    cases he
  · rw [← C.eq_of_out C.ℓ_mem hym h] at hin
    exact C.ℓ_not_self hin

/-- An op other than the readout reading its output is a bias. -/
theorem bias_reader {j : ℕ} {x : GOp} (hx : c.ops[j]? = some x) (hin : x.ins = [C.g₀.out]) (hne : x ≠ C.g₀) :
    Protocol.str x.fields "kind" "" = "bias" := by
  have ht : ∀ {t}, x.ins = [t] → t = C.g₀.out := fun h => (List.cons.inj (h.symm.trans hin)).1
  cases C.f.done j x (List.getElem?_eq_some_iff.1 hx).1 hx with
  | act h1 _ _ _ h5 => rw [ht h1, C.fw_g0] at h5; cases h5
  | biasOut _ h2 => exact h2
  | biasZero _ _ h3 => exact h3
  | biasDrawn _ _ h3 => exact h3
  | input _ h2 _ _ _ h6 => rw [ht h2, produced_out C.g0_mem] at h6; cases h6
  | square _ h2 _ _ _ _ _ h8 => rw [ht h2, C.fw_g0] at h8; cases h8
  | readout h =>
    obtain ⟨_, _, _, -, -, -, -, -, -, -, -, -, h10, -⟩ := h
    rw [C.ro] at h10
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj h10)
    exact absurd (Option.some.inj (hx.symm.trans C.g0)) hne

/-- The readout's output has one term with no unknowns: the seed, through the readout's zero bias if it is the loss. -/
theorem out_g0 (hr : Reads c) (k : ℕ) :
    ∃ G, gradTerms c (k + 2) C.g₀.out = [G] ∧ Exp.Canon G ∧ ∀ y, valAt y G = 0 := by
  have hb := C.bw_none C.fw_g0
  have hdead : ∀ j y, c.ops[j]? = some y → y.ins = [C.g₀.out] → y ≠ C.ℓ → gradTerms c (k + 1) y.out = [] :=
    fun j y hy hin hne => by
      have hym := List.mem_of_getElem? hy
      refine C.dead _ y.out (produced_out hym) (C.bw_reader hy hin (produced_out C.g0_mem) hb) (fun h => ?_)
        (fun h => hne (C.eq_of_out C.ℓ_mem hym h).symm)
      rw [C.eq_of_out hym C.g0_mem h, C.g0_ins] at hin
      exact C.t0_ne (List.cons.inj hin).1
  by_cases hℓ : C.ℓ = C.g₀
  · have hs : c.ops.any (fun g => g.loss && g.out == C.g₀.out) = true :=
      List.any_eq_true.2 ⟨C.ℓ, C.ℓ_mem, by rw [(C.loss_iff C.ℓ_mem).2 rfl, hℓ]; simp⟩
    refine ⟨Exp.one, ?_, ⟨List.Pairwise.nil, by simp [Exp.one]⟩, valAt_one⟩
    rw [gradTerms_succ, hs, readerTerms_nil fun j y hy hin => hdead j y hy hin fun h => ?_]
    · rfl
    rw [h, hℓ, C.g0_ins] at hin
    exact C.t0_ne (List.cons.inj hin).1
  · have hin := C.ℓ_cases.resolve_left hℓ
    have hs : c.ops.any (fun g => g.loss && g.out == C.g₀.out) = false := by
      refine List.any_eq_false.2 fun x hx h => hℓ ?_
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      rw [← (C.loss_iff hx).1 h.1]
      exact C.eq_of_out hx C.g0_mem h.2
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 C.ℓ_mem
    refine ⟨Exp.one.add Exp.one, ?_, canon_add _ _, fun y => by simp [valAt_add, valAt_one]⟩
    rw [gradTerms_succ, hs, readerTerms_one hi hin fun j y hy hin hji => hdead j y hy hin fun h => hji ?_, C.out_ℓ,
      List.filterMap_cons, ruleGrad_pass hr hi (Or.inr (C.bias_reader hi hin hℓ))]
    · rfl
    rw [h] at hy
    exact out_inj C.nd (u := C.ℓ.out) (by simp [hy]) (by simp [hi])

theorem params_eq : p.params = C.s.prog.params := (congrArg Prog.params C.hp :)

theorem instrs_eq : p.instrs = C.s.prog.instrs := (congrArg Prog.instrs C.hp :)

theorem gaugeOf_idx {q : String} (hq : q ∈ C.s.prog.params) :
    gaugeOf c p (C.s.prog.params.idxOf q) = (gaugeForm c q).getD [] := by
  simp [gaugeOf, C.params_eq, List.getElem?_idxOf hq]

/-- An op before the readout reading a tensor with a gradient row reads an earlier op's output. -/
theorem made_reader {k : ℕ} {y : GOp} (hy : c.ops[k]? = some y) (hk : k < C.r) {t : String} (hin : y.ins = [t])
    {d : Expr} (hb : C.s.bw.lookup t = some d) : Made c k t := by
  have ht : ∀ {t'}, y.ins = [t'] → t' = t := fun h => (List.cons.inj (h.symm.trans hin)).1
  obtain ⟨e, he⟩ := C.B.keys _ _ (lookup_mem hb)
  cases C.f.done k y (List.getElem?_eq_some_iff.1 hy).1 hy with
  | act h1 _ _ h4 => rwa [← ht h1]
  | biasOut h1 _ _ _ h5 =>
    obtain ⟨⟨r', t'⟩, hr', hrt⟩ := (Option.any_eq_true _ _).1 h5
    rw [C.ro] at hr'
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hr')
    simp only [C.g0, Option.any_some, beq_iff_eq] at hrt
    rw [← ht h1, ← hrt, C.bw_none C.fw_g0] at hb
    cases hb
  | biasZero _ h2 _ _ h5 => rwa [← ht h2]
  | biasDrawn _ h2 _ _ _ h6 => rwa [← ht h2]
  | input _ h2 _ _ _ h6 =>
    rw [ht h2, C.f.produced he] at h6
    cases h6
  | square _ h2 _ _ _ _ h7 => rwa [← ht h2]
  | readout h => exact (h.absurd C.ro hk).elim

/-- A linear op before the readout reading a produced tensor is a square layer: a gauge and two sizes. -/
theorem square_reader {k : ℕ} {y : GOp} (hy : c.ops[k]? = some y) (hk : k < C.r)
    (hkind : Protocol.str y.fields "kind" "" = "linear") {t : String} (hin : y.ins = [t]) (ht : produced c t = true) :
    ∃ q a v w, y.param = some q ∧ gauge c y q = .ok a ∧ Netsor.size c y "pin" = .ok v ∧
      Netsor.size c y "pout" = .ok w := by
  cases C.f.done k y (List.getElem?_eq_some_iff.1 hy).1 hy with
  | act _ h2 => exact absurd (h2.symm.trans hkind) (by decide)
  | biasOut _ h2 => exact absurd (h2.symm.trans hkind) (by decide)
  | biasZero _ _ h3 => exact absurd (h3.symm.trans hkind) (by decide)
  | biasDrawn _ _ h3 => exact absurd (h3.symm.trans hkind) (by decide)
  | input _ h2 _ _ _ h6 =>
    rw [(List.cons.inj (h2.symm.trans hin)).1, ht] at h6
    cases h6
  | square h1 _ _ h4 h5 h6 => exact ⟨_, _, _, _, h1, h6, h4, h5⟩
  | readout h => exact (h.absurd C.ro hk).elim

/-- **Each one-term gradient row's rule term is its chain's gain.** The rule terms (`gradTerms`) of the input of a
    compiled op's output with a chain gradient row (`Chain`) are one canonical term whose unknowns' part at every point
    is the sum of the row's base constants' gauge forms (`Expr.atoms`, `Prog.gainAtoms`), within one step per op from
    the producing op on and two past the readout. -/
theorem live (hr : Reads c) : ∀ k i x d, c.ops[i]? = some x → c.ops.length + 1 ≤ k + i →
    C.s.bw.lookup x.out = some d → Chain p d → ∃ e, gradTerms c k x.out = [e] ∧ Exp.Canon e ∧
      ∀ y, valAt y e = ((d.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum
  | 0, i, x, d, hx, hk, hd, _ => by
    have := C.lt_r hx hd
    have := C.r_lt
    omega
  | k + 1, i, x, d, hx, hk, hd, hch => by
    have hir := C.lt_r hx hd
    have hrN := C.r_lt
    have hxm := List.mem_of_getElem? hx
    have hs : c.ops.any (fun g => g.loss && g.out == x.out) = false := by
      refine List.any_eq_false.2 fun z hz h => ?_
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      rw [(C.loss_iff hz).1 h.1] at h
      have := C.bw_fw hd
      rw [← h.2, C.fw_ℓ] at this
      cases this
    have hnot : ∀ {j : ℕ} {y : GOp}, c.ops[j]? = some y → y.ins = [x.out] → y = C.ℓ → y = C.g₀ := fun hy hin hyℓ => by
      rcases C.ℓ_cases with h' | h'
      · rw [hyℓ, h']
      · rw [← hyℓ, hin] at h'
        rw [(List.cons.inj h').1, C.bw_none C.fw_g0] at hd
        cases hd
    rcases C.B.syn x.out d hd (hch.not_add) with ⟨ht0, rfl, hnone⟩ | ⟨hne, k', y, dx, -, hk', hy, hyin, hdx, hcon, huniq⟩
    · -- the readout's input: its row is the seed times the readout's base constant
      obtain ⟨k, rfl⟩ : ∃ k', k = k' + 2 := ⟨k - 2, by omega⟩
      obtain ⟨G, hG, hGc, hGv⟩ := C.out_g0 hr k
      obtain ⟨q, t, e, hq, -, hkind, hpin, hpout, hga, -, -, -, h10, -, h12, h13⟩ := C.rd
      obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hr C.sp C.g0 hkind hq hga hpin hpout G
      refine ⟨T, ?_, hTc, fun y => ?_⟩
      · rw [gradTerms_succ, hs, readerTerms_one C.g0 (by rw [C.g0_ins, ht0]) fun j y hy hin hjr => ?_, hG,
          List.filterMap_cons, hT]
        · rfl
        have hym := List.mem_of_getElem? hy
        have hyg : y ≠ C.g₀ := fun h => hjr (out_inj C.nd (u := C.g₀.out) (by simp [hy, h]) (by simp [C.g0]))
        refine C.dead _ y.out (produced_out hym) ?_ (fun h => hyg (C.eq_of_out hym C.g0_mem h))
          (fun h => hyg (hnot hy hin (C.eq_of_out hym C.ℓ_mem h.symm)))
        cases hb : C.s.bw.lookup y.out with
        | none => rfl
        | some d' =>
          rw [hnone j y (Nat.zero_le _) (C.lt_r hy hb) hy hin] at hb
          cases hb
      · rw [hTv, hGv, add_zero, h13, ← idxOf_prefix C.B.le.params h12]
        simp [Expr.atoms, C.gaugeOf_idx (C.B.le.params.subset h12)]
    · -- a reader's contribution: the reader's rule at its output's one term
      have hym := List.mem_of_getElem? hy
      obtain ⟨i', hi', hio⟩ := C.made_reader hy hk' hyin hd
      obtain rfl : i' = i := out_inj C.nd (u := x.out) hio (by simp [hx])
      have hrd : readerTerms c k x.out = (gradTerms c k y.out).filterMap (ruleGrad c k') := by
        refine readerTerms_one hy hyin fun j z hz hin hjk => ?_
        have hzm := List.mem_of_getElem? hz
        have hzg : z ≠ C.g₀ := fun h => by
          rw [h, C.g0_ins] at hin
          exact hne (List.cons.inj hin).1.symm
        refine C.dead _ z.out (produced_out hzm) ?_ (fun h => hzg (C.eq_of_out hzm C.g0_mem h))
          (fun h => hzg (hnot hz hin (C.eq_of_out hzm C.ℓ_mem h.symm)))
        cases hb : C.s.bw.lookup z.out with
        | none => rfl
        | some d' =>
          rw [huniq j z (Nat.zero_le _) (C.lt_r hz hb) hjk hz hin] at hb
          cases hb
      have hdx' : Chain p dx → ∃ G, gradTerms c k y.out = [G] ∧ Exp.Canon G ∧
          ∀ y, valAt y G = ((dx.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum :=
        live hr k k' y dx hy (by omega) hdx
      rw [gradTerms_succ, hs, hrd]
      rcases hcon with ⟨hkind, kk, f, hfn, rfl⟩ | ⟨hkind, rfl⟩ | ⟨hkind, q, j, hq, hm, hpq, rfl, hj⟩
      · cases hch with
        | vjp h =>
          obtain ⟨G, hG, -, hGv⟩ := hdx' h
          refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
          · rw [hG, List.filterMap_cons, ruleGrad_pass hr hy (Or.inl ⟨hkind, by simp [hfn]⟩)]
            rfl
          · rw [valAt_add, valAt_one, zero_add, hGv]
            rfl
      · obtain ⟨G, hG, -, hGv⟩ := hdx' hch
        refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
        · rw [hG, List.filterMap_cons, ruleGrad_pass hr hy (Or.inr hkind)]
          rfl
        · rw [valAt_add, valAt_one, zero_add, hGv]
      · obtain ⟨q', a, v, w, hq', ha, hin, hout⟩ := C.square_reader hy hk' hkind hyin (produced_out hxm)
        obtain rfl : q' = q := Option.some.inj (hq'.symm.trans hq)
        have hj' : p.instrs[j]? = some (Instr.mk (C.s.prog.mats.idxOf q') true (C.s.prog.params.idxOf q') dx) := by
          rw [C.instrs_eq]
          exact hj
        cases hch with
        | g hji hin' =>
          rw [hj'] at hji
          cases hji
          obtain ⟨G, hG, -, hGv⟩ := hdx' hin'
          obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hr C.sp hy hkind hq' ha hin hout G
          refine ⟨T, ?_, hTc, fun y => ?_⟩
          · rw [hG, List.filterMap_cons, hT]
            rfl
          · have hjl : C.sF.prog.instrs.length ≤ j := by
              by_contra hlt
              obtain ⟨m, sc, e, he, -⟩ := C.f.instrs j (by omega)
              rw [getElem?_prefix C.B.le.instrs he] at hj
              cases hj
            obtain ⟨m, sc, e, he, hbel, -⟩ := C.B.binstrs j hjl (List.getElem?_eq_some_iff.1 hj).1
            rw [hj] at he
            cases he
            rw [hTv, hGv, Expr.atoms, Prog.gainAtoms, hj', List.map_cons, List.sum_cons, atoms_below _ hbel,
              C.gaugeOf_idx hpq]

end Compiled

/-! ### The row tie -/

variable {c : Cert} {p : Prog}

/-- The rule form of a chain gradient row (`bwdForm`) is, at every point, the sum of the row's base constants' gauge
    forms. -/
theorem bwdForm_eval (hc : compile c = .ok p) (hr : Reads c) {t : String} {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧
      ∀ y, evalR f y = ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum := by
  obtain ⟨C⟩ := compiled hc
  have hrows : p.rows = rowsOf C.s := (congrArg Prog.rows C.hp :)
  rw [hrows, find?_rowsOf] at hrow
  obtain ⟨d, hd, rfl⟩ := Option.map_eq_some_iff.1 hrow
  obtain ⟨i, x, hx, rfl, -⟩ := C.bw_op hd
  obtain ⟨e, he, hec, hev⟩ := C.live hr (c.ops.length + 1) i x d hx (by omega) hd hch
  exact ⟨unknownForm e, by simp [bwdForm, he], fun y => by rw [evalR_canon hec, hev]⟩

/-- **The row tie (O34).** For a compiled program whose ops' backward calls read (`Reads`), a tensor's gradient row
    that is one chain (`Chain`) has a rule form (`bwdForm`: the engine's backward rules, `Gen.backwardRules` at each
    op's fields as `gradNode` reads them, summed along the chain from the loss's seed) whose move from `x*` to any
    point `y` is the sum of the moves of the row's base constants' gauges (`Expr.atoms` over `Prog.gainAtoms`): the
    exponent `linear_backward_random` gives the row at `y` is its compiled chain's gain there. Verifies that the
    rule term the update-attainment decision reads on a marked op's backward edge scales as `ub_lift`'s rescaled
    program (`gaugeGain`). -/
theorem row_tie (hc : compile c = .ok p) (hr : Reads c) {t : String} {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧ ∀ y, evalR f y - evalR f (solved c) =
      ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c)).sum := by
  obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc hr hrow hch
  refine ⟨f, hf, fun y => ?_⟩
  rw [hfe, hfe]
  generalize row.expr.atoms p.gainAtoms = l
  induction l with
  | nil => simp
  | cons q l ih =>
    simp only [List.map_cons, List.sum_cons, ← ih]
    ring

/-- **The row tie as a gain.** n to the rule form's move is the row's factor (`Expr.facK`) in the program with base
    constants moved by `gaugeGain`, the factor `ub_lift`'s bound is about. -/
theorem row_tie_gain (hc : compile c = .ok p) (hr : Reads c) {t : String} {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) (y : ℕ → ℝ)
    (n : ℕ) : ∃ f, bwdForm c t = some f ∧ ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
      row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨f, hf, hΔ⟩ := row_tie hc hr hrow hch
  refine ⟨f, hf, ?_⟩
  rw [Expr.facK_atoms (gaugeGain c p y n) (Prog.gainK_atoms p _) row.expr, hΔ y]
  exact (prod_rpow (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _ _).symm

/-- **The row tie on the marked ops.** Each op `limitOps` marks backward has a chain row, so its rule form's move is its
    factor in the rescaled program. -/
theorem row_tie_marked (hc : compile c = .ok p) (hr : Reads c) {i : ℕ} (hi : (limitOps c .backward)[i]? = some true)
    (y : ℕ → ℝ) (n : ℕ) : ∃ g t row f, c.ops[i]? = some g ∧ g.ins = [t] ∧
      p.rows.find? (fun r => r.tensor == t && r.backward) = some row ∧ bwdForm c t = some f ∧
      ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
        row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨-, -, -, -, g, t, row, hg, hin, hfind, hrow⟩ := bwdLimitOps_row hc hi
  have hch : Chain p row.expr := by
    rcases hrow with ⟨j, he, hj⟩ | ⟨k, he, -⟩
    · rw [he]
      exact bwdOk_chain j (Prog.bwdHom_ok hj)
    · rw [he]
      exact Chain.seed k
  obtain ⟨f, hf, h⟩ := row_tie_gain hc hr hfind hch y n
  exact ⟨g, t, row, f, hg, hin, hfind, hf, h⟩

end TensorEngine.Core.Netsor
