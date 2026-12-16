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

end TensorEngine.Core.Netsor
