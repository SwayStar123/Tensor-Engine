/- The row tie (O34): a tensor's chain gradient row, evaluated through the engine's backward rules with their scales as
   the LP's unknowns (`bwdForm`), moves between LP points exactly as the sum of its base constants' gauge moves
   (`row_tie`), so n^(change) is the row's factor in the program `ub_lift` lifts (`row_tie_gain`, `row_tie_marked`). -/
import TensorEngine.Proofs.Core.NetsorTie
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Proofs.RuleCheck.GenRules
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

/-- Op `j`'s backward rule into its first input at its `fieldsOf` fields and `ruleScales`, input sizes unit (the act,
    bias and linear rules do not read them). -/
def ruleGrad (c : Cert) (j : ℕ) (gr : Exp) : Option Exp := do
  let (g, f, _) ← (fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩).toOption
  let op ← (Protocol.opInfo f).toOption
  let ctx ← (Protocol.context f).toOption
  let (p, factor) := ruleScales c g
  let (outs, _) ← ((Rules.backward op (op.inputSizes.map fun _ => Exp.one) gr p factor
    (c.withRanks (c.withStructures ctx.assumptions))).run {}).toOption
  outs.head?.join

/-- The terms `t`'s single-input readers pass back from their outputs' terms `F` (`ruleGrad`). -/
def readers (c : Cert) (F : String → List Exp) (t : String) : List Exp :=
  (List.range c.ops.length).flatMap fun j =>
    match c.ops[j]? with
    | some g => if g.ins == [t] then (F g.out).filterMap (ruleGrad c j) else []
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

/-- With one live reader (op `i`), `readers` is that reader's rule at its output's terms. -/
theorem readers_one {c : Cert} {F : String → List Exp} {t : String} {i : ℕ} {y : GOp} (hy : c.ops[i]? = some y)
    (hin : y.ins = [t]) (h : ∀ (j : ℕ) (y' : GOp), c.ops[j]? = some y' → y'.ins = [t] → j ≠ i → F y'.out = []) :
    readers c F t = (F y.out).filterMap (ruleGrad c i) := by
  unfold readers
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

/-- With no live reader, `readers` gives no term. -/
theorem readers_nil {c : Cert} {F : String → List Exp} {t : String}
    (h : ∀ (j : ℕ) (y' : GOp), c.ops[j]? = some y' → y'.ins = [t] → F y'.out = []) : readers c F t = [] := by
  unfold readers
  refine List.flatMap_eq_nil_iff.2 fun j _ => ?_
  cases hy' : c.ops[j]? with
  | none => rfl
  | some y' =>
    simp only
    split_ifs with hin'
    · rw [h j y' hy' (by simpa using hin'), List.filterMap_nil]
    · rfl

/-- The unknowns' part of `e` as a linear form; its axis coordinate is dropped. -/
def unknownForm (e : Exp) : Form := e.filterMap fun (k, q) => (Exp.unknownKey k).map (·, q)

/-- The engine's backward rule for `t`'s gradient, evaluated with its scales as the LP's unknowns: the unknowns' part
    of its one gradient term (`none` for several or none). -/
def bwdForm (c : Cert) (t : String) : Option Form :=
  match gradTerms c (c.ops.length + 1) t with
  | [e] => some (unknownForm e)
  | _ => none

/-- Tensor `u` is `t` or downstream of it. -/
inductive Down (c : Cert) (t : String) : String → Prop
  | refl : Down c t t
  | step {u : String} {j : ℕ} {g : GOp} : Down c t u → c.ops[j]? = some g → u ∈ g.ins → Down c t g.out

theorem Down.trans {c : Cert} {a b u : String} (hab : Down c a b) (hbu : Down c b u) : Down c a u := by
  induction hbu with
  | refl => exact hab
  | step _ hg hin ih => exact .step ih hg hin

/-- Op `j`'s backward call's fields (`fieldsOf`), op and context parse, and a linear op has a factor. -/
def readsAt (c : Cert) (j : ℕ) : Bool :=
  match fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩ with
  | .ok (g, f, _) => (Protocol.opInfo f).isOk && (Protocol.context f).isOk &&
      (Protocol.str g.fields "kind" "" != "linear" || g.factor.isSome)
  | .error _ => false

/-- The axis is no unknown `$i` (the LP's rows read that key as the axis), and every op reading a tensor downstream of
    `t` reads (`readsAt`). -/
def Reads (c : Cert) (t : String) : Prop :=
  Exp.unknownKey c.axis = none ∧ ∀ j g u, c.ops[j]? = some g → Down c t u → u ∈ g.ins → readsAt c j = true

theorem Reads.down {c : Cert} {t u : String} (hr : Reads c t) (hd : Down c t u) : Reads c u :=
  ⟨hr.1, fun j g v hg hv hin => hr.2 j g v hg (hd.trans hv) hin⟩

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

/-- The fields op `j`'s backward call reads (`readsAt`). -/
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
        have h0 := Protocol.parseMono_bar
        rw [← h', hp] at h0
        cases h0
      refine ⟨e, ?_, hall⟩
      rw [Protocol.mono, h.lookup hkey (lookup_of_str rfl hne)]
      exact hp

theorem readsAt_sound {c : Cert} {j : ℕ} {g : GOp} (hj : readsAt c j = true) (hg : c.ops[j]? = some g) :
    ∃ f op ctx, Call.Read c j g f op ctx ∧ (Protocol.str g.fields "kind" "" = "linear" → g.factor.isSome) := by
  unfold readsAt at hj
  split at hj
  · rename_i g' f own hf
    obtain rfl : g' = g := Option.some.inj ((fieldsOf_op hf).symm.trans hg)
    cases ho : Protocol.opInfo f with
    | error => simp [ho, Except.isOk, Except.toBool] at hj
    | ok op =>
      cases hx : Protocol.context f with
      | error => simp [ho, hx, Except.isOk, Except.toBool] at hj
      | ok ctx =>
        simp only [ho, hx, Except.isOk, Except.toBool, Bool.true_and, Bool.or_eq_true, bne_iff_ne] at hj
        exact ⟨f, op, ctx, ⟨⟨own, hf⟩, ho, hx⟩, fun hl => hj.resolve_left (not_not.2 hl)⟩
  · cases hj

theorem ruleGrad_of {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Ctx}
    (h : Call.Read c j g f op ctx) {G T : Exp}
    (hb : ∀ a, (Rules.backward op (op.inputSizes.map fun _ => Exp.one) G (ruleScales c g).1 (ruleScales c g).2
      a).run {} = .ok ([some T], {})) : ruleGrad c j G = some T := by
  obtain ⟨own, hf⟩ := h.fields
  have hb' := hb (c.withRanks (c.withStructures ctx.assumptions))
  simp only [List.map_const'] at hb'
  simp [ruleGrad, hf, h.op, h.ctx, Except.toOption, hb']

/-- An activation in the catalogue or a bias passes its output's gradient term (`act_backward`, `add_backward`). -/
theorem ruleGrad_pass {c : Cert} {j : ℕ} {g : GOp} (hj : readsAt c j = true) (hg : c.ops[j]? = some g)
    (hk : (Protocol.str g.fields "kind" "" = "act" ∧ (Kernel.ofName (Protocol.str g.fields "fn" "")).isSome) ∨
      Protocol.str g.fields "kind" "" = "bias") (G : Exp) : ruleGrad c j G = some (Exp.one.add G) := by
  obtain ⟨f, op, ctx, h, -⟩ := readsAt_sound hj hg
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
      simp [Rules.backward, hkind, hfn', Rules.need, Claims.ACT_BACKWARD, Claim.exponent, Claim.termValue,
        Exp.maxList] <;>
      rfl
  · have hkind := h.kind hk (by decide)
    simp [Rules.backward, hkind, Rules.need, Claims.ADD_BACKWARD, Claim.exponent, Claim.termValue, Exp.maxList]
    rfl


theorem canon_add (a b : Exp) : Exp.Canon (a.add b) := Exp.canon_build _ _

/-- A linear op reading parameter `q` at a gauge (`compile`'s `gauge`) and two sizes along the axis moves its output's
    gradient term by `q`'s gauge form (`linear_backward_random`: σ + fan_out/2 + g + factor). -/
theorem ruleGrad_linear {c : Cert} (hax : Exp.unknownKey c.axis = none) (hsp : (c.ops.filterMap (·.param)).Nodup)
    {j : ℕ} {g : GOp} (hj : readsAt c j = true) (hg : c.ops[j]? = some g)
    (hk : Protocol.str g.fields "kind" "" = "linear") {q : String} (hq : g.param = some q)
    {a : ℚ} (ha : gauge c g q = .ok a) {v w : ℚ} (hin : Netsor.size c g "pin" = .ok v)
    (hout : Netsor.size c g "pout" = .ok w) (G : Exp) :
    ∃ T, ruleGrad c j G = some T ∧ Exp.Canon T ∧
      ∀ y : ℕ → ℝ, Exp.lin y T = evalR ((gaugeForm c q).getD []) y + Exp.lin y G := by
  obtain ⟨f, op, ctx, h, hfac⟩ := readsAt_sound hj hg
  have hkind := h.kind hk (by decide)
  obtain ⟨ei, hei, hia⟩ := h.sizeAxis (by decide) hin
  obtain ⟨eo, heo, hoa⟩ := h.sizeAxis (by decide) hout
  obtain ⟨-, -, hpin, hpout⟩ := opInfo_fields h.op
  obtain rfl : op.paramFanIn = ei := Except.ok.inj (hpin.symm.trans hei)
  obtain rfl : op.paramFanOut = eo := Except.ok.inj (hpout.symm.trans heo)
  have hfo : ∀ y : ℕ → ℝ, Exp.lin y (fans op).2 = 0 := fun y => by
    refine lin_axis hax ?_ y
    unfold fans
    cases op.transpose <;> cases op.selects <;> simpa using fun a b hab => ‹∀ p ∈ _, p.1 = c.axis› (a, b) hab
  have hgf : c.ops.find? (·.param == some q) = some g := find?_param hsp (List.mem_of_getElem? hg) hq
  unfold gauge at ha
  cases hs : varOf c "sigma" q with
  | none => simp [hs, throw, throwThe, MonadExceptOf.throw] at ha
  | some s =>
  simp only [hs] at ha
  have hb : ∀ k : Exp, (ruleScales c g).1 = some {sigma := some (Exp.var s), mu := none} → (ruleScales c g).2 = some k →
      ruleGrad c j G = some ((((Exp.one.add (Exp.var s)).add ((fans op).2.smul (1/2))).add G).add k) := by
    intro k h1 h2
    refine ruleGrad_of h fun _ => ?_
    rw [h1, h2]
    simp [Rules.backward, hkind, Rules.need, Claims.LINEAR_BACKWARD_RANDOM, Claim.exponent, Claim.termValue,
      Exp.maxList]
    rfl
  have h1 : (ruleScales c g).1 = some {sigma := some (Exp.var s), mu := none} := by simp [ruleScales, hq, hs]
  have hv : ∀ k (y : ℕ → ℝ), Exp.lin y ((((Exp.one.add (Exp.var s)).add ((fans op).2.smul (1/2))).add G).add k) =
      y s + Exp.lin y G + Exp.lin y k := fun k y => by
    simp only [Exp.lin_add, Exp.lin_one, Exp.lin_var, Exp.lin_smul, hfo]
    ring
  rcases hf : g.factor with _ | _ | e
  · exact absurd (hfac hk) (by simp [hf])
  · cases hal : varOf c "alpha" g.out with
    | none => simp [factor, hf, hal, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at ha
    | some al =>
      refine ⟨_, hb (Exp.var al) h1 (by simp [ruleScales, hf, hal]), canon_add _ _, fun y => ?_⟩
      rw [hv]
      simp [gaugeForm, hgf, hs, hf, hal, evalR, Exp.lin_var]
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
      rw [hv, lin_axis hax he]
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
  | .v _, _ | .c _, _ | .add _ _, _ | .seed, _ | .lit _, _ | .mom _, _ | .map .., _ => rfl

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

/-- `compile`'s `lossLaw` leaves one loss op. -/
theorem compile_loss {c : Cert} {p : Prog} (hc : compile c = .ok p) : ∃ ℓ, c.ops.filter (·.loss) = [ℓ] := by
  obtain ⟨x, h⟩ := compile_lossLaw hc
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
  pm : ∀ i ∈ sF.prog.instrs, i.mom = false

theorem compiled {c : Cert} {p : Prog} (hc : compile c = .ok p) (hpl : p.plain = true) :
    Nonempty (Compiled c p) := by
  obtain ⟨hnd, hsp, sF, r, t0, s, hf, hro, -, hlat, hB, hp⟩ := compile_spec hc
  obtain ⟨g₀, hg₀, -, hrd⟩ := hf.readout r t0 hro
  obtain ⟨ℓ, hℓ⟩ := compile_loss hc
  have hB' := hB (Wts.zero 0)
  have pm : ∀ i ∈ sF.prog.instrs, i.mom = false := fun i hi =>
    Prog.plain_not_mom hpl (by rw [hp]; exact hB'.le.instrs.subset hi)
  exact ⟨⟨sF, s, r, t0, g₀, ℓ, hnd, hsp, hf, hro, hB', hp, hg₀, hrd, hℓ, hlat, pm⟩⟩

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
  | norm _ _ h3 _ h5 => rw [ht h3, C.fw_g0] at h5; cases h5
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

/-- The loss op does not read its own output. -/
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
    rw [gradTerms_succ, hs, readers_nil fun j y hy hin => ?_]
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
  rw [gradTerms_succ, hs, readers_nil fun j y hy hin => ?_]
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
  | norm _ _ h3 _ h5 => rw [ht h3, C.fw_g0] at h5; cases h5
  | readout h =>
    obtain ⟨_, _, _, -, -, -, -, -, -, -, -, -, h10, -⟩ := h
    rw [C.ro] at h10
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj h10)
    exact absurd (Option.some.inj (hx.symm.trans C.g0)) hne

/-- The readout's output has one term with no unknowns: the seed, through the readout's zero bias if it is the loss. -/
theorem out_g0 (hr : Reads c C.t0) (k : ℕ) :
    ∃ G, gradTerms c (k + 2) C.g₀.out = [G] ∧ Exp.Canon G ∧ ∀ y : ℕ → ℝ, Exp.lin y G = 0 := by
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
    refine ⟨Exp.one, ?_, ⟨List.Pairwise.nil, by simp [Exp.one]⟩, Exp.lin_one⟩
    rw [gradTerms_succ, hs, readers_nil fun j y hy hin => hdead j y hy hin fun h => ?_]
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
    refine ⟨Exp.one.add Exp.one, ?_, canon_add _ _, fun y => by simp [Exp.lin_add, Exp.lin_one]⟩
    rw [gradTerms_succ, hs, readers_one hi hin fun j y hy hin hji => hdead j y hy hin fun h => hji ?_, C.out_ℓ,
      List.filterMap_cons, ruleGrad_pass (hr.2 i C.ℓ _ hi (.step .refl C.g0 (by simp [C.g0_ins])) (by simp [hin]))
        hi (Or.inr (C.bias_reader hi hin hℓ))]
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
  | norm _ _ h3 h4 => rwa [← ht h3]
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
  | norm h1 => exact absurd (h1.symm.trans hkind) (by decide)
  | readout h => exact (h.absurd C.ro hk).elim

/-- A chain gradient row's tensor has one canonical gradient term whose `Exp.lin` at every point is the sum of the
    row's base constants' gauge forms. -/
theorem live : ∀ k i x d, c.ops[i]? = some x → Reads c x.out → c.ops.length + 1 ≤ k + i →
    C.s.bw.lookup x.out = some d → Chain p d → ∃ e, gradTerms c k x.out = [e] ∧ Exp.Canon e ∧
      ∀ y : ℕ → ℝ, Exp.lin y e = ((d.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum
  | 0, i, x, d, hx, _, hk, hd, _ => by
    have := C.lt_r hx hd
    have := C.r_lt
    omega
  | k + 1, i, x, d, hx, hr, hk, hd, hch => by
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
    rcases C.B.syn x.out d hd (hch.not_add) with
      ⟨ht0, rfl, hnone⟩ | ⟨hne, k', y, dx, -, hk', hy, hyin, hdx, hcon, huniq⟩
    · -- the readout's input: its row is the seed times the readout's base constant
      obtain ⟨k, rfl⟩ : ∃ k', k = k' + 2 := ⟨k - 2, by omega⟩
      obtain ⟨G, hG, hGc, hGv⟩ := C.out_g0 (ht0 ▸ hr) k
      obtain ⟨q, t, e, hq, -, hkind, hpin, hpout, hga, -, -, -, h10, -, h12, h13⟩ := C.rd
      obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hr.1 C.sp (hr.2 _ _ _ C.g0 .refl (by simp [C.g0_ins, ht0])) C.g0
        hkind hq hga hpin hpout G
      refine ⟨T, ?_, hTc, fun y => ?_⟩
      · rw [gradTerms_succ, hs, readers_one C.g0 (by rw [C.g0_ins, ht0]) fun j y hy hin hjr => ?_, hG,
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
      have hjr : readsAt c k' = true := hr.2 k' y _ hy .refl (by simp [hyin])
      obtain ⟨i', hi', hio⟩ := C.made_reader hy hk' hyin hd
      obtain rfl : i' = i := out_inj C.nd (u := x.out) hio (by simp [hx])
      have hrd : readers c (gradTerms c k) x.out = (gradTerms c k y.out).filterMap (ruleGrad c k') := by
        refine readers_one hy hyin fun j z hz hin hjk => ?_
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
          ∀ y : ℕ → ℝ, Exp.lin y G = ((dx.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum :=
        live k k' y dx hy (hr.down (.step .refl hy (by simp [hyin]))) (by omega) hdx
      rw [gradTerms_succ, hs, hrd]
      rcases hcon with ⟨hkind, kk, f, hfn, rfl⟩ | ⟨hkind, rfl⟩ | ⟨hkind, q, j, hq, hm, hpq, rfl, hj⟩ | hkind
      · cases hch with
        | vjp h =>
          obtain ⟨G, hG, -, hGv⟩ := hdx' h
          refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
          · rw [hG, List.filterMap_cons, ruleGrad_pass hjr hy (Or.inl ⟨hkind, by simp [hfn]⟩)]
            rfl
          · rw [Exp.lin_add, Exp.lin_one, zero_add, hGv]
            rfl
      · obtain ⟨G, hG, -, hGv⟩ := hdx' hch
        refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
        · rw [hG, List.filterMap_cons, ruleGrad_pass hjr hy (Or.inr hkind)]
          rfl
        · rw [Exp.lin_add, Exp.lin_one, zero_add, hGv]
      · obtain ⟨q', a, v, w, hq', ha, hin, hout⟩ := C.square_reader hy hk' hkind hyin (produced_out hxm)
        obtain rfl : q' = q := Option.some.inj (hq'.symm.trans hq)
        have hj' : p.instrs[j]? = some (Instr.mk (C.s.prog.mats.idxOf q') true (C.s.prog.params.idxOf q') dx false) := by
          rw [C.instrs_eq]
          exact hj
        cases hch with
        | g hji hin' =>
          rw [hj'] at hji
          cases hji
          obtain ⟨G, hG, -, hGv⟩ := hdx' hin'
          obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hr.1 C.sp hjr hy hkind hq' ha hin hout G
          refine ⟨T, ?_, hTc, fun y => ?_⟩
          · rw [hG, List.filterMap_cons, hT]
            rfl
          · have hjl : C.sF.prog.instrs.length ≤ j := by
              by_contra hlt
              obtain ⟨i, he, hok⟩ := C.f.instrs j (by omega)
              rw [getElem?_prefix C.B.le.instrs he] at hj
              cases hj
              have h := (hok.2 rfl).1
              simp at h
            obtain ⟨i, he, hbel, -⟩ := C.B.binstrs j hjl (List.getElem?_eq_some_iff.1 hj).1
            rw [hj] at he
            cases he
            rw [hTv, hGv, Expr.atoms, Prog.gainAtoms, hj', List.map_cons, List.sum_cons, atoms_below _ hbel,
              C.gaugeOf_idx hpq]
      · exact absurd hkind ((C.f.done k' y (List.getElem?_eq_some_iff.1 hy).1 hy).nonorm C.pm)

end Compiled

/-! ### The row tie -/

variable {c : Cert} {p : Prog}

/-- A chain row's `bwdForm` is, at every point and up to its dropped axis constant, the sum of its base constants'
    gauge forms. -/
theorem bwdForm_eval {t : String} (hc : compile c = .ok p) (hpl : p.plain = true) (hr : Reads c t) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧
      ∀ y, evalR f y = ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum := by
  obtain ⟨C⟩ := compiled hc hpl
  have hrows : p.rows = rowsOf C.s := (congrArg Prog.rows C.hp :)
  rw [hrows, find?_rowsOf] at hrow
  obtain ⟨d, hd, rfl⟩ := Option.map_eq_some_iff.1 hrow
  obtain ⟨i, x, hx, rfl, -⟩ := C.bw_op hd
  obtain ⟨e, he, hec, hev⟩ := C.live (c.ops.length + 1) i x d hx hr (by omega) hd hch
  exact ⟨unknownForm e, by simp [bwdForm, he], fun y => by rw [evalR_canon hec, hev]⟩

/-- **The row tie (O34).** A chain row's `bwdForm` moves between LP points exactly as its base constants' gauges.
    The seed is `Exp.one` at every point (`out_g0`): the open order-one-logit gap. -/
theorem row_tie {t : String} (hc : compile c = .ok p) (hpl : p.plain = true) (hr : Reads c t) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧ ∀ y, evalR f y - evalR f (solved c) =
      ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c)).sum := by
  obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc hpl hr hrow hch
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
theorem row_tie_gain {t : String} (hc : compile c = .ok p) (hpl : p.plain = true) (hr : Reads c t) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) (y : ℕ → ℝ)
    (n : ℕ) : ∃ f, bwdForm c t = some f ∧ ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
      row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨f, hf, hΔ⟩ := row_tie hc hpl hr hrow hch
  refine ⟨f, hf, ?_⟩
  rw [Expr.facK_atoms (gaugeGain c p y n) (Prog.gainK_atoms p _) row.expr, hΔ y]
  exact (prod_rpow (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _ _).symm

/-- **The row tie on the marked ops.** Each op `limitOps` marks backward has a chain row, so `row_tie_gain` applies. -/
theorem row_tie_marked {i : ℕ} (hc : compile c = .ok p) (hpl : p.plain = true) (hi : (limitOps c .backward)[i]? = some true)
    (hr : ∀ g, c.ops[i]? = some g → ∀ t ∈ g.ins, Reads c t) (y : ℕ → ℝ) (n : ℕ) :
    ∃ g t row f, c.ops[i]? = some g ∧ g.ins = [t] ∧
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
  obtain ⟨f, hf, h⟩ := row_tie_gain hc hpl (hr g hg t (by simp [hin])) hfind hch y n
  exact ⟨g, t, row, f, hg, hin, hfind, hf, h⟩

end TensorEngine.Core.Netsor
