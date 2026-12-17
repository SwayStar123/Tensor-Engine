/- The row tie (O34): a tensor's chain gradient row, evaluated through the engine's backward rules with their scales as
   the LP's unknowns (`bwdForm`), moves between LP points exactly as the sum of its base constants' gauge moves
   (`row_tie`), so n^(change) is the row's factor in the program `ub_lift` lifts (`row_tie_gain`, `row_tie_marked`).
   Its syntactic premises are decided (`Prog.tie`). -/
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
structure Call.Read (c : Cert) (j : ℕ) (g : GOp) (f : Protocol.Fields) (op : OpInfo) (ctx : Rules.Ctx) : Prop where
  fields : ∃ own, fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩ = .ok (g, f, own)
  op : Protocol.opInfo f = .ok op
  ctx : Protocol.context f = .ok ctx

theorem Call.Read.lookup {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Rules.Ctx}
    (h : Call.Read c j g f op ctx) {k v : String} (hk : k ≠ "selects") (hv : Protocol.lookupField g.fields k = some v) :
    Protocol.lookupField f k = some v := by
  obtain ⟨own, hf⟩ := h.fields
  obtain ⟨fac, aa, rfl⟩ := fieldsOf_fields hf
  exact callFields_lookup hk hv

theorem Call.Read.kind {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Rules.Ctx}
    (h : Call.Read c j g f op ctx) {k : String} (hk : Protocol.str g.fields "kind" "" = k) (hne : k ≠ "") :
    op.kind = k := by
  rw [(opInfo_fields h.op).1, Protocol.str, h.lookup (by decide) (lookup_of_str hk hne)]
  rfl

/-- A size the compiler read along the axis is the call's, and is along the axis alone. -/
theorem Call.Read.sizeAxis {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Rules.Ctx}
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

theorem ruleGrad_of {c : Cert} {j : ℕ} {g : GOp} {f : Protocol.Fields} {op : OpInfo} {ctx : Rules.Ctx}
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
        Exp.maxList]
  · have hkind := h.kind hk (by decide)
    simp [Rules.backward, hkind, Rules.need, Claims.ADD_BACKWARD, Claim.exponent, Claim.termValue, Exp.maxList]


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

/-- A chain reads its base constants at init: its atoms are its init view's. -/
theorem Chain.atoms_init {p : Prog} {z : ℕ → Bool} {tg : ℕ → List ℕ} {d : Expr} (h : Chain p d) :
    (d.init z).atoms tg = d.atoms tg := by
  induction h with
  | seed q => simp [Expr.init, Expr.zcol]
  | g _ _ _ => rfl
  | vjp _ ih => simp [Expr.init, Expr.atoms, ih]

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

/-! ### The row tie's syntactic premises -/

/-- Reader `y`'s gradient row `d` into its input is its contribution from its output's row `dx`: an activation's VJP,
    a bias's pass-through or a square layer's transposed instruction. -/
def Prog.passes (p : Prog) (y : GOp) (d dx : Expr) : Bool :=
  let kind := Protocol.str y.fields "kind" ""
  kind == "act" && (Kernel.ofName (Protocol.str y.fields "fn" "")).isSome &&
      (match d with | .vjp _ dy _ => decide (dy = dx) | _ => false) ||
    kind == "bias" && decide (d = dx) ||
    kind == "linear" && (match y.param, d with
      | some q, .g j => p.params.contains q &&
          decide (p.instrs[j]? = some (Instr.mk (p.mats.idxOf q) true (p.params.idxOf q) dx false))
      | _, _ => false)

/-- No op before `r` but op `k` reading `t` has a gradient row. -/
def Prog.alone (c : Cert) (p : Prog) (r k : ℕ) (t : String) : Bool :=
  (List.range r).all fun j => j == k || c.ops[j]?.all fun z => z.ins != [t] || (p.rowOf z.out true).isNone

/-- Tensor `t`'s gradient row `d` (op `r` the readout, reading `t0`) is a sum, the readout's seed, or one reader's
    contribution (`Prog.passes`) with no other reader before the readout having a gradient row. -/
def Prog.synAt (c : Cert) (p : Prog) (r : ℕ) (t0 t : String) (d : Expr) : Bool :=
  match d with
  | .add _ _ => true
  | _ => t == t0 && decide (d = .mul (.c p.scale) .seed) && p.alone c r r t ||
      t != t0 && (List.range r).any fun k => c.ops[k]?.any fun y => y.ins == [t] &&
        (p.rowOf y.out true).any (p.passes y d) && p.alone c r k t

/-- The row tie's premises at readout op `r`: it reads one row with a gradient row, through a linear layer whose base
    constant is the program's scale; the loss is it or a bias on it, and only biases without rows read it; each
    gradient row's tensor is an earlier op's output with a forward row (`Prog.synAt`); a single-input op with a gradient
    row passes one to a produced input; ops read earlier outputs; a linear op on a produced tensor has a gauge and both
    sizes. -/
def Prog.tieAt (c : Cert) (p : Prog) (r : ℕ) : Bool :=
  match c.ops[r]? with
  | some g₀ => match g₀.ins, g₀.param with
    | [t0], some q₀ =>
      let kind := fun (g : GOp) => Protocol.str g.fields "kind" ""
      let layer := fun (g : GOp) (q : String) => (gauge c g q).isOk && (size c g "pin").isOk && (size c g "pout").isOk
      kind g₀ == "linear" && layer g₀ q₀ && p.params.contains q₀ && p.scale == p.params.idxOf q₀ &&
        (c.ops.filter (·.loss)).all (fun l => l.out == g₀.out || l.ins == [g₀.out]) &&
        (p.rowOf g₀.out false).isNone && (p.rowOf t0 false).isSome && (p.rowOf t0 true).isSome &&
        c.ops.all (fun x => x.ins != [g₀.out] || (p.rowOf x.out false).isNone && kind x == "bias") &&
        p.rows.all (fun row => !row.backward || (c.ops.take r).any (·.out == row.tensor) &&
          (p.rowOf row.tensor false).isSome && p.synAt c r t0 row.tensor row.expr) &&
        c.ops.all (fun y => match y.ins with
          | [t] => !produced c t || (p.rowOf y.out true).isNone || (p.rowOf t true).isSome
          | _ => true) &&
        c.ops.zipIdx.all (fun (gj : GOp × ℕ) => gj.1.ins.all fun u => !produced c u || (c.ops.take gj.2).any (·.out == u)) &&
        c.ops.all (fun y => kind y != "linear" || (match y.ins with | [t] => !produced c t | _ => true) ||
          y.param.any (layer y))
    | _, _ => false
  | none => false

/-- Some op is a readout `Prog.tieAt` holds at. -/
def Prog.tie (c : Cert) (p : Prog) : Bool := (List.range c.ops.length).any (p.tieAt c)

/-- `compile`'s `lossLaw` leaves one loss op. -/
theorem compile_loss {c : Cert} {p : Prog} (hc : compile c = .ok p) : ∃ ℓ, c.ops.filter (·.loss) = [ℓ] := by
  obtain ⟨x, h⟩ := compile_lossLaw hc
  unfold lossLaw at h
  split at h
  · exact ⟨_, ‹_›⟩
  all_goals cases h

theorem out_inj {ops : List GOp} (hnd : (ops.map (·.out)).Nodup) {u : String} {j k : ℕ}
    (hj : ops[j]?.map (·.out) = some u) (hk : ops[k]?.map (·.out) = some u) : j = k := by
  rw [← List.getElem?_map] at hj hk
  exact (hnd.getElem?_inj (List.getElem?_eq_some_iff.1 hj).1).1 (hj.trans hk.symm)

theorem rowOf_true (p : Prog) (t : String) :
    p.rowOf t true = (p.rows.find? fun r => r.tensor == t && r.backward).map (·.expr) := by
  simp [Prog.rowOf]

/-- What `Prog.tieAt` decides at the readout `g₀` (op `r`, input `t0`, parameter `q₀`), with the one loss op `ℓ`. -/
structure Tie (c : Cert) (p : Prog) where
  r : ℕ
  t0 : String
  q₀ : String
  g₀ : GOp
  ℓ : GOp
  nd : (c.ops.map (·.out)).Nodup
  sp : (c.ops.filterMap (·.param)).Nodup
  wf : p.Wf
  g0 : c.ops[r]? = some g₀
  ins : g₀.ins = [t0]
  q : g₀.param = some q₀
  kind : Protocol.str g₀.fields "kind" "" = "linear"
  layer : ∃ a v w, gauge c g₀ q₀ = .ok a ∧ Netsor.size c g₀ "pin" = .ok v ∧ Netsor.size c g₀ "pout" = .ok w
  qmem : q₀ ∈ p.params
  scale : p.scale = p.params.idxOf q₀
  loss : c.ops.filter (·.loss) = [ℓ]
  lossAt : ℓ.out = g₀.out ∨ ℓ.ins = [g₀.out]
  fw_g0 : p.rowOf g₀.out false = none
  fw_t0 : ∃ e, p.rowOf t0 false = some e
  key0 : ∃ d, p.rowOf t0 true = some d
  readers0 : ∀ x ∈ c.ops, x.ins = [g₀.out] → p.rowOf x.out false = none ∧ Protocol.str x.fields "kind" "" = "bias"
  bw : ∀ t d, p.rowOf t true = some d → (∃ i x, c.ops[i]? = some x ∧ x.out = t ∧ i < r) ∧
    (p.rowOf t false).isSome ∧ p.synAt c r t0 t d = true
  contrib : ∀ y ∈ c.ops, ∀ t, y.ins = [t] → produced c t = true → (p.rowOf y.out true).isSome →
    (p.rowOf t true).isSome
  order : ∀ (j : ℕ) (g : GOp), c.ops[j]? = some g → ∀ u ∈ g.ins, produced c u = true →
    ∃ (i : ℕ) (x : GOp), i < j ∧ c.ops[i]? = some x ∧ x.out = u
  square : ∀ y ∈ c.ops, Protocol.str y.fields "kind" "" = "linear" → ∀ t, y.ins = [t] → produced c t = true →
    ∃ q a v w, y.param = some q ∧ gauge c y q = .ok a ∧ Netsor.size c y "pin" = .ok v ∧ Netsor.size c y "pout" = .ok w

theorem isOk_ok {α : Type} {e : Except Refusal α} (h : e.isOk = true) : ∃ a, e = .ok a := by
  cases e with
  | error => cases h
  | ok a => exact ⟨a, rfl⟩

/-- A row each tensor has at most one of, as `find?` takes it, is one of the rows. -/
theorem rowOf_mem {p : Prog} {t : String} {b : Bool} {d : Expr} (h : p.rowOf t b = some d) :
    ⟨t, b, d⟩ ∈ p.rows := by
  obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.1 h
  have hm := List.mem_of_find?_eq_some hr
  have hp := List.find?_some hr
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  obtain ⟨t', b', e⟩ := r
  simp only at hp
  rw [hp.1, hp.2] at hm
  exact hm

theorem tie_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) (ht : p.tie c = true) : Nonempty (Tie c p) := by
  obtain ⟨hwf, hnd, hsh, -⟩ := compile_spec hc
  obtain ⟨ℓ, hℓ⟩ := compile_loss hc
  simp only [Prog.tie, List.any_eq_true, List.mem_range] at ht
  obtain ⟨r, -, ht⟩ := ht
  unfold Prog.tieAt at ht
  split at ht
  · rename_i g₀ hg₀
    split at ht
    · rename_i t0 q₀ hins hq
      simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
        bne_iff_ne, ne_eq, Option.isNone_iff_eq_none, List.contains_iff_mem, List.any_eq_true, and_assoc] at ht
      obtain ⟨hk, hga, hpi, hpo, hqm, hsc, hl, hf0, hft, hbt, hrd, hrows, hcon, hord, hsq⟩ := ht
      obtain ⟨a, ha⟩ := isOk_ok hga
      obtain ⟨v, hv⟩ := isOk_ok hpi
      obtain ⟨w, hw⟩ := isOk_ok hpo
      have hmem : ℓ ∈ c.ops.filter (·.loss) := by rw [hℓ]; exact List.mem_singleton_self _
      refine ⟨⟨r, t0, q₀, g₀, ℓ, hnd, by simpa [sharedParam] using hsh, Prog.wf_sound hwf, hg₀, hins,
        hq, hk, ⟨a, v, w, ha, hv, hw⟩, hqm, hsc, hℓ, ?_, hf0, Option.isSome_iff_exists.1 hft, Option.isSome_iff_exists.1 hbt, ?_, ?_, ?_, ?_, ?_⟩⟩
      · rcases hl ℓ hmem with h | h
        · exact Or.inl h
        · exact Or.inr h
      · intro x hx hin
        rcases hrd x hx with h | h
        · exact absurd hin h
        · exact h
      · intro t d hd
        rcases hrows ⟨t, true, d⟩ (rowOf_mem hd) with h | h
        · cases h
        obtain ⟨⟨x, hx, hxo⟩, hf, hs⟩ := h
        obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 hx
        have hil := (List.getElem?_eq_some_iff.1 hi).1
        have hil' : i < r ∧ i < c.ops.length := by simpa using hil
        rw [List.getElem?_take_of_lt hil'.1] at hi
        exact ⟨⟨i, x, hi, hxo, hil'.1⟩, hf, hs⟩
      · intro y hy t hin hpr hb
        have h := hcon y hy
        rw [hin] at h
        simp only [Bool.or_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at h
        rcases h with (h | h) | h
        · rw [hpr] at h
          cases h
        · rw [h] at hb
          cases hb
        · exact h
      · intro j g hg u hu hpr
        have h := hord (g, j) (List.mem_zipIdx_iff_getElem?.2 hg) u hu
        rcases h with h | ⟨x, hx, hxo⟩
        · rw [hpr] at h
          cases h
        obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 hx
        have hil := (List.getElem?_eq_some_iff.1 hi).1
        have hil' : i < j ∧ i < c.ops.length := by simpa using hil
        rw [List.getElem?_take_of_lt hil'.1] at hi
        exact ⟨i, x, hil'.1, hi, hxo⟩
      · intro y hy hk t hin hpr
        rcases hsq y hy with (h | h) | h
        · exact absurd hk h
        · rw [hin] at h
          simp [hpr] at h
        · obtain ⟨q, hq, hl⟩ := (Option.any_eq_true _ _).1 h
          simp only [Bool.and_eq_true] at hl
          obtain ⟨⟨h1, h2⟩, h3⟩ := hl
          obtain ⟨a, ha⟩ := isOk_ok h1
          obtain ⟨v, hv⟩ := isOk_ok h2
          obtain ⟨w, hw⟩ := isOk_ok h3
          exact ⟨q, a, v, w, hq, ha, hv, hw⟩
    · simp at ht
  · simp at ht

theorem produced_out {c : Cert} {x : GOp} (hx : x ∈ c.ops) : produced c x.out = true := by
  simp only [produced, List.any_eq_true, beq_iff_eq]
  exact ⟨x, hx, rfl⟩

theorem gaugeOf_idx {c : Cert} {p : Prog} {q : String} (hq : q ∈ p.params) : gaugeOf c p (p.params.idxOf q) = (gaugeForm c q).getD [] := by
  simp [gaugeOf, List.getElem?_idxOf hq]

namespace Tie

variable {c : Cert} {p : Prog} (C : Tie c p)
include C

theorem eq_of_out {x y : GOp} (hx : x ∈ c.ops) (hy : y ∈ c.ops) (h : x.out = y.out) : x = y :=
  List.inj_on_of_nodup_map C.nd hx hy h

theorem g0_mem : C.g₀ ∈ c.ops := List.mem_of_getElem? C.g0

theorem r_lt : C.r < c.ops.length := (List.getElem?_eq_some_iff.1 C.g0).1

theorem t0_ne : C.t0 ≠ C.g₀.out := fun h => by
  obtain ⟨e, he⟩ := C.fw_t0
  rw [h, C.fw_g0] at he
  cases he

/-- An op reading the readout's output has no forward row. -/
theorem fw_reader {j : ℕ} {x : GOp} (hx : c.ops[j]? = some x) (hin : x.ins = [C.g₀.out]) :
    p.rowOf x.out false = none :=
  (C.readers0 x (List.mem_of_getElem? hx) hin).1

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

theorem ℓ_cases : C.ℓ = C.g₀ ∨ C.ℓ.ins = [C.g₀.out] :=
  C.lossAt.imp (C.eq_of_out C.ℓ_mem C.g0_mem) id

theorem fw_ℓ : p.rowOf C.ℓ.out false = none := by
  rcases C.ℓ_cases with h | h
  · rw [h]
    exact C.fw_g0
  · obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 C.ℓ_mem
    exact C.fw_reader hj h

/-- The loss op does not read its own output. -/
theorem ℓ_not_self : C.ℓ.ins ≠ [C.ℓ.out] := fun h => by
  rcases C.ℓ_cases with h' | h'
  · rw [h', C.ins] at h
    exact C.t0_ne (List.cons.inj h).1
  · have := (List.cons.inj (h'.symm.trans h)).1
    have e := C.eq_of_out C.g0_mem C.ℓ_mem this
    rw [← e, C.ins] at h'
    exact C.t0_ne (List.cons.inj h').1

theorem bw_fw {t : String} {d : Expr} (h : p.rowOf t true = some d) : (p.rowOf t false).isSome := (C.bw t d h).2.1

theorem bw_none {t : String} (h : p.rowOf t false = none) : p.rowOf t true = none := by
  cases hb : p.rowOf t true with
  | none => rfl
  | some d => simpa [h] using C.bw_fw hb

/-- An op whose output has a gradient row is before the readout. -/
theorem lt_r {i : ℕ} {x : GOp} (hx : c.ops[i]? = some x) {d : Expr} (h : p.rowOf x.out true = some d) : i < C.r := by
  obtain ⟨i', x', hx', ho, hi'⟩ := (C.bw _ _ h).1
  have := out_inj C.nd (u := x.out) (j := i) (by simp [hx]) (k := i') (by simp [hx', ho])
  omega

/-- An op reading a produced tensor with no gradient row has none. -/
theorem bw_reader {j : ℕ} {y : GOp} (hy : c.ops[j]? = some y) {t : String} (hin : y.ins = [t])
    (ht : produced c t = true) (hb : p.rowOf t true = none) : p.rowOf y.out true = none := by
  cases hd : p.rowOf y.out true with
  | none => rfl
  | some d =>
    have := C.contrib y (List.mem_of_getElem? hy) t hin ht (by simp [hd])
    rw [hb] at this
    cases this

/-- Off the loss and the readout's outputs, a produced tensor with no gradient row has no rule term. -/
theorem dead : ∀ k t, produced c t = true → p.rowOf t true = none → t ≠ C.g₀.out → C.ℓ.out ≠ t →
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
      rw [this, C.ins] at hin
      obtain ⟨d, hd⟩ := C.key0
      rw [(List.cons.inj hin).1, hb] at hd
      cases hd
    · have := C.eq_of_out C.ℓ_mem hym h
      rcases C.ℓ_cases with h' | h'
      · rw [← this, h', C.ins] at hin
        obtain ⟨d, hd⟩ := C.key0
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
  · rw [C.eq_of_out hym C.g0_mem h, C.ins] at hin
    obtain ⟨e, he⟩ := C.fw_t0
    rw [(List.cons.inj hin).1, C.fw_ℓ] at he
    cases he
  · rw [← C.eq_of_out C.ℓ_mem hym h] at hin
    exact C.ℓ_not_self hin

/-- The readout's output has one term with no unknowns: the seed, through the readout's zero bias if it is the loss. -/
theorem out_g0 (hr : Reads c C.t0) (k : ℕ) :
    ∃ G, gradTerms c (k + 2) C.g₀.out = [G] ∧ Exp.Canon G ∧ ∀ y : ℕ → ℝ, Exp.lin y G = 0 := by
  have hb := C.bw_none C.fw_g0
  have hdead : ∀ j y, c.ops[j]? = some y → y.ins = [C.g₀.out] → y ≠ C.ℓ → gradTerms c (k + 1) y.out = [] :=
    fun j y hy hin hne => by
      have hym := List.mem_of_getElem? hy
      refine C.dead _ y.out (produced_out hym) (C.bw_reader hy hin (produced_out C.g0_mem) hb) (fun h => ?_)
        (fun h => hne (C.eq_of_out C.ℓ_mem hym h).symm)
      rw [C.eq_of_out hym C.g0_mem h, C.ins] at hin
      exact C.t0_ne (List.cons.inj hin).1
  by_cases hℓ : C.ℓ = C.g₀
  · have hs : c.ops.any (fun g => g.loss && g.out == C.g₀.out) = true :=
      List.any_eq_true.2 ⟨C.ℓ, C.ℓ_mem, by rw [(C.loss_iff C.ℓ_mem).2 rfl, hℓ]; simp⟩
    refine ⟨Exp.one, ?_, ⟨List.Pairwise.nil, by simp [Exp.one]⟩, Exp.lin_one⟩
    rw [gradTerms_succ, hs, readers_nil fun j y hy hin => hdead j y hy hin fun h => ?_]
    · rfl
    rw [h, hℓ, C.ins] at hin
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
      List.filterMap_cons, ruleGrad_pass (hr.2 i C.ℓ _ hi (.step .refl C.g0 (by simp [C.ins])) (by simp [hin]))
        hi (Or.inr (C.readers0 C.ℓ C.ℓ_mem hin).2)]
    · rfl
    rw [h] at hy
    exact out_inj C.nd (u := C.ℓ.out) (by simp [hy]) (by simp [hi])

/-- A chain gradient row's tensor has one canonical gradient term whose `Exp.lin` at every point is the sum of the
    row's base constants' gauge forms. -/
theorem live : ∀ k i x d, c.ops[i]? = some x → Reads c x.out → c.ops.length + 1 ≤ k + i →
    p.rowOf x.out true = some d → Chain p d → ∃ e, gradTerms c k x.out = [e] ∧ Exp.Canon e ∧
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
    have hsyn := (C.bw _ _ hd).2.2
    unfold Prog.synAt at hsyn
    split at hsyn
    · exact absurd rfl (hch.not_add _ _)
    simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, decide_eq_true_eq,
      List.any_eq_true, List.mem_range] at hsyn
    rcases hsyn with ⟨⟨ht0, rfl⟩, hal⟩ | ⟨hne, k', hk', hany⟩
    · -- the readout's input: its row is the seed times the readout's base constant
      obtain ⟨k, rfl⟩ : ∃ k', k = k' + 2 := ⟨k - 2, by omega⟩
      obtain ⟨G, hG, hGc, hGv⟩ := C.out_g0 (ht0 ▸ hr) k
      obtain ⟨a, v, w, hga, hpin, hpout⟩ := C.layer
      obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hr.1 C.sp (hr.2 _ _ _ C.g0 .refl (by simp [C.ins, ht0])) C.g0
        C.kind C.q hga hpin hpout G
      refine ⟨T, ?_, hTc, fun y => ?_⟩
      · rw [gradTerms_succ, hs, readers_one C.g0 (by rw [C.ins, ht0]) fun j y hy hin hjr => ?_, hG,
          List.filterMap_cons, hT]
        · rfl
        have hym := List.mem_of_getElem? hy
        have hyg : y ≠ C.g₀ := fun h => hjr (out_inj C.nd (u := C.g₀.out) (by simp [hy, h]) (by simp [C.g0]))
        refine C.dead _ y.out (produced_out hym) ?_ (fun h => hyg (C.eq_of_out hym C.g0_mem h))
          (fun h => hyg (hnot hy hin (C.eq_of_out hym C.ℓ_mem h.symm)))
        cases hb : p.rowOf y.out true with
        | none => rfl
        | some d' =>
          have hjr' := C.lt_r hy hb
          have := List.all_eq_true.1 hal j (List.mem_range.2 hjr')
          simp [hy, hin, hb, show j ≠ C.r by omega] at this
      · rw [hTv, hGv, add_zero, C.scale]
        simp [Expr.atoms, gaugeOf_idx C.qmem]
    · -- a reader's contribution: the reader's rule at its output's one term
      obtain ⟨y, hy, hyb⟩ := (Option.any_eq_true _ _).1 hany
      clear hany
      simp only [Bool.and_eq_true, beq_iff_eq] at hyb
      obtain ⟨⟨hyin, hdx⟩, hal⟩ := hyb
      obtain ⟨dx, hdx, hpass⟩ := (Option.any_eq_true _ _).1 hdx
      have hym := List.mem_of_getElem? hy
      have hjr : readsAt c k' = true := hr.2 k' y _ hy .refl (by simp [hyin])
      obtain ⟨i', x', hi', hx', hio⟩ := C.order k' y hy x.out (by simp [hyin]) (produced_out hxm)
      obtain rfl : i' = i := out_inj C.nd (u := x.out) (by simp [hx', hio]) (by simp [hx])
      have hrd : readers c (gradTerms c k) x.out = (gradTerms c k y.out).filterMap (ruleGrad c k') := by
        refine readers_one hy hyin fun j z hz hin hjk => ?_
        have hzm := List.mem_of_getElem? hz
        have hzg : z ≠ C.g₀ := fun h => by
          rw [h, C.ins] at hin
          exact hne (List.cons.inj hin).1.symm
        refine C.dead _ z.out (produced_out hzm) ?_ (fun h => hzg (C.eq_of_out hzm C.g0_mem h))
          (fun h => hzg (hnot hz hin (C.eq_of_out hzm C.ℓ_mem h.symm)))
        cases hb : p.rowOf z.out true with
        | none => rfl
        | some d' =>
          have hjr' := C.lt_r hz hb
          have := List.all_eq_true.1 hal j (List.mem_range.2 hjr')
          simp [hz, hin, hb, hjk] at this
      have hdx' : Chain p dx → ∃ G, gradTerms c k y.out = [G] ∧ Exp.Canon G ∧
          ∀ y : ℕ → ℝ, Exp.lin y G = ((dx.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum :=
        live k k' y dx hy (hr.down (.step .refl hy (by simp [hyin]))) (by omega) hdx
      rw [gradTerms_succ, hs, hrd]
      unfold Prog.passes at hpass
      simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hpass
      rcases hpass with (⟨⟨hkind, hfn⟩, he⟩ | ⟨hkind, he⟩) | ⟨hkind, he⟩
      · cases hch with
        | vjp h =>
          obtain rfl := of_decide_eq_true he
          obtain ⟨G, hG, -, hGv⟩ := hdx' h
          refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
          · rw [hG, List.filterMap_cons, ruleGrad_pass hjr hy (Or.inl ⟨hkind, hfn⟩)]
            rfl
          · rw [Exp.lin_add, Exp.lin_one, zero_add, hGv]
            rfl
        | _ => cases he
      · obtain rfl := of_decide_eq_true he
        obtain ⟨G, hG, -, hGv⟩ := hdx' hch
        refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
        · rw [hG, List.filterMap_cons, ruleGrad_pass hjr hy (Or.inr hkind)]
          rfl
        · rw [Exp.lin_add, Exp.lin_one, zero_add, hGv]
      · obtain ⟨q, a, v, w, hq, ha, hin, hout⟩ := C.square y hym hkind x.out hyin (produced_out hxm)
        rw [hq] at he
        cases hch with
        | g hji hin' =>
          simp only [Bool.and_eq_true, List.contains_iff_mem, decide_eq_true_eq] at he
          obtain ⟨hpq, hj⟩ := he
          rw [hj] at hji
          cases hji
          obtain ⟨G, hG, -, hGv⟩ := hdx' hin'
          obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hr.1 C.sp hjr hy hkind hq ha hin hout G
          refine ⟨T, ?_, hTc, fun y => ?_⟩
          · rw [hG, List.filterMap_cons, hT]
            rfl
          · obtain ⟨i, he, hbel, -⟩ := C.wf.instr _ (List.getElem?_eq_some_iff.1 hj).1
            rw [hj] at he
            cases he
            rw [hTv, hGv, Expr.atoms, Prog.gainAtoms, hj, List.map_cons, Chain.atoms_init hin', List.sum_cons,
              atoms_below _ hbel, gaugeOf_idx hpq]
        | _ => cases he

end Tie

/-! ### The row tie -/

variable {c : Cert} {p : Prog}

/-- A chain row's `bwdForm` is, at every point and up to its dropped axis constant, the sum of its base constants'
    gauge forms. -/
theorem bwdForm_eval {t : String} (hc : compile c = .ok p) (ht : p.tie c = true) (hr : Reads c t) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧
      ∀ y, evalR f y = ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum := by
  obtain ⟨C⟩ := tie_sound hc ht
  have hd : p.rowOf t true = some row.expr := by rw [rowOf_true, hrow]; rfl
  obtain ⟨i, x, hx, rfl, -⟩ := (C.bw _ _ hd).1
  obtain ⟨e, he, hec, hev⟩ := C.live (c.ops.length + 1) i x row.expr hx hr (by omega) hd hch
  exact ⟨unknownForm e, by simp [bwdForm, he], fun y => by rw [evalR_canon hec, hev]⟩

/-- **The row tie (O34).** A chain row's `bwdForm` moves between LP points exactly as its base constants' gauges.
    The seed is `Exp.one` at every point (`out_g0`): the open order-one-logit gap. -/
theorem row_tie {t : String} (hc : compile c = .ok p) (ht : p.tie c = true) (hr : Reads c t) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧ ∀ y, evalR f y - evalR f (solved c) =
      ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c)).sum := by
  obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc ht hr hrow hch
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
theorem row_tie_gain {t : String} (hc : compile c = .ok p) (ht : p.tie c = true) (hr : Reads c t) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) (y : ℕ → ℝ)
    (n : ℕ) : ∃ f, bwdForm c t = some f ∧ ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
      row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨f, hf, hΔ⟩ := row_tie hc ht hr hrow hch
  refine ⟨f, hf, ?_⟩
  rw [Expr.facK_atoms (gaugeGain c p y n) (Prog.gainK_atoms p _) row.expr, hΔ y]
  exact (prod_rpow (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _ _).symm

/-- **The row tie on the marked ops.** Each op `limitOps` marks backward has a chain row, so `row_tie_gain` applies. -/
theorem row_tie_marked {i : ℕ} (hc : compile c = .ok p) (ht : p.tie c = true) (hi : (limitOps c .backward)[i]? = some true)
    (hz : p.zvecs = []) (hr : ∀ g, c.ops[i]? = some g → ∀ t ∈ g.ins, Reads c t) (y : ℕ → ℝ) (n : ℕ) :
    ∃ g t row f, c.ops[i]? = some g ∧ g.ins = [t] ∧
      p.rows.find? (fun r => r.tensor == t && r.backward) = some row ∧ bwdForm c t = some f ∧
      ((max n 1 : ℕ) : ℝ) ^ (evalR f y - evalR f (solved c)) =
        row.expr.facK (gaugeGain c p y n) (p.gainK (gaugeGain c p y n)) := by
  obtain ⟨-, -, -, -, g, t, row, hg, hin, hfind, hrow⟩ := bwdLimitOps_row hc hi
  rw [Expr.init_id (p.zeroVec_nil hz)] at hrow
  have hch : Chain p row.expr := by
    rcases hrow with ⟨j, he, hj⟩ | ⟨k, he, -⟩
    · rw [he]
      exact bwdOk_chain j (Prog.bwdHom_ok hj)
    · rw [he]
      exact Chain.seed k
  obtain ⟨f, hf, h⟩ := row_tie_gain hc ht (hr g hg t (by simp [hin])) hfind hch y n
  exact ⟨g, t, row, f, hg, hin, hfind, hf, h⟩

end TensorEngine.Core.Netsor
