/- The single-input backward rules on a compiled graph have one live path
   to the loss. On its checked suffix, the rule form moves exactly as the
   compiled row's base constants (`bwdForm_eval`, `row_tie_gain`). -/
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

/-- Paths along exactly the single-input edges used by `readers`. -/
inductive Down (c : Cert) (t : String) : String → Prop
  | refl : Down c t t
  | step {u : String} {j : ℕ} {g : GOp} : Down c t u → c.ops[j]? = some g → g.ins = [u] → Down c t g.out

theorem Down.trans {c : Cert} {a b u : String} (hab : Down c a b) (hbu : Down c b u) : Down c a u := by
  induction hbu with
  | refl => exact hab
  | step _ hg hin ih => exact .step ih hg hin

/-- Two paths to the same output lie on a single chain: the last edge has a unique input. -/
theorem Down.comparable {c : Cert} (nd : (c.ops.map (·.out)).Nodup) {a b u : String}
    (ha : Down c a u) (hb : Down c b u) : Down c a b ∨ Down c b a := by
  induction ha with
  | refl => exact .inr hb
  | @step v j g h hg hin ih =>
    generalize he : g.out = t at hb
    cases hb with
    | refl => exact .inl (he ▸ Down.step h hg hin)
    | step hb hz hiz =>
      have e := List.inj_on_of_nodup_map nd (List.mem_of_getElem? hg) (List.mem_of_getElem? hz) he
      rw [← e, hin] at hiz
      exact ih ((List.cons.inj hiz).1.symm ▸ hb)

/-- Unique producers, one loss, and the order checked by the compiler's forward fold. -/
structure RuleGraph (c : Cert) (ℓ : GOp) : Prop where
  nd : (c.ops.map (·.out)).Nodup
  loss : ∀ g ∈ c.ops, g.loss = true ↔ g = ℓ
  order : ∀ {i j : ℕ} {x y : GOp}, c.ops[i]? = some x → c.ops[j]? = some y → y.ins = [x.out] → i < j

namespace RuleGraph

variable {c : Cert} {ℓ : GOp} (C : RuleGraph c ℓ)
include C

theorem no_return {j : ℕ} {g : GOp} {t : String} (hg : c.ops[j]? = some g) (hin : g.ins = [t]) :
    ¬ Down c g.out t := by
  intro hd
  suffices ∃ i x, c.ops[i]? = some x ∧ x.out = t ∧ j ≤ i by
    obtain ⟨i, x, hx, rfl, hle⟩ := this
    exact (C.order hx hg hin).not_ge hle
  clear hin
  induction hd with
  | refl => exact ⟨j, g, hg, rfl, le_rfl⟩
  | step _ hy hi ih =>
    obtain ⟨i, x, hx, rfl, hle⟩ := ih
    exact ⟨_, _, hy, rfl, hle.trans (C.order hx hy hi).le⟩

/-- No path to the loss means no term, regardless of fuel or whether a rule parses. -/
theorem dead (k : ℕ) {t : String} (h : ¬ Down c t ℓ.out) : gradTerms c k t = [] := by
  induction k generalizing t with
  | zero => rfl
  | succ k ih =>
    have hs : c.ops.any (fun g => g.loss && g.out == t) = false := by
      refine List.any_eq_false.2 fun g hg hl => h ?_
      simp only [Bool.and_eq_true, beq_iff_eq, C.loss g hg] at hl
      rw [← hl.2, hl.1]
      exact .refl
    rw [gradTerms_succ, hs, readers_nil fun _ _ hy hin =>
      ih (fun hd => h ((Down.step .refl hy hin).trans hd))]
    rfl

theorem seed {j : ℕ} (hj : c.ops[j]? = some ℓ) (k : ℕ) :
    gradTerms c (k + 1) ℓ.out = [Exp.one] := by
  have hm := List.mem_of_getElem? hj
  have hs : c.ops.any (fun g => g.loss && g.out == ℓ.out) = true :=
    List.any_eq_true.2 ⟨ℓ, hm, by simp [(C.loss ℓ hm).2 rfl]⟩
  rw [gradTerms_succ, hs, readers_nil fun _ _ hy hi => C.dead k (C.no_return hy hi)]
  rfl

/-- On a path to the loss, *every other* single-input reader is dead. Thus the
    full rule expansion equals this one call, not merely a selected summand. -/
theorem extend {j : ℕ} {g : GOp} {t : String} (hg : c.ops[j]? = some g) (hin : g.ins = [t])
    (hd : Down c g.out ℓ.out) (k : ℕ) :
    gradTerms c (k + 1) t = (gradTerms c k g.out).filterMap (ruleGrad c j) := by
  have hs : c.ops.any (fun g => g.loss && g.out == t) = false := by
    refine List.any_eq_false.2 fun y hy hl => C.no_return hg hin ?_
    simp only [Bool.and_eq_true, beq_iff_eq, C.loss y hy] at hl
    rw [← hl.2, hl.1]
    exact hd
  have sep : ∀ {i j : ℕ} {x y : GOp}, c.ops[i]? = some x → x.ins = [t] →
      c.ops[j]? = some y → y.ins = [t] → Down c x.out y.out → i = j := by
    intro i j x y hx hi hy hj hp
    generalize he : y.out = u at hp
    cases hp with
    | refl => exact out_idx_inj C.nd hx hy he.symm
    | step hp hz hz' =>
      have e := List.inj_on_of_nodup_map C.nd (List.mem_of_getElem? hy) (List.mem_of_getElem? hz) he
      rw [← e, hj] at hz'
      exact absurd ((List.cons.inj hz').1.symm ▸ hp) (C.no_return hx hi)
  rw [gradTerms_succ, hs, readers_one hg hin fun i y hy hi hij => C.dead k fun hp => ?_]
  · rfl
  rcases Down.comparable C.nd hp hd with h | h
  · exact hij (sep hy hi hg hin h)
  · exact hij (sep hg hin hy hi h).symm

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
      simp [gaugeForm, gaugeFrom, hgf, hs, hf, hal, evalR, Exp.lin_var]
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
      simp [gaugeForm, gaugeFrom, hgf, hs, hf, evalR]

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

theorem isOk_ok {α : Type} {e : Except Refusal α} (h : e.isOk = true) : ∃ a, e = .ok a := by
  cases e with
  | error => cases h
  | ok a => exact ⟨a, rfl⟩

/-- A matched path on the original backward rows. A sum cannot be a step:
    the predecessor must carry exactly the next reader's contribution. -/
inductive Tie (c : Cert) (p : Prog) (loss : GOp × ℕ) : String → Prop
  | seed {j g t d} : c.ops[j]? = some g → g.ins = [t] → readsFrom c j g = true →
      p.rowOf t true = some d → p.tieAt c loss g d = true → Tie c p loss t
  | step {j g t d dx} : c.ops[j]? = some g → g.ins = [t] → readsFrom c j g = true →
      p.rowOf t true = some d → p.rowOf g.out true = some dx → p.passes g d dx = true →
      Tie c p loss g.out → Tie c p loss t

variable {c : Cert} {p : Prog} {loss : GOp × ℕ}

/-- The earlier-producer check of every successful forward step precludes cycles
    even on edges whose backward rules are not read. -/
theorem compiled_graph (hc : compile c = .ok p) {ℓ : GOp} (hl : ℓ ∈ c.ops) (hloss : ℓ.loss = true) :
    RuleGraph c ℓ := by
  obtain ⟨-, hnd, -, -, -, -, D, f, bw, -, hp, -⟩ := compile_spec hc
  obtain ⟨hF, -⟩ := passes_ok hp
  obtain ⟨l, h⟩ := compile_loss hc
  have he : ∀ g ∈ c.ops, g.loss = true ↔ g = l := by
    intro g hg
    have := List.mem_filter (p := GOp.loss) (as := c.ops) (x := g)
    simpa [hg, h] using this.symm
  obtain rfl := (he ℓ hl).mp hloss
  refine ⟨hnd, he, ?_⟩
  intro i j x y hx hy hin
  have hmem : (y,j) ∈ c.ops.zipIdx := List.mem_zipIdx_iff_getElem?.2 hy
  obtain ⟨a, b, hab⟩ := List.append_of_mem hmem
  rw [hab, List.foldlM_append, Time.bind_ok] at hF
  obtain ⟨f', -, hF⟩ := hF
  rw [List.foldlM_cons, Time.bind_ok] at hF
  obtain ⟨f'', hs, -⟩ := hF
  obtain ⟨k, hk, z, hz, ho⟩ := take_any ((fwdOp_ok hs).2.1 x.out (by simp [hin]) (produced_of hx))
  rwa [out_idx_inj hnd hz hx ho] at hk

theorem tie_sound (hc : compile c = .ok p) {t : String} (ht : t ∈ p.tie c) :
    Exp.unknownKey c.axis = none ∧ ∃ loss : GOp × ℕ, c.ops[loss.2]? = some loss.1 ∧
      RuleGraph c loss.1 ∧ Tie c p loss t := by
  unfold Prog.tie at ht
  dsimp only at ht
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
  rename_i loss hl
  have hm := List.mem_zipIdx_iff_getElem?.mp (List.mem_of_find?_eq_some hl)
  have hsome := List.find?_some hl
  refine ⟨loss, hm, compiled_graph hc (List.mem_of_getElem? hm) hsome, ?_⟩
  have hr : (fun t => (p.findRow t true).map Row.expr) = fun t => p.rowOf t true := by
    funext u
    rw [Prog.findRow_true, rowOf_true]
  rw [hr] at ht
  generalize he : c.ops.zipIdx = l at ht
  replace he : ∀ x : GOp × ℕ, x ∈ l → c.ops[x.2]? = some x.1 := by
    rw [← he]
    exact fun _ hx => List.mem_zipIdx_iff_getElem?.mp hx
  induction l generalizing t with
  | nil => cases ht
  | cons op l ih =>
    obtain ⟨g, j⟩ := op
    have hj : c.ops[j]? = some g := he _ List.mem_cons_self
    have prev {u : String} (hu : u ∈ l.foldr (p.tieStep c loss (fun t => p.rowOf t true)) []) :=
      ih hu (fun x hx => he x (List.mem_cons_of_mem _ hx))
    rw [List.foldr_cons, Prog.tieStep] at ht
    dsimp only at ht
    split at ht
    · rename_i u hin
      split at ht
      · rename_i hok
        rcases List.mem_cons.mp ht with rfl | ht
        · obtain ⟨hd, hread⟩ := Bool.and_eq_true_iff.mp hok
          obtain ⟨d, hd, h⟩ := (Option.any_eq_true _ _).mp hd
          generalize hs : l.foldr _ _ = ts at h
          cases ts with
          | nil => exact .seed hj hin hread hd h
          | cons v vs =>
            simp only [Bool.and_eq_true, beq_iff_eq] at h
            obtain ⟨rfl, hdx⟩ := h
            obtain ⟨dx, hx, hp⟩ := (Option.any_eq_true _ _).mp hdx
            exact .step hj hin hread hd hx hp (prev (by rw [hs]; exact List.mem_cons_self))
        · exact prev ht
      · exact prev ht
    · exact prev ht

/-- All the local hypotheses used by the backward rule identities. -/
theorem readsFrom_sound {j : ℕ} {g : GOp} (h : readsFrom c j g = true) :
    readsAt c j = true ∧ (Protocol.str g.fields "kind" "" = "linear" →
      ∃ q a v w, g.param = some q ∧ gauge c g q = .ok a ∧
        Netsor.size c g "pin" = .ok v ∧ Netsor.size c g "pout" = .ok w) := by
  simp only [readsFrom, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne] at h
  refine ⟨h.1, fun hk => ?_⟩
  obtain ⟨q, hq, hl⟩ := (Option.any_eq_true _ _).mp (h.2.resolve_left (not_not.mpr hk))
  simp only [Bool.and_eq_true] at hl
  obtain ⟨a, ha⟩ := isOk_ok hl.1.1
  obtain ⟨v, hv⟩ := isOk_ok hl.1.2
  obtain ⟨w, hw⟩ := isOk_ok hl.2
  exact ⟨q, a, v, w, hq, ha, hv, hw⟩

theorem gaugeOf_idx {q : String} (hq : q ∈ p.params) :
    gaugeOf c p (p.params.idxOf q) = (gaugeForm c q).getD [] := by
  simp [gaugeOf, List.getElem?_idxOf hq]

theorem Tie.path {t : String} (h : Tie c p loss t) (hl : c.ops[loss.2]? = some loss.1) :
    Down c t loss.1.out := by
  induction h with
  | seed hg hin _ _ hs =>
    simp only [Prog.tieAt, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hs
    have hd := Down.step .refl hg hin
    rcases hs.1.1.1 with h | h
    · rwa [h]
    · exact .step hd hl h.1.1
  | step hg hin _ _ _ _ _ ih => exact (Down.step .refl hg hin).trans ih

/-- The readout gets one term with zero unknown part, through the loss bias if present. -/
theorem RuleGraph.readout (C : RuleGraph c loss.1) (hl : c.ops[loss.2]? = some loss.1)
    {j : ℕ} {g : GOp} (hg : c.ops[j]? = some g)
    (h : loss.1.out = g.out ∨ (loss.1.ins = [g.out] ∧ Protocol.str loss.1.fields "kind" "" = "bias") ∧
      readsAt c loss.2 = true) {k : ℕ} (hk : c.ops.length ≤ k + j) :
    Down c g.out loss.1.out ∧ ∃ e, gradTerms c k g.out = [e] ∧ Exp.Canon e ∧ ∀ y : ℕ → ℝ, Exp.lin y e = 0 := by
  have hj := (List.getElem?_eq_some_iff.mp hg).1
  rcases h with h | ⟨⟨hi, hb⟩, hr⟩
  · obtain ⟨k, rfl⟩ : ∃ n, k = n + 1 := ⟨k - 1, by omega⟩
    rw [← h]
    exact ⟨.refl, Exp.one, C.seed hl _, ⟨List.Pairwise.nil, by simp [Exp.one]⟩, Exp.lin_one⟩
  have := C.order hg hl hi
  have := (List.getElem?_eq_some_iff.mp hl).1
  obtain ⟨k, rfl⟩ : ∃ n, k = n + 2 := ⟨k - 2, by omega⟩
  refine ⟨.step .refl hl hi, Exp.one.add Exp.one, ?_, canon_add _ _, fun y => by simp [Exp.lin_add, Exp.lin_one]⟩
  rw [C.extend hl hi .refl, C.seed hl, List.filterMap_cons, ruleGrad_pass hr hl (Or.inr hb)]
  rfl

/-- Each checked row's *full* expansion is a single canonical term whose
    unknown part is the sum of its base constants' gauge forms. -/
theorem Tie.live (hc : compile c = .ok p) (hax : Exp.unknownKey c.axis = none)
    (C : RuleGraph c loss.1) (hl : c.ops[loss.2]? = some loss.1) {t : String} (h : Tie c p loss t)
    {k : ℕ} (hk : ∀ j g, c.ops[j]? = some g → g.ins = [t] → c.ops.length + 1 ≤ k + j)
    {d : Expr} (hd : p.rowOf t true = some d) (hch : Chain p d) :
    ∃ e, gradTerms c k t = [e] ∧ Exp.Canon e ∧
      ∀ y : ℕ → ℝ, Exp.lin y e = ((d.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum := by
  obtain ⟨hwf, -, hsh, -⟩ := compile_spec hc
  have sp : (c.ops.filterMap (·.param)).Nodup := by simpa [sharedParam] using hsh
  induction h generalizing k d with
  | @seed j g t d' hg hi hread hrow hs =>
    obtain rfl := Option.some.inj (hrow.symm.trans hd)
    simp only [Prog.tieAt, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨hat, hkind⟩, hq⟩, rfl⟩ := hs
    obtain ⟨hr, hmat⟩ := readsFrom_sound hread
    obtain ⟨q, a, v, w, hpar, ha, hin, hout⟩ := hmat hkind
    simp only [hpar, Option.any_some, Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at hq
    specialize hk j g hg hi
    have hj := (List.getElem?_eq_some_iff.mp hg).1
    obtain ⟨k, rfl⟩ : ∃ n, k = n + 1 := ⟨k - 1, by omega⟩
    obtain ⟨hpath, G, hG, -, hGv⟩ := C.readout hl hg hat (k := k) (by omega)
    obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hax sp hr hg hkind hpar ha hin hout G
    refine ⟨T, ?_, hTc, fun y => ?_⟩
    · rw [C.extend hg hi hpath, hG, List.filterMap_cons, hT]
      rfl
    · rw [hTv, hGv, add_zero, hq.2]
      simp [Expr.atoms, gaugeOf_idx hq.1]
  | @step j g t d' dx hg hi hread hrow hdx hpass ht ih =>
    obtain rfl := Option.some.inj (hrow.symm.trans hd)
    specialize hk j g hg hi
    have hj := (List.getElem?_eq_some_iff.mp hg).1
    obtain ⟨k, rfl⟩ : ∃ n, k = n + 1 := ⟨k - 1, by omega⟩
    specialize ih (k := k) (fun _ _ hz hin => by have := C.order hg hz hin; omega) hdx
    rw [C.extend hg hi (ht.path hl)]
    obtain ⟨hr, hmat⟩ := readsFrom_sound hread
    simp only [Prog.passes, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hpass
    rcases hpass with (⟨⟨hkind, hfn⟩, he⟩ | ⟨hkind, he⟩) | ⟨hkind, he⟩
    · cases hch with
      | vjp h =>
        obtain rfl := of_decide_eq_true he
        obtain ⟨G, hG, -, hGv⟩ := ih h
        refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
        · rw [hG, List.filterMap_cons, ruleGrad_pass hr hg (Or.inl ⟨hkind, hfn⟩)]
          rfl
        · rw [Exp.lin_add, Exp.lin_one, zero_add, hGv]
          rfl
      | _ => cases he
    · obtain rfl := of_decide_eq_true he
      obtain ⟨G, hG, -, hGv⟩ := ih hch
      refine ⟨Exp.one.add G, ?_, canon_add _ _, fun y => ?_⟩
      · rw [hG, List.filterMap_cons, ruleGrad_pass hr hg (Or.inr hkind)]
        rfl
      · rw [Exp.lin_add, Exp.lin_one, zero_add, hGv]
    · obtain ⟨q, a, v, w, hq, ha, hin, hout⟩ := hmat hkind
      rw [hq] at he
      cases hch with
      | g hji hin' =>
        simp only [Bool.and_eq_true, List.contains_iff_mem, decide_eq_true_eq] at he
        obtain ⟨hpq, hj⟩ := he
        rw [hj] at hji
        cases hji
        obtain ⟨G, hG, -, hGv⟩ := ih hin'
        obtain ⟨T, hT, hTc, hTv⟩ := ruleGrad_linear hax sp hr hg hkind hq ha hin hout G
        refine ⟨T, ?_, hTc, fun y => ?_⟩
        · rw [hG, List.filterMap_cons, hT]
          rfl
        · obtain ⟨i, he, hbel, -⟩ := (Prog.wf_sound hwf).instr _ (List.getElem?_eq_some_iff.1 hj).1
          rw [hj] at he
          cases he
          rw [hTv, hGv, Expr.atoms, Prog.gainAtoms, hj, List.map_cons, List.sum_cons, atoms_below _ hbel,
            gaugeOf_idx hpq]
      | _ => cases he

/-! ### The row tie -/

/-- A chain row's `bwdForm` is, at every point and up to its dropped axis constant, the sum of its base constants'
    gauge forms. -/
theorem bwdForm_eval {t : String} (hc : compile c = .ok p) (ht : t ∈ p.tie c) {row : Row}
    (hrow : p.rows.find? (fun r => r.tensor == t && r.backward) = some row) (hch : Chain p row.expr) :
    ∃ f, bwdForm c t = some f ∧
      ∀ y, evalR f y = ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum := by
  obtain ⟨hax, loss, hl, C, h⟩ := tie_sound hc ht
  have hd : p.rowOf t true = some row.expr := by rw [rowOf_true, hrow]; rfl
  obtain ⟨e, he, hec, hev⟩ := h.live hc hax C hl (k := c.ops.length + 1) (by intros; omega) hd hch
  exact ⟨unknownForm e, by simp [bwdForm, he], fun y => by rw [evalR_canon hec, hev]⟩

/-- **The row tie (O34).** A chain row's `bwdForm` moves between LP points exactly as its base constants' gauges.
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
