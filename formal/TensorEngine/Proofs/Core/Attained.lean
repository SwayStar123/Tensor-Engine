/- Soundness of the attainment deciders (`Core/Role.lean`, `Core/Attained.lean`).

   Roles are multisets of factors: `same` is equality of channel, slot and factor multiset (`same_iff`), `within`
   inclusion of a known role's factors in a role of its channel and slot (`within_iff`), `join` multiset sum
   (`join_factors`), and an `unknown` factor matches no row (`among_known`). Every term a rule of the `Direct` fragment
   returns is the value of a known route `directRoutes` gives it (`directRoutes_cover`); the fragment leaves out
   `maxOf`, `saturate`, `term`, `scale`, claims and gain helpers, `acting` and emitted terms. And `witnesses` accepting
   a reading means a lower-bound row for each term it needs: every direct route has an attained passthrough row of its
   role and slot in each variant, and each role a claim read lists in a variant (but one reading an absent change, and one a
   lower replay skips) has an attained row of that role in that variant, whose premises are shown at the op or returned
   and whose lower claim is returned (`directWitness_sound`, `attainedAt_sound`, `witnesses_sound`). Relative to the
   table: that a row of a role bounds that role's term from below on its premises is the table's claim (trusted,
   `Generated/Readings.lean`). -/
import Mathlib.Data.Multiset.Basic
import TensorEngine.Core.Attained
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Core

namespace Role

variable {α : Type} [DecidableEq α]

theorem same_iff {r s : Role α} :
    r.same s = true ↔
      r.channel = s.channel ∧ r.slot = s.slot ∧ (r.factors : Multiset (Atom α × Rat)) = s.factors := by
  simp [same, List.isPerm_iff, Multiset.coe_eq_coe, and_assoc]

theorem beq_iff {r s : Role α} :
    (r == s) = true ↔
      r.channel = s.channel ∧ r.slot = s.slot ∧ (r.factors : Multiset (Atom α × Rat)) = s.factors := same_iff

theorem same_refl (r : Role α) : r.same r = true := same_iff.mpr ⟨rfl, rfl, rfl⟩

theorem same_symm {r s : Role α} (h : r.same s = true) : s.same r = true := by
  obtain ⟨a, b, c⟩ := same_iff.mp h
  exact same_iff.mpr ⟨a.symm, b.symm, c.symm⟩

theorem same_trans {r s t : Role α} (h1 : r.same s = true) (h2 : s.same t = true) : r.same t = true := by
  obtain ⟨a, b, c⟩ := same_iff.mp h1
  obtain ⟨d, e, f⟩ := same_iff.mp h2
  exact same_iff.mpr ⟨a.trans d, b.trans e, c.trans f⟩

theorem known_iff {r : Role α} : r.known = true ↔ ∀ f ∈ r.factors, f.1 ≠ .unknown := by
  simp [known]

omit [DecidableEq α] in
private theorem count_lawful {β : Type} (i1 i2 : BEq β) [@LawfulBEq β i1] [@LawfulBEq β i2] (f : β) (l : List β) :
    @List.count β i1 f l = @List.count β i2 f l := by
  rw [lawful_beq_subsingleton i1 i2]

/-- A known role is within `w` iff its factors are a sub-multiset of `w`'s. -/
theorem within_iff {r w : Role α} :
    r.within w = true ↔ r.known = true ∧ r.channel = w.channel ∧ r.slot = w.slot ∧
      (r.factors : Multiset (Atom α × Rat)) ≤ w.factors := by
  have hc : ∀ f l, @List.count _ instBEqProd f l = Multiset.count f (l : Multiset (Atom α × Rat)) := by
    intro f l
    rw [Multiset.coe_count]
    exact count_lawful instBEqProd instBEqOfDecidableEq f l
  simp only [within, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq, Multiset.le_iff_count, hc,
    and_assoc]
  constructor
  · rintro ⟨hk, hch, hsl, h⟩
    refine ⟨hk, hch, hsl, fun f => ?_⟩
    by_cases hf : f ∈ r.factors
    · exact h f hf
    · rw [Multiset.count_eq_zero.mpr (by simpa using hf)]
      exact Nat.zero_le _
  · rintro ⟨hk, hch, hsl, h⟩
    exact ⟨hk, hch, hsl, fun f _ => h f⟩

theorem within_trans {r s w : Role α} (h1 : r.within s = true) (h2 : s.within w = true) : r.within w = true := by
  obtain ⟨hk, c1, s1, a⟩ := within_iff.mp h1
  obtain ⟨-, c2, s2, b⟩ := within_iff.mp h2
  exact within_iff.mpr ⟨hk, c1.trans c2, s1.trans s2, a.trans b⟩

omit [DecidableEq α] in
/-- A product's factors are both sides', where they claim no two channels or slots. -/
theorem join_factors {x y : Role α} (hc : x.channel = none ∨ y.channel = none)
    (hs : x.slot = none ∨ y.slot = none) :
    ((x.join y).factors : Multiset (Atom α × Rat)) = x.factors + y.factors := by
  have : (x.channel.isSome && y.channel.isSome || x.slot.isSome && y.slot.isSome) = false := by
    rcases hc with h | h <;> rcases hs with k | k <;> simp [h, k]
  simp [join, this]

/-- A known role is within its product with a role of no channel or slot. -/
theorem within_join {x : Role α} (hx : x.known = true) {y : Role α} (hc : y.channel = none) (hs : y.slot = none) :
    x.within (x.join y) = true := by
  refine within_iff.mpr ⟨hx, ?_, ?_, ?_⟩
  · cases h : x.channel <;> simp [Role.join, h, hc]
  · cases h : x.slot <;> simp [Role.join, h, hs]
  · simp only [join, List.append_assoc, ← Multiset.coe_add]
    exact Multiset.le_add_right _ _

/-- The product with the unit is the same role. -/
theorem join_unit (x : Role α) : (({} : Role α).join x).same x = true := by
  refine same_iff.mpr ⟨?_, ?_, ?_⟩ <;> simp [join]

theorem join_comm {x y : Role α} (hc : x.channel = none ∨ y.channel = none) (hs : x.slot = none ∨ y.slot = none) :
    (x.join y).same (y.join x) = true := by
  refine same_iff.mpr ⟨?_, ?_, ?_⟩
  · rcases hc with h | h <;> simp [join, h]
  · rcases hs with h | h <;> simp [join, h]
  · rw [join_factors hc hs, join_factors hc.symm hs.symm, add_comm]

/-- An `unknown` factor matches nothing. -/
theorem among_known {r : Role α} {rs : List (Role α)} (h : r.among rs = true) : r.known = true := by
  simp only [among, Bool.and_eq_true] at h
  exact h.1

theorem among_iff {r : Role α} {rs : List (Role α)} :
    r.among rs = true ↔ r.known = true ∧ ∃ s ∈ rs, r.same s = true := by
  simp [among]

end Role

namespace Cert

open TensorEngine.Rules

/-! ### Direct routes name every term of the `Direct` fragment -/

/-- What `eval` reads in `env` for atom `a` (the unit where it reads none). -/
def atomValue (env : Env) : Atom Nat → Exp
  | .input i => env.xs[i]?.getD Exp.one
  | .change i => (env.dxs[i]?.bind id).getD Exp.one
  | .grad => env.g.getD Exp.one
  | .factor => env.ctx.factor.getD Exp.one
  | .mu => (env.p.bind (·.mu)).getD Exp.one
  | .sigma => (env.p.bind (·.sigma)).getD Exp.one
  | .grown => (env.p.bind (·.grown)).getD Exp.one
  | _ => Exp.one

/-- Role `r`'s value in `env` at axis `ax`: each factor's value there times its power, summed. -/
def roleValue (env : Env) (r : Role Nat) (ax : String) : Rat :=
  (r.factors.map fun f => f.2 * (atomValue env f.1).get ax).sum

/-- `r` names term `t`: a known role of the result (no channel or slot) whose value is `t`. -/
def Names (env : Env) (r : Role Nat) (t : Exp) : Prop :=
  r.known = true ∧ r.channel = none ∧ r.slot = none ∧ ∀ ax, t.get ax = roleValue env r ax

/-- Every term of `ts` is named by a route of `rs`. -/
def Covers (env : Env) (rs : List (Role Nat)) (ts : List Exp) : Prop := ∀ t ∈ ts, ∃ r ∈ rs, Names env r t

/-- The claim-free rules whose terms `directRoutes` names: an operand's value or change, the unit, the gradient, the
    factor and the parameter's scales, closed under `cat`, `orElse`, `ite` (any condition), `sum`, a quotient by the
    unit, `need`, `prune`, `seq` (any effect), `let` and its references; and `none` and `emit`, which return no term.
    Not in it: `maxOf`, `saturate`, `term`, `scale`, claims and gain helpers, `acting`, `item` / `each`, the op's
    sizes. -/
inductive Direct : Expr → Prop
  | input (i : Nat) : Direct (.input i)
  | change (i : Nat) : Direct (.change i)
  | unit : Direct .unit
  | none : Direct .none
  | grad : Direct (.var .grad)
  | factor : Direct (.var .factor)
  | mu : Direct (.var .mu)
  | sigma : Direct (.var .sigma)
  | grown : Direct (.var .grown)
  | cat {a b : Expr} : Direct a → Direct b → Direct (.cat a b)
  | orElse {a b : Expr} : Direct a → Direct b → Direct (.orElse a b)
  | ite (c : Cond) {a b : Expr} : Direct a → Direct b → Direct (.ite c a b)
  | sum {a b : Expr} : Direct a → Direct b → Direct (.sum a b)
  | quot {a : Expr} : Direct a → Direct (.sub a .unit)
  | need {a : Expr} (what : String) : Direct a → Direct (.need a what)
  | prune {a : Expr} : Direct a → Direct (.prune a)
  | seq (effect : Expr) {b : Expr} : Direct b → Direct (.seq effect b)
  | letE (n : String) {a b : Expr} : Direct a → Direct b → Direct (.letE n a b)
  | ref (n : String) : Direct (.ref n)
  | emit (ch : String) (e : Expr) : Direct (.emit ch e)

/-- The operands the routing reads as unchanged have no change in `env`. -/
def Unchanged (rt : Routing) (env : Env) : Prop := ∀ i ∈ rt.unchanged, ∀ x, env.dxs[i]? ≠ some (some x)

/-- Each binding `env` holds is named by the routes `lets` holds for it. -/
def LetsCover (env : Env) (lets : List (String × List (Role Nat))) : Prop :=
  ∀ n v, env.bound.find? (·.1 == n) = some v → ∃ rs, lets.lookup n = some rs ∧ Covers env rs v.2

private theorem bind_ok {α β : Type} {m : RuleM α} {f : α → RuleM β} {s : Effects} {b : β} {s' : Effects}
    (h : (m >>= f).run s = .ok (b, s')) : ∃ a s1, m.run s = .ok (a, s1) ∧ (f a).run s1 = .ok (b, s') := by
  rw [StateT.run_bind] at h
  cases hm : m.run s with
  | error e => rw [hm] at h; cases h
  | ok v => rw [hm] at h; exact ⟨v.1, v.2, rfl, h⟩

private theorem pure_ok {α : Type} {a b : α} {s s' : Effects} (h : (pure a : RuleM α).run s = .ok (b, s')) :
    a = b := by
  cases h
  rfl

private theorem need_ok {α : Type} {o : Option α} {w : String} {s : Effects} {a : α} {s' : Effects}
    (h : (need o w).run s = .ok (a, s')) : o = some a := by
  cases o with
  | none => cases h
  | some v => cases h; rfl

private theorem covers_bound {env : Env} {b : List (String × List Exp)} {rs : List (Role Nat)} {ts : List Exp} :
    Covers { env with bound := b } rs ts ↔ Covers env rs ts := by
  have : atomValue { env with bound := b } = atomValue env := by
    funext a
    cases a <;> rfl
  simp only [Covers, Names, roleValue, this]

private theorem names_of {env : Env} (a : Atom Nat) (ha : a ≠ .unknown) {t : Exp} (ht : atomValue env a = t) :
    Names env (.of a) t :=
  ⟨by simp [Role.of, Role.known, ha], rfl, rfl, fun ax => by simp [roleValue, Role.of, ht]⟩

private theorem names_join {env : Env} {rx ry : Role Nat} {x y : Exp} (hx : Names env rx x) (hy : Names env ry y) :
    Names env (rx.join ry) (x.add y) := by
  obtain ⟨kx, cx, sx, vx⟩ := hx
  obtain ⟨ky, cy, sy, vy⟩ := hy
  have hj : rx.join ry = { factors := rx.factors ++ ry.factors } := by simp [Role.join, cx, cy, sx, sy]
  rw [hj]
  refine ⟨?_, rfl, rfl, fun ax => ?_⟩
  · simp only [Role.known, List.all_append, Bool.and_eq_true] at kx ky ⊢
    exact ⟨kx, ky⟩
  · simp [roleValue, vx, vy]

private theorem mem_prune {t : Exp} {ts : List Exp} (h : t ∈ prune ts) : t ∈ ts := by
  simp only [prune, List.mem_filterMap] at h
  obtain ⟨⟨i, u⟩, hm, hu⟩ := h
  split at hu
  · cases hu
  · cases hu
    exact List.of_mem_zip hm |>.2

/-- Every term a rule of the `Direct` fragment returns in `env` is named by one of its direct routes, the bindings in
    scope named by `lets`. -/
theorem directRoutes_covers {rt : Routing} {e : Expr} (he : Direct e) :
    ∀ {env : Env} {lets : List (String × List (Role Nat))} {s : Effects} {ts : List Exp} {s' : Effects},
      Unchanged rt env → LetsCover env lets →
      (eval env e).run s = .ok (ts, s') → Covers env (directRoutes rt lets e) ts := by
  induction he with
  | input i =>
    intro env lets s ts s' _ _ h
    simp only [eval, nth] at h
    obtain ⟨x, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    rw [List.mem_singleton] at ht
    subst ht
    exact ⟨.of (.input i), by simp [directRoutes], names_of (.input i) (by simp) (by simp [atomValue, need_ok h1])⟩
  | change i =>
    intro env lets s ts s' hun _ h
    simp only [eval, nth] at h
    obtain ⟨o, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    have ho := need_ok h1
    intro t ht
    cases o with
    | none => simp at ht
    | some x =>
      simp only [Option.toList_some, List.mem_singleton] at ht
      subst ht
      have hi : rt.unchanged.contains i = false := by
        cases hc : rt.unchanged.contains i
        · rfl
        · exact absurd ho (hun i (by simpa using hc) t)
      have hi' : i ∉ rt.unchanged := by simpa using hi
      exact ⟨.of (.change i), by simp [directRoutes, hi'], names_of (.change i) (by simp) (by simp [atomValue, ho])⟩
  | unit =>
    intro env lets s ts s' _ _ h
    simp only [eval] at h
    cases pure_ok h
    intro t ht
    rw [List.mem_singleton] at ht
    subst ht
    exact ⟨{}, by simp [directRoutes], by simp [Role.known], rfl, rfl, fun ax => by simp [roleValue]⟩
  | none =>
    intro env lets s ts s' _ _ h
    simp only [eval] at h
    cases pure_ok h
    intro t ht
    simp at ht
  | grad =>
    intro env lets s ts s' _ _ h
    simp only [eval, Env.var] at h
    obtain ⟨x, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    rw [List.mem_singleton] at ht
    subst ht
    exact ⟨.of (.grad), by simp [directRoutes], names_of (.grad) (by simp) (by simp [atomValue, need_ok h1])⟩
  | factor =>
    intro env lets s ts s' _ _ h
    simp only [eval, Env.var] at h
    obtain ⟨x, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    rw [List.mem_singleton] at ht
    subst ht
    exact ⟨.of (.factor), by simp [directRoutes], names_of (.factor) (by simp) (by simp [atomValue, need_ok h1])⟩
  | mu =>
    intro env lets s ts s' _ _ h
    simp only [eval, Env.var] at h
    obtain ⟨p, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    rw [Option.mem_toList] at ht
    exact ⟨.of (.mu), by simp [directRoutes], names_of (.mu) (by simp) (by simp [atomValue, need_ok h1, ht])⟩
  | sigma =>
    intro env lets s ts s' _ _ h
    simp only [eval, Env.var] at h
    obtain ⟨p, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    rw [Option.mem_toList] at ht
    exact ⟨.of (.sigma), by simp [directRoutes], names_of (.sigma) (by simp) (by simp [atomValue, need_ok h1, ht])⟩
  | grown =>
    intro env lets s ts s' _ _ h
    simp only [eval, Env.var] at h
    obtain ⟨p, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    rw [Option.mem_toList] at ht
    exact ⟨.of (.grown), by simp [directRoutes], names_of (.grown) (by simp) (by simp [atomValue, need_ok h1, ht])⟩
  | @cat a b _ _ iha ihb =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨xs, s1, h1, h2⟩ := bind_ok h
    obtain ⟨ys, s2, h3, h4⟩ := bind_ok h2
    cases pure_ok h4
    intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨r, hr, hn⟩ := iha hun hl h1 t ht
      exact ⟨r, by simp [directRoutes, hr], hn⟩
    · obtain ⟨r, hr, hn⟩ := ihb hun hl h3 t ht
      exact ⟨r, by simp [directRoutes, hr], hn⟩
  | @orElse a b _ _ iha ihb =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨xs, s1, h1, h2⟩ := bind_ok h
    intro t ht
    split at h2
    · obtain ⟨r, hr, hn⟩ := ihb hun hl h2 t ht
      exact ⟨r, by simp [directRoutes, hr], hn⟩
    · cases pure_ok h2
      obtain ⟨r, hr, hn⟩ := iha hun hl h1 t ht
      exact ⟨r, by simp [directRoutes, hr], hn⟩
  | @ite c a b _ _ iha ihb =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨q, s1, _, h2⟩ := bind_ok h
    intro t ht
    split at h2
    · obtain ⟨r, hr, hn⟩ := iha hun hl h2 t ht
      exact ⟨r, by simp [directRoutes, hr], hn⟩
    · obtain ⟨r, hr, hn⟩ := ihb hun hl h2 t ht
      exact ⟨r, by simp [directRoutes, hr], hn⟩
  | @sum a b _ _ iha ihb =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨xs, s1, h1, h2⟩ := bind_ok h
    obtain ⟨ys, s2, h3, h4⟩ := bind_ok h2
    cases pure_ok h4
    intro t ht
    obtain ⟨x, hx, hxt⟩ := List.mem_flatMap.mp ht
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hxt
    obtain ⟨rx, hrx, nx⟩ := iha hun hl h1 x hx
    obtain ⟨ry, hry, ny⟩ := ihb hun hl h3 y hy
    exact ⟨rx.join ry, by simp only [directRoutes, List.mem_flatMap, List.mem_map]; exact ⟨rx, hrx, ry, hry, rfl⟩,
      names_join nx ny⟩
  | @quot a _ iha =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨xs, s1, h1, h2⟩ := bind_ok h
    obtain ⟨us, s2, h3, h4⟩ := bind_ok h2
    cases pure_ok h3
    obtain ⟨y, s3, h5, h6⟩ := bind_ok h4
    simp only [oneTerm] at h5
    cases pure_ok h5
    cases pure_ok h6
    intro t ht
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
    obtain ⟨r, hr, k, c, sl, v⟩ := iha hun hl h1 x hx
    exact ⟨r, by simpa [directRoutes] using hr, k, c, sl, fun ax => by simp [v]⟩
  | @need a w _ iha =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨xs, s1, h1, h2⟩ := bind_ok h
    split at h2
    · obtain ⟨_, _, h3, _⟩ := bind_ok h2
      cases h3
    cases pure_ok h2
    intro t ht
    obtain ⟨r, hr, hn⟩ := iha hun hl h1 t ht
    exact ⟨r, by simpa [directRoutes] using hr, hn⟩
  | @prune a _ iha =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨xs, s1, h1, h2⟩ := bind_ok h
    cases pure_ok h2
    intro t ht
    obtain ⟨r, hr, hn⟩ := iha hun hl h1 t (mem_prune ht)
    exact ⟨r, by simpa [directRoutes] using hr, hn⟩
  | @seq effect b _ ihb =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨_, s1, _, h2⟩ := bind_ok h
    intro t ht
    obtain ⟨r, hr, hn⟩ := ihb hun hl h2 t ht
    exact ⟨r, by simp [directRoutes, hr], hn⟩
  | @letE n a b _ _ iha ihb =>
    intro env lets s ts s' hun hl h
    simp only [eval] at h
    obtain ⟨v, s1, h1, h2⟩ := bind_ok h
    have hl' : LetsCover { env with bound := (n, v) :: env.bound } ((n, directRoutes rt lets a) :: lets) := by
      intro m u hf
      by_cases hm : n = m
      · subst hm
        simp only [List.find?_cons, beq_self_eq_true] at hf
        cases hf
        exact ⟨_, by simp [List.lookup], covers_bound.mpr (iha hun hl h1)⟩
      · have hnm : (n == m) = false := by simpa using hm
        have hmn : (m == n) = false := by simpa using Ne.symm hm
        simp only [List.find?_cons, hnm] at hf
        obtain ⟨rs, hrs, hc⟩ := hl m u hf
        exact ⟨rs, by simp [List.lookup, hmn, hrs], covers_bound.mpr hc⟩
    exact covers_bound.mp (ihb (env := { env with bound := (n, v) :: env.bound }) hun hl' h2)
  | ref n =>
    intro env lets s ts s' _ hl h
    simp only [eval] at h
    obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp (need_ok h)
    obtain ⟨rs, hrs, hc⟩ := hl n v hv
    simpa [directRoutes, hrs] using hc
  | emit ch e =>
    intro env lets s ts s' _ _ h
    simp only [eval] at h
    obtain ⟨_, s1, _, h2⟩ := bind_ok h
    obtain ⟨_, s2, _, h4⟩ := bind_ok h2
    cases pure_ok h4
    intro t ht
    simp at ht

/-- At the rule's root, with nothing bound: every term a rule of the `Direct` fragment returns is named by a known
    route of the result whose value it is (`directRoutes` covers it). -/
theorem directRoutes_cover {rt : Routing} {env : Env} {e : Expr} (he : Direct e) (hb : env.bound = [])
    (hun : Unchanged rt env) {s : Effects} {ts : List Exp} {s' : Effects} (h : (eval env e).run s = .ok (ts, s')) :
    Covers env (directRoutes rt [] e) ts :=
  directRoutes_covers he hun (fun n v hf => by simp [hb] at hf) h

/-! ### Accepted readings have a lower-bound row for every term -/

/-- Row `r` is a witness at op `g` within `w`: attained there, its premises shown at the op or in `w`, its lower claim
    in `w`. -/
def Backs (c : Cert) (g : GOp) (w : Witness) (r : Generated.Reading) : Prop :=
  readingAttained c g r = true ∧ (∀ p ∈ readingPremises c g r, g.shows p = true ∨ p ∈ w.premises) ∧
    ∀ claim, lowerClaim r = some claim → claim ∈ w.lowerBy

theorem Backs.mono {c : Cert} {g : GOp} {w w' : Witness} {r : Generated.Reading} (h : Backs c g w r)
    (hp : ∀ p ∈ w.premises, p ∈ w'.premises) (hl : ∀ l ∈ w.lowerBy, l ∈ w'.lowerBy) : Backs c g w' r :=
  ⟨h.1, fun p hp' => (h.2.1 p hp').imp_right (hp p), fun l hl' => hl l (h.2.2 l hl')⟩

theorem mem_readingRows {g : GOp} {rows : List Generated.Reading} {v : String} {slot : Option Nat}
    {x : Generated.Reading × Role Nat} :
    x ∈ readingRows g rows v slot ↔
      x.1 ∈ rows ∧ x.1.variant = v ∧ roleAt g x.1 = some x.2 ∧ slot.all (x.2.slot == some ·) = true := by
  obtain ⟨r, role⟩ := x
  simp only [readingRows, List.mem_filterMap]
  constructor
  · rintro ⟨r', hr', h⟩
    cases hv : (r'.variant == v) <;> simp [hv, guard, failure] at h
    cases hra : roleAt g r' <;> simp [hra] at h
    split at h <;> simp_all
  · rintro ⟨hr, hv, hra, hs⟩
    exact ⟨r, hr, by simp [hv, hra, hs, guard]⟩

private theorem option_mapM_some {α β : Type} {f : α → Option β} :
    ∀ {l : List α} {r : List β}, l.mapM f = some r → ∀ a ∈ l, ∃ b ∈ r, f a = some b
  | [], _, _, a, ha => absurd ha List.not_mem_nil
  | x :: l, r, h, a, ha => by
    rw [List.mapM_cons] at h
    cases hx : f x with
    | none => simp [hx] at h
    | some b =>
      cases hl : l.mapM f with
      | none => simp [hx, hl] at h
      | some bs =>
        simp only [hx, hl, Option.bind_eq_bind, Option.bind_some, Option.pure_def, Option.some.injEq] at h
        subst h
        rcases List.mem_cons.mp ha with rfl | ha
        · exact ⟨b, List.mem_cons_self, hx⟩
        · obtain ⟨c, hc, hfc⟩ := option_mapM_some hl a ha
          exact ⟨c, List.mem_cons_of_mem _ hc, hfc⟩

private theorem except_mapM_ok {ε α β : Type} {f : α → Except ε β} :
    ∀ {l : List α} {r : List β}, l.mapM f = .ok r → ∀ a ∈ l, ∃ b ∈ r, f a = .ok b
  | [], _, _, a, ha => absurd ha List.not_mem_nil
  | x :: l, r, h, a, ha => by
    rw [List.mapM_cons] at h
    cases hx : f x with
    | error e => simp [hx, bind, Except.bind] at h
    | ok b =>
      cases hl : l.mapM f with
      | error e => simp [hx, hl, bind, Except.bind] at h
      | ok bs =>
        simp only [hx, hl, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        rcases List.mem_cons.mp ha with rfl | ha
        · exact ⟨b, List.mem_cons_self, hx⟩
        · obtain ⟨c, hc, hfc⟩ := except_mapM_ok hl a ha
          exact ⟨c, List.mem_cons_of_mem _ hc, hfc⟩

private theorem except_flatMapM_ok {ε α β : Type} {f : α → Except ε (List β)} :
    ∀ {l : List α} {r : List β}, l.flatMapM f = .ok r → ∀ a ∈ l, ∃ b, f a = .ok b ∧ ∀ y ∈ b, y ∈ r
  | [], _, _, a, ha => absurd ha List.not_mem_nil
  | x :: l, r, h, a, ha => by
    rw [List.flatMapM_cons] at h
    cases hx : f x with
    | error e => simp [hx, bind, Except.bind] at h
    | ok b =>
      cases hl : l.flatMapM f with
      | error e => simp [hx, hl, bind, Except.bind] at h
      | ok bs =>
        simp only [hx, hl, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        rcases List.mem_cons.mp ha with rfl | ha
        · exact ⟨b, hx, fun y hy => List.mem_append_left _ hy⟩
        · obtain ⟨c, hc, hfc⟩ := except_flatMapM_ok hl a ha
          exact ⟨c, hc, fun y hy => List.mem_append_right _ (hfc y hy)⟩

private theorem opt_bind_some {α β : Type} {x : Option α} {f : α → Option β} {b : β} (h : (x >>= f) = some b) :
    ∃ a, x = some a ∧ f a = some b := by
  cases x with
  | none => cases h
  | some a => exact ⟨a, rfl, h⟩

private theorem toOption_ok {ε α : Type} {x : Except ε α} {a : α} (h : x.toOption = some a) : x = .ok a := by
  cases x with
  | error e => cases h
  | ok b => cases h; rfl

private theorem join_keeps (a b : Witness) :
    (∀ p ∈ a.premises, p ∈ (a.join b).premises) ∧ (∀ l ∈ a.lowerBy, l ∈ (a.join b).lowerBy) ∧
      (∀ p ∈ b.premises, p ∈ (a.join b).premises) ∧ ∀ l ∈ b.lowerBy, l ∈ (a.join b).lowerBy := by
  simp only [Witness.join, List.mem_eraseDups, List.mem_append]
  exact ⟨fun _ h => .inl h, fun _ h => .inl h, fun _ h => .inr h, fun _ h => .inr h⟩

private theorem fold_keeps : ∀ (l : List Witness) (acc : Witness),
    (∀ p ∈ acc.premises, p ∈ (l.foldl Witness.join acc).premises) ∧
      ∀ x ∈ acc.lowerBy, x ∈ (l.foldl Witness.join acc).lowerBy
  | [], _ => ⟨fun _ h => h, fun _ h => h⟩
  | b :: l, acc => by
    obtain ⟨h1, h2, -, -⟩ := join_keeps acc b
    obtain ⟨k1, k2⟩ := fold_keeps l (acc.join b)
    exact ⟨fun p hp => k1 p (h1 p hp), fun x hx => k2 x (h2 x hx)⟩

private theorem fold_has : ∀ (l : List Witness) (acc : Witness) {b : Witness}, b ∈ l →
    (∀ p ∈ b.premises, p ∈ (l.foldl Witness.join acc).premises) ∧
      ∀ x ∈ b.lowerBy, x ∈ (l.foldl Witness.join acc).lowerBy
  | [], _, _, hb => absurd hb List.not_mem_nil
  | a :: l, acc, b, hb => by
    rcases List.mem_cons.mp hb with rfl | hb
    · obtain ⟨-, -, h3, h4⟩ := join_keeps acc b
      obtain ⟨k1, k2⟩ := fold_keeps l (acc.join b)
      exact ⟨fun p hp => k1 p (h3 p hp), fun x hx => k2 x (h4 x hx)⟩
    · exact fold_has l (acc.join a) hb

private theorem except_bind_ok {ε α β : Type} {m : Except ε α} {f : α → Except ε β} {b : β}
    (h : (m >>= f) = .ok b) : ∃ a, m = .ok a ∧ f a = .ok b := by
  cases m with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

private theorem elim_ok {ε α β : Type} {o : Option α} {e : ε} {f : α → β} {y : β}
    (h : o.elim (throw e) (fun a => pure (f a)) = (.ok y : Except ε β)) : ∃ a, o = some a ∧ f a = y := by
  cases o with
  | none => cases h
  | some a => exact ⟨a, rfl, Except.ok.inj h⟩

private theorem backs_of {c : Cert} {g : GOp} {rows : List Generated.Reading} {r : Generated.Reading}
    (hr : r ∈ rows) (ha : readingAttained c g r = true) : Backs c g (Witness.of c g rows) r := by
  refine ⟨ha, fun p hp => ?_, fun l hl => ?_⟩
  · cases hs : g.shows p
    · exact .inr (List.mem_filter.mpr ⟨List.mem_flatMap.mpr ⟨r, hr, hp⟩, by simp [hs]⟩)
    · exact .inl rfl
  · exact List.mem_filterMap.mpr ⟨r, hr, hl⟩

/-- Every direct route of an accepted reading is known and has, in each variant, an attained passthrough row of its
    role at the result slot, a witness within the returned premises and lower claims. -/
theorem directWitness_sound {c : Cert} {rt : Routing} {direction : String} {slot : Option Nat} {taken : List Expr}
    {w : Witness} (h : directWitness c rt direction slot taken = .ok w) {role : Role Nat}
    (hr : role ∈ taken.flatMap (directRoutes rt [])) {v : String} (hv : v ∈ variants rt.g) :
    ∃ x ∈ readingRows rt.g (claimRows rt.g direction "passthrough") v slot,
      role.known = true ∧ ({ role with slot } : Role Nat).same x.2 = true ∧ Backs c rt.g w x.1 := by
  have hne : (taken.flatMap (directRoutes rt [])).isEmpty = false := by
    cases hl : taken.flatMap (directRoutes rt []) with
    | nil => rw [hl] at hr; exact absurd hr List.not_mem_nil
    | cons _ _ => rfl
  have hvs : (variants rt.g).isEmpty = false := by
    cases hl : variants rt.g with
    | nil => rw [hl] at hv; exact absurd hv List.not_mem_nil
    | cons _ _ => rfl
  simp only [directWitness, hne, hvs, Bool.false_eq_true, ite_false] at h
  obtain ⟨used, hu, hw⟩ := except_bind_ok h
  cases hw
  obtain ⟨b, hb, hsub⟩ := except_flatMapM_ok hu v hv
  obtain ⟨y, hy, hfy⟩ := except_mapM_ok hb role hr
  obtain ⟨x, hf, rfl⟩ := elim_ok hfy
  have hp := List.find?_some hf
  simp only [Bool.and_eq_true] at hp
  obtain ⟨hk, s, hs, hsame⟩ := Role.among_iff.mp hp.1
  rw [List.mem_singleton] at hs
  subst hs
  exact ⟨x, List.mem_of_find?_eq_some hf, by simpa [Role.known] using hk, hsame, backs_of (hsub _ hy) hp.2⟩

/-- Each role a reading of `claim` lists at this use (but one reading an absent change, and one a lower replay skips)
    has, in each variant, an attained row of the same role, a witness within the returned premises and lower claims. -/
theorem attainedAt_sound {c : Cert} {g : GOp} {direction claim : String} {slot : Option Nat} {unchanged : List Nat}
    {skip : List (Role Nat)} {w : Witness} (h : attainedAt c g direction claim slot unchanged skip = some w)
    {v : String} (hv : v ∈ variants g)
    {x : Generated.Reading × Role Nat}
    (hx : x ∈ readingRows g ((claimRows g direction claim).filter (!readsChange g unchanged ·)) v slot)
    (hs : skip.contains x.2 = false) :
    ∃ y ∈ readingRows g ((claimRows g direction claim).filter (!readsChange g unchanged ·)) v slot,
      y.2.same x.2 = true ∧ Backs c g w y.1 := by
  have hne : ((claimRows g direction claim).filter (!readsChange g unchanged ·)).isEmpty = false := by
    cases hl : (claimRows g direction claim).filter (!readsChange g unchanged ·) with
    | nil => rw [hl] at hx; simp [readingRows] at hx
    | cons _ _ => rfl
  unfold attainedAt at h
  obtain ⟨⟨rows, gaps⟩, ha, h⟩ := opt_bind_some h
  obtain ⟨_, hg, h⟩ := opt_bind_some h
  obtain ⟨_, _, h⟩ := opt_bind_some h
  cases h
  have hg' : gaps.all skip.contains = true := by
    by_contra hn
    simp [hn, guard, failure] at hg
  unfold attainment at ha
  obtain ⟨_, _, ha⟩ := opt_bind_some ha
  simp only [hne, Bool.false_and, Bool.false_eq_true, ite_false] at ha
  obtain ⟨per, hper, ha⟩ := opt_bind_some ha
  obtain ⟨_, _, ha⟩ := opt_bind_some ha
  simp only [pure, Option.some.injEq, Prod.mk.injEq] at ha
  obtain ⟨rfl, rfl⟩ := ha
  obtain ⟨pv, hpv, hfv⟩ := option_mapM_some hper v hv
  obtain ⟨_, _, hfv⟩ := opt_bind_some hfv
  simp only [pure, Option.some.injEq] at hfv
  subst hfv
  have hxr : x.2 ∈ (readingRows g ((claimRows g direction claim).filter (!readsChange g unchanged ·)) v slot).map
      (·.2) := List.mem_map_of_mem hx
  by_cases hany : ((readingRows g ((claimRows g direction claim).filter (!readsChange g unchanged ·)) v slot).filter
      (readingAttained c g ·.1)).any (·.2 == x.2) = true
  · obtain ⟨z, hz, hzx⟩ := List.any_eq_true.mp hany
    cases hf : ((readingRows g ((claimRows g direction claim).filter (!readsChange g unchanged ·)) v slot).filter
        (readingAttained c g ·.1)).find? (·.2 == x.2) with
    | none => exact absurd hzx (by simpa using List.find?_eq_none.mp hf z hz)
    | some y =>
      have hyr := List.mem_of_find?_eq_some hf
      have hyx : y.2.same x.2 = true := by
        have := List.find?_some hf
        exact this
      obtain ⟨hyin, hya⟩ := List.mem_filter.mp hyr
      have hsk : skip.contains y.2 = false := by
        by_contra hn
        obtain ⟨k, hk, hyk⟩ := List.contains_iff_exists_mem_beq.mp (by simpa using hn)
        have : skip.contains x.2 = true :=
          List.contains_iff_exists_mem_beq.mpr ⟨k, hk, Role.same_trans (Role.same_symm hyx) hyk⟩
        rw [hs] at this
        cases this
      have hy : y ∈ per.flatMap (·.1) :=
        List.mem_flatMap.mpr ⟨_, hpv, List.mem_filterMap.mpr ⟨x.2, hxr, hf⟩⟩
      exact ⟨y, hyin, hyx, backs_of (List.mem_map_of_mem (List.mem_filter.mpr ⟨hy, by simp [hsk]⟩)) hya⟩
  · have hgap : x.2 ∈ per.flatMap (·.2) :=
      List.mem_flatMap.mpr ⟨_, hpv, List.mem_filter.mpr ⟨hxr, by simpa using hany⟩⟩
    have := List.all_eq_true.mp hg' _ hgap
    rw [hs] at this
    cases this

/-- An accepted reading (`witnesses`) has a lower-bound row for every term it needs: each direct route is known and has
    an attained passthrough row of its role and slot in each variant, and each role every claim read lists at this use
    (but those reading an absent change and those `skip`ped) has an attained row of the same role in each variant; each
    such row's premises are shown at the op or returned, and its lower claim returned. -/
theorem witnesses_sound {c : Cert} {rt : Routing} {direction : String} {taken : List Expr} {used : List String}
    {slot : Option Nat} {skip : List (Role Nat)} {w : Witness}
    (h : witnesses c rt direction taken used slot skip = some w) :
    (∀ role ∈ taken.flatMap (directRoutes rt []), ∀ v ∈ variants rt.g,
      ∃ x ∈ readingRows rt.g (claimRows rt.g direction "passthrough") v slot,
        role.known = true ∧ ({ role with slot } : Role Nat).same x.2 = true ∧ Backs c rt.g w x.1) ∧
    ∀ claim ∈ used, ∀ v ∈ variants rt.g,
      ∀ x ∈ readingRows rt.g ((claimRows rt.g direction claim).filter (!readsChange rt.g rt.unchanged ·)) v slot,
        skip.contains x.2 = false →
        ∃ y ∈ readingRows rt.g ((claimRows rt.g direction claim).filter (!readsChange rt.g rt.unchanged ·)) v slot,
          y.2.same x.2 = true ∧ Backs c rt.g w y.1 := by
  unfold witnesses at h
  obtain ⟨d, hd, h⟩ := opt_bind_some h
  obtain ⟨ws, hws, h⟩ := opt_bind_some h
  cases h
  refine ⟨fun role hr v hv => ?_, fun claim hc v hv x hx hs => ?_⟩
  · obtain ⟨x, hx, hk, hsame, hb⟩ := directWitness_sound (toOption_ok hd) hr hv
    obtain ⟨h1, h2, -, -⟩ := join_keeps d {}
    obtain ⟨k1, k2⟩ := fold_keeps ws (d.join {})
    exact ⟨x, hx, hk, hsame, hb.mono (fun p hp => k1 p (h1 p hp)) (fun l hl => k2 l (h2 l hl))⟩
  · obtain ⟨wc, hwc, hat⟩ := option_mapM_some hws claim (List.mem_eraseDups.mpr hc)
    obtain ⟨y, hy, hyx, hb⟩ := attainedAt_sound hat hv hx hs
    obtain ⟨k1, k2⟩ := fold_has ws (d.join {}) hwc
    exact ⟨y, hy, hyx, hb.mono k1 k2⟩

end Cert

end TensorEngine.Core
