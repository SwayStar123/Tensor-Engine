/- A certificate's rule replay (`Core/Cert.lean`) is the rule model's symbolic value: substituting a point `x` of the
   LP's unknowns into each replayed term gives the term the rule model computes on the substituted inputs.

   `Exp.subst axis x` drops every unknown key `$i` and adds its coefficient times `x i` to the `axis` coordinate; it is
   linear (`subst_add`, `subst_sub`, `subst_smul`, `subst_one`). `eval_subst` is the commuting lemma (terms, requires
   and emits substituted, errors kept) on the fragment `Expr.substFrag`, for an environment whose reads the
   substitution leaves alone hold no unknown (`Env.Fixed`). `Expr.linear` also admits comparisons of untainted values;
   those are not covered here.

   Covered: input, change, var, item, each, attr, unit, none, sum, sub, scale, times, cat, orElse, claim, term, ite,
   case, need, letE, ref, require, fail, regime, emit, deviation, acting, actingClaim, seq; conditions absent, flag,
   strIn, deviatingAlong, onCopies, fixedSums, not, and, or.
   Outside the fragment: maxOf, prune, effectiveCount, saturate, updateGains, sumGains, propagationGain; condition le.
   For result-position saturations `pairedTerms_min` proves the separate pointwise comparison law; `eval_min_iff`
   characterizes when substituting into the symbolic comparison would give the same result. -/
import TensorEngine.Core.Linear
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Rules

namespace Exp

/-- The unknown a key names: `$i` read as `Core/CertData.lean`'s `termRow` reads it. Any other key, `$`-prefixed or not,
    is an ordinary key (which `termRow` refuses unless it is the axis). -/
def unknownKey (k : String) : Option Nat :=
  match k.toList with
  | '$' :: ds => parseNatChars ds
  | _ => none

/-- The unknown `$i` as an exponent. -/
def var (i : Nat) : Exp := [("$" ++ toString i, 1)]

section Lin

variable {R : Type} [Field R]

/-- The value `x` gives key `k` (0 for an ordinary key). -/
def keyValue (x : Nat → R) (k : String) : R := ((unknownKey k).map x).getD 0

/-- The unknowns' part of `e` at `x`: the sum over its unknown keys `$i` of coefficient times `x i`. -/
def lin (x : Nat → R) (e : Exp) : R := ∑ k ∈ e.axes.toFinset, keyValue x k * (e.get k : R)

end Lin

/-- `e` at the point `x`: its unknown keys removed, `lin x e` added to the `axis` coordinate. -/
def subst (axis : String) (x : Nat → Rat) (e : Exp) : Exp :=
  build (e.axes ++ [axis]) fun k => (if (unknownKey k).isSome then 0 else e.get k) + if k = axis then lin x e else 0

/-- The canonical form `build` produces: keys strictly increasing, no zero coefficient. -/
def Canon (e : Exp) : Prop := e.Pairwise (fun p q => p.1 < q.1) ∧ ∀ p ∈ e, p.2 ≠ 0

/-- A canonical vector without unknowns: what the substitution leaves alone (`subst_plain`). -/
def Plain (e : Exp) : Prop := Canon e ∧ ∀ k, (unknownKey k).isSome → e.get k = 0

variable (axis : String) (x : Nat → Rat)
variable {R : Type} [Field R]

theorem nodup_eraseDups : ∀ l : List String, l.eraseDups.Nodup
  | [] => List.nodup_nil
  | a :: as => by
    rw [List.eraseDups_cons]
    refine List.nodup_cons.2 ⟨fun h => ?_, nodup_eraseDups _⟩
    simpa using List.mem_eraseDups.1 h
termination_by l => l.length
decreasing_by exact Nat.lt_add_one_of_le (List.length_filter_le _ _)

theorem canon_build (L : List String) (f : String → Rat) : Canon (build L f) := by
  have hs : (sortAxes L).Pairwise (· < ·) := by
    have hn : (sortAxes L).Nodup := (perm_isort _).nodup_iff.2 (nodup_eraseDups L)
    exact ((sorted_isort _).and hn).imp fun h => lt_of_le_of_ne h.1 h.2
  refine ⟨hs.filterMap _ fun a b hab p hp q hq => ?_, fun p hp => ?_⟩
  · split at hp <;> split at hq <;> cases hp <;> cases hq
    exact hab
  · obtain ⟨a, _, ha⟩ := List.mem_filterMap.1 hp
    split at ha
    · cases ha
    · rename_i h0
      cases ha
      simpa using h0

theorem get_eq_zero_of_forall {e : Exp} {k : String} (h : ∀ p ∈ e, p.1 ≠ k) : get e k = 0 :=
  get_eq_zero_of_not_mem e k fun hk => by
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hk
    exact h p hp rfl

/-- Canonical vectors with the same coordinates are equal. -/
theorem eq_of_canon : ∀ {e g : Exp}, Canon e → Canon g → (∀ k, get e k = get g k) → e = g
  | [], [], _, _, _ => rfl
  | [], q :: _, _, hg, h => absurd (by simpa [get_nil, get_cons] using (h q.1).symm) (hg.2 q (by simp))
  | p :: _, [], he, _, h => absurd (by simpa [get_nil, get_cons] using h p.1) (he.2 p (by simp))
  | p :: es, q :: gs, he, hg, h => by
    have hes := List.pairwise_cons.1 he.1
    have hgs := List.pairwise_cons.1 hg.1
    have below_e : ∀ k, k ≤ p.1 → get es k = 0 := fun k hk =>
      get_eq_zero_of_forall fun r hr hrk => absurd (hes.1 r hr) (not_lt.2 (hrk.trans_le hk))
    have below_g : ∀ k, k ≤ q.1 → get gs k = 0 := fun k hk =>
      get_eq_zero_of_forall fun r hr hrk => absurd (hgs.1 r hr) (not_lt.2 (hrk.trans_le hk))
    have hp := h p.1
    have hq := h q.1
    simp only [get_cons, ite_true] at hp hq
    rcases lt_trichotomy p.1 q.1 with hlt | heq | hgt
    · rw [ite_eq_right (ne_of_gt hlt), below_g _ hlt.le] at hp
      exact absurd hp (he.2 p (by simp))
    · have h2 : p.2 = q.2 := hp.trans (ite_eq_left heq.symm)
      have hrest : es = gs := eq_of_canon ⟨hes.2, fun r hr => he.2 r (by simp [hr])⟩
        ⟨hgs.2, fun r hr => hg.2 r (by simp [hr])⟩ fun k => by
          by_cases hk : k = p.1
          · rw [below_e k hk.le, below_g k (by rw [hk, heq])]
          · have := h k
            have hk' : q.1 ≠ k := heq ▸ Ne.symm hk
            simpa only [get_cons, ite_eq_right (Ne.symm hk), ite_eq_right hk'] using this
      rw [Prod.ext heq h2, hrest]
    · rw [ite_eq_right (ne_of_gt hgt), below_e _ hgt.le] at hq
      exact absurd hq.symm (hg.2 q (by simp))

/-- `lin` sums over any set of keys outside which `e` is zero. -/
theorem lin_eq (y : Nat → R) (e : Exp) (S : Finset String) (h : ∀ k, k ∉ S → e.get k = 0) :
    lin y e = ∑ k ∈ S, keyValue y k * (e.get k : R) := by
  unfold lin
  rw [Finset.sum_subset (Finset.subset_union_left (s₂ := S)), ← Finset.sum_subset Finset.subset_union_right]
  · intro k _ hk
    rw [h k hk, Rat.cast_zero, mul_zero]
  · intro k _ hk
    rw [get_eq_zero_of_not_mem e k (by simpa using hk), Rat.cast_zero, mul_zero]

theorem lin_add [CharZero R] (y : Nat → R) (e g : Exp) : lin y (add e g) = lin y e + lin y g := by
  let S := (e.axes ++ g.axes).toFinset
  have he : ∀ k, k ∉ S → e.get k = 0 := fun k hk => get_eq_zero_of_not_mem e k (by simp_all [S])
  have hg : ∀ k, k ∉ S → g.get k = 0 := fun k hk => get_eq_zero_of_not_mem g k (by simp_all [S])
  rw [lin_eq y (add e g) S (fun k hk => by simp [he k hk, hg k hk]), lin_eq y e S he, lin_eq y g S hg,
    ← Finset.sum_add_distrib]
  simp [mul_add]

theorem lin_sub [CharZero R] (y : Nat → R) (e g : Exp) : lin y (sub e g) = lin y e - lin y g := by
  let S := (e.axes ++ g.axes).toFinset
  have he : ∀ k, k ∉ S → e.get k = 0 := fun k hk => get_eq_zero_of_not_mem e k (by simp_all [S])
  have hg : ∀ k, k ∉ S → g.get k = 0 := fun k hk => get_eq_zero_of_not_mem g k (by simp_all [S])
  rw [lin_eq y (sub e g) S (fun k hk => by simp [he k hk, hg k hk]), lin_eq y e S he, lin_eq y g S hg,
    ← Finset.sum_sub_distrib]
  simp [mul_sub]

theorem lin_smul [CharZero R] (y : Nat → R) (q : Rat) (e : Exp) : lin y (smul q e) = q * lin y e := by
  have he : ∀ k, k ∉ e.axes.toFinset → e.get k = 0 := fun k hk => get_eq_zero_of_not_mem e k (by simpa using hk)
  rw [lin_eq y (smul q e) _ (fun k hk => by simp [he k hk]), lin, Finset.mul_sum]
  simp only [get_smul, Rat.cast_mul]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem lin_one (y : Nat → R) : lin y one = 0 := rfl

theorem foldl_digits (n a : Nat) :
    (Nat.toDigits 10 n).foldl (fun acc c => acc.bind fun n =>
      if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some a) =
      some (a * 10 ^ (Nat.toDigits 10 n).length + n) := by
  induction n using Nat.strong_induction_on generalizing a with
  | _ n ih =>
    have hd : ∀ d b : Nat, d < 10 → [Nat.digitChar d].foldl (fun acc c => acc.bind fun n =>
        if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some b) = some (10 * b + d) := by
      intro d b hd
      match d, hd with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ | 8, _ | 9, _ => simp [Nat.digitChar]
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

theorem unknownKey_var (i : Nat) : unknownKey ("$" ++ toString i) = some i := by
  have h : ("$" ++ toString i).toList = '$' :: Nat.toDigits 10 i := by
    simp [Nat.toString_eq_repr, Nat.repr]
  unfold unknownKey
  rw [h]
  obtain ⟨c, cs, hc⟩ := List.exists_cons_of_ne_nil (Nat.toDigits_ne_nil (b := 10) (n := i))
  simp only [parseNatChars, hc]
  rw [← hc, foldl_digits]
  simp

theorem lin_var (y : Nat → R) (i : Nat) : lin y (var i) = y i := by
  have h := unknownKey_var i
  simp only [Nat.toString_eq_repr] at h
  simp [lin, var, axes, get, keyValue, h]

theorem get_subst (e : Exp) (k : String) :
    get (subst axis x e) k = (if (unknownKey k).isSome then 0 else e.get k) + if k = axis then lin x e else 0 := by
  unfold subst
  rw [get_build]
  split_ifs with h1 h2 h3 <;> simp_all [get_eq_zero_of_not_mem e k]

theorem canon_subst (e : Exp) : Canon (subst axis x e) := canon_build _ _

theorem subst_add (e g : Exp) : subst axis x (add e g) = add (subst axis x e) (subst axis x g) :=
  eq_of_canon (canon_subst axis x _) (canon_build _ _) fun k => by
    simp only [get_add, get_subst, lin_add]
    split_ifs <;> ring

theorem subst_sub (e g : Exp) : subst axis x (sub e g) = sub (subst axis x e) (subst axis x g) :=
  eq_of_canon (canon_subst axis x _) (canon_build _ _) fun k => by
    simp only [get_sub, get_subst, lin_sub]
    split_ifs <;> ring

theorem subst_smul (q : Rat) (e : Exp) : subst axis x (smul q e) = smul q (subst axis x e) :=
  eq_of_canon (canon_subst axis x _) (canon_build _ _) fun k => by
    simp only [get_smul, get_subst, lin_smul, Rat.cast_id]
    split_ifs <;> ring

theorem subst_one : subst axis x one = one :=
  eq_of_canon (canon_subst axis x _) ⟨List.Pairwise.nil, by simp [one]⟩ fun k => by
    simp only [get_subst, lin_one, get_one]
    split_ifs <;> simp

theorem subst_plain {e : Exp} (h : Plain e) : subst axis x e = e := by
  have hlin : lin x e = 0 := Finset.sum_eq_zero fun k _ => by
    unfold keyValue
    cases hk : unknownKey k with
    | none => simp
    | some i => simp [h.2 k (by simp [hk])]
  refine eq_of_canon (canon_subst axis x e) h.1 fun k => ?_
  rw [get_subst, hlin]
  by_cases hk : (unknownKey k).isSome
  · simp [hk, h.2 k hk]
  · simp [hk]

end Exp

/-! ### Effects, environments and the commuting relation -/

/-- The effects with every term at the point `x`. -/
def Effects.subst (axis : String) (x : Nat → Rat) (s : Effects) : Effects where
  requires := s.requires.map fun r => (r.1.subst axis x, r.2.subst axis x)
  emits := s.emits.map fun c => (c.1, c.2.subst axis x)

/-- `env` at the point `x`: every value that may hold an unknown substituted. -/
def Env.subst (axis : String) (x : Nat → Rat) (env : Env) : Env :=
  { env with
    xs := env.xs.map (Exp.subst axis x)
    dxs := env.dxs.map (Option.map (Exp.subst axis x))
    g := env.g.map (Exp.subst axis x)
    p := env.p.map fun p => ⟨p.sigma.map (Exp.subst axis x), p.mu.map (Exp.subst axis x),
      p.grown.map (Exp.subst axis x)⟩
    ctx := { env.ctx with
      factor := env.ctx.factor.map (Exp.subst axis x)
      exact := env.ctx.exact.map (Exp.subst axis x)
      deviations := env.ctx.deviations.map (Option.map (Option.map (Exp.subst axis x))) }
    bound := env.bound.map fun b => (b.1, b.2.map (Exp.subst axis x)) }

/-- The reads of `env` the substitution leaves alone hold no unknown: the op's attributes, input and feature sizes and
    the terms of the variables that are not unknowns. -/
structure Env.Fixed (env : Env) : Prop where
  attr : ∀ a, ∀ t ∈ env.attr a, t.Plain
  sizes : ∀ t ∈ env.op.inputSizes, t.Plain
  features : ∀ o ∈ env.op.inFeatures, ∀ t ∈ o, t.Plain
  copies : ∀ o ∈ env.op.broadcastCopies, ∀ t ∈ o, t.Plain
  var : ∀ v : Var, v.unknown = false → ∀ s ts s', (env.var v).run s = .ok (ts, s') → ∀ t ∈ ts, t.Plain

/-- `m'` is `m` at the point `x`: run from the substituted effects, it gives `m`'s value mapped by `f` and its
    effects substituted (or `m`'s error). -/
def Commutes {α β : Type} (axis : String) (x : Nat → Rat) (f : α → β) (m : RuleM α) (m' : RuleM β) : Prop :=
  ∀ s, m'.run (s.subst axis x) = (fun p => (f p.1, p.2.subst axis x)) <$> m.run s

/-- `m` neither reads nor writes the effects. -/
def Lifted {α : Type} (m : RuleM α) : Prop := ∃ r : Except String α, ∀ s, m.run s = (fun a => (a, s)) <$> r

section Commutes

variable {axis : String} {x : Nat → Rat} {α β γ δ : Type}

theorem Commutes.pure {f : α → β} (a : α) : Commutes axis x f (Pure.pure a) (Pure.pure (f a)) := fun _ => rfl

theorem Commutes.pure_eq {f : α → β} {a : α} {b : β} (h : b = f a) :
    Commutes axis x f (Pure.pure a) (Pure.pure b) := h ▸ Commutes.pure a

theorem Commutes.throw {f : α → β} (e : String) : Commutes axis x f (MonadExcept.throw e) (MonadExcept.throw e) :=
  fun _ => rfl

theorem Commutes.bind {f : α → β} {g : γ → δ} {m : RuleM α} {m' : RuleM β} {k : α → RuleM γ}
    {k' : β → RuleM δ} (hm : Commutes axis x f m m') (hk : ∀ a, Commutes axis x g (k a) (k' (f a))) :
    Commutes axis x g (m >>= k) (m' >>= k') := by
  intro s
  rw [StateT.run_bind, StateT.run_bind, hm s]
  generalize m.run s = r
  rcases r with e | ⟨a, s'⟩
  · rfl
  · exact hk a s'

theorem Commutes.ite {f : α → β} {c : Prop} {_ : Decidable c} {a b : RuleM α} {a' b' : RuleM β}
    (ha : Commutes axis x f a a') (hb : Commutes axis x f b b') :
    Commutes axis x f (if c then a else b) (if c then a' else b') := by
  split
  · exact ha
  · exact hb

@[simp] private theorem throw_bind (e : String) (k : α → RuleM β) :
    (MonadExcept.throw e >>= k : RuleM β) = MonadExcept.throw e := rfl

theorem Lifted.pure (a : α) : Lifted (Pure.pure a : RuleM α) := ⟨.ok a, fun _ => rfl⟩

theorem Lifted.throw (e : String) : Lifted (MonadExcept.throw e : RuleM α) := ⟨.error e, fun _ => rfl⟩

theorem Lifted.bind {m : RuleM α} {k : α → RuleM β} (hm : Lifted m) (hk : ∀ a, Lifted (k a)) :
    Lifted (m >>= k) := by
  obtain ⟨r, hr⟩ := hm
  choose rk hrk using hk
  refine ⟨r >>= rk, fun s => ?_⟩
  rw [StateT.run_bind, hr s]
  rcases r with e | a
  · rfl
  · exact hrk a s

theorem Lifted.need (o : Option α) (w : String) : Lifted (need o w) := by
  cases o
  · exact Lifted.throw _
  · exact Lifted.pure _

theorem Commutes.of_lifted {m : RuleM α} {f : α → α} (hm : Lifted m)
    (hf : ∀ s a s', m.run s = .ok (a, s') → f a = a) : Commutes axis x f m m := by
  obtain ⟨r, hr⟩ := hm
  intro s
  rw [hr, hr]
  rcases r with e | a
  · rfl
  · show Except.ok (a, _) = Except.ok (f a, _)
    rw [hf s a s (hr s)]

theorem Commutes.lifted {m : RuleM α} (hm : Lifted m) : Commutes axis x id m m :=
  Commutes.of_lifted hm fun _ _ _ _ => rfl

theorem Commutes.need {f : α → β} (o : Option α) (w : String) :
    Commutes axis x f (Rules.need o w) (Rules.need (o.map f) w) := by
  cases o
  · exact Commutes.throw _
  · exact Commutes.pure _

theorem Commutes.nth {f : α → β} (l : List α) (i : Nat) (w : String) :
    Commutes axis x f (Rules.nth l i w) (Rules.nth (l.map f) i w) := by
  unfold Rules.nth
  rw [List.getElem?_map]
  exact Commutes.need _ _

theorem Commutes.foldlM {ε : Type} {f : α → β} {k : α → ε → RuleM α} {k' : β → ε → RuleM β}
    (hk : ∀ acc c, Commutes axis x f (k acc c) (k' (f acc) c)) :
    ∀ (l : List ε) (acc : α), Commutes axis x f (l.foldlM k acc) (l.foldlM k' (f acc))
  | [], acc => Commutes.pure acc
  | c :: l, acc => Commutes.bind (hk acc c) fun a => Commutes.foldlM hk l a

theorem map_subst_plain {ts : List Exp} (h : ∀ t ∈ ts, t.Plain) : ts.map (Exp.subst axis x) = ts := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.map_cons, Exp.subst_plain axis x h.1, ih h.2]

theorem toList_map_subst (o : Option Exp) :
    (o.map (Exp.subst axis x)).toList = o.toList.map (Exp.subst axis x) := by
  cases o <;> rfl

theorem Commutes.requireLe (e b : Exp) :
    Commutes axis x id (Rules.requireLe e b) (Rules.requireLe (e.subst axis x) (b.subst axis x)) := by
  intro s
  simp [Rules.requireLe, Effects.subst]

theorem Commutes.emit (c : String) (e : Exp) :
    Commutes axis x id (Rules.emit c e) (Rules.emit c (e.subst axis x)) := by
  intro s
  simp [Rules.emit, Effects.subst]

theorem Commutes.emitAll (c : String) :
    ∀ ts : List Exp, Commutes axis x id (Rules.emitAll c ts) (Rules.emitAll c (ts.map (Exp.subst axis x)))
  | [] => Commutes.pure ()
  | t :: ts => Commutes.bind (Commutes.emit c t) fun _ => Commutes.emitAll c ts

theorem Commutes.requireAll (b : Exp) :
    ∀ ts : List Exp, Commutes axis x id (Rules.requireAll b ts)
      (Rules.requireAll (b.subst axis x) (ts.map (Exp.subst axis x)))
  | [] => Commutes.pure ()
  | t :: ts => Commutes.bind (Commutes.requireLe t b) fun _ => Commutes.requireAll b ts

theorem Commutes.oneTerm (ts : List Exp) :
    Commutes axis x (Exp.subst axis x) (Rules.oneTerm ts) (Rules.oneTerm (ts.map (Exp.subst axis x))) := by
  rcases ts with _ | ⟨t, _ | ⟨u, r⟩⟩
  · exact Commutes.throw _
  · exact Commutes.pure _
  · simp only [Rules.oneTerm, List.map_cons, List.length_cons, List.length_map]
    exact Commutes.throw _

theorem Commutes.route (dest : Option String) (ts : List Exp) :
    Commutes axis x (List.map (Exp.subst axis x)) (Rules.route dest ts)
      (Rules.route dest (ts.map (Exp.subst axis x))) := by
  cases dest
  · exact Commutes.pure _
  · exact Commutes.bind (Commutes.emitAll _ ts) fun _ => Commutes.pure _

theorem Commutes.lift {f : α → β} (r : Except String α) :
    Commutes axis x f (StateT.lift r) (StateT.lift (f <$> r)) := by
  intro s
  cases r <;> rfl

end Commutes

/-! ### What the rule model reads -/

/-- Every step is a `pure`, a `throw`, a `need`, a bind or a branch: the effects are untouched. -/
macro "lifted" : tactic => `(tactic| repeat' first
  | exact Lifted.pure _ | exact Lifted.throw _ | exact Lifted.need _ _
  | refine Lifted.bind ?_ fun _ => ?_ | split)

section Reads

variable {axis : String} {x : Nat → Rat}

theorem Env.subst_op (env : Env) : (env.subst axis x).op = env.op := rfl

theorem Env.var_congr {env env' : Env} (hop : env'.op = env.op) (ha : env'.ctx.assumptions = env.ctx.assumptions)
    {v : Var} (hv : v.unknown = false) : env'.var v = env.var v := by
  cases v <;> simp only [Var.unknown, Bool.true_eq_false] at hv <;> simp only [Env.var, hop, ha]

theorem Env.attr_congr {env env' : Env} (hop : env'.op = env.op) (a : Attr) : env'.attr a = env.attr a := by
  cases a <;> simp only [Env.attr, hop]

theorem Env.str_subst (env : Env) (s : Str) : (env.subst axis x).str s = env.str s := by
  rcases s with v | _
  · cases v <;> rfl
  · rfl

theorem Env.flag_subst (env : Env) (f : Flag) : (env.subst axis x).flag f = env.flag f := by
  cases f <;> simp [Env.flag, Env.subst]

theorem Env.Fixed.congr {env env' : Env} (h : env.Fixed) (hop : env'.op = env.op)
    (ha : env'.ctx.assumptions = env.ctx.assumptions) : env'.Fixed where
  attr a := Env.attr_congr hop a ▸ h.attr a
  sizes := hop ▸ h.sizes
  features := hop ▸ h.features
  copies := hop ▸ h.copies
  var v hv := Env.var_congr hop ha hv ▸ h.var v hv

theorem Env.lifted_str (env : Env) (s : Str) : Lifted (env.str s) := by
  rcases s with v | _
  · cases v <;> simp only [Env.str, structureOf, Env.currentItem] <;> lifted
  · exact Lifted.pure _

theorem Env.lifted_var (env : Env) {v : Var} (hv : v.unknown = false) : Lifted (env.var v) := by
  cases v <;> simp only [Var.unknown, Bool.true_eq_false] at hv <;>
    simp only [Env.var, nth, rankOf, broadcastMeanOf, acrossEffectiveCount, effectiveCount, dominantInputSize, maxOf,
      Claim.value] <;> lifted

theorem Env.var_commutes (env : Env) (hf : env.Fixed) (v : Var) :
    Commutes axis x (List.map (Exp.subst axis x)) (env.var v) ((env.subst axis x).var v) := by
  cases hv : v.unknown
  · rw [Env.var_congr (env := env) (env' := env.subst axis x) rfl rfl hv]
    exact Commutes.of_lifted (env.lifted_var hv) fun s ts s' h =>
      map_subst_plain (axis := axis) (x := x) (hf.var v hv s ts s' h)
  · cases v <;> simp only [Var.unknown, Bool.false_eq_true] at hv <;> simp only [Env.var]
    · exact Commutes.bind (Commutes.need _ _) fun p => Commutes.pure_eq (toList_map_subst _)
    · exact Commutes.bind (Commutes.need _ _) fun p => Commutes.pure_eq (toList_map_subst _)
    · exact Commutes.bind (Commutes.need _ _) fun p => Commutes.pure_eq (toList_map_subst _)
    · exact Commutes.bind (Commutes.need _ _) fun t => Commutes.pure _
    · exact Commutes.bind (Commutes.need _ _) fun t => Commutes.pure _

theorem Env.itemRead_commutes (env : Env) (hf : env.Fixed) (i : Nat) (r : ItemRead) :
    Commutes axis x (List.map (Exp.subst axis x)) (env.itemRead i r) ((env.subst axis x).itemRead i r) := by
  cases r <;> simp only [Env.itemRead]
  · exact Commutes.bind (Commutes.nth _ _ _) fun t => Commutes.pure _
  · exact Commutes.bind (Commutes.nth _ _ _) fun o => Commutes.pure_eq (toList_map_subst o)
  · have h := Commutes.nth (axis := axis) (x := x) (f := Exp.subst axis x) env.op.inputSizes i "inputs[i].size"
    rw [map_subst_plain hf.sizes] at h
    exact Commutes.bind h fun t => Commutes.pure _
  · have h := Commutes.nth (axis := axis) (x := x) (f := Option.map (Exp.subst axis x)) env.op.inFeatures i
      "inputs[i].dims[-1].size"
    have hfix : env.op.inFeatures.map (Option.map (Exp.subst axis x)) = env.op.inFeatures := by
      refine (List.map_congr_left fun o ho => ?_).trans (List.map_id _)
      cases o with
      | none => rfl
      | some t => exact congrArg some (Exp.subst_plain axis x (hf.features _ ho t rfl))
    rw [hfix] at h
    exact Commutes.bind h fun o => Commutes.pure_eq (toList_map_subst o)
  · simp only [throw_bind]
    repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
    refine Commutes.pure_eq ?_
    simp only [Env.subst]
    rcases ho : env.op.broadcastCopies[i]? with _ | _ | t
    · rfl
    · rfl
    · simp [Exp.subst_plain axis x (hf.copies _ (List.mem_of_getElem? ho) t rfl)]

theorem Env.copyDeviation_commutes (env : Env) (input : Nat) (a : String) :
    Commutes axis x (Option.map (List.map (Exp.subst axis x))) (env.copyDeviation input a)
      ((env.subst axis x).copyDeviation input a) := by
  simp only [Env.copyDeviation, throw_bind]
  repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
  all_goals exact Commutes.bind (Commutes.nth _ _ _) fun o => Commutes.pure_eq (by rcases o with _ | _ | t <;> rfl)

end Reads

/-! ### Claims and routes -/

section Claims

variable {axis : String} {x : Nat → Rat} {α β ε : Type}

theorem foldlM_except {f : α → β} {k : α → ε → Except String α} {k' : β → ε → Except String β}
    (hk : ∀ a c, k' (f a) c = f <$> k a c) : ∀ (l : List ε) (a : α), l.foldlM k' (f a) = f <$> l.foldlM k a
  | [], _ => rfl
  | c :: l, a => by
    rw [List.foldlM_cons, List.foldlM_cons, hk]
    rcases k a c with e | b
    · rfl
    · exact foldlM_except hk l b

theorem mapM_except {f : α → β} {g : ε → Except String α} {g' : ε → Except String β}
    (h : ∀ c, g' c = f <$> g c) : ∀ l : List ε, l.mapM g' = List.map f <$> l.mapM g
  | [] => rfl
  | c :: l => by
    rw [List.mapM_cons, List.mapM_cons, h c, mapM_except h l]
    rcases g c with e | a
    · rfl
    · rcases l.mapM g with e | as <;> rfl

theorem find?_subst (env : List (String × Exp)) (n : String) :
    (env.map fun b => (b.1, b.2.subst axis x)).find? (·.1 == n) =
      (env.find? (·.1 == n)).map fun b => (b.1, b.2.subst axis x) := by
  rw [List.find?_map]
  rfl

theorem termValue_subst (c : Claim) (env : List (String × Exp)) (term : List (String × Rat)) :
    c.termValue (env.map fun b => (b.1, b.2.subst axis x)) term = Exp.subst axis x <$> c.termValue env term := by
  unfold Claim.termValue
  conv_lhs => rw [← Exp.subst_one axis x]
  refine foldlM_except (fun m p => ?_) term Exp.one
  rcases p with ⟨n, q⟩
  simp only [find?_subst]
  by_cases hq : (q == 0) = true
  · simp only [hq, ite_true]
    rfl
  · simp only [hq, Bool.false_eq_true, ite_false]
    generalize env.find? (·.1 == n) = o
    rcases o with _ | ⟨_, v⟩
    · rfl
    · by_cases h1 : (q == 1) = true
      · simp only [Option.map_some, h1, ite_true]
        exact congrArg Pure.pure (Exp.subst_add axis x m v).symm
      · simp only [Option.map_some, h1, Bool.false_eq_true, ite_false]
        exact congrArg Pure.pure (by rw [Exp.subst_add, Exp.subst_smul])

theorem Commutes.exponent (c : Claim) (env : List (String × Exp)) :
    Commutes axis x (List.map (Exp.subst axis x)) (c.exponent env)
      (c.exponent (env.map fun b => (b.1, b.2.subst axis x))) := by
  unfold Claim.exponent
  rw [mapM_except (fun t => termValue_subst c env t) c.terms]
  exact Commutes.lift _

theorem filterMap_subst (φ : String × Option Exp → Option (String × Exp))
    (hφ : ∀ n v, φ (n, v) = v.map fun t => (n, t)) (inputs : List (String × Option Exp)) :
    (inputs.map fun b => (b.1, b.2.map (Exp.subst axis x))).filterMap φ =
      (inputs.filterMap φ).map fun b => (b.1, b.2.subst axis x) := by
  rw [List.filterMap_map, List.map_filterMap]
  refine List.filterMap_congr fun ⟨n, v⟩ _ => ?_
  cases v <;> simp [hφ]

theorem map_some_subst (h : String × Exp → String × Option Exp) (hh : ∀ n v, h (n, v) = (n, some v))
    (env : List (String × Exp)) :
    (env.map fun b => (b.1, b.2.subst axis x)).map h = (env.map h).map fun b => (b.1, b.2.map (Exp.subst axis x)) := by
  simp only [List.map_map]
  exact List.map_congr_left fun ⟨n, v⟩ _ => by simp [hh]

theorem Commutes.present (c : Claim) (inputs : List (String × Option Exp)) :
    Commutes axis x (List.map (Exp.subst axis x)) (c.present inputs)
      (c.present (inputs.map fun b => (b.1, b.2.map (Exp.subst axis x)))) := by
  simp only [Claim.present]
  rw [filterMap_subst _ fun _ _ => rfl]
  simp only [List.any_map]
  exact Commutes.exponent _ _

theorem combinations_subst (args : List (String × List Exp)) :
    combinations (args.map fun a => (a.1, a.2.map (Exp.subst axis x))) =
      (combinations args).map (List.map fun b => (b.1, b.2.subst axis x)) := by
  induction args with
  | nil => rfl
  | cons a rest ih =>
    rcases a with ⟨n, _ | ⟨t, ts⟩⟩
    · simpa [combinations] using ih
    · simp only [List.map_cons, combinations, ih, List.map_flatMap, List.map_map]
      rw [← List.map_cons, List.flatMap_map]
      rfl

theorem refuseNegated_subst (c : Claim) : ∀ args : List (String × List Exp),
    refuseNegated c (args.map fun a => (a.1, a.2.map (Exp.subst axis x))) = refuseNegated c args
  | [] => rfl
  | (_, []) :: rest | (_, [_]) :: rest => by simp [refuseNegated_subst c rest]
  | (_, _ :: _ :: _) :: rest => by simp [refuseNegated_subst c rest]

theorem Commutes.refuseNegated (c : Claim) : ∀ args : List (String × List Exp),
    Commutes axis x id (refuseNegated c args) (refuseNegated c args)
  | [] => Commutes.pure _
  | (_, []) :: rest | (_, [_]) :: rest => by simpa [Rules.refuseNegated] using Commutes.refuseNegated c rest
  | (_, _ :: _ :: _) :: rest => by
    simp only [Rules.refuseNegated]
    exact Commutes.ite (Commutes.throw _) (Commutes.refuseNegated c rest)

theorem Commutes.claimTerms (c : Claim) (args : List (String × List Exp)) (present : Bool) :
    Commutes axis x (List.map (Exp.subst axis x)) (claimTerms c args present)
      (claimTerms c (args.map fun a => (a.1, a.2.map (Exp.subst axis x))) present) := by
  unfold Rules.claimTerms
  rw [refuseNegated_subst, combinations_subst, List.foldlM_map]
  refine Commutes.bind (Commutes.refuseNegated c args) fun _ => ?_
  refine Commutes.foldlM (fun acc env => ?_) _ []
  dsimp only
  rw [map_some_subst _ fun _ _ => rfl]
  exact Commutes.ite (Commutes.bind (Commutes.present _ _) fun _ => Commutes.pure_eq (List.map_append ..).symm)
    (Commutes.bind (Commutes.exponent _ _) fun _ => Commutes.pure_eq (List.map_append ..).symm)

theorem Commutes.presentEach (c : Claim) (inputs : List (String × Option Exp)) :
    ∀ (i : Nat) (ts : List (List (String × Rat))),
      Commutes axis x (List.map fun p : Nat × List Exp => (p.1, p.2.map (Exp.subst axis x)))
        (presentEach c inputs i ts) (presentEach c (inputs.map fun b => (b.1, b.2.map (Exp.subst axis x))) i ts)
  | _, [] => Commutes.pure []
  | i, _ :: ts => Commutes.bind (Commutes.present _ _) fun _ =>
      Commutes.bind (Commutes.presentEach c inputs (i + 1) ts) fun _ => Commutes.pure _

theorem Commutes.claimComponents (c : Claim) (args : List (String × List Exp)) :
    Commutes axis x (List.map fun p : Nat × List Exp => (p.1, p.2.map (Exp.subst axis x))) (claimComponents c args)
      (claimComponents c (args.map fun a => (a.1, a.2.map (Exp.subst axis x)))) := by
  unfold Rules.claimComponents
  rw [refuseNegated_subst, combinations_subst, List.foldlM_map]
  refine Commutes.bind (Commutes.refuseNegated c args) fun _ => ?_
  refine Commutes.foldlM (fun acc env => ?_) _ []
  rw [map_some_subst _ fun _ _ => rfl]
  exact Commutes.bind (Commutes.presentEach _ _ _ _) fun _ => Commutes.pure_eq (List.map_append ..).symm

theorem Commutes.actOn (channel : String) (init grown : List Nat) (decorrelates : Bool)
    (components : List (Nat × List Exp)) :
    Commutes axis x (List.map (Exp.subst axis x)) (actOn channel init grown decorrelates components)
      (actOn channel init grown decorrelates (components.map fun p => (p.1, p.2.map (Exp.subst axis x)))) := by
  unfold Rules.actOn
  generalize actingRoutes channel decorrelates = r
  rcases r with ⟨toInit, toGrown⟩
  dsimp only
  rw [List.foldlM_map]
  refine Commutes.foldlM (fun out p => ?_) _ []
  rcases p with ⟨i, ts⟩
  exact Commutes.bind (Commutes.route _ ts) fun _ => Commutes.pure_eq (List.map_append ..).symm

end Claims

/-! ### The commuting lemma -/

section Main

variable {axis : String} {x : Nat → Rat}

mutual
/-- On the fragment, the rule model run on the substituted environment is its run on `env` at the point `x`. -/
theorem eval_commutes (env : Env) (hf : env.Fixed) : ∀ e : Expr, e.substFrag →
    Commutes axis x (List.map (Exp.subst axis x)) (eval env e) (eval (env.subst axis x) e)
  | .input i, _ => by
    simp only [eval]
    exact Commutes.bind (Commutes.nth _ _ _) fun _ => Commutes.pure _
  | .change i, _ => by
    simp only [eval]
    exact Commutes.bind (Commutes.nth _ _ _) fun o => Commutes.pure_eq (toList_map_subst o)
  | .var v, _ => by
    simp only [eval]
    exact env.var_commutes hf v
  | .item r none, _ => by
    simp only [eval]
    exact Commutes.bind (Commutes.lifted (Lifted.need _ _)) fun i => env.itemRead_commutes hf i r
  | .item r (some name), _ => by
    simp only [eval]
    rw [Env.subst_op]
    rcases List.findIdx? (· == name) env.op.slots with _ | i
    · exact Commutes.pure []
    · exact env.itemRead_commutes hf i r
  | .each first body, h => by
    simp only [eval]
    refine Commutes.foldlM (fun acc i => ?_) _ []
    exact Commutes.bind (eval_commutes { env with item := some i } (hf.congr rfl rfl) body h) fun _ =>
      Commutes.pure_eq (List.map_append ..).symm
  | .attr a, _ => by
    simp only [eval]
    rw [Env.attr_congr (env := env) (env' := env.subst axis x) rfl]
    exact Commutes.pure_eq (map_subst_plain (hf.attr a)).symm
  | .unit, _ => by
    simp only [eval]
    exact Commutes.pure_eq (by simp [Exp.subst_one])
  | .none, _ => by
    simp only [eval]
    exact Commutes.pure []
  | .sum a b, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf a h.1) fun xs => Commutes.bind (eval_commutes env hf b h.2) fun ys => ?_
    exact Commutes.pure_eq (by simp [List.map_flatMap, List.flatMap_map, Function.comp_def, Exp.subst_add])
  | .sub a b, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf a h.1) fun xs => Commutes.bind (eval_commutes env hf b h.2) fun ys => ?_
    refine Commutes.bind (Commutes.oneTerm ys) fun y => ?_
    exact Commutes.pure_eq (by simp [Exp.subst_sub])
  | .cat a b, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf a h.1) fun xs => Commutes.bind (eval_commutes env hf b h.2) fun ys => ?_
    exact Commutes.pure_eq (List.map_append ..).symm
  | .scale c name term e, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf e h) fun ts => ?_
    simp only [List.length_map, throw_bind, pure_bind]
    cases term <;> dsimp only
    · have hv : Lifted (c.value name) := by
        unfold Claim.value
        lifted
      refine Commutes.bind (Commutes.lifted hv) fun k => ?_
      repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
      all_goals exact Commutes.pure_eq (by simp [Function.comp_def, Exp.subst_smul])
    · repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
      all_goals exact Commutes.pure_eq (by simp [Function.comp_def, Exp.subst_smul])
  | .times e r, h => by
    simp only [Expr.substFrag] at h
    simp only [eval, Env.str_subst]
    refine Commutes.bind (eval_commutes env hf e h) fun ts => ?_
    refine Commutes.bind (Commutes.lifted (env.lifted_str r)) fun s => ?_
    refine Commutes.bind (Commutes.lifted (Lifted.need _ _)) fun k => ?_
    simp only [throw_bind]
    repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
    all_goals exact Commutes.pure_eq (by simp [Function.comp_def, Exp.subst_smul])
  | .term e i count, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf e h) fun ts => ?_
    simp only [List.length_map, throw_bind]
    cases count <;> dsimp only
    all_goals repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
    all_goals exact Commutes.bind (Commutes.nth _ _ _) fun _ => Commutes.pure _
  | .under _ _ _ e, h | .testedUse _ _ _ _ e, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    exact eval_commutes env hf e h
  | .need e what, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf e h) fun ts => ?_
    simp only [List.isEmpty_map, throw_bind]
    repeat' first | exact Commutes.throw _ | refine Commutes.ite ?_ ?_
    all_goals exact Commutes.pure _
  | .letE name value body, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    exact Commutes.bind (eval_commutes env hf value h.1) fun v =>
      eval_commutes { env with bound := (name, v) :: env.bound } (hf.congr rfl rfl) body h.2
  | .ref name, _ => by
    simp only [eval]
    have hb : ((env.subst axis x).bound.find? (·.1 == name)).map (·.2) =
        ((env.bound.find? (·.1 == name)).map (·.2)).map (List.map (Exp.subst axis x)) := by
      simp only [Env.subst, List.find?_map, Option.map_map]
      rfl
    rw [hb]
    exact Commutes.need _ _
  | .require e b, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf e h.1) fun ts => ?_
    simp only [List.isEmpty_map]
    refine Commutes.ite ?_ (Commutes.pure [])
    refine Commutes.bind (eval_commutes env hf b h.2) fun bs => Commutes.bind (Commutes.oneTerm bs) fun t => ?_
    exact Commutes.bind (Commutes.requireAll t ts) fun _ => Commutes.pure []
  | .fail what, _ => by
    simp only [eval]
    exact Commutes.throw _
  | .regime operand gain saturates _, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf operand h.1) fun os => ?_
    refine Commutes.bind (eval_commutes env hf gain h.2) fun gs => Commutes.bind (Commutes.oneTerm gs) fun g => ?_
    have hmu : ((env.subst axis x).p.bind (·.mu)).isNone = (env.p.bind (·.mu)).isNone := by
      cases hp : env.p <;> simp [Env.subst, hp]
    simp only [hmu, List.isEmpty_map]
    refine Commutes.ite (Commutes.pure []) (Commutes.bind (Commutes.oneTerm os) fun o => ?_)
    have hr := Commutes.requireLe (axis := axis) (x := x) (o.add g) Exp.one
    rw [Exp.subst_add, Exp.subst_one] at hr
    exact Commutes.ite (Commutes.bind hr fun _ => Commutes.pure []) (Commutes.pure [])
  | .emit channel e, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    exact Commutes.bind (eval_commutes env hf e h) fun ts =>
      Commutes.bind (Commutes.emitAll channel ts) fun _ => Commutes.pure []
  | .deviation input a otherwise, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    refine Commutes.bind (env.copyDeviation_commutes input a) fun o => ?_
    rcases o with _ | seen
    · exact eval_commutes env hf otherwise h
    · exact Commutes.pure _
  | .orElse a b, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    refine Commutes.bind (eval_commutes env hf a h.1) fun xs => ?_
    simp only [List.isEmpty_map]
    exact Commutes.ite (eval_commutes env hf b h.2) (Commutes.pure _)
  | .seq effect next, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    exact Commutes.bind (eval_commutes env hf effect h.1) fun _ => eval_commutes env hf next h.2
  | .ite c a b, h => by
    simp only [Expr.substFrag, Bool.and_eq_true] at h
    simp only [eval]
    exact Commutes.bind (holds_commutes env hf c h.1.1) fun _ =>
      Commutes.ite (eval_commutes env hf a h.1.2) (eval_commutes env hf b h.2)
  | .case s cs, h => by
    simp only [Expr.substFrag] at h
    simp only [eval, Env.str_subst]
    exact Commutes.bind (Commutes.lifted (env.lifted_str s)) fun v => evalCase_commutes env hf v cs h
  | .claim c args present, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    exact Commutes.bind (evalArgs_commutes env hf args h) fun _ => Commutes.claimTerms _ _ _
  | .acting parts init grown decorrelates, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    exact Commutes.bind (evalParts_commutes env hf 0 parts h) fun _ => Commutes.actOn _ _ _ _ _
  | .actingClaim c args init grown decorrelates, h => by
    simp only [Expr.substFrag] at h
    simp only [eval]
    exact Commutes.bind (evalArgs_commutes env hf args h) fun _ =>
      Commutes.bind (Commutes.claimComponents _ _) fun _ => Commutes.actOn _ _ _ _ _
  | .maxOf _, h | .prune _, h | .effectiveCount _ _, h | .saturate _ _, h | .updateGains .., h | .sumGains _ _, h
  | .propagationGain .., h => by simp [Expr.substFrag] at h

theorem evalArgs_commutes (env : Env) (hf : env.Fixed) : ∀ args : Args, args.substFrag →
    Commutes axis x (List.map fun a : String × List Exp => (a.1, a.2.map (Exp.subst axis x))) (evalArgs env args)
      (evalArgs (env.subst axis x) args)
  | .nil, _ => Commutes.pure []
  | .cons name e rest, h => by
    simp only [Args.substFrag, Bool.and_eq_true] at h
    simp only [evalArgs]
    exact Commutes.bind (eval_commutes env hf e h.1) fun _ =>
      Commutes.bind (evalArgs_commutes env hf rest h.2) fun _ => Commutes.pure _

theorem evalParts_commutes (env : Env) (hf : env.Fixed) : ∀ (i : Nat) (parts : Parts), parts.substFrag →
    Commutes axis x (List.map fun p : Nat × List Exp => (p.1, p.2.map (Exp.subst axis x))) (evalParts env i parts)
      (evalParts (env.subst axis x) i parts)
  | _, .nil, _ => Commutes.pure []
  | i, .cons e rest, h => by
    simp only [Parts.substFrag, Bool.and_eq_true] at h
    simp only [evalParts]
    exact Commutes.bind (eval_commutes env hf e h.1) fun _ =>
      Commutes.bind (evalParts_commutes env hf (i + 1) rest h.2) fun _ => Commutes.pure _

theorem evalCase_commutes (env : Env) (hf : env.Fixed) (v : String) : ∀ cs : Cases, cs.substFrag →
    Commutes axis x (List.map (Exp.subst axis x)) (evalCase env v cs) (evalCase (env.subst axis x) v cs)
  | .nil, _ => Commutes.throw _
  | .cons values e rest, h => by
    simp only [Cases.substFrag, Bool.and_eq_true] at h
    simp only [evalCase]
    exact Commutes.ite (eval_commutes env hf e h.1) (evalCase_commutes env hf v rest h.2)

theorem holds_commutes (env : Env) (hf : env.Fixed) : ∀ c : Cond, c.substFrag →
    Commutes axis x id (holds env c) (holds (env.subst axis x) c)
  | .absent e, h => by
    simp only [Cond.substFrag] at h
    simp only [holds]
    exact Commutes.bind (eval_commutes env hf e h) fun _ => Commutes.pure_eq (List.isEmpty_map ..)
  | .flag f, _ => by
    simp only [holds, Env.flag_subst]
    exact Commutes.pure _
  | .strIn s values, _ => by
    simp only [holds, Env.str_subst]
    exact Commutes.bind (Commutes.lifted (env.lifted_str s)) fun _ => Commutes.pure _
  | .deviatingAlong a, _ => by
    simp only [holds]
    unfold Env.deviatingAlong
    exact Commutes.lifted (by lifted)
  | .onCopies input a, _ => by
    simp only [holds]
    exact Commutes.bind (env.copyDeviation_commutes input a) fun o => Commutes.pure_eq (Option.isSome_map ..)
  | .fixedSums input a, _ => by
    simp only [holds]
    simp only [Env.fixedSums, nth]
    exact Commutes.lifted (by lifted)
  | .not c, h => by
    simp only [Cond.substFrag] at h
    simp only [holds]
    exact Commutes.bind (holds_commutes env hf c h) fun _ => Commutes.pure _
  | .and a b, h => by
    simp only [Cond.substFrag, Bool.and_eq_true] at h
    simp only [holds]
    exact Commutes.bind (holds_commutes env hf a h.1) fun _ =>
      Commutes.ite (holds_commutes env hf b h.2) (Commutes.pure _)
  | .or a b, h => by
    simp only [Cond.substFrag, Bool.and_eq_true] at h
    simp only [holds]
    exact Commutes.bind (holds_commutes env hf a h.1) fun _ =>
      Commutes.ite (Commutes.pure _) (holds_commutes env hf b h.2)
  | .le _ _, h => by simp [Cond.substFrag] at h
end

/-- The commuting lemma: on the fragment, evaluating `e` on the substituted environment from the substituted effects
    gives `e`'s terms on `env` substituted, its requires and emits substituted, or its error. -/
theorem eval_subst (env : Env) (hf : env.Fixed) (e : Expr) (he : e.substFrag) (s : Effects) :
    (eval (env.subst axis x) e).run (s.subst axis x) =
      (fun r => (r.1.map (Exp.subst axis x), r.2.subst axis x)) <$> (eval env e).run s :=
  eval_commutes env hf e he s

end Main

/-- Planted case of `Expr.specialize`'s `orElse` guard (no generated rule's first operand compares, so no certificate
    plant reaches it): a first operand comparing an unknown is refused, an untainted one specialises. -/
private def orElseRefused (a : Expr) : Bool :=
  let env : Env := { op := { kind := "" }, xs := [], p := Option.none, ctx := {} }
  match ((Expr.orElse a .unit |>.specialize env {} []).run ([], [])).run.run' {} with
  | .ok (.error m) => m == "an orElse's first operand compares an unknown"
  | _ => false

#guard orElseRefused (.maxOf (.var .sigma))
#guard !orElseRefused (.var .sigma)

-- Replaying effects under a prune is a model error, even if an empty alternative hides them.
private def effectRefused (e : Expr) (why : String) : Bool :=
  let env : Env := { op := { kind := "" }, xs := [[("$0", 1)]], p := Option.none, ctx := {} }
  match ((e.specialize env {} []).run ([], [])).run.run' {} with
  | .error m => m == why
  | .ok _ => false

#guard effectRefused (.prune (.seq (.require .unit .unit) (.var .sigma))) "a prune over effects"
#guard effectRefused (.prune (.cat (.orElse (.require .unit (.input 0)) .unit) (.input 0))) "a prune over effects"
#guard
  let env : Env := { op := { kind := "" }, xs := [[("$0", 1)]], p := Option.none, ctx := { channel := "prop" } }
  let c : Claim := { name := "copy", terms := [[("x", 1)]] }
  let e := Expr.prune (.actingClaim c (.cons "x" (.input 0) .nil) [] [0] false)
  match (eval env e).run {}, ((e.specialize env {} []).run ([], [])).run.run' {} with
  | .ok ([], eff), .error m => eff.emits == [("prop_grown", [("$0", 1)])] && m == "a prune over effects"
  | _, _ => false
#guard effectRefused (.orElse (.require .unit (.input 0)) (.prune (.cat .unit (.input 0))))
    "an effect in an empty orElse arm"
#guard effectRefused (.ite (.absent (.emit "shared" .unit)) (.prune (.cat .unit (.input 0))) .none)
    "an effect in a branch condition"

/-! ### Minima at the result -/

/-- The model's own comparison is one instance of projection. -/
theorem projectMin_eval (env : Env) (e : Expr) :
    projectMin (fun a b => if a.le b then a else b) env e = eval env e := by
  cases e with
  | letE n a b =>
    simp only [projectMin, eval]
    congr 1
    funext xs
    exact projectMin_eval _ b
  | cat a b | ite _ a b => simp only [projectMin, eval, projectMin_eval env a, projectMin_eval env b]
  | saturate => simp only [projectMin, eval]
  | _ => simp [projectMin]
termination_by structural e

/-- Fusing both projections preserves the terms and effects, including those of the unselected arm. -/
theorem projectMin_map {α : Type} (pick : Exp → Exp → α) (env : Env) (e : Expr) :
    projectMin pick env e = (do
      let pairs ← pairedTerms env e
      pure (pairs.map fun p => pick p.1 p.2)) := by
  unfold pairedTerms
  cases e with
  | letE n a b =>
    simp only [projectMin, bind_assoc]
    congr 1
    funext xs
    exact projectMin_map pick _ b
  | cat a b =>
    simp only [projectMin, projectMin_map pick env a, projectMin_map pick env b, pairedTerms, bind_assoc,
      pure_bind, List.map_append]
  | ite _ a b =>
    simp only [projectMin, bind_assoc]
    congr 1
    funext choice
    split
    · exact projectMin_map pick env a
    · exact projectMin_map pick env b
  | saturate => simp only [projectMin, bind_assoc, pure_bind, List.map_cons, List.map_nil]
  | _ => simp [projectMin, List.map_map, Function.comp_def]
termination_by structural e

/-- At every real valuation, compare the operands at that point, not their symbolic coefficients.
    The two projections align exactly and the value of every result is their pointwise minimum. -/
theorem pairedTerms_min (env : Env) (e : Expr) {s s' : Effects} {ps : List (Exp × Exp)}
    (h : (pairedTerms env e).run s = .ok (ps, s')) (v : Exp → ℝ) :
    ∃ left right, (projectMin (fun a _ => a) env e).run s = .ok (left, s') ∧
      (projectMin (fun _ b => b) env e).run s = .ok (right, s') ∧
      left.length = right.length ∧ left.zip right = ps ∧
      (projectMin (fun a b => if v a ≤ v b then v a else v b) env e).run s =
        .ok ((left.zip right).map (fun p => min (v p.1) (v p.2)), s') := by
  have hz : (ps.map Prod.fst).zip (ps.map Prod.snd) = ps := by
    clear h
    induction ps with
    | nil => rfl
    | cons p ps ih => simp [ih]
  refine ⟨ps.map Prod.fst, ps.map Prod.snd, ?_, ?_, by simp, ?_, ?_⟩
  · rw [projectMin_map, StateT.run_bind, h]
    rfl
  · rw [projectMin_map, StateT.run_bind, h]
    rfl
  · exact hz
  · rw [projectMin_map, StateT.run_bind, h, hz]
    simp only [min_def]
    rfl

/-- Exactly when reading the symbolic model at `v` also gives the pointwise minimum.
    In particular a tie never needs agreement on the choice. -/
theorem eval_min_iff (env : Env) (e : Expr) {s s' : Effects} {ps : List (Exp × Exp)}
    (h : (pairedTerms env e).run s = .ok (ps, s')) (v : Exp → ℝ) :
    ((eval env e).run' s).map (List.map v) = .ok (ps.map fun p => min (v p.1) (v p.2)) ↔
      ∀ p ∈ ps, if p.1.le p.2 then v p.1 ≤ v p.2 else v p.2 ≤ v p.1 := by
  have hm : (eval env e).run s = .ok
      (ps.map (fun p => if p.1.le p.2 then p.1 else p.2), s') := by
    rw [← projectMin_eval, projectMin_map, StateT.run_bind, h]
    rfl
  change Except.map (List.map v) (Prod.fst <$> (eval env e).run s) = _ ↔ _
  rw [hm]
  change Except.ok (ε := String)
    ((ps.map fun p => if p.1.le p.2 then p.1 else p.2).map v) = _ ↔ _
  rw [Except.ok.injEq, List.map_map, List.map_inj_left]
  apply forall_congr'
  intro p
  apply forall_congr'
  intro _
  dsimp only [Function.comp_apply]
  split <;> simp

end TensorEngine.Rules
