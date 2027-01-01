/- The broadcast pullback passes the gradients `Rules.passes` names, so there `Rules.backward`'s gradient is its rule
   set's expression evaluated at that input (`backward_passes`): the expression `Core/Attained.lean`'s `gradNode`
   reads an edge's attainment from (trusted: `attainedRun`'s specialised reading of that expression). -/
import TensorEngine.Rules.Backward

namespace TensorEngine.Rules

/-- `Gen.pullback` read at an input broadcast along no copies, every extent bound, is its gradient. -/
private theorem eval_pullback {env : Env} {i : Nat} {g : Exp} (hi : env.item = some i) (hg : env.g = some g)
    (hu : env.op.broadcastUnbound = false) (hc : env.op.broadcastCopies.getD i none = none) (s : Effects) :
    (eval env Gen.pullback).run s = .ok ([g], s) := by
  have hn : (env.op.broadcastCopies[i]?).join = none := by
    cases h : env.op.broadcastCopies[i]? <;> simp_all [List.getD_eq_getElem?_getD]
  simp [Gen.pullback, eval, holds, Env.currentItem, Env.itemRead, Env.var, need, hi, hg, hu, hn]
  rfl

/-- `mapM` returns one entry per element, each its function's value there from some state. -/
private theorem mapM_run {α β : Type} {f : α → RuleM β} {l : List α} {out : List β} {s s' : Effects}
    (h : (l.mapM f).run s = .ok (out, s')) : out.length = l.length ∧
      ∀ (i : Nat) x, l[i]? = some x → ∃ r t t', out[i]? = some r ∧ (f x).run t = .ok (r, t') := by
  induction l generalizing s out with
  | nil =>
    simp only [List.mapM_nil, StateT.run_pure] at h
    cases h
    simp
  | cons y l ih =>
    simp only [List.mapM_cons, StateT.run_bind] at h
    rcases hy : (f y).run s with _ | ⟨r, t⟩
    · simp [hy, bind, Except.bind] at h
    rcases hl : (l.mapM f).run t with _ | ⟨rs, t'⟩
    · simp [hy, hl, bind, Except.bind] at h
    simp only [hy, hl, bind, Except.bind] at h
    obtain ⟨rfl, rfl⟩ := h
    refine ⟨by simpa using (ih hl).1, fun i x hx => ?_⟩
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hx
      exact ⟨r, s, t, rfl, hx ▸ hy⟩
    | succ i => simpa using (ih hl).2 i x (by simpa using hx)

/-- Gradient `i` of `gs` is `pullback`'s where `passes` holds. -/
theorem pullback_passes {op : OpInfo} {a : Assumptions} {gs out : List (Option Exp)} {s s' : Effects}
    (h : (pullback op a gs).run s = .ok (out, s')) {i : Nat} (hp : passes op i = true) :
    out[i]? = gs[i]? := by
  unfold pullback at h
  split at h
  · cases h
    rfl
  rename_i hb
  have hp : op.broadcastUnbound = false ∧ op.broadcastCopies.getD i none = none := by
    simp only [passes, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, Bool.not_eq_true',
      Option.isNone_iff_eq_none] at hp hb
    rcases hp with hp | hp
    · exact absurd (Or.inl hp) hb
    · exact hp
  rcases hx : gs[i]? with _ | x
  · rw [List.getElem?_eq_none_iff] at hx ⊢
    rw [(mapM_run h).1, List.length_zipIdx]
    exact hx
  obtain ⟨r, t, t', hr, hf⟩ := (mapM_run h).2 i (x, i) (by simp [List.getElem?_zipIdx, hx])
  rw [hr]
  cases x with
  | none =>
    cases hf
    rfl
  | some g =>
    have he : (eval { op, xs := [], g := some g, p := none, ctx := { assumptions := a }, item := some i }
        Gen.pullback).run t = .ok ([g], t) := eval_pullback rfl rfl hp.1 hp.2 t
    simp only [StateT.run_bind] at hf
    rw [he] at hf
    cases hf
    rfl

/-- Where `passes` holds, `backward`'s gradient is its rule set's expression at that input, before the pullback. -/
theorem backward_passes {op : OpInfo} {xs : List Exp} {g : Exp} {p : Option ParamScales} {factor : Option Exp}
    {a : Assumptions} {rs : RuleSet} {out : List (Option Exp)} {s s' : Effects}
    (hrs : Gen.backwardRules op.kind = some rs) (h : (backward op xs g p factor a).run s = .ok (out, s'))
    {i : Nat} (hp : passes op i = true)
    {env : Env} {e : Expr} (he : match rs.backward with
      | .each body => i < op.inputSizes.length ∧ e = body ∧
          env = { op, xs, g := some g, p, ctx := { assumptions := a, factor }, item := some i }
      | .inputs es => es[i]? = some e ∧ env = { op, xs, g := some g, p, ctx := { assumptions := a, factor } }) :
    ∃ v t t', (eval env e).run t = .ok (v, t') ∧ out[i]? = some (Exp.maxList v) := by
  simp only [backward, StateT.run_bind] at h
  rcases hr : (ruleBackward op xs g p factor a).run s with _ | ⟨gs, t⟩
  · simp [hr, bind, Except.bind] at h
  simp only [hr] at h
  rw [pullback_passes h hp]
  simp only [ruleBackward, hrs, RuleSet.runBackward] at hr
  split at hr <;> rename_i heq <;> simp only [heq] at he
  · obtain ⟨hi, rfl, rfl⟩ := he
    obtain ⟨r, t0, t1, hg, hf⟩ := (mapM_run hr).2 i i (by simp [hi])
    simp only [StateT.run_bind] at hf
    rcases hv : (eval _ _).run t0 with _ | ⟨v, t2⟩ <;> rw [hv] at hf
    · cases hf
    cases hf
    exact ⟨v, t0, t2, hv, hg⟩
  · obtain ⟨hi, rfl⟩ := he
    obtain ⟨r, t0, t1, hg, hf⟩ := (mapM_run hr).2 i e hi
    simp only [StateT.run_bind] at hf
    rcases hv : (eval _ _).run t0 with _ | ⟨v, t2⟩ <;> rw [hv] at hf
    · cases hf
    cases hf
    exact ⟨v, t0, t2, hv, hg⟩

end TensorEngine.Rules
