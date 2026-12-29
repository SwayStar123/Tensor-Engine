/- A broadcast sum's maximum, including its evaluation in an untaken alternative (`Expr.agreeingReads`).
   A missing training-only mean at init is not an upper bound: the maximum must agree at *every*
   relative mean at most one. -/
import TensorEngine.Proofs.Core.Replay

namespace TensorEngine.Rules

/-- Replace only the mean table, leaving the gradient scale and every other reading fixed. -/
def Env.withMeans (env : Env) (ms : List (String × Option Exp × Bool)) : Env :=
  { env with ctx.assumptions.broadcastMeans := ms }

section Stability

variable {α β : Type}

/-- Same result (including errors) at both tables, independently of the effect state. -/
private def Stable (a b : RuleM α) : Prop := a = b ∧ Lifted b

private theorem Stable.bind {a b : RuleM α} {k l : α → RuleM β} (h : Stable a b)
    (hk : ∀ x, Stable (k x) (l x)) : Stable (a >>= k) (b >>= l) :=
  ⟨by rw [h.1, funext fun x => (hk x).1], h.2.bind fun x => (hk x).2⟩

private theorem Stable.fold {f g : α → β → RuleM α} (h : ∀ a b, Stable (f a b) (g a b)) :
    ∀ (xs : List β) (a : α), Stable (xs.foldlM f a) (xs.foldlM g a)
  | [], a => ⟨rfl, Lifted.pure a⟩
  | b :: bs, a => (h a b).bind (Stable.fold h bs)

private theorem Lifted.fold {f : α → β → RuleM α} (h : ∀ a b, Lifted (f a b)) (xs : List β) (a : α) :
    Lifted (xs.foldlM f a) := (Stable.fold (f := f) (g := f) (fun u v => ⟨rfl, h u v⟩) xs a).2

private theorem liftedRaw (r : Except String α) : Lifted (StateT.lift r : RuleM α) :=
  ⟨r, fun _ => by cases r <;> rfl⟩

private theorem liftedClaim (c : Claim) (args : List (String × List Exp)) (p : Bool) :
    Lifted (claimTerms c args p) := by
  unfold claimTerms
  refine Lifted.fold (fun _ _ => ?_) _ _
  split <;> exact Lifted.bind (liftedRaw _) fun _ => Lifted.pure _

private theorem liftedEffective (size : Exp) (how : String) (d : Exp) :
    Lifted (effectiveCount size how d) := by
  simp only [effectiveCount, Claim.value]
  lifted

private theorem liftedSum (size : Exp) (how : String) (d : Exp) : Lifted (sumGains size how d) := by
  unfold sumGains
  exact Lifted.bind (liftedEffective _ _ _) fun _ => Lifted.bind (liftedRaw _) fun _ => Lifted.pure _

private theorem liftedGains (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) (part : String) :
    Lifted (updateGainsPart fi fo how positions rank part) := by
  have upd : Lifted (updateGains fi fo how positions rank) := by
    simp only [updateGains, flatCapped]
    lifted
    all_goals first | exact liftedRaw _ | exact liftedEffective _ _ _
  simp only [updateGainsPart]
  lifted
  all_goals first | exact upd | exact liftedRaw _

private theorem liftedPropagation (fi fo : Exp) (share : Option Exp) (part : String) :
    Lifted (propagationGainPart fi fo share part) := by
  simp only [propagationGainPart, propagationGain, maxOf]
  lifted
  all_goals exact liftedRaw _

variable (ms : List (String × Option Exp × Bool))

private theorem stableVar (env : Env) (v : Var) (h : (Expr.var v).meanOrEffect = false) :
    Stable ((env.withMeans ms).var v) (env.var v) := by
  cases v <;> first | contradiction | exact ⟨rfl, env.lifted_var rfl⟩ | refine ⟨rfl, ?_⟩
  all_goals simp only [Env.var]
  all_goals lifted

private theorem stableStr (env : Env) (s : Str) :
    Stable ((env.withMeans ms).str s) (env.str s) := by
  refine ⟨?_, env.lifted_str _⟩
  rcases s with v | _
  · cases v <;> rfl
  · rfl

private theorem stableFlag (env : Env) (f : Flag) : (env.withMeans ms).flag f = env.flag f := by
  cases f <;> rfl

private theorem withMeans_exact (env : Env) : (env.withMeans ms).atExact = env.atExact.withMeans ms := by
  simp only [Env.atExact, Env.withMeans]
  split <;> rfl

set_option maxHeartbeats 600000 in
/-- Pure operands with no mean occurrence are unchanged by replacing the table. -/
private theorem stableEval (e : Expr) : ∀ env : Env, e.has Expr.meanOrEffect = false →
    Stable (eval (env.withMeans ms) e) (eval env e) := by
  revert e
  apply Expr.rec
    (motive_1 := fun e => ∀ env : Env, e.has Expr.meanOrEffect = false →
      Stable (eval (env.withMeans ms) e) (eval env e))
    (motive_2 := fun args => ∀ env : Env, args.has Expr.meanOrEffect = false →
      Stable (evalArgs (env.withMeans ms) args) (evalArgs env args))
    (motive_3 := fun _ => True) -- only `acting` has Parts; the guard excludes its routes
    (motive_4 := fun cs => ∀ (env : Env) v, cs.has Expr.meanOrEffect = false →
      Stable (evalCase (env.withMeans ms) v cs) (evalCase env v cs))
    (motive_5 := fun c => ∀ env : Env, c.has Expr.meanOrEffect = false →
      Stable (holds (env.withMeans ms) c) (holds env c))
  all_goals intros
  all_goals try exact True.intro
  case var v env h =>
    simp only [eval]
    exact stableVar ms env v (by simpa only [Expr.has, Bool.or_false] using h)
  all_goals
    simp only [Expr.has, Args.has, Cases.has, Cond.has, Expr.meanOrEffect, Expr.effect, Expr.routes,
      Bool.false_or, Bool.or_eq_false_iff, Bool.true_eq_false, false_and] at *
  all_goals try casesm* _ ∧ _
  case item r slot env _ =>
    cases slot <;> cases r <;> simp only [eval, Env.currentItem, Env.itemRead, nth, Env.withMeans]
    all_goals refine ⟨rfl, ?_⟩
    all_goals lifted
  all_goals simp only [eval, evalArgs, evalCase, holds, withMeans_exact, stableFlag]
  case each first body ih env h =>
    refine Stable.fold (fun acc i => ?_) _ _
    exact (ih { env with item := some i } h).bind fun _ => ⟨rfl, Lifted.pure _⟩
  case letE n v body iv ib env hv hb =>
    exact (iv env hv).bind fun xs => ib { env with bound := (n, xs) :: env.bound } hb
  all_goals
    repeat' first
      | with_reducible refine Stable.bind ?_ fun _ => ?_
      | (apply_assumption <;> assumption)
      | exact stableStr ms _ _
      | split
  all_goals refine ⟨rfl, ?_⟩
  all_goals
    first
      | exact Lifted.pure _
      | exact Lifted.throw _
      | exact Lifted.need _ _
      | exact liftedClaim _ _ _
      | exact liftedEffective _ _ _
      | exact liftedSum _ _ _
      | exact liftedGains _ _ _ _ _ _
      | exact liftedPropagation _ _ _ _
      | (simp only [oneTerm, optTerm, Claim.value, Env.copyDeviation, Env.fixedSums, Env.deviatingAlong, rankOf]
         lifted)

end Stability

private theorem lifted_ok {α : Type} {f : RuleM α} {x : α} (hf : Lifted f) (h : f.run' {} = .ok x) :
    f = pure x := by
  obtain ⟨r, hr⟩ := hf
  rw [StateT.run'_eq, hr] at h
  cases r with
  | error => contradiction
  | ok a =>
    have : a = x := Except.ok.inj h
    subst a
    exact funext hr

private theorem mean_ok {env : Env} {m : Option Exp}
    (h : (broadcastMeanOf env.op env.ctx.assumptions).run' {} = .ok m) :
    broadcastMeanOf env.op env.ctx.assumptions = pure m := by
  apply lifted_ok _ h
  unfold broadcastMeanOf
  split <;> lifted

/-- The guarded operands denote one canonical term, at every mean table and from any effect state. -/
theorem meanFree_terms {env : Env} {t b : Expr} (h : meanFree env t b = true) :
    (∃ x : Exp, x.Canon ∧ ∀ ms, eval (env.withMeans ms) t = pure [x] ∧ eval (env.withMeans ms) b = pure [x]) ∧
    ∃ m, (broadcastMeanOf env.op env.ctx.assumptions).run' {} = .ok m ∧ ∀ e ∈ m, e.le Exp.one = true := by
  unfold meanFree at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  obtain ⟨⟨ht, hb⟩, hm⟩ := h
  split at hm
  · next x y m hx hy hmean =>
    simp only [Bool.and_eq_true, beq_iff_eq, Option.all_eq_true] at hm
    obtain ⟨⟨rfl, hcanon⟩, hle⟩ := hm
    refine ⟨⟨x, ?_, fun ms => ?_⟩, m, hmean, hle⟩
    · rw [hcanon]
      exact Exp.canon_build _ _
    · have a := stableEval ms t env ht
      have d := stableEval ms b env hb
      exact ⟨a.1.trans (lifted_ok a.2 hx), d.1.trans (lifted_ok d.2 hy)⟩
  · contradiction

/-- The evaluator's singleton broadcast maximum, with absence omitting the first term. -/
def broadcastValue (x y : Exp) : Option Exp → Exp
  | none => y
  | some m => (x.add m).max y

theorem broadcast_eval {env : Env} {t b : Expr} {x y : Exp} {m : Option Exp}
    (ht : eval env t = pure [x]) (hb : eval env b = pure [y])
    (hm : broadcastMeanOf env.op env.ctx.assumptions = pure m) :
    eval env (.maxOf (.cat (.sum t (.var .broadcastMean)) b)) = pure [broadcastValue x y m] := by
  cases m <;> simp only [eval, Env.var, ht, hb, hm, pure_bind] <;> rfl

/-- Monotonicity in the explicit mean slot, not in arbitrary rule expressions (which include subtraction). -/
theorem broadcastValue_mono (x y : Exp) {m n : Option Exp} (h : ∀ a ∈ m, ∃ d ∈ n, a.le d = true) :
    (broadcastValue x y m).le (broadcastValue x y n) = true := by
  apply (Exp.le_true_iff _ _).mpr
  intro k
  cases m with
  | none =>
    cases n
    · exact le_rfl
    · rw [broadcastValue, broadcastValue, Exp.get_max]
      exact le_max_right _ _
  | some a =>
    obtain ⟨d, hd, had⟩ := h a rfl
    change n = some d at hd
    rw [hd, broadcastValue, broadcastValue, Exp.get_max, Exp.get_max, Exp.get_add, Exp.get_add]
    exact max_le_max (add_le_add_right ((Exp.le_true_iff _ _).mp had k) _) le_rfl

/-- Even if the bound reading was absent at init, replacing the mean table by any that resolves the
    use to none or at most 1 leaves exactly the independent term. -/
theorem meanFree_every {env : Env} {t b : Expr} (h : meanFree env t b = true)
    (ms : List (String × Option Exp × Bool)) {m : Option Exp}
    (hm : (broadcastMeanOf env.op (env.withMeans ms).ctx.assumptions).run' {} = .ok m)
    (hle : ∀ e ∈ m, e.le Exp.one = true) :
    eval (env.withMeans ms) (.maxOf (.cat (.sum t (.var .broadcastMean)) b)) = eval env b ∧
    eval (env.withMeans ms) (.maxOf b) = eval env b := by
  obtain ⟨⟨x, hc, hxs⟩, -⟩ := meanFree_terms h
  have hb : eval env b = pure [x] := (hxs env.ctx.assumptions.broadcastMeans).2
  rw [broadcast_eval (hxs ms).1 (hxs ms).2 (mean_ok (env := env.withMeans ms) hm), hb]
  constructor
  · have upper := broadcastValue_mono x x (m := m) (n := some Exp.one) fun a ha => ⟨_, rfl, hle a ha⟩
    suffices broadcastValue x x m = x by rw [this]
    cases m
    · rfl
    · refine Exp.eq_of_canon (Exp.canon_build _ _) hc fun k => le_antisymm ?_ ?_
      · simpa [broadcastValue] using (Exp.le_true_iff _ _).mp upper k
      · rw [broadcastValue, Exp.get_max]
        exact le_max_right _ _
  · simp only [eval, (hxs ms).2, pure_bind]
    rfl

/-- The full `rulelang.broadcast_pick` choice, including the absence test at init. -/
theorem meanFree_pick {env : Env} {t b : Expr} (h : meanFree env t b = true)
    (ms : List (String × Option Exp × Bool)) {m : Option Exp}
    (hm : (broadcastMeanOf env.op (env.withMeans ms).ctx.assumptions).run' {} = .ok m)
    (hle : ∀ e ∈ m, e.le Exp.one = true) :
    eval (env.withMeans ms) (.ite (.absent (.var .broadcastMean)) b
      (.maxOf (.cat (.sum t (.var .broadcastMean)) b))) = eval env b := by
  obtain ⟨⟨x, _, hxs⟩, _⟩ := meanFree_terms h
  have hb : eval (env.withMeans ms) b = eval env b :=
    (hxs ms).2.trans (hxs env.ctx.assumptions.broadcastMeans).2.symm
  rw [eval, holds, eval, Env.var, mean_ok (env := env.withMeans ms) hm]
  simp only [pure_bind, (meanFree_every h ms hm hle).1, hb, ite_self]

/-- The specialization at the bound mean itself. -/
theorem meanFree_eval {env : Env} {t b : Expr} (h : meanFree env t b = true) :
    eval env (.maxOf (.cat (.sum t (.var .broadcastMean)) b)) = eval env (.maxOf b) := by
  obtain ⟨m, hm, hle⟩ := (meanFree_terms h).2
  have he := meanFree_every h env.ctx.assumptions.broadcastMeans hm hle
  exact he.1.trans he.2.symm

/-- The only change to an untaken branch's reads removes one guarded mean. -/
theorem agreeingReads_sound {env : Env} {own : Own} {e : Expr}
    (h : e.agreeingReads env own ≠ e.decided env own) :
    ∃ t b, e = .maxOf (.cat (.sum t (.var .broadcastMean)) b) ∧ meanFree env t b = true ∧
      e.agreeingReads env own = t.decided env own ++ b.decided env own := by
  unfold Expr.agreeingReads at *
  split at h
  · next t b =>
    split at h
    · next hg => exact ⟨t, b, rfl, hg, ite_eq_left hg⟩
    · contradiction
  · contradiction

/-- A training-only mean is absent at init. With a width⁻¹ mean the coherent term is width, but the
    independent term still wins at width². -/
theorem meanFree_witness :
    let env : Env := {
      op := { kind := "", outputName := "y", stackDepth := some [("width", 2)] }, p := none, xs := [[("width", 2)]],
      ctx := { assumptions := { gradientScale := "init", broadcastMeans := [("y", some Exp.one, true)] } } }
    let ms := [("y", some [("width", (-1 : Rat))], false)]
    let t := Expr.var .stackDepth
    let e := Expr.maxOf (.cat (.sum t (.var .broadcastMean)) (.input 0))
    meanFree env t (.input 0) = true ∧
    e.agreeingReads env {} = t.decided env {} ∧ e.agreeingReads env {} ≠ e.decided env {} ∧
    eval env (.var .broadcastMean) = pure [] ∧
    (eval (env.withMeans ms) (.sum t (.var .broadcastMean))).run' {} = .ok [[("width", 1)]] ∧
    eval (env.withMeans ms) e = pure [[("width", 2)]] := by
  intro env ms t e
  have h : meanFree env t (.input 0) = true := by decide +kernel
  refine ⟨h, by decide +kernel, by decide +kernel, rfl, ?_, ?_⟩
  · decide +kernel
  exact (meanFree_every h ms (m := some [("width", -1)]) rfl (by decide)).1

end TensorEngine.Rules
