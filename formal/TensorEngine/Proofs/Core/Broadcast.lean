/- A broadcast sum's maximum, including its evaluation in an untaken alternative (`agreeingReads`).
   A missing training-only mean at init is not an upper bound: the maximum must agree at *every*
   relative mean at most one. `meanFree_every` varies the mean table at fixed `gs`; the replay at
   the other gradient scale checks the guard again. -/
import TensorEngine.Core.StepCoef
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Proofs.Core.Undecided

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

variable (ms : List (String × Option Exp × Bool))

private theorem stableVar (env : Env) (v : Var) (h : (Expr.var v).blocksMean = false) :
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

set_option maxHeartbeats 400000 in
/-- Self-contained pure operands with no mean occurrence are unchanged by replacing the table. -/
private theorem stableEval (e : Expr) : ∀ env : Env, e.meanOperand = true →
    Stable (eval (env.withMeans ms) e) (eval env e) := by
  revert e
  apply Expr.rec
    (motive_1 := fun e => ∀ env : Env, e.meanOperand = true →
      Stable (eval (env.withMeans ms) e) (eval env e))
    (motive_2 := fun args => ∀ env : Env, (args.substFrag && !args.has Expr.blocksMean) = true →
      Stable (evalArgs (env.withMeans ms) args) (evalArgs env args))
    (motive_3 := fun _ => True) -- only `acting` has Parts; the guard excludes its routes
    (motive_4 := fun cs => ∀ (env : Env) v, (cs.substFrag && !cs.has Expr.blocksMean) = true →
      Stable (evalCase (env.withMeans ms) v cs) (evalCase env v cs))
    (motive_5 := fun c => ∀ env : Env, (c.substFrag && !c.has Expr.blocksMean) = true →
      Stable (holds (env.withMeans ms) c) (holds env c))
  all_goals intros
  all_goals try exact True.intro
  case var v env h =>
    simp only [eval]
    exact stableVar ms env v (by simpa [Expr.meanOperand, Expr.substFrag, Expr.has] using h)
  all_goals
    simp only [Expr.meanOperand, Expr.substFrag, Args.substFrag, Cases.substFrag, Cond.substFrag,
      Bool.and_eq_true, Bool.not_eq_true', Expr.has, Args.has, Cases.has, Cond.has, Expr.blocksMean,
      Expr.isRef, Expr.effect, Expr.routes,
      Bool.false_or, Bool.or_eq_false_iff, Bool.true_eq_false, Bool.false_eq_true, false_and, and_false, true_and] at *
  all_goals try casesm* _ ∧ _
  case item r slot env _ =>
    cases slot <;> cases r <;> simp only [eval, Env.currentItem, Env.itemRead, nth, Env.withMeans]
    all_goals refine ⟨rfl, ?_⟩
    all_goals lifted
  all_goals simp only [eval, evalArgs, evalCase, holds, stableFlag]
  case each first body env ih hf hp =>
    refine Stable.fold (fun acc i => ?_) _ _
    exact (ih { env with item := some i } ⟨hf, hp⟩).bind fun _ => ⟨rfl, Lifted.pure _⟩
  case letE n v body env iv ib _ _ _ _ =>
    refine Stable.bind (iv env ⟨by assumption, by assumption⟩) fun xs => ?_
    exact ib { env with bound := (n, xs) :: env.bound } ⟨by assumption, by assumption⟩
  all_goals
    repeat' first
      | with_reducible refine Stable.bind ?_ fun _ => ?_
      | (apply_assumption <;> constructor <;> assumption)
      | exact stableStr ms _ _
      | split
  all_goals refine ⟨rfl, ?_⟩
  all_goals
    first
      | exact Lifted.pure _
      | exact Lifted.throw _
      | exact Lifted.need _ _
      | exact liftedClaim _ _ _
      | (simp only [oneTerm, Claim.value, Env.copyDeviation, Env.fixedSums, Env.deviatingAlong]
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

private theorem operand_value {env : Env} {e : Expr} {x : Exp} (he : e.meanOperand = true)
    (hx : (eval env e).run' {} = .ok [x]) (ms : List (String × Option Exp × Bool)) :
    eval (env.withMeans ms) e = pure [x] :=
  let hs := stableEval ms e env he
  hs.1.trans (lifted_ok hs.2 hx)

/-- The guarded operands denote one canonical term, at every mean table and from any effect state. -/
theorem meanFree_terms {env : Env} {t b : Expr} (h : meanFree env t b = true) :
    (∃ x : Exp, x.Canon ∧ ∀ ms, eval (env.withMeans ms) t = pure [x] ∧ eval (env.withMeans ms) b = pure [x]) ∧
    ∃ m, (broadcastMeanOf env.op env.ctx.assumptions).run' {} = .ok m ∧ ∀ e ∈ m, e.le Exp.one = true := by
  unfold meanFree at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨ht, hb⟩, hm⟩ := h
  split at hm
  · next x y m hx hy hmean =>
    simp only [Bool.and_eq_true, beq_iff_eq, Option.all_eq_true] at hm
    obtain ⟨⟨rfl, hcanon⟩, hle⟩ := hm
    refine ⟨⟨x, ?_, fun ms => ?_⟩, m, hmean, hle⟩
    · rw [hcanon]
      exact Exp.canon_build _ _
    · exact ⟨operand_value ht hx ms, operand_value hb hy ms⟩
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

private theorem broadcastValue_eq_of_le {x y : Exp} {m : Option Exp} (hc : y.Canon) (hxy : x.le y = true)
    (hle : ∀ e ∈ m, e.le Exp.one = true) : broadcastValue x y m = y := by
  have upper := broadcastValue_mono x y (m := m) (n := some Exp.one) fun a ha => ⟨_, rfl, hle a ha⟩
  cases m
  · rfl
  · refine Exp.eq_of_canon (Exp.canon_build _ _) hc fun k => le_antisymm ?_ ?_
    · simpa [broadcastValue, max_eq_right ((Exp.le_true_iff _ _).mp hxy k)] using (Exp.le_true_iff _ _).mp upper k
    · rw [broadcastValue, Exp.get_max]
      exact le_max_right _ _

/-- The complete absence test at a replacement table. The two unshifted terms need not coincide. -/
theorem broadcast_pick_value {env : Env} {t b : Expr} {x y : Exp}
    (ht : t.meanOperand = true) (hb : b.meanOperand = true)
    (hx : (eval env t).run' {} = .ok [x]) (hy : (eval env b).run' {} = .ok [y])
    (ms : List (String × Option Exp × Bool)) {m : Option Exp}
    (hm : (broadcastMeanOf env.op (env.withMeans ms).ctx.assumptions).run' {} = .ok m) :
    eval (env.withMeans ms) (.ite (.absent (.var .broadcastMean)) b
      (.maxOf (.cat (.sum t (.var .broadcastMean)) b))) = pure [broadcastValue x y m] := by
  have hm' := mean_ok (env := env.withMeans ms) hm
  have hy' := operand_value hb hy ms
  have hmax := broadcast_eval (operand_value ht hx ms) hy' hm'
  rw [eval, holds, eval, Env.var, hm']
  cases m <;> simp only [pure_bind, hmax, hy'] <;> rfl

/-- At fixed inputs the independent term is the answer at *every* admissible table exactly when it
    dominates the unshifted coherent term. Canonicality matters for literal evaluator equality. -/
theorem broadcast_pick_invariant_iff {env : Env} {t b : Expr} {x y : Exp}
    (ht : t.meanOperand = true) (hb : b.meanOperand = true)
    (hx : (eval env t).run' {} = .ok [x]) (hy : (eval env b).run' {} = .ok [y]) :
    (∀ ms m, (broadcastMeanOf env.op (env.withMeans ms).ctx.assumptions).run' {} = .ok m →
      (∀ e ∈ m, e.le Exp.one = true) →
      eval (env.withMeans ms) (.ite (.absent (.var .broadcastMean)) b
        (.maxOf (.cat (.sum t (.var .broadcastMean)) b))) = eval env b) ↔
      y.Canon ∧ x.le y = true := by
  have hbase : eval env b = pure [y] := operand_value hb hy env.ctx.assumptions.broadcastMeans
  constructor
  · intro h
    let top := [(env.op.outputName, some Exp.one, false)]
    have hm : (broadcastMeanOf env.op (env.withMeans top).ctx.assumptions).run' {} = .ok (some Exp.one) := by
      simp only [top, Env.withMeans, broadcastMeanOf, List.find?_cons, beq_self_eq_true]
      rfl
    have hh := h top _ hm (by simp [Exp.le, Exp.one])
    rw [broadcast_pick_value ht hb hx hy top hm, hbase] at hh
    have he : (x.add Exp.one).max y = y := by
      have hh' := congrFun hh {}
      simpa [pure, StateT.pure, Except.pure, broadcastValue] using hh'
    refine ⟨he ▸ (show ((x.add Exp.one).max y).Canon from Exp.canon_build _ _), ?_⟩
    apply (Exp.le_true_iff _ _).mpr
    intro k
    simpa [Exp.get_max] using congrArg (fun e : Exp => e.get k) he
  · rintro ⟨hc, hxy⟩ ms m hm hle
    rw [broadcast_pick_value ht hb hx hy ms hm, hbase, broadcastValue_eq_of_le hc hxy hle]

/-- Exact thresholds on one axis: when the independent term suffices and, for a growing gap,
    when the unshifted coherent order is reached. -/
theorem broadcastValue_endpoints (x y : Exp) (m : Option Exp) (k : String) :
    y.get k ≤ (broadcastValue x y m).get k ∧
    ((broadcastValue x y m).get k = y.get k ↔ ∀ d ∈ m, d.get k ≤ y.get k - x.get k) ∧
    (y.get k < x.get k → ((broadcastValue x y m).get k = x.get k ↔ ∃ d ∈ m, d.get k = 0)) := by
  cases m with
  | none =>
    simp only [broadcastValue]
    exact ⟨le_rfl, by simp, fun h => by simp [h.ne]⟩
  | some d =>
    refine ⟨?_, ?_, fun h => ?_⟩
    · simp [broadcastValue]
    · simp [broadcastValue, le_sub_iff_add_le, add_comm]
    · simp [broadcastValue, max_eq_iff, h.ne]
      intro hd
      simpa [hd] using h.le

/-- For two single-use readings with output-gradient exponents g and h, the minimum used by
    `Derived.least` stays at the independent minimum iff a minimizing reading stays at its floor.
    The two means are the effective ones returned by `broadcastMeanOf`, not necessarily equal. -/
theorem broadcast_pick_min_iff {e f : Env} {t b : Expr} {x y u v : Exp}
    (ht : t.meanOperand = true) (hb : b.meanOperand = true)
    (hx : (eval e t).run' {} = .ok [x]) (hy : (eval e b).run' {} = .ok [y])
    (hu : (eval f t).run' {} = .ok [u]) (hv : (eval f b).run' {} = .ok [v])
    (ms : List (String × Option Exp × Bool)) {m n : Option Exp}
    (hm : (broadcastMeanOf e.op (e.withMeans ms).ctx.assumptions).run' {} = .ok m)
    (hn : (broadcastMeanOf f.op (f.withMeans ms).ctx.assumptions).run' {} = .ok n) :
    let pick := Expr.ite (.absent (.var .broadcastMean)) b (.maxOf (.cat (.sum t (.var .broadcastMean)) b))
    ∃ z w : Exp, eval (e.withMeans ms) pick = pure [z] ∧ eval (f.withMeans ms) pick = pure [w] ∧
      ∀ (k : String) (g h : Rat), min (g + z.get k) (h + w.get k) = min (g + y.get k) (h + v.get k) ↔
        (g + y.get k ≤ h + v.get k ∧ ∀ d ∈ m, d.get k ≤ y.get k - x.get k) ∨
        (h + v.get k ≤ g + y.get k ∧ ∀ d ∈ n, d.get k ≤ v.get k - u.get k) := by
  refine ⟨_, _, broadcast_pick_value ht hb hx hy ms hm, broadcast_pick_value ht hb hu hv ms hn, ?_⟩
  intro k g h
  obtain ⟨hl, el, _⟩ := broadcastValue_endpoints x y m k
  obtain ⟨hr, er, _⟩ := broadcastValue_endpoints u v n k
  rw [← el, ← er]
  have hl' := add_le_add_right hl g
  have hr' := add_le_add_right hr h
  rw [le_antisymm_iff, and_iff_left (min_le_min hl' hr'), min_le_iff, le_min_iff, le_min_iff]
  constructor
  · rintro (⟨a, b⟩ | ⟨a, b⟩)
    · exact .inl ⟨hl'.trans b, add_left_cancel (a.antisymm hl')⟩
    · exact .inr ⟨hr'.trans a, add_left_cancel (b.antisymm hr')⟩
  · rintro (⟨a, b⟩ | ⟨a, b⟩)
    · rw [b]
      exact .inl ⟨le_rfl, a⟩
    · rw [b]
      exact .inr ⟨a, le_rfl⟩

private theorem broadcastValue_eq {x : Exp} (hc : x.Canon) {m : Option Exp} (hle : ∀ e ∈ m, e.le Exp.one = true) :
    broadcastValue x x m = x :=
  broadcastValue_eq_of_le hc ((Exp.le_true_iff _ _).mpr fun _ => le_rfl) hle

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
  rw [broadcastValue_eq hc hle]
  refine ⟨rfl, ?_⟩
  simp only [eval, (hxs ms).2, pure_bind]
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

/-- The only change to an untaken branch's reads removes one guarded mean under the absence test. -/
theorem agreeingReads_sound {env : Env} {own : Own} {takesA : Bool} {c : Cond} {a b : Expr}
    (h : agreeingReads env own takesA c a b ≠ (if takesA then b else a).decided env own) :
    takesA = true ∧ c = .absent (.var .broadcastMean) ∧ a.meanOperand = true ∧
    ∃ t y, b = .maxOf (.cat (.sum t (.var .broadcastMean)) y) ∧ meanFree env t y = true ∧
      agreeingReads env own takesA c a b = t.decided env own ++ y.decided env own := by
  unfold agreeingReads at *
  split at h
  · next t y =>
    split at h
    · next hg =>
      have hboth := hg
      rw [Bool.and_eq_true] at hboth
      obtain ⟨ha, hm⟩ := hboth
      exact ⟨rfl, rfl, ha, t, y, rfl, hm, ite_eq_left hg⟩
    · exact absurd rfl h
  · contradiction

private theorem operand_subst {env : Env} (hf : env.Fixed) {e : Expr} (he : e.meanOperand = true)
    {x : Exp} (h : eval env e = pure [x]) (axis : String) (z : Nat → Rat) (ms : List (String × Option Exp × Bool)) :
    eval ((env.subst axis z).withMeans ms) e = pure [x.subst axis z] := by
  have hs := stableEval ms e (env.subst axis z) he
  rw [hs.1]
  apply lifted_ok hs.2
  have hg := eval_subst (axis := axis) (x := z) env hf e (by
    simp only [Expr.meanOperand, Bool.and_eq_true] at he
    exact he.1) {}
  rw [h] at hg
  rw [StateT.run'_eq, show (eval (env.subst axis z) e).run {} = _ from hg]
  rfl

/-- Where the agreeing-choice charge changes, even after substituting any point for the unknowns,
    the choice has the same value at every resolved mean at most 1 or absent. Fixed readings as in `eval_subst`. -/
theorem agreeingReads_subst {env : Env} {own : Own} {takesA : Bool} {c : Cond} {a b : Expr}
    (h : agreeingReads env own takesA c a b ≠ (if takesA then b else a).decided env own)
    (hag : branchesAgree env a b = true) (hf : env.Fixed) (axis : String) (z : Nat → Rat)
    (ms : List (String × Option Exp × Bool)) {m : Option Exp}
    (hm : (broadcastMeanOf env.op (env.withMeans ms).ctx.assumptions).run' {} = .ok m)
    (hle : ∀ e ∈ m, e.le Exp.one = true) :
    eval ((env.subst axis z).withMeans ms) (.ite c a b) = eval (env.subst axis z) a := by
  obtain ⟨_, rfl, ha, t, y, rfl, hg, _⟩ := agreeingReads_sound h
  obtain ⟨⟨x, _, hxs⟩, n, hn, hle'⟩ := meanFree_terms hg
  have ht : eval env t = pure [x] := (hxs env.ctx.assumptions.broadcastMeans).1
  have hy : eval env y = pure [x] := (hxs env.ctx.assumptions.broadcastMeans).2
  have hx : eval env (.maxOf (.cat (.sum t (.var .broadcastMean)) y)) = pure [x] :=
    (meanFree_every hg env.ctx.assumptions.broadcastMeans hn hle').1.trans hy
  have hax : eval env a = pure [x] := by
    apply lifted_ok (stableEval ms a env ha).2
    rw [← branchesAgree_eval hag false]
    simp only [Bool.false_eq_true, ↓reduceIte, hx]
    rfl
  simp only [meanFree, Bool.and_eq_true] at hg
  have hm' := mean_ok (env := (env.subst axis z).withMeans ms) hm
  have hmax := broadcast_eval (operand_subst hf hg.1.1 ht axis z ms) (operand_subst hf hg.1.2 hy axis z ms) hm'
  rw [broadcastValue_eq (Exp.canon_subst _ _ _) hle] at hmax
  have ha' := operand_subst hf ha hax axis z ms
  have ha0 : eval (env.subst axis z) a = pure [x.subst axis z] :=
    operand_subst hf ha hax axis z env.ctx.assumptions.broadcastMeans
  rw [eval, holds, eval, Env.var, hm']
  simp only [pure_bind, ha', ha0, hmax, ite_self]

-- At absence the two branches agree even for growing copies or a symbolic max. At a present mean a
-- partial test may agree but fail at absence. None may suppress the read.
#guard
  let env : Env := {
    op := { kind := "", outputSize := [("width", 2)] }, xs := [[("width", 1)]], p := none,
    g := some [("$0", 1)], ctx := { assumptions := { broadcastMeans := [("", none, false)] } } }
  let g := Expr.var .grad
  let mean := Expr.var .broadcastMean
  let kept (env : Env) (c : Cond) (t a : Expr) :=
    let b := Expr.maxOf (.cat (.sum t mean) a)
    branchesAgree env a b && match (((Expr.ite c a b).specialize env {} []).run ([], [])).run.run' {} with
      | .ok (.ok (_, reads, _)) => !reads.isEmpty && reads == b.decided env {}
      | _ => false
  kept env (.absent mean) (.maxOf (.cat g .unit)) g &&
    kept env (.absent mean) (.var .outputSize) (.input 0) &&
    kept (env.withMeans [("", some Exp.one, false)]) (.le mean .unit) .unit .unit

-- A comparison outside the fragment takes the fallback. Even if this taints a zero-term prune,
-- both the coherent operand and its sibling retain their reads and claims.
#guard
  let env : Env := {
    op := { kind := "", stackDepth := some Exp.one }, xs := [Exp.one], dxs := [none], p := none,
    ctx := { assumptions := { broadcastMeans := [("", some Exp.one, false)] } } }
  let copy : Claim := { name := "copy", terms := [[("x", 1)]] }
  let kept (env : Env) (sibling t : Expr) :=
    let x := Expr.maxOf (.claim copy (.cons "x" t .nil) false)
    let m := Expr.maxOf (.cat (.sum x (.var .broadcastMean)) .unit)
    let y := Expr.scale { copy with name := "sibling" } "x" (some 0) sibling
    let e := Expr.cat .unit (.prune (.sum y m))
    match ((e.specialize env {} []).run ([], [])).run.run' {} with
    | .ok (.ok (_, reads, claims)) =>
      (reads.map label).contains "stack_depth" && ["copy", "sibling"].all (branchClaims claims).contains
    | _ => false
  kept env (.change 0) (.need (.var .stackDepth) "depth") &&
    kept { env with op.stackDepth := none } (.var .stackDepth) (.input 0)

/-- A gain shared across width copies at output-gradient exponent −1. Changing the mean changes
    the training gradient; changing just its availability at init changes the two-scale ε. -/
theorem broadcast_growing_witness :
    let op : OpInfo := { kind := "norm", normKind := "rms", outputName := "y", outputSize := [("width", 1)] }
    let r : Step.Reading := ⟨Claims.ADAM_STEP_BOUND.name, some (Claims.ADAM_DAMPING.name, 1), false, false, true⟩
    let read (m : Option Exp) (only : Bool) : Except String (Rat × Option Exp) := do
      let grad (gs : String) : Except String Core.Cert.Derived := do
        let a : Assumptions := { gradientScale := gs, broadcastMeans := [("y", m, only)] }
        let gain ← (Gen.norm.runParamActivation op [Exp.one] a Exp.one).run' {}
        return { value := -1 + gain.get "width" }
      let trained ← grad "training"
      let sized := trained.least (← grad "init")
      return (trained.value, ← Step.eps r (Exp.normalize [("width", sized.value)]))
    read (some Exp.one) true = .ok (0, some [("width", -1 / 2)]) ∧
    read none false = .ok (-1 / 2, some [("width", -1 / 2)]) ∧
    read (some Exp.one) false = .ok (0, some Exp.one) := by
  decide +kernel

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
    agreeingReads env {} true (.absent (.var .broadcastMean)) (.input 0) e = t.decided env {} ∧
    agreeingReads env {} true (.absent (.var .broadcastMean)) (.input 0) e ≠ e.decided env {} ∧
    eval env (.var .broadcastMean) = pure [] ∧
    (eval (env.withMeans ms) (.sum t (.var .broadcastMean))).run' {} = .ok [[("width", 1)]] ∧
    eval (env.withMeans ms) e = pure [[("width", 2)]] := by
  intro env ms t e
  have h : meanFree env t (.input 0) = true := by decide +kernel
  refine ⟨h, by decide +kernel, by decide +kernel, rfl, ?_, ?_⟩
  · decide +kernel
  exact (meanFree_every h ms (m := some [("width", -1)]) rfl (by decide)).1

/-- An absent mean at the symbolic point, then a present width⁻¹ mean. The result follows the
    substituted input exponent, even at negative values. -/
theorem agreeingReads_subst_witness :
    let env : Env := {
      op := { kind := "" }, xs := [Exp.var 0], p := none,
      ctx := { assumptions := { broadcastMeans := [("", none, false)] } } }
    let ms := [("", some [("width", (-1 : Rat))], false)]
    let a := Expr.input 0
    let m := Expr.var .broadcastMean
    let b := Expr.maxOf (.cat (.sum a m) a)
    let c := Cond.absent m
    env.Fixed ∧ branchesAgree env a b = true ∧ agreeingReads env {} true c a b ≠ b.decided env {} ∧
    ∀ q : Rat, ∃ x : Exp, eval ((env.subst "width" fun _ => q).withMeans ms) (.ite c a b) = pure [x] ∧
      x.get "width" = q := by
  intro env ms a m b c
  have hf : env.Fixed := by
    constructor
    · intro u
      cases u <;> simp [env, Env.attr]
    · simp [env]
    · simp [env]
    · intro v hv s ts s' h t ht
      have hp : Exp.one.Plain := by simp [Exp.Plain, Exp.Canon, Exp.one, Exp.get_nil]
      cases v <;> first
        | contradiction
        | (change Except.ok ([], s) = Except.ok (ts, s') at h
           cases h
           cases ht)
        | (change Except.ok ([Exp.one], s) = Except.ok (ts, s') at h
           cases h
           simp only [List.mem_singleton] at ht
           exact ht.symm ▸ hp)
  have hag : branchesAgree env a b = true := by decide +kernel
  have hr : agreeingReads env {} true c a b ≠ b.decided env {} := by decide +kernel
  refine ⟨hf, hag, hr, fun q => ⟨(Exp.var 0).subst "width" (fun _ => q), ?_, ?_⟩⟩
  · exact agreeingReads_subst (takesA := true) (b := b) hr hag hf "width" (fun _ => q) ms
      (m := some [("width", -1)]) rfl (by decide)
  · rw [Exp.get_subst, Exp.lin_var]
    simp [show Exp.get (Exp.var 0) "width" = 0 by rfl]

end TensorEngine.Rules

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

-- The two claims agree in size. Sharing the second by let must not authorize its unstated premise.
private def broadcastChecks : Bool := Id.run do
  let .ok g := gop ["kind=norm", "in=x", "enc=_", "out=y"] | return false
  let .ok base := parse "" | return false
  let c := { base with ops := [g], axis := "width" }
  let env : Env := {
    op := { kind := "norm", outputName := "y", outputSize := [("width", 2)] }, xs := [], dxs := [none], p := none,
    ctx := { assumptions := { gradientScale := "init", broadcastMeans := [("y", some Exp.one, true)] } } }
  let check (env : Env) (e : Expr) :=
    let result := rowRun c 0 g {} .change "param_activation" none env e
    let attained := attainedRun c 0 g {} .change "param_activation" none env e
    (match result with | .error r => r.family | .ok _ => "ok", attained.isSome)
  let i := Expr.claim Claims.RMS_NORM_OUTPUT (.cons "gain" (.var .outputSize) .nil) false
  let v := Expr.claim Claims.ROUTE_FLIP (.cons "jump" (.var .outputSize) (.cons "excess" .unit .nil)) false
  let m := Expr.var .broadcastMean
  let pick (t : Expr) := Expr.ite (.absent m) i (.maxOf (.cat (.sum t m) i))
  let alt (a : Expr) := Expr.ite (.absent m) a (.maxOf (.cat (.sum i m) i))
  let empty (t : Expr) := Expr.cat i (.prune (.sum (.change 0) t))
  let shared := Expr.letE "r" v (pick (.ref "r"))
  let trained := { env with ctx.assumptions.gradientScale := "training" }
  let grows := pick (.ite (.strIn (.var .gradientScale) ["init"]) (.sum i i) i)
  let hidden := Expr.ite (.flag .hasParam) (.var .stackDepth) .unit
  let large := { trained with ctx.assumptions.broadcastMeans := [("y", some [("width", 1)], true)] }
  return check env (pick i) == ("ok", true) &&
    check env (pick v) == ("unstated premise", false) &&
    check env shared == ("broadcast mean", false) && check trained shared == ("broadcast mean", false) &&
    check trained (alt v) == ("unstated premise", false) &&
    check trained (.letE "r" v (alt (.ref "r"))) == ("broadcast mean", false) &&
    check env (empty v) == ("unstated premise", false) &&
    check env (.letE "r" v (empty (.ref "r"))) == ("symbolic branch", false) &&
    check trained grows == ("ok", true) && (check env grows).1 == "broadcast mean" &&
    (check large (.maxOf (.cat (.sum hidden m) .unit))).1 == "broadcast mean"

#guard broadcastChecks

end TensorEngine.Core.Cert
