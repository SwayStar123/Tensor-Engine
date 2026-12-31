/- The rule language's reading (`Reads`) and its soundness (`reads_sound`), once for every rule written in it
   (`Rules/Lang.lean`).

   `Reads env e q` says the real quantity `q` (a second moment, or the square of a size or multiplier, as a function of
   N) is read by the rule expression `e`: following the expression, a `sum` multiplies its operands' quantities, a `cat`
   adds them, a claim is its real identity on its arguments' quantities (the claims' own content), a branch reads the
   alternative the rule takes, and after an effect what its recorded checks give may be assumed. `reads_sound`: the
   terms the rule evaluates to bound `q` (an upper bound along every ray), once for the whole language: a rule's per-op
   obligation is a `Reads` derivation, whose leaves are its claims' real inequalities (hypotheses here, as in the
   per-op theorems). `GenFwdHyp` is such a derivation for a generated forward rule; `FwdHyp.gen` lifts it to a graph. -/
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Proofs.RuleCheck.RequiresMono
import TensorEngine.Proofs.RuleCheck.RuleRun
import TensorEngine.Rules.Forward

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- Every `require_le` check recorded holds (`solve.evaluate` reports a violated one; `forwardNode` fails). -/
def ChecksHold (s : Effects) : Prop := ∀ b ∈ s.requires, b.1.le b.2 = true

/-- The alternative a `case` takes for the value `v` (`evalCase`). -/
def Cases.select (v : String) : Cases → Option Expr
  | .nil => none
  | .cons values e rest => if values.contains v then some e else Cases.select v rest

/-- A claim argument's value read as a claim input with quantity `Q name`: one term with the scales the claim's
    coefficients need (an upper bound where one is positive, a lower one where one is negative), or absent with a zero
    quantity (an absent change). -/
def ArgScaled (A : Finset String) (r : String → ℝ) (c : Claim) (Q : String → ℝ → ℝ) (name : String) (ts : List Exp) :
    Prop :=
  (ts = [] ∧ ∀ N : ℝ, 1 ≤ N → Q name N = 0) ∨
    ∃ v, ts = [v] ∧ ∀ t ∈ c.terms, ∀ p ∈ t, p.1 = name →
      (0 < p.2 → Upper A r (Q name) v) ∧ (p.2 < 0 → Lower A r (Q name) v)

/-- The names of a claim's arguments. -/
def Args.names : Args → List String
  | .nil => []
  | .cons n _ rest => n :: rest.names

/-- `Reads A r env e q`: the real quantity `q` is read by the rule expression `e` in `env` (module doc). Every
    constructor's quantities are nonnegative where they are multiplied. -/
inductive Reads (A : Finset String) (r : String → ℝ) : Env → Expr → (ℝ → ℝ) → Prop
  /-- an expression whose evaluated terms (whenever its checks hold) are known to bound `q` by a lemma of its own
      (a size, a shared gain) -/
  | leaf {env : Env} {e : Expr} {q : ℝ → ℝ}
      (h : ∀ s ts s', (eval env e).run s = .ok (ts, s') → ChecksHold s' → UpperSum A r q ts) : Reads A r env e q
  /-- the unit `1`: a bounded quantity -/
  | unit {env : Env} {q : ℝ → ℝ} (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K) : Reads A r env .unit q
  | sum {env : Env} {a b : Expr} {q qa qb : ℝ → ℝ} (ha : Reads A r env a qa) (hb : Reads A r env b qb)
      (h0 : Nonneg qa ∧ Nonneg qb) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qa N * qb N)) :
      Reads A r env (.sum a b) q
  | cat {env : Env} {a b : Expr} {q qa qb : ℝ → ℝ} (ha : Reads A r env a qa) (hb : Reads A r env b qb)
      (h0 : Nonneg qa ∧ Nonneg qb) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qa N + qb N)) :
      Reads A r env (.cat a b) q
  /-- a claim on its arguments' quantities; a `present` claim names only arguments (an absent one has quantity 0) -/
  | claim {env : Env} {c : Claim} {args : Args} {present : Bool} {q : ℝ → ℝ} (Q : String → ℝ → ℝ)
      (hQ : ∀ n (N : ℝ), 1 ≤ N → 0 ≤ Q n N)
      (hargs : ∀ s vals s', (evalArgs env args).run s = .ok (vals, s') → ∀ nv ∈ vals, ArgScaled A r c Q nv.1 nv.2)
      (hpos : present = true → ∀ t ∈ c.terms, ∀ p ∈ t, 0 < p.2)
      (hnamed : present = true → ∀ t ∈ c.terms, ∀ p ∈ t, p.1 ∈ args.names)
      (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * claimSum c Q N) : Reads A r env (.claim c args present) q
  /-- one term of a claim (`kept, _ = CLAIM.exponent(...)`): that term's real reading -/
  | termClaim {env : Env} {c : Claim} {args : Args} {i : Nat} {count : Option Nat} {t : List (String × Rat)}
      {q : ℝ → ℝ} (ht : c.terms[i]? = some t) (Q : String → ℝ → ℝ) (hQ : ∀ n (N : ℝ), 1 ≤ N → 0 ≤ Q n N)
      (hargs : ∀ s vals s', (evalArgs env args).run s = .ok (vals, s') → ∀ nv ∈ vals, ArgScaled A r c Q nv.1 nv.2)
      (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * termProd Q N t) :
      Reads A r env (.term (.claim c args false) i count) q
  | iteTrue {env : Env} {c : Cond} {a b : Expr} {q : ℝ → ℝ}
      (hc : ∀ s v s', (holds env c).run s = .ok (v, s') → v = true) (ha : Reads A r env a q) :
      Reads A r env (.ite c a b) q
  | iteFalse {env : Env} {c : Cond} {a b : Expr} {q : ℝ → ℝ}
      (hc : ∀ s v s', (holds env c).run s = .ok (v, s') → v = false) (hb : Reads A r env b q) :
      Reads A r env (.ite c a b) q
  | case {env : Env} {s : Str} {cases : Cases} {v : String} {e : Expr} {q : ℝ → ℝ}
      (hs : ∀ s0 v' s1, (env.str s).run s0 = .ok (v', s1) → v' = v) (hsel : cases.select v = some e)
      (he : Reads A r env e q) : Reads A r env (.case s cases) q
  /-- after an effect, what its checks give (`P`) may be assumed: a run whose checks fail is not a result -/
  | seq {env : Env} {effect next : Expr} {q : ℝ → ℝ} (P : Prop)
      (hP : ∀ s ts s', (eval env effect).run s = .ok (ts, s') → ChecksHold s' → P) (h : P → Reads A r env next q) :
      Reads A r env (.seq effect next) q
  | letE {env : Env} {name : String} {value body : Expr} {q : ℝ → ℝ}
      (h : ∀ s tv s', (eval env value).run s = .ok (tv, s') →
        Reads A r { env with bound := (name, tv) :: env.bound } body q) :
      Reads A r env (.letE name value body) q
  | need {env : Env} {e : Expr} {what : String} {q : ℝ → ℝ} (h : Reads A r env e q) : Reads A r env (.need e what) q
  | maxOf {env : Env} {e : Expr} {q : ℝ → ℝ} (h : Reads A r env e q) : Reads A r env (.maxOf e) q
  /-- The selected operand bounds `q`; when the operands cross, evaluation conservatively selects the second. -/
  | saturate {env : Env} {a b : Expr} {q : ℝ → ℝ}
      (ha : Reads A r env.atExact a q) (hb : Reads A r env b q) : Reads A r env (.saturate a b) q

/-! ### Reading a run -/

theorem checksHold_of_kr {α : Type} {m : RuleM α} (hm : KR m) {s s' : Effects} {a : α}
    (h : m.run s = .ok (a, s')) (hc : ChecksHold s') : ChecksHold s := fun b hb => hc b ((hm s a s' h).subset hb)

theorem sum_flatMap_add (N : ℝ) (hN : 1 ≤ N) (xs ys : List Exp) :
    (((xs.flatMap fun x => ys.map x.add).map fun t => N ^ (2 * val A r t)).sum)
      = (xs.map fun t => N ^ (2 * val A r t)).sum * (ys.map fun t => N ^ (2 * val A r t)).sum := by
  have hN0 : 0 < N := by linarith
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hx : ((ys.map x.add).map fun t => N ^ (2 * val A r t)).sum
        = N ^ (2 * val A r x) * (ys.map fun t => N ^ (2 * val A r t)).sum := by
      rw [List.map_map, ← List.sum_map_mul_left]
      congr 1
      apply List.map_congr_left
      intro t _
      simp only [Function.comp, val_add]
      rw [mul_add, Real.rpow_add hN0]
    simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons, ih, hx]
    ring

/-- A `sum`: the product of two bounded quantities is bounded by the cartesian sum of the terms. -/
theorem upperSum_flatMap_add {q qa qb : ℝ → ℝ} {xs ys : List Exp} (ha : UpperSum A r qa xs) (hb : UpperSum A r qb ys)
    (h0 : Nonneg qa ∧ Nonneg qb) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qa N * qb N)) :
    UpperSum A r q (xs.flatMap fun x => ys.map x.add) := by
  obtain ⟨Ca, hCa0, hCa⟩ := upperSum_nonneg_const ha
  obtain ⟨Cb, hCb0, hCb⟩ := upperSum_nonneg_const hb
  refine ⟨max K 0 * (Ca * Cb), fun N hN => ?_⟩
  rw [sum_flatMap_add N hN]
  have hSa := upperSum_nonneg_sum (A := A) (r := r) N hN xs
  have hSb := upperSum_nonneg_sum (A := A) (r := r) N hN ys
  calc q N ≤ K * (qa N * qb N) := h N hN
    _ ≤ max K 0 * (qa N * qb N) :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) (mul_nonneg (h0.1 N hN) (h0.2 N hN))
    _ ≤ max K 0 * ((Ca * (xs.map fun t => N ^ (2 * val A r t)).sum) * (Cb * (ys.map fun t => N ^ (2 * val A r t)).sum)) := by
        apply mul_le_mul_of_nonneg_left _ (le_max_right _ _)
        exact mul_le_mul (hCa N hN) (hCb N hN) (h0.2 N hN) (mul_nonneg hCa0 hSa)
    _ = _ := by ring

/-- A `cat`: the sum of two bounded quantities is bounded by the concatenated terms. -/
theorem upperSum_cat {q qa qb : ℝ → ℝ} {xs ys : List Exp} (ha : UpperSum A r qa xs) (hb : UpperSum A r qb ys)
    (h0 : Nonneg qa ∧ Nonneg qb) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qa N + qb N)) :
    UpperSum A r q (xs ++ ys) :=
  upperSum_append (q1 := fun N => max K 0 * qa N) (q2 := fun N => max K 0 * qb N)
    (upperSum_of_le ha (max K 0) (fun N _ => le_refl _) h0.1) (upperSum_of_le hb (max K 0) (fun N _ => le_refl _) h0.2)
    fun N hN => (h N hN).trans (by
      rw [← mul_add]
      exact mul_le_mul_of_nonneg_right (le_max_left _ _) (add_nonneg (h0.1 N hN) (h0.2 N hN)))

theorem upperSum_maxList (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} (h : UpperSum A r q ts) :
    UpperSum A r q (maxList ts).toList := by
  cases hm : maxList ts with
  | none =>
    cases ts with
    | nil => simpa using h
    | cons t ts => simp [maxList] at hm
  | some m => exact upperSum_single (upper_of_upperSum hr h hm)

theorem evalCase_select (env : Env) (v : String) :
    ∀ (cs : Cases) (e : Expr), cs.select v = some e → evalCase env v cs = eval env e
  | .nil, e, h => by simp [Cases.select] at h
  | .cons values e' rest, e, h => by
    by_cases hv : values.contains v = true
    · simp only [Cases.select, hv, ite_true, Option.some.injEq] at h
      subst h
      simp only [evalCase, hv, ite_true]
    · simp only [Cases.select, hv] at h
      simp only [evalCase, hv]
      exact evalCase_select env v rest e h

theorem evalCase_none (env : Env) (v : String) :
    ∀ (cs : Cases), cs.select v = none → ∀ (s : Effects) (r : List Exp × Effects), (evalCase env v cs).run s ≠ .ok r
  | .nil, _, s, r => by
    simp only [evalCase]
    intro h
    cases h
  | .cons values e' rest, h, s, r => by
    by_cases hv : values.contains v = true
    · simp only [Cases.select, hv, ite_true] at h
      cases h
    · simp only [Cases.select, hv] at h
      simp only [evalCase, hv]
      exact evalCase_none env v rest h s r

/-- The environment of a claim's arguments, each absent or one term. -/
def singles (vals : List (String × List Exp)) : List (String × Exp) :=
  vals.filterMap fun nv => nv.2.head?.map (nv.1, ·)

theorem ArgScaled.length_le {c : Claim} {Q : String → ℝ → ℝ} {name : String} {ts : List Exp}
    (h : ArgScaled A r c Q name ts) : ts.length ≤ 1 := by
  rcases h with ⟨rfl, _⟩ | ⟨v, rfl, _⟩ <;> simp

theorem combinations_singles :
    ∀ vals : List (String × List Exp), (∀ nv ∈ vals, nv.2.length ≤ 1) → combinations vals = [singles vals]
  | [], _ => rfl
  | (n, ts) :: rest, h => by
    have ih := combinations_singles rest (fun nv hnv => h nv (List.mem_cons_of_mem _ hnv))
    have hl := h (n, ts) List.mem_cons_self
    match ts, hl with
    | [], _ =>
      simp only [combinations]
      rw [ih]
      rfl
    | [t], _ => simp [combinations, singles, ih]

theorem lookupE_singles {vals : List (String × List Exp)} {n : String} {v : Exp}
    (h : lookupE (singles vals) n = some v) : ∃ nv ∈ vals, nv.1 = n ∧ nv.2.head? = some v := by
  unfold lookupE at h
  obtain ⟨⟨n', v'⟩, hf, hv⟩ := Option.map_eq_some_iff.mp h
  have hmem := List.mem_of_find?_eq_some hf
  have hn := List.find?_some hf
  obtain ⟨nv, hnv, hnv2⟩ := List.mem_filterMap.mp hmem
  obtain ⟨w, hw, hw2⟩ := Option.map_eq_some_iff.mp hnv2
  simp only [Prod.mk.injEq] at hw2 hv
  simp only [beq_iff_eq] at hn
  obtain ⟨rfl, rfl⟩ := hw2
  subst hv
  exact ⟨nv, hnv, hn, hw⟩

theorem scaled_singles {c : Claim} {Q : String → ℝ → ℝ} {vals : List (String × List Exp)}
    (hv : ∀ nv ∈ vals, ArgScaled A r c Q nv.1 nv.2) : ∀ t ∈ c.terms, Scaled A r Q (singles vals) t := by
  intro t ht p hp v hlook
  obtain ⟨nv, hnv, hn, hh⟩ := lookupE_singles hlook
  rcases hv nv hnv with ⟨hnil, _⟩ | ⟨v', hts, hall⟩
  · rw [hnil] at hh; simp at hh
  · rw [hts] at hh
    simp only [List.head?_cons, Option.some.injEq] at hh
    subst hh
    have := hall t ht p hp hn.symm
    rw [hn] at this
    exact this

theorem claimTerms_single (c : Claim) (vals : List (String × List Exp)) (present : Bool) (e : List (String × Exp))
    (hcomb : combinations vals = [e]) {s : Effects} {ts : List Exp} {s' : Effects}
    (h : (claimTerms c vals present).run s = .ok (ts, s')) :
    (if present then c.present (e.map fun (n, v) => (n, some v)) else c.exponent e).run s = .ok (ts, s') := by
  unfold claimTerms at h
  obtain ⟨_, _, hr, hf⟩ := run_bind_ok' _ _ _ _ _ h
  obtain rfl := refuseNegated_run c vals hr
  rw [hcomb] at hf
  simp only [List.foldlM_cons, List.foldlM_nil, List.nil_append] at hf
  cases present <;> simpa using hf

theorem evalArgs_names (env : Env) :
    ∀ (a : Args) {s : Effects} {vals : List (String × List Exp)} {s' : Effects},
      (evalArgs env a).run s = .ok (vals, s') → vals.map Prod.fst = a.names
  | .nil, s, vals, s', h => by
    simp only [evalArgs] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    rfl
  | .cons n e rest, s, vals, s', h => by
    simp only [evalArgs] at h
    obtain ⟨ts, s1, -, h2⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨vs, s2, h3, h4⟩ := run_bind_ok' _ _ _ _ _ h2
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h4)
    simp [Args.names, evalArgs_names env rest h3]

theorem claim_run {Q : String → ℝ → ℝ} {env : Env} {c : Claim} {args : Args} {present : Bool} {s : Effects}
    {ts : List Exp} {s' : Effects}
    (hargs : ∀ s vals s', (evalArgs env args).run s = .ok (vals, s') → ∀ nv ∈ vals, ArgScaled A r c Q nv.1 nv.2)
    (h : (eval env (.claim c args present)).run s = .ok (ts, s')) :
    ∃ vals s1, (∀ nv ∈ vals, ArgScaled A r c Q nv.1 nv.2) ∧ vals.map Prod.fst = args.names ∧
      (if present then c.present ((singles vals).map fun (n, v) => (n, some v)) else c.exponent (singles vals)).run s1
        = .ok (ts, s') := by
  simp only [eval] at h
  obtain ⟨vals, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  have hv := hargs _ _ _ h1
  exact ⟨vals, s1, hv, evalArgs_names env args h1,
    claimTerms_single c vals present _ (combinations_singles vals fun nv hnv => (hv nv hnv).length_le) h2⟩

theorem term_run {env : Env} {e : Expr} {i : Nat} {count : Option Nat} {s : Effects} {ts : List Exp} {s' : Effects}
    (h : (eval env (.term e i count)).run s = .ok (ts, s')) :
    ∃ ts0 s1 m, (eval env e).run s = .ok (ts0, s1) ∧ ts0[i]? = some m ∧ ts = [m] := by
  simp only [eval] at h
  obtain ⟨ts0, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  cases hi : ts0[i]? with
  | none =>
    exfalso
    cases count with
    | none => simp [nth, need, hi] at h2; cases h2
    | some n => by_cases hl : (ts0.length != n) = true <;> simp [hl, nth, need, hi] at h2 <;> cases h2
  | some m =>
    refine ⟨ts0, s1, m, h1, hi, ?_⟩
    cases count with
    | none => simp [nth, need, hi] at h2; exact (Prod.mk.inj (Except.ok.inj h2)).1.symm
    | some n =>
      by_cases hl : (ts0.length != n) = true
      · simp [hl, nth, need, hi] at h2; cases h2
      · simp [hl, nth, need, hi] at h2; exact (Prod.mk.inj (Except.ok.inj h2)).1.symm

theorem forall₂_getElem {α β : Type} {R : α → β → Prop} {l1 : List α} {l2 : List β} (hf : List.Forall₂ R l1 l2) :
    ∀ (i : Nat) (a : α) (b : β), l1[i]? = some a → l2[i]? = some b → R a b := by
  induction hf with
  | nil => intro i a b h; simp at h
  | cons hab _ ih =>
    intro i a b h1 h2
    cases i with
    | zero => simp at h1 h2; subst h1; subst h2; exact hab
    | succ i => exact ih i a b h1 h2

theorem exponent_getElem (c : Claim) (env : List (String × Exp)) (ts : List Exp) (s s' : Effects)
    (h : (c.exponent env).run s = .ok (ts, s')) (i : Nat) (t : List (String × Rat)) (m : Exp)
    (ht : c.terms[i]? = some t) (hm : ts[i]? = some m) : c.termValue env t = .ok m := by
  unfold Claim.exponent at h
  simp only [StateT.run, StateT.lift] at h
  cases hm' : c.terms.mapM (c.termValue env) with
  | error e => rw [hm'] at h; cases h
  | ok v =>
    rw [hm'] at h
    cases h
    exact forall₂_getElem (mapM_forall₂ _ _ _ hm') i t m ht hm

theorem oneTerm_eq {ts : List Exp} {x : Exp} {s s' : Effects} (h : (oneTerm ts).run s = .ok (x, s')) :
    ts = [x] := by
  match ts, h with
  | [t], h =>
    have h' : (t, s) = (x, s') := Except.ok.inj h
    rw [(Prod.mk.inj h').1]
  | [], h => cases h
  | _ :: _ :: _, h => cases h

/-- **Soundness of the rule language.** If `q` is read by `e`, every successful evaluation of `e` whose `require_le`
    checks hold gives terms that bound `q` (`q N ≤ C Σ_t N^(2 val t)`). -/
theorem reads_sound (hr : ∀ a, 0 ≤ r a) {env : Env} {e : Expr} {q : ℝ → ℝ} (h : Reads A r env e q) :
    ∀ s ts s', (eval env e).run s = .ok (ts, s') → ChecksHold s' → UpperSum A r q ts := by
  induction h with
  | leaf h => intro s ts s' hrun hc; exact h s ts s' hrun hc
  | @unit env q K h =>
    intro s ts s' hrun _
    simp only [eval] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact upperSum_single ⟨K, fun N hN => by simpa using h N hN⟩
  | @sum env a b q qa qb ha hb h0 K h iha ihb =>
    intro s ts s' hrun hc
    simp only [eval] at hrun
    obtain ⟨xs, s1, h1, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨ys, s2, h2, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact upperSum_flatMap_add (iha s xs s1 h1 (checksHold_of_kr (kr_eval env b) h2 hc)) (ihb s1 ys s2 h2 hc) h0 K h
  | @cat env a b q qa qb ha hb h0 K h iha ihb =>
    intro s ts s' hrun hc
    simp only [eval] at hrun
    obtain ⟨xs, s1, h1, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨ys, s2, h2, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact upperSum_cat (iha s xs s1 h1 (checksHold_of_kr (kr_eval env b) h2 hc)) (ihb s1 ys s2 h2 hc) h0 K h
  | @claim env c args present q Q hQ hargs hpos hnamed K h =>
    intro s ts s' hrun hc
    obtain ⟨vals, s1, hv, hnames, hcl⟩ := claim_run hargs hrun
    cases present with
    | false =>
      simp only [Bool.false_eq_true, ite_false] at hcl
      exact exponent_sound c _ ts s1 s' hcl Q (fun _ _ p _ => hQ p.1) (scaled_singles hv) q ⟨K, h⟩
    | true =>
      simp only [ite_true] at hcl
      refine present_sound c _ ts s1 s' hcl Q (fun _ _ p _ => hQ p.1) ?_ ?_ q ⟨K, h⟩
      · rw [filterMap_some_pairs]; exact scaled_singles hv
      · intro t ht hd N hN
        rw [filterMap_some_pairs] at hd
        obtain ⟨p, hp, hnot⟩ : ∃ p ∈ t, ¬ ((singles vals).any (·.1 == p.1)) = true := by
          simpa [List.all_eq_false] using hd
        have hpos' := hpos rfl t ht p hp
        obtain ⟨nv, hnv, hn⟩ := List.mem_map.mp (hnames ▸ hnamed rfl t ht p hp)
        rcases hv nv hnv with ⟨hnil, hz⟩ | ⟨v, hts, _⟩
        · exact termProd_eq_zero Q N t p hp hpos' (by rw [← hn]; exact hz N hN)
        · exact absurd (List.any_eq_true.mpr ⟨(nv.1, v), List.mem_filterMap.mpr ⟨nv, hnv, by simp [hts]⟩, by simp [hn]⟩) hnot
  | @termClaim env c args i count t q ht Q hQ hargs K h =>
    intro s ts s' hrun hc
    obtain ⟨ts0, s1, m, h1, hm, rfl⟩ := term_run hrun
    obtain ⟨vals, s2, hv, -, hcl⟩ := claim_run hargs h1
    simp only [Bool.false_eq_true, ite_false] at hcl
    obtain ⟨hval, hl⟩ := termValue_val (A := A) (r := r) (exponent_getElem c _ ts0 s2 s1 hcl i t m ht hm)
    obtain ⟨D, hD0, hD⟩ := termProd_le Q (singles vals) t (fun p _ N hN => hQ p.1 N hN)
      (scaled_singles hv t (List.mem_of_getElem? ht)) hl
    refine ⟨max K 0 * D, fun N hN => ?_⟩
    have hP0 : 0 ≤ termProd Q N t := List.prod_nonneg fun y hy => by
      obtain ⟨p, _, rfl⟩ := List.mem_map.mp hy
      exact Real.rpow_nonneg (hQ p.1 N hN) _
    calc q N ≤ K * termProd Q N t := h N hN
      _ ≤ max K 0 * termProd Q N t := mul_le_mul_of_nonneg_right (le_max_left _ _) hP0
      _ ≤ max K 0 * (D * N ^ (2 * termExp A r (singles vals) t)) :=
          mul_le_mul_of_nonneg_left (hD N hN) (le_max_right _ _)
      _ = max K 0 * D * ([m].map fun t => N ^ (2 * val A r t)).sum := by rw [List.map_singleton, List.sum_singleton, hval]; ring
  | @iteTrue env c a b q hc ha iha =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨v, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain rfl := hc s v s1 h1
    exact iha s1 ts s' h2 hcs
  | @iteFalse env c a b q hc hb ihb =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨v, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain rfl := hc s v s1 h1
    exact ihb s1 ts s' h2 hcs
  | @case env sx cases v e q hs hsel he ihe =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨v', s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain rfl := hs s v' s1 h1
    rw [evalCase_select env v' cases e hsel] at h2
    exact ihe s1 ts s' h2 hcs
  | @seq env effect next q P hP h ih =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨_, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    exact ih (hP s _ s1 h1 (checksHold_of_kr (kr_eval env next) h2 hcs)) s1 ts s' h2 hcs
  | @letE env name value body q h ih =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨tv, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    exact ih s tv s1 h1 s1 ts s' h2 hcs
  | @need env e what q h ih =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨ts0, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    by_cases hemp : ts0.isEmpty = true
    · simp only [hemp, ite_true] at h2
      cases h2
    · simp only [hemp] at h2
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h2)
      exact ih s _ _ h1 hcs
  | @maxOf env e q h ih =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨ts0, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h2)
    exact upperSum_maxList hr (ih s ts0 s1 h1 hcs)
  | @saturate env a b q ha hb iha ihb =>
    intro s ts s' hrun hcs
    simp only [eval] at hrun
    obtain ⟨ta, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨x, s2, h3, h4⟩ := run_bind_ok' _ _ _ _ _ h2
    obtain ⟨tb, s3, h5, h6⟩ := run_bind_ok' _ _ _ _ _ h4
    obtain ⟨y, s4, h7, h8⟩ := run_bind_ok' _ _ _ _ _ h6
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h8)
    obtain rfl := oneTerm_eq h3
    obtain rfl := oneTerm_eq h7
    by_cases hxy : x.le y = true
    · simp only [hxy, ite_true]
      exact iha s [x] s1 h1 (checksHold_of_kr (kr_oneTerm [x]) h3
        (checksHold_of_kr (kr_eval env b) h5 (checksHold_of_kr (kr_oneTerm [y]) h7 hcs)))
    · simp only [hxy]
      exact ihb s2 [y] s3 h5 (checksHold_of_kr (kr_oneTerm [y]) h7 hcs)

/-- A forward op whose primitive's forward rule is generated, and whose output's quantity is read by that rule from any
    input scales its inputs' quantities have. -/
def GenFwdHyp (A : Finset String) (r : String → ℝ) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx)
    (qIn : List (ℝ → ℝ)) (qOut : ℝ → ℝ) : Prop :=
  ∃ rs, Gen.forwardRules op.kind = some rs ∧
    ∀ es, List.Forall₂ (fun q e => Upper A r q e) qIn es → Reads A r { op, xs := es, p, ctx } rs.forward qOut

theorem forwardPrim_gen {op : OpInfo} {xs : List Exp} {p : Option ParamScales} {ctx : Ctx} {rs : RuleSet}
    (h : Gen.forwardRules op.kind = some rs) : forwardPrim op xs p ctx = rs.runForward op xs p ctx := by
  unfold forwardPrim
  rw [h]

/-- The kinds whose generated forward rule is its input: the stream marker, a stop-gradient, a spatial pool and a depth
    stack. -/
def identityKinds : List String := ["stream", "stop_gradient", "spatial_pool", "depth_stack"]

theorem identity_rule_sets : ∀ k ∈ identityKinds, ∃ rs, Gen.forwardRules k = some rs ∧ rs.forward = .input 0 := by
  intro k hk
  simp only [identityKinds, List.mem_cons, List.not_mem_nil, or_false] at hk
  rcases hk with rfl | rfl | rfl | rfl <;> exact ⟨_, rfl, rfl⟩

/-- **`GenFwdHyp` for a rule that is its input** (`identityKinds`): the output's quantity is at most its input's. -/
theorem genFwdHyp_identity (op : OpInfo) (p : Option ParamScales) (ctx : Ctx) (hk : op.kind ∈ identityKinds)
    (qx qy : ℝ → ℝ) (rest : List (ℝ → ℝ)) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ qx N) :
    GenFwdHyp A r op p ctx (qx :: rest) qy := by
  obtain ⟨rs, hrs, hf⟩ := identity_rule_sets _ hk
  refine ⟨rs, hrs, fun es hes => ?_⟩
  cases hes with
  | cons hx _ =>
    rw [hf]
    refine Reads.leaf fun s ts s' hrun _ => ?_
    simp [eval, nth, need] at hrun
    obtain ⟨rfl, -⟩ := hrun
    obtain ⟨C, hC⟩ := upperSum_single hx
    exact ⟨C, fun N hN => (hid N hN).trans (hC N hN)⟩

end TensorEngine.Rules
