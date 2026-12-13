/- Soundness of the rule language, once for every rule written in it (`Rules/Lang.lean`).

   `Reads env e q` says the real quantity `q` (a second moment, or the square of a size or multiplier, as a function of
   N) is read by the rule expression `e`: following the expression, a `sum` multiplies its operands' quantities, a `cat`
   adds them, a claim is its real identity on its arguments' quantities (the claims' own content), a branch reads the
   alternative the rule takes, and after an effect what its recorded checks give may be assumed. `reads_sound`: the
   terms the rule evaluates to bound `q` (an upper bound along every ray), once for the whole language: a rule's per-op
   obligation is a `Reads` derivation, whose leaves are its claims' real inequalities (hypotheses here, as in the
   per-op theorems). `generated_forward_graph_sound` lifts it to a graph of ops whose forward rules are generated
   (`Gen.forwardRules`), each with either `GenFwdHyp` (a `Reads` derivation) or the per-op hypotheses `FwdHyp` (the
   per-op theorems now run the generated rules too). `GenFwdHyp` is built for every activation at once
   (`genFwdHyp_act`: no activation is named, the selected claim's real reading `hid` is a hypothesis, derived from the
   claims by the Link3 theorems as for `FwdHyp`'s act constructors), for a rule that is
   its input (`genFwdHyp_identity`: stream, stop_gradient, spatial_pool, depth_stack; `FwdHyp` lacks the last
   three) and for the linear op at init; `exGraph_bounds` runs the graph theorem on a concrete linear -> relu ->
   linear chain. -/
import TensorEngine.Proofs.RuleCheck.ActBounded
import TensorEngine.Proofs.RuleCheck.BridgeGraph
import TensorEngine.Proofs.RuleCheck.WitnessNet
import TensorEngine.Rules.Examples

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
  rw [hcomb] at h
  simp only [List.foldlM_cons, List.foldlM_nil, List.nil_append] at h
  cases present <;> simpa using h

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

/-- A forward op whose primitive's forward rule is generated, with a weight that has no pretrained grown part, and
    whose output's quantity is read by that rule from any input scales its inputs' quantities have. -/
def GenFwdHyp (A : Finset String) (r : String → ℝ) (o : FOp) (qIn : List (ℝ → ℝ)) (qOut : ℝ → ℝ) : Prop :=
  ∃ rs, Gen.forwardRules o.op.kind = some rs ∧ pretrainedShape o.p = false ∧
    ∀ es, List.Forall₂ (fun q e => Upper A r q e) qIn es →
      Reads A r { op := o.op, xs := es, p := o.p, ctx := o.ctx } rs.forward qOut

theorem forwardPrim_gen {op : OpInfo} {xs : List Exp} {p : Option ParamScales} {ctx : Ctx} {rs : RuleSet}
    (h : Gen.forwardRules op.kind = some rs) : forwardPrim op xs p ctx = rs.runForward op xs p ctx := by
  unfold forwardPrim
  rw [h]

/-- **Graph soundness of the generated forward rules.** In a graph each of whose ops either has its per-op hypotheses
    (`FwdHyp`) or runs a generated forward rule read by it (`GenFwdHyp`: in the end, the claims its rule reads, on the
    real quantities), with inputs at their scales,
    every tensor's second moment has the scale the forward propagation computes, whenever propagation succeeds (every
    rule applies and every `require_le` check holds). -/
theorem generated_forward_graph_sound (hr : ∀ a, 0 ≤ r a) (q : Nat → ℝ → ℝ) (ops : List FOp) (env final : List Exp)
    (h : propagate env (ops.map fun o => forwardNode o.op o.inputs o.p o.ctx) = some final)
    (henv : ∀ i (hi : i < env.length), Upper A r (q i) env[i])
    (hyp : ∀ k (hk : k < ops.length),
      FwdHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q) (q (env.length + k)) ∨
        GenFwdHyp A r ops[k] (ops[k].inputs.map q) (q (env.length + k))) :
    ∀ i (hi : i < final.length), Upper A r (q i) final[i] := by
  refine graph_sound q _ env final h henv fun k hk => ?_
  simp only [List.length_map] at hk
  simp only [List.getElem_map]
  rcases hyp k hk with hf | ⟨rs, hrs, hng, hread⟩
  · exact forwardNode_localSound hr hf _
  intro es e he hes
  obtain ⟨ts, eff, hrun, hchk, hmax⟩ := forwardNode_ok he
  rw [forward_of_noGrown hng] at hrun
  rw [forwardPrim_gen hrs] at hrun
  exact upper_of_upperSum hr (reads_sound hr (hread es hes) {} ts eff hrun hchk) hmax

/-- A `case` is read through the alternative it selects for the string it takes (`none`: the rule fails). -/
theorem reads_case {env : Env} {sx : Str} {cases : Cases} {q : ℝ → ℝ} (v : String)
    (hs : ∀ s0 v' s1, (env.str sx).run s0 = .ok (v', s1) → v' = v)
    (hall : ∀ e, cases.select v = some e → Reads A r env e q) : Reads A r env (.case sx cases) q := by
  cases hsel : cases.select v with
  | some e => exact Reads.case hs hsel (hall e hsel)
  | none =>
    refine Reads.leaf fun s ts s' hrun _ => ?_
    simp only [eval] at hrun
    obtain ⟨v', s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain rfl := hs s v' s1 h1
    exact absurd h2 (evalCase_none env v' cases hsel s1 (ts, s'))

/-- Every alternative of the cases satisfies `P`. -/
def Cases.All (P : Expr → Prop) : Cases → Prop
  | .nil => True
  | .cons _ e rest => P e ∧ Cases.All P rest

theorem Cases.select_all {P : Expr → Prop} {v : String} {e : Expr} :
    ∀ {cs : Cases}, Cases.All P cs → cs.select v = some e → P e
  | .nil, _, h => by simp [Cases.select] at h
  | .cons values e' rest, hall, h => by
    by_cases hv : values.contains v = true
    · simp only [Cases.select, hv, ite_true, Option.some.injEq] at h
      subst h
      exact hall.1
    · simp only [Cases.select, hv] at h
      exact Cases.select_all hall.2 h

/-- The claim `c` of the act op's input as a rule alternative. -/
abbrev actClaimOf (c : Claim) : Expr := .claim c (.cons "x" (.input 0) .nil) false

/-- The input-law flags an act rule branches on (`act._by_fn`), which `Env.flag` reads off the op (`opFlag`). -/
def ActFlag (f : Flag) : Prop := f = .nonpositiveInput ∨ f = .subgaussianInput

/-- An input-law flag's value on the op. -/
def opFlag (op : OpInfo) : Flag → Bool
  | .nonpositiveInput => op.nonpositiveInput
  | .subgaussianInput => op.subgaussianInput
  | _ => false

/-- The act rule reads claim `c` of its input: directly, or down the arms of its input-law `ite`s that the op's
    flags select. -/
inductive ActClaim (op : OpInfo) : Expr → Claim → Prop
  | leaf (c : Claim) : ActClaim op (actClaimOf c) c
  | yes {f a b c} : opFlag op f = true → ActClaim op a c → ActClaim op (.ite (.flag f) a b) c
  | no {f a b c} : opFlag op f = false → ActClaim op b c → ActClaim op (.ite (.flag f) a b) c

/-- A claim with nonnegative coefficients (so it needs only an upper bound on the input). -/
def NonnegClaim (c : Claim) : Prop := ∀ t ∈ c.terms, ∀ p ∈ t, 0 ≤ p.2

/-- A claim of the act op's input with nonnegative coefficients, or an input-law `ite` of two such trees. -/
inductive ActTree : Expr → Prop
  | leaf {c} : NonnegClaim c → ActTree (actClaimOf c)
  | node {f a b} : ActFlag f → ActTree a → ActTree b → ActTree (.ite (.flag f) a b)

/-- An alternative of the act rule: the input itself or a claim tree (`ActTree`). -/
def ActAlt (e : Expr) : Prop := e = .input 0 ∨ ActTree e

/-- The alternatives of the generated act forward rule's `case` over the activation (after its bounded-input check). -/
def actForwardCases : Cases :=
  match Gen.act.forward with
  | .seq _ (.case _ cases) => cases
  | _ => .nil

theorem actForwardCases_alts : Cases.All ActAlt actForwardCases := by
  simp only [actForwardCases, Gen.act, Cases.All, ActAlt]
  repeat' apply And.intro
  all_goals first | exact trivial | exact Or.inl trivial | refine Or.inr ?_
  repeat' first | apply ActTree.node | apply ActTree.leaf
  all_goals first
    | exact Or.inl rfl
    | exact Or.inr rfl
    | simp [NonnegClaim, Claims.BOUNDED_DECAY_FORWARD, Claims.ACT_BOUNDED_FORWARD,
             Claims.ACT_HARDSIGMOID_FORWARD, Claims.ACT_RELU_FORWARD, Claims.ACT_SIGMOID_FORWARD,
             Claims.ACT_SOFTPLUS_FORWARD, Claims.ACT_ABS_FORWARD, Claims.ACT_EXP_FORWARD,
             Claims.ACT_EXP_SUBGAUSSIAN_FORWARD, Claims.ACT_EXP_NONPOSITIVE_FORWARD, Claims.ACT_LEAKY_RELU_FORWARD,
             Claims.ACT_SQRT_FORWARD]

/-- A claim tree (`ActTree`) is read by the claim the op's flags select, given that each such claim is. -/
theorem actTree_reads {op : OpInfo} {xs : List Exp} {p : Option ParamScales} {ctx : Ctx} {qy : ℝ → ℝ} {e₀ : Expr}
    (hclaim : ∀ c, ActClaim op e₀ c → NonnegClaim c → Reads A r { op, xs, p, ctx } (actClaimOf c) qy)
    {e : Expr} (ht : ActTree e) : (∀ c, ActClaim op e c → ActClaim op e₀ c) → Reads A r { op, xs, p, ctx } e qy := by
  induction ht with
  | leaf hnn => exact fun hsub => hclaim _ (hsub _ (.leaf _)) hnn
  | @node f a b hf _ _ iha ihb =>
    intro hsub
    cases hv : opFlag op f
    · refine Reads.iteFalse (fun s v s' h => ?_) (ihb fun c hc => hsub c (.no hv hc))
      rcases hf with rfl | rfl <;> simp only [opFlag] at hv <;> simp [holds, Env.flag, hv] at h <;>
        exact (Prod.mk.inj (ok_pure_inj h)).1.symm
    · refine Reads.iteTrue (fun s v s' h => ?_) (iha fun c hc => hsub c (.yes hv hc))
      rcases hf with rfl | rfl <;> simp only [opFlag] at hv <;> simp [holds, Env.flag, hv] at h <;>
        exact (Prod.mk.inj (ok_pure_inj h)).1.symm

theorem act_forward_shape : Gen.act.forward
    = .seq (.ite (.strIn (.var .fn) actBoundedFns) (.regime (.input 0) .unit true "input") .none)
      (.case (.var .fn) actForwardCases) :=
  rfl

/-- **Every activation at once.** For an act op and an input of scale `x`, the generated forward rule is read from the
    real reading `hid` of whichever claim the generated rule selects for `op.fn` (`qy ≤ K Σ_terms Π qx^coef`), or of
    `qy ≤ K qx` for an activation without one (output ~ input). `hid` may use that the input is bounded when the rule
    checks it is O(1) (`actBoundedFns`): a claim without input terms (sigmoid, softplus, ...) holds only there. No
    activation is named here, so a new one in the registry needs no new theorem here; `hid` stays a hypothesis
    (derived from the claims by the Link3 theorems). Under the input-law `ite`s, `hid` is asked only of the claim
    the op's flags select (`ActClaim`). -/
theorem act_forward_reads (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (x : Exp) (rest : List Exp) (p : Option ParamScales)
    (ctx : Ctx) (qx qy : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx)
    (hid : ∀ e, Cases.select op.fn actForwardCases = some e →
      (op.fn ∈ actBoundedFns → ∃ C, ∀ N : ℝ, 1 ≤ N → qx N ≤ C) → ∃ K : ℝ,
      (e = .input 0 → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) ∧
      (∀ c, ActClaim op e c → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * claimSum c (fun _ => qx) N)) :
    Reads A r { op, xs := x :: rest, p, ctx } Gen.act.forward qy := by
  rw [act_forward_shape]
  refine Reads.seq (op.fn ∈ actBoundedFns → (x.add Exp.one).le Exp.one = true) (fun s ts s' hrun hc hm => ?_) fun hb =>
    reads_case op.fn (fun s0 v' s1 hs => (Prod.mk.inj (ok_pure_inj hs)).1.symm) fun e hsel => ?_
  · simp [eval, holds, Env.str, nth, need, requireAll_run] at hrun
    rw [if_pos hm] at hrun
    obtain ⟨u, h1, -⟩ := run_map_ok _ _ _ _ _ hrun
    have hreq : (requireLe (x.add Exp.one) Exp.one).run s
        = .ok (PUnit.unit, { requires := s.requires ++ [(x.add Exp.one, Exp.one)], emits := s.emits }) := rfl
    rw [hreq] at h1
    cases h1
    exact hc (x.add Exp.one, Exp.one) (by simp)
  obtain ⟨K, hK1, hK2⟩ := hid e hsel fun hm => bounded_of_upper hr hx
    ((le_true_iff _ _).mpr fun a => by simpa using (le_true_iff _ _).mp (hb hm) a)
  have hclaim : ∀ c, ActClaim op e c → NonnegClaim c →
      Reads A r { op, xs := x :: rest, p, ctx } (actClaimOf c) qy := by
    intro c hc hnn
    refine Reads.claim (fun _ => qx) (fun _ N hN => h0 N hN) ?_ (fun h => by simp at h) (fun h => by simp at h) K
      (hK2 c hc)
    intro s vals s' hrun nv hnv
    simp [evalArgs, eval, nth, need] at hrun
    obtain ⟨rfl, -⟩ := hrun
    simp only [List.mem_singleton] at hnv
    subst hnv
    exact Or.inr ⟨x, rfl, fun t ht p hp _ => ⟨fun _ => hx, fun hneg => absurd (hnn t ht p hp) (not_le.mpr hneg)⟩⟩
  rcases Cases.select_all actForwardCases_alts hsel with rfl | htree
  · refine Reads.leaf fun s ts s' hrun _ => ?_
    simp [eval, nth, need] at hrun
    obtain ⟨rfl, -⟩ := hrun
    exact upperSum_of_le (upperSum_single hx) K (hK1 rfl) h0
  exact actTree_reads hclaim htree fun c hc => hc


/-- A linear op at init (random part, no weight reuse) is read by its generated rule
    from the hypotheses of the hand-written per-op theorem (`forward_linear_init_sound`): claims.LINEAR_INIT_FORWARD on
    the real quantities, its weight's and multiplier's scales, the fan-in an exact size. -/
theorem linear_init_forward_reads (op : OpInfo) (x σ k : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (qx qy s2 kk n : ℝ → ℝ) (hx : Upper A r qx x) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * qx N)) :
    Reads A r { op, xs := x :: rest, p := some ⟨some σ, μ, g⟩, ctx } Gen.linear.forward qy := by
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_in" then (fun N => n N ^ 2)
    else if nm = "x" then qx else kk
  refine Reads.iteFalse ?_ (Reads.iteFalse ?_ (Reads.claim Q ?_ ?_ (fun h => by simp at h) (fun h => by simp at h) 1 ?_))
  · intro s v s' h
    simp [holds, eval, Env.var, need] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro s v s' h
    simp [holds, Env.flag, hcoh] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro nm N hN
    simp only [Q]
    split_ifs
    · exact h0.1 N hN
    · exact sq_nonneg _
    · exact h0.2.1 N hN
    · exact h0.2.2 N hN
  · intro s vals s' h nv hnv
    simp [evalArgs, eval, Env.var, need, nth, hf] at h
    obtain ⟨rfl, -⟩ := h
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hnv
    rcases hnv with rfl | rfl | rfl | rfl <;>
    · refine Or.inr ⟨_, rfl, fun t ht p hp hpn => ?_⟩
      simp only [LINEAR_INIT_FORWARD, List.mem_singleton] at ht
      subst ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> simp [Q] at hpn ⊢
      all_goals first | exact hs2 | exact upper_count hn | exact hx | exact hkk
  · intro N hN
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    simp [claimSum, termProd, LINEAR_INIT_FORWARD, Q, hid N hN]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    linarith

/-- **`GenFwdHyp` for every activation, given its claim's reading.** An act op without a pretrained grown part is
    read by its generated rule from `act_forward_reads`' hypotheses (`hid`), which concern the real quantities only. -/
theorem genFwdHyp_act (hr : ∀ a, 0 ≤ r a) (o : FOp) (hk : o.op.kind = "act") (hng : pretrainedShape o.p = false)
    (qx qy : ℝ → ℝ) (rest : List (ℝ → ℝ)) (h0 : Nonneg qx)
    (hid : ∀ e, Cases.select o.op.fn actForwardCases = some e →
      (o.op.fn ∈ actBoundedFns → ∃ C, ∀ N : ℝ, 1 ≤ N → qx N ≤ C) → ∃ K : ℝ,
      (e = .input 0 → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) ∧
      (∀ c, ActClaim o.op e c → ∀ N : ℝ, 1 ≤ N → qy N ≤ K * claimSum c (fun _ => qx) N)) :
    GenFwdHyp A r o (qx :: rest) qy := by
  refine ⟨Gen.act, by simp [Gen.forwardRules, hk], hng, fun es hes => ?_⟩
  cases hes with
  | cons hx _ => exact act_forward_reads hr o.op _ _ o.p o.ctx qx qy hx h0 hid

/-- **`GenFwdHyp` for a generated rule that is its input** (no per-op theorem needed): any op whose generated forward
    rule is `input 0` (`identity_rule_sets`) whose output's quantity is at most a constant times its
    input's. -/
theorem genFwdHyp_identity (o : FOp) {rs : RuleSet} (hrs : Gen.forwardRules o.op.kind = some rs)
    (hf : rs.forward = .input 0) (hng : pretrainedShape o.p = false) (qx qy : ℝ → ℝ) (rest : List (ℝ → ℝ))
    (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : GenFwdHyp A r o (qx :: rest) qy := by
  refine ⟨rs, hrs, hng, fun es hes => ?_⟩
  cases hes with
  | cons hx _ =>
    rw [hf]
    refine Reads.leaf fun s ts s' hrun _ => ?_
    simp [eval, nth, need] at hrun
    obtain ⟨rfl, -⟩ := hrun
    exact upperSum_of_le (upperSum_single hx) K hid h0

/-- `genFwdHyp_identity` applies to the stream marker, a stop-gradient, a spatial pool and a depth stack. -/
theorem identity_rule_sets : ∀ k ∈ ["stream", "stop_gradient", "spatial_pool", "depth_stack"],
    ∃ rs, Gen.forwardRules k = some rs ∧ rs.forward = .input 0 := by
  intro k hk
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
  rcases hk with rfl | rfl | rfl | rfl <;> exact ⟨_, rfl, rfl⟩

/-- **`GenFwdHyp` is inhabited for a linear op at init**, from the hypotheses of the hand-written per-op theorem. -/
theorem genFwdHyp_linear_init (o : FOp) (σ k : Exp) (μ g : Option Exp) (hk : o.op.kind = "linear")
    (hp : o.p = some ⟨some σ, μ, g⟩) (hng : pretrainedShape o.p = false) (hf : o.ctx.factor = some k)
    (hcoh : initCoherent o.op o.ctx.assumptions = false) (qx qy s2 kk n : ℝ → ℝ) (rest : List (ℝ → ℝ))
    (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans o.op).1)
    (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk) (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * qx N)) :
    GenFwdHyp A r o (qx :: rest) qy := by
  refine ⟨Gen.linear, by simp [Gen.forwardRules, hk], hng, fun es hes => ?_⟩
  cases hes with
  | cons hx _ =>
    rw [hp]
    exact linear_init_forward_reads o.op _ σ k _ μ g o.ctx hf hcoh qx qy s2 kk n hx hs2 hkk hn h0 hid

/-- A contraction of distinct operands read coherent at init along some contracted dims (`coherentSizeOf`, of count
    `c = N^coh`) is read by its generated rule from claims.CONTRACT_SELF_DIAGONAL over those dims and
    claims.EQUICORRELATED_SUM (independent) over the rest (`m = N^(over - coh)`): `hid`, E[S²] ≤ K kk c² m qx qy, the
    bound of a sum whose terms differing along a CLT dim are uncorrelated. -/
theorem contract_coherent_forward_reads (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (o x y k : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (hs : op.sameInputs = false) (hcoh : initCoherent op ctx.assumptions = true)
    (ho : op.over = some o) (hf : ctx.factor = some k) (qx qy qz kk c m : ℝ → ℝ) (hx : Upper A r qx x)
    (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hc : ∀ N : ℝ, 1 ≤ N → c N = N ^ val A r (coherentSizeOf op ctx.assumptions))
    (hm : ∀ N : ℝ, 1 ≤ N → m N = N ^ val A r (o.sub (coherentSizeOf op ctx.assumptions)))
    (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * c N ^ 2 * m N * qx N * qy N)) :
    Reads A r { op, xs := x :: y :: rest, p, ctx } Gen.contract.forward qz := by
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else if nm = "b" then qy
    else if nm = "size" then (fun N => c N ^ 2) else kk
  have nm := count_nonneg hm
  have nq : Nonneg fun N => kk N * c N ^ 2 * qx N * qy N := fun N hN =>
    mul_nonneg (mul_nonneg (mul_nonneg (h0.2.2 N hN) (sq_nonneg _)) (h0.1 N hN)) (h0.2.1 N hN)
  refine Reads.iteFalse ?_ (Reads.iteTrue ?_ (Reads.sum (qa := fun N => kk N * c N ^ 2 * qx N * qy N) (qb := m)
    (Reads.claim Q ?_ ?_ (fun h => by simp at h) (fun h => by simp at h) 1 ?_) (Reads.leaf ?_) ⟨nq, nm⟩ K ?_))
  · intro s v s' h
    simp [holds, Env.flag, hs] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro s v s' h
    simp [holds, Env.flag, hcoh] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  · intro nm N hN
    simp only [Q]
    split_ifs
    · exact h0.1 N hN
    · exact h0.2.1 N hN
    · exact sq_nonneg _
    · exact h0.2.2 N hN
  · intro s vals s' h nv hnv
    simp [evalArgs, eval, Env.var, need, nth, hf] at h
    obtain ⟨rfl, -⟩ := h
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hnv
    rcases hnv with rfl | rfl | rfl | rfl <;>
    · refine Or.inr ⟨_, rfl, fun t ht p hp hpn => ?_⟩
      simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton] at ht
      subst ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> simp [Q] at hpn ⊢
      all_goals first | exact hx | exact hy | exact upper_count hc | exact hkk
  · intro N hN
    simp [claimSum, termProd, CONTRACT_SELF_DIAGONAL, Q]
    linarith [mul_comm (kk N * c N ^ 2) (qx N * qy N)]
  · intro s ts s' hrun _
    simp [eval, Env.var, Env.str, need, oneTerm, ho] at hrun
    have heff : effectiveCount (o.sub (coherentSizeOf op ctx.assumptions)) "independent" Exp.one
        = pure ((o.sub (coherentSizeOf op ctx.assumptions)).smul 1) := by
      simp [effectiveCount, Claim.value, EQUICORRELATED_SUM]
    refine sumGains_sound hr _ _ Exp.one "independent" heff s ts s' hrun m m m hm
      (fun N hN => by rw [hm N hN, val_smul]; simp) 1 fun N hN => ?_
    have := div_nonneg (sq_nonneg (m N)) (nm N hN)
    linarith
  · intro N hN
    calc qz N ≤ K * (kk N * c N ^ 2 * m N * qx N * qy N) := hid N hN
      _ = K * ((kk N * c N ^ 2 * qx N * qy N) * m N) := by ring

/-- **`GenFwdHyp` for a contraction of distinct operands coherent at init along some contracted dims**, from
    `contract_coherent_forward_reads`' hypotheses. -/
theorem genFwdHyp_contract_coherent (hr : ∀ a, 0 ≤ r a) (o : FOp) (over k : Exp) (hk : o.op.kind = "contract")
    (hng : pretrainedShape o.p = false) (hs : o.op.sameInputs = false)
    (hcoh : initCoherent o.op o.ctx.assumptions = true) (ho : o.op.over = some over) (hf : o.ctx.factor = some k)
    (qx qy qz kk c m : ℝ → ℝ) (rest : List (ℝ → ℝ)) (hkk : Upper A r kk k)
    (hc : ∀ N : ℝ, 1 ≤ N → c N = N ^ val A r (coherentSizeOf o.op o.ctx.assumptions))
    (hm : ∀ N : ℝ, 1 ≤ N → m N = N ^ val A r (over.sub (coherentSizeOf o.op o.ctx.assumptions)))
    (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * c N ^ 2 * m N * qx N * qy N)) :
    GenFwdHyp A r o (qx :: qy :: rest) qz := by
  refine ⟨Gen.contract, by simp [Gen.forwardRules, hk], hng, fun es hes => ?_⟩
  cases hes with | cons hx hes => cases hes with | cons hy _ =>
    exact contract_coherent_forward_reads hr o.op over _ _ k _ o.p o.ctx hs hcoh ho hf qx qy qz kk c m hx hy hkk hc hm
      h0 K hid

/-! ### A concrete graph through the generated rules -/

/-- The graph op of an evaluator op (`Rules/Examples.lean`). -/
def GOp.toFOp (g : GOp) : FOp := ⟨g.op, g.inputs, g.p, g.ctx⟩

/-- Tensors: 0 the input, 1 `W_in x`, 2 its ReLU, 3 `W_out` of that (`Mlp2.ops` without the biases, Adam's scales). -/
def exOps : List FOp :=
  [(Mlp2.linear "W_in" 0 Exp.one (Mlp2.width 1) Exp.one Exp.one Exp.one).toFOp,
   (Mlp2.relu "h" 1 (Mlp2.width 1)).toFOp,
   (Mlp2.linear "W_out" 2 (Mlp2.width 1) Exp.one (Mlp2.width (-1)) (Mlp2.width (-1)) Exp.one).toFOp]

/-- The forward propagation of the chain (computed by the kernel): scale 1 through the ReLU, width^(-1/2) at the output. -/
theorem exOps_propagate : propagate [Exp.one] (exOps.map fun o => forwardNode o.op o.inputs o.p o.ctx)
    = some [Exp.one, Exp.one, Exp.one, Mlp2.width (-1/2)] := by decide +kernel

/-- The real quantities of the chain's tensors on the ray `width ~ N` (positive, none identically zero): the input
    second moment 1, `W_in`'s output 1 (init variance 1, fan-in 1), its ReLU half of that, and `W_out`'s output with
    init variance N^(-2) and fan-in N. -/
noncomputable def exQ : Nat → ℝ → ℝ
  | 0 => fun _ => 1
  | 1 => fun _ => 1
  | 2 => fun _ => 1 / 2
  | _ => fun N => N ^ (-2 : ℝ) * (N ^ (1 : ℝ) * (1 / 2))

theorem exQ_pos (i : Nat) (hi : i < 4) (N : ℝ) (hN : 1 ≤ N) : 0 < exQ i N := by
  have hN0 : 0 < N := by linarith
  match i, hi with
  | 0, _ => simp [exQ]
  | 1, _ => simp [exQ]
  | 2, _ => simp [exQ]
  | 3, _ => simp only [exQ]; positivity

theorem exOps_fans0 : (fans exOps[0].op).1 = Exp.one := by rfl

theorem exOps_fans2 : (fans exOps[2].op).1 = Mlp2.width 1 := by rfl

theorem exSel : Cases.select "relu" actForwardCases
    = some (.claim ACT_RELU_FORWARD (.cons "x" (.input 0) .nil) false) := by rfl

/-- **The graph theorem on a concrete graph, every op through the generated rules.** For the chain linear -> ReLU ->
    linear, each op's `GenFwdHyp` holds (`genFwdHyp_linear_init`, `genFwdHyp_act`) for the explicit quantities `exQ`, so
    each has the scale the kernel-computed propagation gives it: 1, 1, 1, width^(-1/2) (`exQ_pos`: all positive). -/
theorem exGraph_bounds : ∀ i (hi : i < 4),
    Upper wA wr (exQ i) [Exp.one, Exp.one, Exp.one, Mlp2.width (-1/2)][i] := by
  refine generated_forward_graph_sound wr_nonneg exQ exOps [Exp.one] _ exOps_propagate (fun i hi => ?_)
    fun k hk => Or.inr ?_
  · obtain rfl : i = 0 := by simpa using hi
    exact ⟨1, fun N hN => by simp [exQ]⟩
  · have hlen : exOps.length = 3 := rfl
    rw [hlen] at hk
    match k, hk with
    | 0, _ =>
      exact genFwdHyp_linear_init _ Exp.one Exp.one (some Exp.one) (some Exp.one) rfl rfl rfl rfl rfl (qx := exQ 0)
        (qy := exQ 1) (s2 := fun _ => 1) (kk := fun _ => 1) (n := fun _ => 1) [] ⟨1, fun N hN => by simp⟩
        ⟨1, fun N hN => by simp⟩ (fun N hN => by rw [exOps_fans0]; simp)
        ⟨fun N hN => by simp, fun N hN => by simp [exQ], fun N hN => by simp⟩ (fun N hN => by simp [exQ])
    | 1, _ =>
      refine genFwdHyp_act wr_nonneg _ rfl rfl (exQ 1) (exQ 2) [] (fun N hN => by simp [exQ]) fun e hsel _ => ?_
      rw [show exOps[1].op.fn = "relu" from rfl, exSel] at hsel
      obtain rfl := Option.some.inj hsel
      refine ⟨1, (fun h => nomatch h), fun c hc N hN => ?_⟩
      cases hc
      simp [claimSum, termProd, ACT_RELU_FORWARD, exQ]
      norm_num
    | 2, _ =>
      refine genFwdHyp_linear_init _ (Mlp2.width (-1)) Exp.one (some (Mlp2.width (-1))) (some (Mlp2.width (-1)))
        rfl rfl rfl rfl rfl (qx := exQ 2) (qy := exQ 3) (s2 := fun N => N ^ (-2 : ℝ)) (kk := fun _ => 1)
        (n := fun N => N ^ (1 : ℝ)) [] ⟨1, fun N hN => ?_⟩ ⟨1, fun N hN => by simp⟩
        (fun N hN => by rw [exOps_fans2, val_width]; norm_num)
        ⟨fun N hN => by positivity, fun N hN => by simp [exQ], fun N hN => by simp⟩ (fun N hN => ?_)
      · rw [val_width]
        norm_num
      · simp [exQ]
    | n + 3, h => exact absurd h (by omega)

end TensorEngine.Rules
