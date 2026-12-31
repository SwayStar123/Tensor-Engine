/- Reading a generated rule's run: a successful run of a sequence, claim, prune or argument list unfolds into its
   parts' runs, a claim's terms are among those `claimTerms` returns, and the max of the terms. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.ScaleRule
import TensorEngine.Rules.Lang

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- A claim's terms on every combination of its arguments are among `claimTerms`'. -/
theorem mem_claimTerms_aux (c : Claim) : ∀ (l : List (List (String × Exp))) (acc : List Exp) (s : Effects)
    (ts : List Exp) (s' : Effects),
    (l.foldlM (fun acc env => do let t ← c.exponent env; return acc ++ t) acc).run s = .ok (ts, s') →
      (∀ m ∈ acc, m ∈ ts) ∧ ∀ e ∈ l, ∀ t ∈ c.terms, ∀ m, c.termValue e t = .ok m → m ∈ ts := by
  intro l
  induction l with
  | nil =>
    intro acc s ts s' h
    simp only [List.foldlM_nil] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
    simp
  | cons e l ih =>
    intro acc s ts s' h
    simp only [List.foldlM_cons] at h
    obtain ⟨acc', s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨tsE, s2, h3, h4⟩ := run_bind_ok' _ _ _ _ _ h1
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h4)
    obtain ⟨hacc, hrest⟩ := ih _ _ _ _ h2
    have hE : c.terms.mapM (c.termValue e) = .ok tsE := by
      simp only [Claim.exponent, StateT.run, StateT.lift] at h3
      cases hm : c.terms.mapM (c.termValue e) with
      | error _ => rw [hm] at h3; cases h3
      | ok v => rw [hm] at h3; cases h3; rfl
    refine ⟨fun m hm => hacc m (List.mem_append_left _ hm), fun e' he' t ht m hm => ?_⟩
    rcases List.mem_cons.mp he' with rfl | he'
    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
      have hf := mapM_forall₂ _ _ _ hE
      have := (List.forall₂_iff_get.mp hf).2 i hi (hf.length_eq ▸ hi)
      simp only [List.get_eq_getElem] at this
      rw [hm] at this
      cases this
      exact hacc _ (List.mem_append_right _ (List.getElem_mem _))
    · exact hrest e' he' t ht m hm

/-- `refuseNegated` only fails: a successful run leaves the effects. -/
theorem refuseNegated_run (c : Claim) : ∀ (args : List (String × List Exp)) {s s' : Effects} {u : Unit},
    (refuseNegated c args).run s = .ok (u, s') → s' = s
  | [], _, _, _, h => (Prod.mk.inj (Except.ok.inj h)).2.symm
  | (_, []) :: rest, _, _, _, h | (_, [_]) :: rest, _, _, _, h =>
    refuseNegated_run c rest (by simpa [refuseNegated] using h)
  | (_, _ :: _ :: _) :: rest, _, _, _, h => by
    simp only [refuseNegated] at h
    split at h
    · cases h
    · exact refuseNegated_run c rest h

/-- A claim's term on a combination of its arguments is among the terms a successful `claimTerms` returns. -/
theorem mem_claimTerms {c : Claim} {vals : List (String × List Exp)} {s s' : Effects} {ts : List Exp}
    (h : (claimTerms c vals false).run s = .ok (ts, s')) {e : List (String × Exp)} (he : e ∈ combinations vals)
    {t : List (String × Rat)} (ht : t ∈ c.terms) {m : Exp} (hm : c.termValue e t = .ok m) : m ∈ ts := by
  unfold claimTerms at h
  obtain ⟨_, _, hr, hf⟩ := run_bind_ok' _ _ _ _ _ h
  obtain rfl := refuseNegated_run c vals hr
  exact (mem_claimTerms_aux c _ [] _ ts s' (by simpa using hf)).2 e he t ht m hm

/-- A sequence's run: its effect's, then its value's. -/
theorem eval_seq_run {env : Env} {a b : Expr} {s s' : Effects} {ts : List Exp}
    (h : (eval env (.seq a b)).run s = .ok (ts, s')) :
    ∃ v s1, (eval env a).run s = .ok (v, s1) ∧ (eval env b).run s1 = .ok (ts, s') := by
  simp only [eval] at h
  exact run_bind_ok' _ _ _ _ _ h

/-- A pruned expression's run prunes its terms. -/
theorem eval_prune_run {env : Env} {e : Expr} {s s' : Effects} {ts : List Exp}
    (h : (eval env (.prune e)).run s = .ok (ts, s')) : ∃ ts0, (eval env e).run s = .ok (ts0, s') ∧ ts = prune ts0 :=
        by
  simp only [eval] at h
  obtain ⟨ts0, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h2)
  exact ⟨ts0, h1, rfl⟩

/-- A claim's run: its arguments', then `claimTerms`. -/
theorem eval_claim_run {env : Env} {c : Claim} {args : Args} {present : Bool} {s s' : Effects} {ts : List Exp}
    (h : (eval env (.claim c args present)).run s = .ok (ts, s')) :
    ∃ vals s1, (evalArgs env args).run s = .ok (vals, s1) ∧ (claimTerms c vals present).run s1 = .ok (ts, s') := by
  simp only [eval] at h
  exact run_bind_ok' _ _ _ _ _ h

/-- The arguments' run, one at a time. -/
theorem evalArgs_cons {env : Env} {n : String} {e : Expr} {rest : Args} {s s' : Effects}
    {vals : List (String × List Exp)} (h : (evalArgs env (.cons n e rest)).run s = .ok (vals, s')) :
    ∃ ts s1 vs, (eval env e).run s = .ok (ts, s1) ∧ (evalArgs env rest).run s1 = .ok (vs, s') ∧
      vals = (n, ts) :: vs := by
  simp only [evalArgs] at h
  obtain ⟨ts, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨vs, s2, h3, h4⟩ := run_bind_ok' _ _ _ _ _ h2
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h4)
  exact ⟨ts, s1, vs, h1, h3, rfl⟩

theorem evalArgs_nil {env : Env} {s s' : Effects} {vals : List (String × List Exp)}
    (h : (evalArgs env .nil).run s = .ok (vals, s')) : vals = [] := by
  simp only [evalArgs] at h
  exact (Prod.mk.inj (Except.ok.inj h)).1.symm

/-- An expression whose run is pure gives its value. -/
theorem eval_pure_run {env : Env} {e : Expr} {v : List Exp} (he : ∀ s, (eval env e).run s = .ok (v, s))
    {s s' : Effects} {ts : List Exp} (h : (eval env e).run s = .ok (ts, s')) : ts = v := by
  rw [he] at h
  exact (Prod.mk.inj (Except.ok.inj h)).1.symm

/-- A term of the pruned list's max dominates every term of the list. -/
theorem val_le_of_prune (hr : ∀ a, 0 ≤ r a) {ts0 : List Exp} {t e : Exp} (ht : t ∈ ts0)
    (hm : maxList (prune ts0) = some e) : val A r t ≤ val A r e := by
  obtain ⟨u, hu, hle⟩ := prune_dominates ts0 t ht
  exact val_mono A r hr fun z => (hle z).trans (le_maxList hm u hu z)

theorem except_map_ok {α β : Type} {f : α → β} {E : Except String α} {b : β} (h : f <$> E = .ok b) :
    ∃ a, E = .ok a ∧ f a = b := by
  cases E with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, Except.ok.inj h⟩

theorem val_congr {e e' : Exp} (h : ∀ z, get e z = get e' z) : val A r e = val A r e' := by
  simp only [val, h]

/-- A max of two exponents is their componentwise max. -/
theorem maxList_pair {a b m : Exp} (h : maxList [a, b] = some m) : ∀ z, get m z = max (get a z) (get b z) := by
  simp only [maxList, List.foldl_cons, List.foldl_nil, Option.some.injEq] at h
  subst h
  simp

/-- Every term at most `t` on every axis: so is their max. -/
theorem get_maxList_le {ts : List Exp} {m t : Exp} (h : maxList ts = some m)
    (hle : ∀ t' ∈ ts, ∀ x, get t' x ≤ get t x) : ∀ x, get m x ≤ get t x := by
  cases ts with
  | nil => simp [maxList] at h
  | cons e es =>
    simp only [maxList, Option.some.injEq] at h
    subst h
    have key : ∀ (es : List Exp) (acc : Exp), (∀ x, get acc x ≤ get t x) →
        (∀ t' ∈ es, ∀ x, get t' x ≤ get t x) →
        ∀ x, get (es.foldl Exp.max acc) x ≤ get t x := by
      intro es
      induction es with
      | nil => intro acc hacc _; simpa using hacc
      | cons f fs ih =>
        intro acc hacc hfs
        simp only [List.foldl_cons]
        refine ih _ (fun x => ?_) (fun t' ht' => hfs t' (List.mem_cons_of_mem _ ht'))
        rw [get_max]
        exact max_le (hacc x) (hfs f List.mem_cons_self x)
    exact key es e (hle e List.mem_cons_self) (fun t' ht' => hle t' (List.mem_cons_of_mem _ ht'))

/-- A max whose terms one member dominates has that member's real exponent. -/
theorem val_maxList_of_dom (hr : ∀ a, 0 ≤ r a) {ts : List Exp} {m t : Exp} (h : maxList ts = some m) (ht : t ∈ ts)
    (hdom : ts.all (fun t' => t'.le t) = true) : val A r m = val A r t := by
  have hle : ∀ t' ∈ ts, ∀ x, get t' x ≤ get t x := fun t' ht' => by
    rw [List.all_eq_true] at hdom
    exact (le_true_iff t' t).mp (hdom t' ht')
  exact le_antisymm (val_mono A r hr (get_maxList_le h hle)) (val_mono A r hr (le_maxList h t ht))

end TensorEngine.Rules
