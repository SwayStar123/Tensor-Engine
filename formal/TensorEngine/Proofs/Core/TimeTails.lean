/- Match the reported heads and tails to the nonzero terms. The diagonal of the tail square
   uses a square even for a coefficient of unknown sign. -/
import TensorEngine.Proofs.Core.TimeGeometric

namespace TensorEngine.Core.Time.Filter

abbrev Raw := Gaps × Gaps

variable {k : Clocks} {c : ℝ × ℝ}

def live (k : Clocks) (x : Gaps) : Bool := k.lead x matches .ok (some _)

def Checked {α : Type} (k : Clocks) (p : α → Gaps) (xs : List α) :=
  ∀ x ∈ xs, ∃ l, k.lead (p x) = .ok l

theorem heads_spec (hc : k.Base c) {xs : List Gaps} {hs : List Lead} (h : xs.filterMapM k.lead = .ok hs) :
    Checked k id xs ∧ List.Forall₂ (fun x l => Reads (fun B K => x.eval (k.gaps c B K)) l)
      (xs.filter (live k)) hs := by
  induction xs generalizing hs with
  | nil =>
    simp [Checked] at *
    cases h
    rfl
  | cons x xs ih =>
    rw [List.filterMapM_cons] at h
    unfold Checked
    rw [List.forall_mem_cons]
    obtain ⟨l, hl, h⟩ := bind_ok.mp h
    cases l with
    | none =>
      rw [List.filter_cons, show live k x = false by simp [live, hl]]
      exact ⟨⟨⟨_, hl⟩, (ih h).1⟩, (ih h).2⟩
    | some l =>
      obtain ⟨ts, ht, he⟩ := bind_ok.mp h
      cases he
      rw [List.filter_cons, show live k x = true by simp [live, hl]]
      exact ⟨⟨⟨_, hl⟩, (ih ht).1⟩, .cons (Clocks.lead_reads hc hl) (ih ht).2⟩

structure Valid (k : Clocks) (c : ℝ × ℝ) (x : Raw) (t : Tail) : Prop where
  read : Reads (fun B K => x.1.eval (k.gaps c B K)) t.coefficient
  mem : Memory (fun B K => x.2.eval (k.gaps c B K)) t.gap
  bounded : t.gap.le .zero

private theorem tail_spec (hc : k.Base c) {j : ℕ} {x : Raw} {u : Option Tail} (h : tail k j x = .ok u) :
    match u with
    | none => k.lead x.1 = .ok none
    | some t => k.lead x.1 = .ok (some t.coefficient) ∧ Valid k c x t := by
  unfold tail at h
  obtain ⟨_ | ⟨o,s⟩, hg, h⟩ := bind_ok.mp h
  · contradiction
  obtain ⟨_ | r, hr, hnext⟩ := bind_ok.mp h
  · contradiction
  dsimp only at hnext
  split at hnext
  · contradiction
  rename_i e
  simp at e
  obtain ⟨⟨hs, ho⟩, heq⟩ := e
  subst s r
  obtain ⟨l, hl, he⟩ := bind_ok.mp hnext
  cases he
  cases l with
  | none => exact hl
  | some l =>
    refine ⟨hl, Clocks.lead_reads hc hl, ⟨Clocks.lead_reads hc hr, ?_⟩, ho⟩
    refine (Clocks.lead_reads hc hg).replace ((Clocks.den_ne hc hr).mono ?_)
    intro B _ K _ hn
    simp only [Gaps.eval, Gaps.complement, Poly.eval_add, Poly.eval_neg]
    rw [add_div, div_self hn, neg_div, sub_eq_add_neg]

theorem tails_spec (hc : k.Base c) {xs : List Raw} {ts : List Tail} {i : ℕ}
    (h : (xs.zipIdx i).filterMapM (fun (t,j) => tail k j t) = .ok ts) :
    Checked k Prod.fst xs ∧ List.Forall₂ (Valid k c) (xs.filter fun x => live k x.1) ts := by
  induction xs generalizing i ts with
  | nil =>
    simp [Checked] at *
    cases h
    rfl
  | cons x xs ih =>
    rw [List.zipIdx_cons, List.filterMapM_cons] at h
    unfold Checked
    rw [List.forall_mem_cons, List.filter_cons]
    obtain ⟨l, hl, h⟩ := bind_ok.mp h
    have e := tail_spec hc hl
    cases l with
    | none =>
      change k.lead x.1 = .ok none at e
      rw [show live k x.1 = false by simp [live, e]]
      exact ⟨⟨⟨_,e⟩, (ih h).1⟩, (ih h).2⟩
    | some l =>
      obtain ⟨ts, ht, he⟩ := bind_ok.mp h
      cases he
      obtain ⟨he, hv⟩ := e
      rw [show live k x.1 = true by simp [live, he]]
      exact ⟨⟨⟨_,he⟩, (ih ht).1⟩, .cons hv (ih ht).2⟩

theorem sum_live {α : Type} {p : α → Gaps} {xs : List α} (hc : k.Base c) (h : Checked k p xs)
    {B K : ℝ} (hb : 0 < B) (hk : 0 < K) (f : α → ℝ)
    (hz : ∀ a, (p a).eval (k.gaps c B K) = 0 → f a = 0) :
    (xs.map f).sum = ((xs.filter fun a => live k (p a)).map f).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    unfold Checked at h
    rw [List.forall_mem_cons] at h
    obtain ⟨_ | l, he⟩ := h.1
    · simp [live, he, hz x (Clocks.lead_zero hc he B hb K hk), ih h.2]
    · simp [live, he, ih h.2]

section Lists

variable {α β γ : Type} {R : α → β → Prop} {S : α → γ → Prop} {xs : List α} {ys : List β} {zs : List γ}

theorem related_append {as : List α} {bs : List β} (h : List.Forall₂ R xs ys) (g : List.Forall₂ R as bs) :
    List.Forall₂ R (xs ++ as) (ys ++ bs) := by
  induction h with
  | nil => exact g
  | cons h _ ih => exact .cons h ih

theorem related_mapM {f : β → Except Refusal γ} (h : List.Forall₂ R xs ys) (e : ys.mapM f = .ok zs)
    (step : ∀ a b d, R a b → f b = .ok d → S a d) : List.Forall₂ S xs zs := by
  induction h generalizing zs with
  | nil =>
    simp at e
    cases e
    exact .nil
  | cons h _ ih =>
    rw [List.mapM_cons] at e
    obtain ⟨d, hd, e⟩ := bind_ok.mp e
    obtain ⟨_, hz, he⟩ := bind_ok.mp e
    cases he
    exact .cons (step _ _ _ h hd) (ih hz)

private theorem indexed (h : List.Forall₂ R xs ys) :
    List.Forall₂ (fun x y => R x y.1 ∧ xs[y.2]? = some x) xs ys.zipIdx := by
  suffices ∀ i, List.Forall₂ (fun x y => R x y.1 ∧ i ≤ y.2 ∧ xs[y.2 - i]? = some x) xs (ys.zipIdx i) by
    simpa using this 0
  intro i
  induction h generalizing i with
  | nil => exact .nil
  | cons h _ ih =>
    rw [List.zipIdx_cons]
    refine .cons ⟨h, le_rfl, by simp⟩ ((ih (i+1)).imp ?_)
    rintro a ⟨b,j⟩ ⟨hab, hj, he⟩
    change i+1 ≤ j at hj
    exact ⟨hab, by omega, by simpa [show j-i = j-(i+1)+1 by omega] using he⟩

private theorem related_flat {rows : List (List β)} (f : α → List γ) (T : γ → β → Prop)
    (h : List.Forall₂ (fun x row => List.Forall₂ T (f x) row) xs rows) :
    List.Forall₂ T (xs.flatMap f) rows.flatten := by
  induction h with
  | nil => exact .nil
  | cons h _ ih => exact related_append h ih

end Lists

noncomputable def contribution (k : Clocks) (c : ℝ × ℝ) (L : ℕ) (x : Raw) (B : ℝ) (n : ℕ) :=
  x.1.eval (k.gaps c B n) * geometric (x.2.eval (k.gaps c B n)) L n

noncomputable def cross (k : Clocks) (c : ℝ × ℝ) (L : ℕ) (x y : Raw) (B : ℝ) (n : ℕ) :=
  x.1.eval (k.gaps c B n) * y.1.eval (k.gaps c B n) *
    geometric (x.2.eval (k.gaps c B n) * y.2.eval (k.gaps c B n)) L n

theorem squares_spec {heads : List Lead} {tails : List Tail} {xs : List Gaps} {ys : List Raw}
    (hh : List.Forall₂ (fun x l => Reads (fun B K => x.eval (k.gaps c B K)) l) xs heads)
    (ht : List.Forall₂ (Valid k c) ys tails) {q : Lead} (h : squares heads tails = .ok q) (L : ℕ) :
    ReadsRun (fun B n => ((xs.map (fun (x : Gaps) (B : ℝ) (n : ℕ) => x.eval (k.gaps c B n) ^ 2) ++
        ys.flatMap fun x => ys.map (cross k c L x)).map fun f => f B n).sum) q := by
  unfold squares at h
  obtain ⟨pairs, hp, hs⟩ := bind_ok.mp h
  apply ReadsRun.sum _ hs
  apply related_append
  · rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    exact hh.imp fun _ _ e => ⟨_, Lead.square_reads e, 0, fun _ _ _ _ => rfl⟩
  apply related_flat
  refine related_mapM (indexed ht) hp ?_
  rintro x ⟨s,i⟩ row ⟨hx, hi⟩ hr
  rw [List.forall₂_map_left_iff]
  refine related_mapM (indexed ht) hr ?_
  rintro y ⟨t,j⟩ l ⟨hy,hj⟩ hl
  obtain ⟨o, ho, he⟩ := bind_ok.mp hl
  refine (hx.mem.mul hy.mem ho).runSum (f := fun B K => x.1.eval (k.gaps c B K) * y.1.eval (k.gaps c B K)) ?_ he L
  split
  · rename_i e
    simp only [beq_iff_eq] at e
    subst j
    have eq : x = y := Option.some.inj (hi.symm.trans hj)
    subst y
    simpa only [sq] using Lead.square_reads hx.read
  · exact Lead.mul_reads hx.read hy.read

theorem total_spec {heads : List Gaps} {tails : List Tail} {ys : List Raw}
    (hc : k.Base c) (hh : Checked k id heads) (ht : List.Forall₂ (Valid k c) ys tails)
    {l : Lead} (h : total heads k tails = .ok l) :
    ReadsRun (fun B n => (heads.map fun x => x.eval (k.gaps c B n)).sum +
      (ys.map fun y => contribution k c heads.length y B n).sum) l := by
  unfold total at h
  obtain ⟨a, ha, h⟩ := bind_ok.mp h
  obtain ⟨ts, he, hs⟩ := bind_ok.mp h
  have ht' : List.Forall₂ ReadsRun (ys.map (contribution k c heads.length)) ts := by
    rw [List.forall₂_map_left_iff]
    exact related_mapM ht he fun _ _ _ e g => e.mem.runSum e.read g heads.length
  have hh' := (Clocks.heads_eval hc hh ha).run
  cases a with
  | none =>
    have hz : LateRun (fun B n => (heads.map fun x => x.eval (k.gaps c B n)).sum = 0) := by
      refine (hh'.and (Late.run (Late.of_all fun B hb K hk => Clocks.lead_zero hc ha B
        (zero_lt_one.trans_le hb) K (zero_lt_one.trans_le hk)))).mono ?_
      exact fun _ _ h => h.1.symm.trans h.2
    exact (ReadsRun.sum ht' hs).replace (hz.mono fun _ _ g => by simp [g, Function.comp_def])
  | some a =>
    have read : ReadsRun (fun B n => (heads.map fun x => x.eval (k.gaps c B n)).sum) a :=
      ⟨_, Clocks.lead_reads hc ha, hh'.mono fun _ _ e => e.symm⟩
    exact (ReadsRun.sum (.cons read ht') hs).replace ⟨0, fun _ _ _ _ => by simp [Function.comp_def]⟩

end TensorEngine.Core.Time.Filter
