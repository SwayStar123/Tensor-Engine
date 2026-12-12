/- Match the reported heads and tails to the nonzero terms. The diagonal of the tail square
   uses a square even for a coefficient of unknown sign. -/
import TensorEngine.Proofs.Core.TimeGeometric
import TensorEngine.Proofs.Core.TimeHeads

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
  raw : t.raw = x
  defined : Late fun B K =>
    x.1.den.eval (k.gaps c B K) ≠ 0 ∧ x.2.den.eval (k.gaps c B K) ≠ 0

def liveTail (k : Clocks) (x : Raw) : Bool := live k x.1 && live k x.2

structure TailChecked (k : Clocks) (c : ℝ × ℝ) (x : Raw) : Prop where
  defined : Late fun B K =>
    x.1.den.eval (k.gaps c B K) ≠ 0 ∧ x.2.den.eval (k.gaps c B K) ≠ 0
  zero : liveTail k x = false → ∀ B > 0, ∀ K > 0, ∀ n : ℕ, 0 < n →
    x.1.eval (k.gaps c B K) * x.2.eval (k.gaps c B K) ^ n = 0

private theorem tail_spec (hc : k.Base c) {j : ℕ} {x : Raw} {u : Option Tail} (h : tail k j x = .ok u) :
    TailChecked k c x ∧ match u with
    | none => liveTail k x = false
    | some t => liveTail k x = true ∧ Valid k c x t := by
  unfold tail at h
  obtain ⟨_ | ⟨o,s⟩, hg, h⟩ := bind_ok.mp h
  · contradiction
  obtain ⟨_ | r, hr, hnext⟩ := bind_ok.mp h
  · obtain ⟨_, hd, he⟩ := bind_ok.mp hnext
    cases he
    refine ⟨⟨(Clocks.denominator_ne hc hd).and (Clocks.den_ne hc hr), ?_⟩, by simp [liveTail, live, hr]⟩
    intro _ B hb K hk n hn
    rw [Clocks.lead_zero hc hr B hb K hk, zero_pow hn.ne', mul_zero]
  dsimp only at hnext
  split at hnext
  · contradiction
  rename_i e
  simp at e
  obtain ⟨⟨hs, ho⟩, heq⟩ := e
  subst s r
  obtain ⟨l, hl, he⟩ := bind_ok.mp hnext
  cases he
  have hd := (Clocks.den_ne hc hl).and (Clocks.den_ne hc hr)
  cases l with
  | none =>
    refine ⟨⟨hd, ?_⟩, by simp [liveTail, live, hl]⟩
    intro _ B hb K hk _ _
    rw [Clocks.lead_zero hc hl B hb K hk, zero_mul]
  | some l =>
    have live : liveTail k x = true := by simp [liveTail, live, hl, hr]
    refine ⟨⟨hd, by simp [live]⟩, live, Clocks.lead_reads hc hl,
      ⟨Clocks.lead_reads hc hr, ?_⟩, ho, rfl, hd⟩
    exact (Clocks.lead_reads hc hg).replace ((Clocks.den_ne hc hr).mono
      fun _ _ _ _ hn => (Gaps.eval_complement hn).symm)

theorem tails_spec (hc : k.Base c) {xs : List Raw} {ts : List Tail} {i : ℕ}
    (h : (xs.zipIdx i).filterMapM (fun (t,j) => tail k j t) = .ok ts) :
    (∀ x ∈ xs, TailChecked k c x) ∧ List.Forall₂ (Valid k c) (xs.filter (liveTail k)) ts := by
  induction xs generalizing i ts with
  | nil =>
    simp at *
    cases h
    rfl
  | cons x xs ih =>
    rw [List.zipIdx_cons, List.filterMapM_cons] at h
    rw [List.forall_mem_cons, List.filter_cons]
    obtain ⟨l, hl, h⟩ := bind_ok.mp h
    obtain ⟨hx,e⟩ := tail_spec hc hl
    cases l with
    | none =>
      change liveTail k x = false at e
      rw [e]
      exact ⟨⟨hx, (ih h).1⟩, (ih h).2⟩
    | some l =>
      obtain ⟨ts, ht, he⟩ := bind_ok.mp h
      cases he
      obtain ⟨he,hv⟩ := e
      rw [he]
      exact ⟨⟨hx, (ih ht).1⟩, .cons hv (ih ht).2⟩

theorem sum_tails {xs : List Raw} (ht : ∀ x ∈ xs, TailChecked k c x)
    {B K : ℝ} (hb : 0 < B) (hk : 0 < K) {n : ℕ} (hn : 0 < n) :
    (xs.map fun x => x.1.eval (k.gaps c B K) * x.2.eval (k.gaps c B K) ^ n).sum =
      ((xs.filter (liveTail k)).map fun x => x.1.eval (k.gaps c B K) * x.2.eval (k.gaps c B K) ^ n).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.forall_mem_cons] at ht
    cases he : liveTail k x
    · simp [he, ht.1.zero he B hb K hk n hn, ih ht.2]
    · simp [he, ih ht.2]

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

theorem Checked.defined {α : Type} {p : α → Gaps} {xs : List α} (h : Checked k p xs) (hc : k.Base c) :
    Late fun B K => ∀ x ∈ xs, (p x).den.eval (k.gaps c B K) ≠ 0 := by
  apply late_all
  intro x hx
  obtain ⟨l, hl⟩ := h x hx
  exact Clocks.den_ne hc hl

private theorem valid_terms {xs : List Raw} {ts : List Tail} (h : List.Forall₂ (Valid k c) xs ts) :
    xs = ts.map Tail.raw ∧ ∀ t ∈ ts, Valid k c t.raw t := by
  induction h with
  | nil => simp
  | cons h _ ih =>
    rw [List.forall_mem_cons, List.map_cons, h.raw]
    exact ⟨by rw [ih.1], h, ih.2⟩

private theorem principal_defined {t : Tail} (h : Valid k c t.raw t) (L : ℕ) :
    Late fun B K => (principal L t).den.eval (k.gaps c B K) ≠ 0 := by
  refine (h.defined.and h.mem.gap.positive).mono fun B _ K _ e => ?_
  unfold principal
  split
  · have ne : t.raw.2.complement.num.eval (k.gaps c B K) ≠ 0 := by
      have hp := e.2
      rw [← Gaps.eval_complement e.1.2, Gaps.eval] at hp
      exact (div_ne_zero_iff.mp hp.ne').1
    simp only [Gaps.div, Gaps.mul, Poly.eval_mul]
    exact mul_ne_zero (mul_ne_zero e.1.1 (Gaps.den_pow e.1.2 L)) ne
  · simp

private noncomputable def rest (k : Clocks) (c : ℝ × ℝ) (L : ℕ) (t : Tail) (B : ℝ) (n : ℕ) :=
  contribution k c L t.raw B n - (principal L t).eval (k.gaps c B n)

private theorem rest_reads {t : Tail} (h : Valid k c t.raw t) {p : ℚ} {l : Lead}
    (e : remainder p t = .ok l) (L : ℕ) : ReadsRun (rest k c L t) l := by
  unfold remainder at e
  split at e
  · rename_i he
    cases e
    have hm := h.mem
    rw [beq_iff_eq.mp he] at hm
    have len : LateRun (fun _ n => L ≤ n) := ⟨L, fun _ _ _ hn => hn⟩
    refine (hm.residual h.read (p-1)).replace ((len.and (h.defined.and hm.gap.positive).run).mono ?_)
    rintro B n ⟨hn,⟨_,hd⟩,hp⟩
    simp only [rest, principal, he, ite_true, Gaps.eval_div, Gaps.eval_mul, Gaps.eval_pow,
      Gaps.eval_complement hd, contribution, geometric_fixed hp hn]
    ring
  · rename_i he
    unfold rest
    simpa [rest, principal, he, contribution] using (h.mem.runSum h.read e L)

private theorem sum_parts {ts : List Tail} {ls : List Lead} {a : Option Lead} {l : Lead} {L : ℕ}
    (hr : List.Forall₂ ReadsRun (ts.map (rest k c L)) ls)
    (hc : k.Base c) {u : Gaps} (ha : k.lead u = .ok a) (hs : Lead.sum (a.toList ++ ls) = .ok l) :
    ReadsRun (fun B n => u.eval (k.gaps c B n) + (ts.map fun t => rest k c L t B n).sum) l := by
  cases a with
  | none =>
    have hz : Late fun B K => u.eval (k.gaps c B K) = 0 :=
      Late.of_all fun B hb K hk => Clocks.lead_zero hc ha B (by linarith) K (by linarith)
    exact (ReadsRun.sum hr hs).replace (hz.run.mono fun _ _ g => by simp [g, Function.comp_def])
  | some a =>
    have read : ReadsRun (fun B n => u.eval (k.gaps c B n)) a :=
      ⟨_, Clocks.lead_reads hc ha, 0, fun _ _ _ _ => rfl⟩
    exact (ReadsRun.sum (.cons read hr) hs).replace ⟨0, fun _ _ _ _ => by simp [Function.comp_def]⟩

theorem total_spec {heads : List Gaps} {tails : List Tail} {ys : List Raw}
    (hc : k.Base c) (hh : Late fun B K => ∀ x ∈ heads, x.den.eval (k.gaps c B K) ≠ 0)
    (ht : List.Forall₂ (Valid k c) ys tails) {l : Lead} (h : total heads k tails = .ok l) :
    ReadsRun (fun B n => (heads.map fun x => x.eval (k.gaps c B n)).sum +
      (ys.map fun y => contribution k c heads.length y B n).sum) l := by
  unfold total at h
  obtain ⟨a, ha, h⟩ := bind_ok.mp h
  obtain ⟨ts, he, hs⟩ := bind_ok.mp h
  obtain ⟨rfl, hv⟩ := valid_terms ht
  have hr : List.Forall₂ ReadsRun (tails.map (rest k c heads.length)) ts := by
    rw [List.forall₂_map_left_iff]
    have hvv : List.Forall₂ (fun t u => Valid k c t.raw t ∧ t = u) tails tails :=
      List.forall₂_same.mpr fun t h => ⟨hv t h,rfl⟩
    refine related_mapM hvv he ?_
    rintro x y l ⟨hv, rfl⟩ hx
    exact rest_reads hv hx _
  have hd : Late fun B K => ∀ x ∈ heads ++ tails.map (principal heads.length), x.den.eval (k.gaps c B K) ≠ 0 := by
    have hp := late_all (P := fun t B K => (principal heads.length t).den.eval (k.gaps c B K) ≠ 0)
      (xs := tails) fun t h => principal_defined (hv t h) heads.length
    refine (hh.and hp).mono fun _ _ _ _ e x hx => ?_
    rcases List.mem_append.mp hx with hx | hx
    · exact e.1 x hx
    obtain ⟨t, h, rfl⟩ := List.mem_map.mp hx
    exact e.2 t h
  refine (sum_parts hr hc ha hs).replace (hd.run.mono fun B n e => ?_)
  rw [Gaps.eval_sum e]
  simp only [List.map_append, List.sum_append, List.map_map, Function.comp_def, rest]
  rw [add_assoc, ← List.sum_map_add]
  simp

def pair (x y : Raw) : Raw := (x.1.mul y.1, x.2.mul y.2)

private theorem products_spec {tails ps : List Tail} {ys : List Raw}
    (ht : List.Forall₂ (Valid k c) ys tails) (h : products tails = .ok ps) :
    List.Forall₂ (Valid k c) (ys.flatMap fun x => ys.map (pair x)) ps := by
  obtain ⟨rows, hp, e⟩ := bind_ok.mp h
  cases e
  apply related_flat
  refine related_mapM (indexed ht) hp ?_
  rintro x ⟨s,i⟩ row ⟨hx, hi⟩ hr
  rw [List.forall₂_map_left_iff]
  refine related_mapM (indexed ht) hr ?_
  rintro y ⟨t,j⟩ l ⟨hy,hj⟩ hl
  obtain ⟨o, ho, he⟩ := bind_ok.mp hl
  cases he
  dsimp only at hx hy hi hj
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [pair, Gaps.eval_mul]
    split
    · rename_i e
      rw [beq_iff_eq] at e
      subst j
      have eq : x = y := Option.some.inj (hi.symm.trans hj)
      subst y
      simpa only [sq] using Lead.square_reads hx.read
    · exact Lead.mul_reads hx.read hy.read
  · simpa only [pair, Gaps.eval_mul] using hx.mem.mul hy.mem ho
  · unfold top at ho
    split_ifs at ho <;> cases ho
    · exact hy.bounded
    · exact hx.bounded
  · simp [hx.raw, hy.raw, pair]
  · exact (hx.defined.and hy.defined).mono fun _ _ _ _ e => by
      simp only [pair, Gaps.mul, Poly.eval_mul]
      exact ⟨mul_ne_zero e.1.1 e.2.1, mul_ne_zero e.1.2 e.2.2⟩

private theorem squares_cases {raw : List Gaps} {heads : List Lead} {tails : List Tail} {q : Lead}
    (h : squares raw k heads tails = .ok q) :
    ∃ ps ts, products tails = .ok ps ∧ ps.mapM (fun t => runSum t.coefficient t.gap) = .ok ts ∧
      (Lead.sum (heads.map .square ++ ts) = .ok q ∨ total (raw.map fun x => x.mul x) k ps = .ok q) := by
  unfold squares at h
  obtain ⟨ps, hp, he⟩ := bind_ok.mp h
  obtain ⟨ts, ht, hq⟩ := bind_ok.mp he
  refine ⟨ps, ts, hp, ht, ?_⟩
  dsimp only at hq
  split at hq
  · split at hq
    · cases hq
      exact Or.inl (by assumption)
    · exact Or.inr hq
  · exact Or.inr hq

theorem squares_spec {heads : List Lead} {tails : List Tail} {xs : List Gaps} {ys : List Raw}
    (hc : k.Base c) (ch : Checked k id xs)
    (hh : List.Forall₂ (fun x l => Reads (fun B K => x.eval (k.gaps c B K)) l) (xs.filter (live k)) heads)
    (ht : List.Forall₂ (Valid k c) ys tails) {q : Lead} (h : squares xs k heads tails = .ok q) :
    ReadsRun (fun B n => (xs.map fun x => x.eval (k.gaps c B n) ^ 2).sum +
      ((ys.flatMap fun x => ys.map (pair x)).map fun y => contribution k c xs.length y B n).sum) q := by
  obtain ⟨ps, ts, hp, hs, hq⟩ := squares_cases h
  have hv := products_spec ht hp
  rcases hq with hq | hq
  · have h1 : List.Forall₂ ReadsRun
        ((xs.filter (live k)).map fun x (B : ℝ) (n : ℕ) => x.eval (k.gaps c B n) ^ 2) (heads.map .square) := by
      rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
      exact hh.imp fun _ _ e => ⟨_, Lead.square_reads e, 0, fun _ _ _ _ => rfl⟩
    have h2 : List.Forall₂ ReadsRun
        ((ys.flatMap fun x => ys.map (pair x)).map (contribution k c xs.length)) ts := by
      rw [List.forall₂_map_left_iff]
      exact related_mapM hv hs fun _ _ _ e g => e.mem.runSum e.read g xs.length
    refine (ReadsRun.sum (related_append h1 h2) hq).replace ⟨1, fun B hb n hn => ?_⟩
    have hpos : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
    simp only [List.map_append, List.sum_append, List.map_map, Function.comp_def]
    rw [sum_live hc ch (zero_lt_one.trans_le hb) hpos (fun x => x.eval (k.gaps c B n)^2)
      (fun _ e => by simpa using e)]
    rfl
  · have hd : Late fun B K => ∀ x ∈ xs.map (fun x => x.mul x), x.den.eval (k.gaps c B K) ≠ 0 := by
      refine (ch.defined hc).mono fun B _ K _ e x hx => ?_
      obtain ⟨x,hm,rfl⟩ := List.mem_map.mp hx
      rw [Gaps.mul, Poly.eval_mul]
      exact mul_ne_zero (e x hm) (e x hm)
    simpa [Function.comp_def, Gaps.eval_mul, sq] using total_spec hc hd hv hq

end TensorEngine.Core.Time.Filter
