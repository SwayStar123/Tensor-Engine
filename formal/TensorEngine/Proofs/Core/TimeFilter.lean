/- Soundness of `Core/TimeFilter.lean`: on clocks g_i = c_i B^b K^s the reported total, squared-weight ratio,
   certified nonnegativity and memory bounds hold uniformly over the batch. With base gaps it holds at them;
   without, at every base gap in (0, 1). -/
import TensorEngine.Proofs.Core.TimeTails

namespace TensorEngine.Core.Time

/-- The weight of the gradient `n` steps back. -/
noncomputable def Filter.weight (f : Filter) (g : ℝ × ℝ) (n : ℕ) : ℝ :=
  match f.heads[n]? with
  | some h => h.eval g
  | none => (f.tails.map fun t => t.1.eval g * t.2.eval g ^ n).sum

/-- The filter's weight sum, or its squares', over a run of `n` steps. -/
noncomputable def Filter.run (f : Filter) (g : ℝ × ℝ) (p n : ℕ) : ℝ := ∑ i ∈ Finset.range n, f.weight g i ^ p

namespace Filter

variable {k : Clocks} {c : ℝ × ℝ} {f : Filter} {r : Report}

private structure Sound (k : Clocks) (c : ℝ × ℝ) (f : Filter) (r : Report) (hs : List Lead)
    (ts : List Tail) : Prop where
  heads : Checked k id f.heads
  tails : Checked k Prod.fst f.tails
  ratios : Checked k Prod.snd f.tails
  read : List.Forall₂ (fun x l => Reads (fun B K => x.eval (k.gaps c B K)) l) (f.heads.filter (live k)) hs
  valid : List.Forall₂ (Valid k c) (f.tails.filter fun x => live k x.1) ts
  sum : r.total = total f.heads k ts
  signs : r.nonneg = nonneg hs ts
  memory : r.moves = ts.map moves
  carried : r.carried = (r.total.bind fun s => carrier s ts)
  ratio : ∀ o, r.ratio = .ok o → ∃ s q, r.total = .ok s ∧ squares f.heads k hs ts = .ok q ∧
    q.div s.square = .ok ⟨o, .pos⟩

private theorem report_spec (hc : k.Base c) (h : report k f = .ok r) : ∃ hs ts, Sound k c f r hs ts := by
  unfold report at h
  obtain ⟨_, _, h⟩ := bind_ok.mp h
  obtain ⟨hs, hh, h⟩ := bind_ok.mp h
  obtain ⟨ts, ht, he⟩ := bind_ok.mp h
  cases he
  obtain ⟨ch,rh⟩ := heads_spec hc hh
  obtain ⟨ct,cr,rt⟩ := tails_spec hc ht
  refine ⟨hs, ts, ch, ct, cr, rh, rt, rfl, rfl, rfl, rfl, ?_⟩
  intro o ho
  obtain ⟨s, es, he⟩ := bind_ok.mp ho
  obtain ⟨q, eq, he'⟩ := bind_ok.mp he
  refine ⟨s, q, es, eq, ?_⟩
  dsimp only at he'
  split at he'
  · contradiction
  rename_i e
  cases he'
  simp at e
  rcases s with ⟨so,sg⟩
  rcases q with ⟨qo,qg⟩
  cases sg <;> simp [Sgn.exact] at e <;> simp [Lead.div, Lead.square, e, Sgn.square, Sgn.exact, Sgn.mul]

open Finset

private theorem head_sum (f : Filter) (g : ℝ × ℝ) (p : ℕ) :
    ∑ i ∈ range f.heads.length, f.weight g i ^ p = (f.heads.map fun x => x.eval g ^ p).sum := by
  rcases f with ⟨hs,ts⟩
  induction hs with
  | nil => simp
  | cons h hs ih =>
    simp only [List.length_cons, sum_range_succ', weight, List.getElem?_cons_succ, List.getElem?_cons_zero,
      List.map_cons, List.sum_cons] at *
    rw [add_comm, ← ih]
    congr 1
    exact sum_congr rfl fun i hi => by rw [List.getElem?_eq_getElem (mem_range.mp hi)]

private theorem split_run (hc : k.Base c) (ht : Checked k Prod.fst f.tails)
    {B : ℝ} (hb : 1 ≤ B) {n : ℕ} (hn : f.heads.length ≤ n) (hp : 0 < n) (p : ℕ) :
    f.run (k.gaps c B n) p n = (f.heads.map fun x => x.eval (k.gaps c B n) ^ p).sum +
      ∑ i ∈ range (n - f.heads.length),
        (((f.tails.filter fun x => live k x.1).map fun x =>
          x.1.eval (k.gaps c B n) * x.2.eval (k.gaps c B n) ^ (f.heads.length+i)).sum) ^ p := by
  unfold run
  rw [← sum_range_add_sum_Ico _ hn, head_sum]
  congr 1
  rw [sum_Ico_eq_sum_range]
  refine sum_congr rfl fun i _ => ?_
  rw [weight, List.getElem?_eq_none (by omega)]
  exact congrArg (· ^ p) (sum_live hc ht (zero_lt_one.trans_le hb) (by positivity : 0 < (n : ℝ)) _
    fun _ h => by simp [h])

private theorem commute {α : Type} (xs : List α) (m : ℕ) (u : α → ℕ → ℝ) :
    ∑ i ∈ range m, (xs.map fun x => u x i).sum =
      (xs.map fun x => ∑ i ∈ range m, u x i).sum := by
  induction xs <;> simp_all [sum_add_distrib]

private theorem square_list (xs : List Raw) (u : Raw → ℝ) :
    (xs.map u).sum ^ 2 = (xs.map fun x => (xs.map fun y => u x * u y).sum).sum := by
  simp only [List.sum_map_mul_left, List.sum_map_mul_right, sq]

private theorem sum_flat {α β : Type} (xs : List α) (v : α → List β) (u : β → ℝ) :
    ((xs.flatMap v).map u).sum = (xs.map fun x => ((v x).map u).sum).sum := by
  induction xs <;> simp_all

private theorem cross_sum (k : Clocks) (c : ℝ × ℝ) (xs : List Raw) (B : ℝ) (L n : ℕ) :
    ∑ i ∈ range (n-L), ((xs.map fun x => x.1.eval (k.gaps c B n) * x.2.eval (k.gaps c B n) ^ (L+i)).sum)^2 =
      ((xs.flatMap fun x => xs.map (pair x)).map fun t => contribution k c L t B n).sum := by
  simp only [square_list, sum_flat, List.map_map, Function.comp_def, contribution, pair, Gaps.eval_mul,
    geometric, Finset.mul_sum, mul_pow]
  rw [commute]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  rw [commute]
  congr 1
  refine List.map_congr_left fun y _ => sum_congr rfl fun i _ => ?_
  ring

theorem report_total (hc : k.Base c) (h : report k f = .ok r) {l : Lead} (hl : r.total = .ok l) :
    ReadsRun (fun B K => f.run (k.gaps c B K) 1 K) l := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  have ha := total_spec hc (s.heads.defined hc) s.valid (s.sum.symm.trans hl)
  refine ha.replace ⟨f.heads.length + 1, fun B hb n hn => ?_⟩
  dsimp only
  rw [split_run hc s.tails hb (by omega : f.heads.length ≤ n) (by omega)]
  simp only [pow_one, contribution, geometric, Finset.mul_sum]
  rw [commute]

theorem report_ratio (hc : k.Base c) (h : report k f = .ok r) {o : Order} (ho : r.ratio = .ok o) :
    ReadsRun (fun B K => f.run (k.gaps c B K) 2 K / f.run (k.gaps c B K) 1 K ^ 2) ⟨o, .pos⟩ := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  obtain ⟨_,_,hs,hq,hd⟩ := s.ratio o ho
  obtain ⟨S,hS,eS⟩ := report_total hc h hs
  obtain ⟨Q,hQ,eQ⟩ := squares_spec hc s.heads s.read s.valid hq
  have len : LateRun (fun _ n => f.heads.length + 1 ≤ n) := ⟨_, fun _ _ _ hn => hn⟩
  have hb : LateRun (fun B _ => 1 ≤ B) := ⟨0,fun _ hb _ _ => hb⟩
  refine ⟨_, Lead.div_reads hQ (Lead.square_reads hS) hd, ?_⟩
  refine ((len.and hb).and (eS.and eQ)).mono ?_
  rintro B n ⟨⟨hn,hb⟩,es,eq⟩
  dsimp only at es eq ⊢
  rw [es, ← eq, split_run hc s.tails hb (by omega : f.heads.length ≤ n) (by omega), cross_sum]

/-- Every gap function in the input, even a dropped coefficient, has a nonzero denominator. -/
theorem report_defined (hc : k.Base c) (h : report k f = .ok r) :
    Late fun B K => (∀ x ∈ f.heads, x.den.eval (k.gaps c B K) ≠ 0) ∧
      ∀ t ∈ f.tails, t.1.den.eval (k.gaps c B K) ≠ 0 ∧ t.2.den.eval (k.gaps c B K) ≠ 0 := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  refine ((s.heads.defined hc).and ((s.tails.defined hc).and (s.ratios.defined hc))).mono ?_
  exact fun _ _ _ _ e => ⟨e.1, fun t ht => ⟨e.2.1 t ht, e.2.2 t ht⟩⟩

private def Good (s : Sgn) := s ≠ .neg ∧ s ≠ .unknown

private theorem good_signs {hs : List Lead} {ts : List Tail} (h : nonneg hs ts = some true) :
    (∀ x ∈ hs, Good x.sign) ∧ (∀ t ∈ ts, Good t.coefficient.sign) := by
  simp only [nonneg, List.contains_iff_mem, List.mem_append, List.mem_map] at h
  split_ifs at h <;> unfold Good <;> grind

private theorem good_read {g : ℝ → ℝ → ℝ} {x : Lead} (h : Reads g x) (hg : Good x.sign) :
    Late fun B K => 0 ≤ g B K := by
  rcases x with ⟨o,s⟩
  cases s
  · exact h.positive.mono fun _ _ _ _ he => he.le
  · exact False.elim (hg.1 rfl)
  · obtain ⟨_, e⟩ := h
    exact e.mono fun _ _ _ _ he => he.1
  · exact False.elim (hg.2 rfl)

private theorem all_late {α β : Type} {R : α → β → Prop} {P : β → Prop} {Q : α → ℝ → ℝ → Prop}
    {xs : List α} {ys : List β} (h : List.Forall₂ R xs ys) (hp : ∀ y ∈ ys, P y)
    (step : ∀ x y, R x y → P y → Late (Q x)) : Late fun B K => ∀ x ∈ xs, Q x B K := by
  induction h with
  | nil => exact Late.of_all fun _ _ _ _ => by simp
  | cons h _ ih =>
    rw [List.forall_mem_cons] at hp
    exact ((step _ _ h hp.1).and (ih hp.2)).mono fun _ _ _ _ e => List.forall_mem_cons.mpr e

theorem report_nonneg (hc : k.Base c) (h : report k f = .ok r) (hn : r.nonneg = some true) :
    Late fun B K => ∀ n, 0 ≤ f.weight (k.gaps c B K) n := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  obtain ⟨hh,ht⟩ := good_signs (s.signs.symm.trans hn)
  have he := all_late (Q := fun x B K => 0 ≤ x.eval (k.gaps c B K)) s.read hh
    fun x _ e g => good_read (g := fun B K => x.eval (k.gaps c B K)) e g
  have te := all_late (Q := fun x B K => 0 ≤ x.1.eval (k.gaps c B K) ∧ 0 < x.2.eval (k.gaps c B K))
    s.valid ht fun _ _ e g => (good_read e.read g).and e.mem.ratio.positive
  refine (he.and te).mono fun B hb K hk e n => ?_
  unfold weight
  split
  · rename_i x h
    have hm := List.mem_of_getElem? h
    obtain ⟨_ | l, hl⟩ := s.heads x hm
    · exact (Clocks.lead_zero hc hl B (by linarith) K (by linarith)).ge
    · change k.lead x = _ at hl
      exact e.1 x (List.mem_filter.mpr ⟨hm, by simp [live, hl]⟩)
  · rw [sum_live hc s.tails (zero_lt_one.trans_le hb) (zero_lt_one.trans_le hk)
        (fun x => x.1.eval (k.gaps c B K) * x.2.eval (k.gaps c B K) ^ n) (fun _ hz => by simp [hz])]
    apply List.sum_nonneg
    intro a ha
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ha
    exact mul_nonneg (e.2 x hx).1 (pow_nonneg (e.2 x hx).2.le _)

/-- Tails whose coefficient is not zero: each flagged moving has its gap vanish as the steps grow, each flagged not has
    it bounded below. -/
theorem report_moves (hc : k.Base c) (h : report k f = .ok r) :
    List.Forall₂ (fun t m => (m = some true → ∀ ε : ℝ, ε > 0 → Late fun B K => |1 - t.2.eval (k.gaps c B K)| ≤ ε) ∧
        (m = some false → ∃ a : ℝ, a > 0 ∧ Late fun B K => a ≤ 1 - t.2.eval (k.gaps c B K)))
      (f.tails.filter fun t => k.lead t.1 matches .ok (some _)) r.moves := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  rw [s.memory, List.forall₂_map_right_iff]
  apply s.valid.imp
  intro t u e
  obtain ⟨a, ha, b, he⟩ := e.mem.gap
  constructor
  · intro hm ε hε
    have hbelow : u.gap.below .zero := by
      have hb := e.bounded
      simp only [Order.le, Bool.and_eq_true, decide_eq_true_eq] at hb
      simp only [moves] at hm
      simp only [Order.below, Bool.and_eq_true, decide_eq_true_eq]
      split_ifs at hm <;> try contradiction
      exact ⟨hb.1, by simpa [Order.zero] using (show u.gap.steps < 0 by assumption)⟩
    have hp : 0 < |b| + 1 := by positivity
    have small := Order.below_val hbelow (div_pos hε hp)
    refine (he.and small).mono fun B hb K hk g => ?_
    have hpos := u.gap.val_pos hb hk
    rw [abs_of_pos ((mul_pos ha hpos).trans_le g.1.1)]
    have low := g.2
    rw [zero_val, mul_one, le_div_iff₀ hp] at low
    exact g.1.2.trans ((mul_le_mul_of_nonneg_right (by linarith [le_abs_self b] : b ≤ |b| + 1)
      hpos.le).trans (by rwa [mul_comm]))
  · intro hm
    have hz : u.gap = .zero := by
      unfold moves at hm
      split_ifs at hm <;> try contradiction
      exact beq_iff_eq.mp (by assumption)
    exact ⟨a, ha, he.mono fun _ _ _ _ g => by simpa [hz] using g.1⟩

/-- Adam's EMA on two horizon clocks. -/
theorem ema_ratio :
    let g : Gaps := ⟨[((1,0),1)], [((0,0),1)]⟩
    (report ⟨.horizon, .horizon, none⟩ ⟨[g], [(g, g.complement)]⟩ >>= Report.ratio) = .ok .horizon := by
  decide +kernel

end Filter
end TensorEngine.Core.Time
