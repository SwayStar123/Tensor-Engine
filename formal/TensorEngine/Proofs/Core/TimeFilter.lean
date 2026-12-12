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
  positive : 0 < f.heads.length
  tails : ∀ x ∈ f.tails, TailChecked k c x
  read : List.Forall₂ (fun x l => Reads (fun B K => x.eval (k.gaps c B K)) l) (f.heads.filter (live k)) hs
  valid : List.Forall₂ (Valid k c) (f.tails.filter (liveTail k)) ts
  sum : r.total = total f.heads k ts
  signs : r.nonneg = nonneg hs ts
  memory : r.moves = ts.map moves
  carried : r.carried = (r.total.bind fun s => carrier s ts)
  ratio : ∀ o, r.ratio = .ok o → ∃ s q, r.total = .ok s ∧ squares f.heads k hs ts = .ok q ∧
    q.div s.square = .ok ⟨o, .pos⟩

private theorem report_spec (hc : k.Base c) (h : report k f = .ok r) : ∃ hs ts, Sound k c f r hs ts := by
  unfold report at h
  obtain ⟨_, _, hnext⟩ := bind_ok.mp h
  dsimp only at hnext
  split at hnext
  · contradiction
  rename_i hne
  have hp : 0 < f.heads.length := List.length_pos_iff.mpr (by simpa using hne)
  obtain ⟨hs, hh, hheads⟩ := bind_ok.mp hnext
  obtain ⟨ts, ht, he⟩ := bind_ok.mp hheads
  cases he
  obtain ⟨ch,rh⟩ := heads_spec hc hh
  obtain ⟨ct,rt⟩ := tails_spec hc ht
  refine ⟨hs, ts, ch, hp, ct, rh, rt, rfl, rfl, rfl, rfl, ?_⟩
  intro o ho
  obtain ⟨s, es, he⟩ := bind_ok.mp ho
  obtain ⟨q, eq, he'⟩ := bind_ok.mp he
  refine ⟨s, q, es, eq, ?_⟩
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

private theorem split_run (hf : 0 < f.heads.length) (ht : ∀ x ∈ f.tails, TailChecked k c x)
    {B : ℝ} (hb : 1 ≤ B) {n : ℕ} (hn : f.heads.length ≤ n) (hp : 0 < n) (p : ℕ) :
    f.run (k.gaps c B n) p n = (f.heads.map fun x => x.eval (k.gaps c B n) ^ p).sum +
      ∑ i ∈ range (n - f.heads.length),
        (((f.tails.filter (liveTail k)).map fun x =>
          x.1.eval (k.gaps c B n) * x.2.eval (k.gaps c B n) ^ (f.heads.length+i)).sum) ^ p := by
  unfold run
  rw [← sum_range_add_sum_Ico _ hn, head_sum]
  congr 1
  rw [sum_Ico_eq_sum_range]
  refine sum_congr rfl fun i _ => ?_
  rw [weight, List.getElem?_eq_none (by omega)]
  exact congrArg (· ^ p) (sum_tails ht (zero_lt_one.trans_le hb) (by positivity : 0 < (n : ℝ))
    (by omega : 0 < f.heads.length + i))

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
  rw [split_run s.positive s.tails hb (by omega : f.heads.length ≤ n) (by omega)]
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
  rw [es, ← eq, split_run s.positive s.tails hb (by omega : f.heads.length ≤ n) (by omega), cross_sum]

/-- Every gap function in the input, even a dropped coefficient, has a nonzero denominator. -/
theorem report_defined (hc : k.Base c) (h : report k f = .ok r) :
    Late fun B K => (∀ x ∈ f.heads, x.den.eval (k.gaps c B K) ≠ 0) ∧
      ∀ t ∈ f.tails, t.1.den.eval (k.gaps c B K) ≠ 0 ∧ t.2.den.eval (k.gaps c B K) ≠ 0 := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  exact (s.heads.defined hc).and (late_all fun t ht => (s.tails t ht).defined)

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
  · rename_i hnone
    have hp := s.positive.trans_le (List.getElem?_eq_none_iff.mp hnone)
    rw [sum_tails s.tails (zero_lt_one.trans_le hb) (zero_lt_one.trans_le hk) hp]
    apply List.sum_nonneg
    intro a ha
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ha
    exact mul_nonneg (e.2 x hx).1 (pow_nonneg (e.2 x hx).2.le _)

/-- Only tails with live coefficients and ratios receive memory flags. A moving gap vanishes as the steps
    grow, a fixed one is bounded below. -/
theorem report_moves (hc : k.Base c) (h : report k f = .ok r) :
    List.Forall₂ (fun t m => (m = some true → ∀ ε : ℝ, ε > 0 → Late fun B K => |1 - t.2.eval (k.gaps c B K)| ≤ ε) ∧
        (m = some false → ∃ a : ℝ, a > 0 ∧ Late fun B K => a ≤ 1 - t.2.eval (k.gaps c B K)))
      (f.tails.filter (liveTail k)) r.moves := by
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

private theorem matched {α β : Type} {P : α → β → Prop} {xs : List α} {ys : List β} {x : α}
    (h : List.Forall₂ P xs ys) (hm : x ∈ xs) : ∃ y ∈ ys, P x y := by
  induction h with
  | nil => contradiction
  | cons h _ ih =>
    rcases List.mem_cons.mp hm with rfl | hm
    · exact ⟨_, List.mem_cons_self, h⟩
    obtain ⟨t, ht, h⟩ := ih hm
    exact ⟨t, List.mem_cons_of_mem _ ht, h⟩

private theorem read_neg {g : ℝ → ℝ → ℝ} {x : Lead} (h : Reads g x) (hg : x.sign = .neg) :
    Late fun B K => g B K < 0 := by
  unfold Reads at h
  rw [hg] at h
  obtain ⟨a, ha, _, hb⟩ := h
  exact hb.mono fun B hB K hK e => neg_pos.mp ((mul_pos ha (x.order.val_pos hB hK)).trans_le e.1)

/-- A negative part need not give a negative weight: tails can cancel. -/
theorem report_negative (hc : k.Base c) (h : report k f = .ok r) (hn : r.nonneg = some false) :
    (∃ x ∈ f.heads, Late fun B K => x.eval (k.gaps c B K) < 0) ∨
    (∃ t ∈ f.tails, Late fun B K => t.1.eval (k.gaps c B K) < 0) := by
  obtain ⟨_,_,s⟩ := report_spec hc h
  rw [s.signs] at hn
  simp only [nonneg, List.contains_iff_mem, List.mem_append, List.mem_map] at hn
  split at hn
  · rename_i e
    rcases e with ⟨l,hl,he⟩ | ⟨t,ht,he⟩
    · obtain ⟨x,hx,h⟩ := matched s.read.flip hl
      exact Or.inl ⟨x, (List.mem_filter.mp hx).1, read_neg h he⟩
    · obtain ⟨x,hx,h⟩ := matched s.valid.flip ht
      exact Or.inr ⟨x, (List.mem_filter.mp hx).1, read_neg h.read he⟩
  · split at hn <;> contradiction

private theorem carrier_false {s : Lead} {ts : List Tail} (h : carrier s ts = .ok false) :
    s.sign.exact ∧ ∀ t ∈ ts, Order.horizon.below t.gap ∨
      ∃ a, runSum t.coefficient t.gap = .ok a ∧ a.order.below s.order := by
  simp only [carrier] at h
  split at h
  · contradiction
  rename_i e
  refine ⟨by simpa using e, ?_⟩
  obtain ⟨bs, hb, he⟩ := bind_ok.mp h
  change Except.ok (bs.any id) = _ at he
  have hn := List.any_eq_false.mp (Except.ok.inj he)
  clear h he
  induction ts generalizing bs with
  | nil => simp
  | cons t ts ih =>
    rw [List.forall_mem_cons]
    rw [List.mapM_cons] at hb
    obtain ⟨b, ht, he⟩ := bind_ok.mp hb
    obtain ⟨xs, hx, he⟩ := bind_ok.mp he
    cases he
    obtain ⟨a, ha, he⟩ := bind_ok.mp ht
    cases he
    rw [List.forall_mem_cons] at hn
    refine ⟨?_, ih xs hx hn.2⟩
    have hh := hn.1
    simp at hh
    cases hi : Order.horizon.below t.gap
    · exact Or.inr ⟨a, ha, hh hi⟩
    · exact Or.inl rfl

private theorem smaller {u v : ℝ → ℕ → ℝ} {a s : Lead} (hu : ReadsRun u a) (hv : ReadsRun v s)
    (hs : s.sign.exact) (h : a.order.below s.order) {ε : ℝ} (hε : 0 < ε) :
    LateRun fun B n => |u B n| ≤ ε * |v B n| := by
  obtain ⟨U,hu,eu⟩ := hu
  obtain ⟨V,hv,ev⟩ := hv
  obtain ⟨b,hb,hU⟩ := hu.upper
  obtain ⟨d,hd,hV⟩ := hv.lower hs
  have ho := Order.below_val h (div_pos (mul_pos hε hd) hb)
  refine ((eu.and ev).and ((hU.and hV).and ho).run).mono ?_
  rintro B n ⟨⟨eu,ev⟩,⟨hU,hV⟩,ho⟩
  rw [eu, ev]
  calc
    _ ≤ b * (ε * d / b * s.order.val B n) := hU.trans (mul_le_mul_of_nonneg_left ho hb.le)
    _ = ε * (d * s.order.val B n) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left hV hε.le

/-- A clear carrier check: each tail forgets faster than the horizon, or its entire
    finite-run contribution is negligible compared with the executed sum. -/
theorem report_carried (hc : k.Base c) (h : report k f = .ok r) (he : r.carried = .ok false) :
    ∀ x ∈ f.tails,
      (∀ ε : ℝ, 0 < ε → Late fun B K => K⁻¹ ≤ ε * (1 - x.2.eval (k.gaps c B K))) ∨
      (∀ ε : ℝ, 0 < ε → LateRun fun B n =>
        |contribution k c f.heads.length x B n| ≤ ε * |f.run (k.gaps c B n) 1 n|) := by
  obtain ⟨_,_,spec⟩ := report_spec hc h
  rw [spec.carried] at he
  obtain ⟨s, hs, hno⟩ := bind_ok.mp he
  obtain ⟨exactS, clear⟩ := carrier_false hno
  intro x hx
  cases hl : liveTail k x
  · right
    intro ε hε
    refine ⟨1, fun B hb n hn => ?_⟩
    have hz : contribution k c f.heads.length x B n = 0 := by
      rw [contribution, geometric, Finset.mul_sum]
      apply Finset.sum_eq_zero
      exact fun i _ => (spec.tails x hx).zero hl B (zero_lt_one.trans_le hb) n
        (by exact_mod_cast (show 0 < n by omega)) _ (Nat.add_pos_left spec.positive i)
    simp only [hz, abs_zero]
    positivity
  have hm := List.mem_filter.mpr ⟨hx, hl⟩
  obtain ⟨t, ht, hv⟩ := matched spec.valid hm
  rcases clear t ht with fast | ⟨a,ha,small⟩
  · left
    intro ε hε
    obtain ⟨b,hb,_,hgap⟩ := hv.mem.gap
    refine ((Order.below_val fast (mul_pos hε hb)).and hgap).mono fun B _ K _ e => ?_
    have hle := e.1
    rw [mul_assoc] at hle
    simpa [Order.val, Order.horizon, Real.rpow_neg_one] using hle.trans (mul_le_mul_of_nonneg_left e.2.1 hε.le)
  · exact Or.inr fun _ hε => smaller (hv.mem.runSum hv.read ha _) (report_total hc h hs) exactS small hε

/-- Adam's EMA on two horizon clocks. -/
theorem ema_ratio :
    let g : Gaps := ⟨[((1,0),1)], [((0,0),1)]⟩
    (report ⟨.horizon, .horizon, none⟩ ⟨[g], [(g, g.complement)]⟩ >>= Report.ratio) = .ok .horizon := by
  decide +kernel

end Filter
end TensorEngine.Core.Time
