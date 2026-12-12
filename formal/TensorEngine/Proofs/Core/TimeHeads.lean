/- Adding the heads can cancel an entire order. A dropped zero can have an unsigned denominator,
   so cross-multiply in the domain of formal powers before evaluating. -/
import Mathlib.Algebra.MonoidAlgebra.NoZeroDivisors
import TensorEngine.Proofs.Core.TimePoly

namespace TensorEngine.Core.Time

theorem Reads.positive {f : ℝ → ℝ → ℝ} {o : Order} (h : Reads f ⟨o, .pos⟩) :
    Late fun B K => 0 < f B K := by
  obtain ⟨a, ha, _, hb⟩ := h
  exact hb.mono fun B hB K hK e => (mul_pos ha (o.val_pos hB hK)).trans_le e.1

theorem Clocks.den_ne {k : Clocks} {c : ℝ × ℝ} (hc : k.Base c) {f : Gaps} {x : Lead}
    (h : k.lead f = .ok (some x)) : Late fun B K => f.den.eval (k.gaps c B K) ≠ 0 := by
  obtain ⟨⟨o,s⟩, n, hd, _, he⟩ := lead_some h
  have hr := polyLead_reads hc hd
  cases s
  · exact hr.positive.mono fun _ _ _ _ e => e.ne'
  · obtain ⟨a, ha, _, hb⟩ := hr
    exact hb.mono fun B hB K hK e => (neg_pos.mp ((mul_pos ha (o.val_pos hB hK)).trans_le e.1)).ne
  all_goals contradiction

theorem Poly.eval_mul (p q : Poly) (g : ℝ × ℝ) : (p.mul q).eval g = p.eval g * q.eval g :=
  subAt_mul (Rat.castHom ℝ) g.1 g.2 p q

theorem Gaps.eval_const (a : ℚ) (g : ℝ × ℝ) : (const a).eval g = a := by
  simp [eval, const, Poly.eval]

namespace Clocks

open AddMonoidAlgebra

private abbrev Powers := AddMonoidAlgebra ℝ (ℚ × ℚ)

private noncomputable def rat : ℚ →+* Powers := singleZeroRingHom.comp (Rat.castHom ℝ)

private def key (o : Order) := (o.batch, o.steps)

private noncomputable def expand (k : Clocks) (g : ℝ × ℝ) :=
  Poly.subAt rat (single (key k.first) g.1) (single (key k.second) g.2)

private theorem coeff_expand (k : Clocks) (g : ℝ × ℝ) (p : Poly) (o : Order) :
    (expand k g p).coeff (key o) = (k.part p o).eval g := by
  induction p with
  | nil => simp [expand, Poly.subAt, part, Poly.eval]
  | cons a p ih =>
    have e : key (k.order a.1) = a.1.1 • key k.first + a.1.2 • key k.second := by
      simp [key, order, Order.add, Order.smul, nsmul_eq_mul]
    have eq : key (k.order a.1) = key o ↔ k.order a.1 = o := by
      cases o
      cases k.order a.1
      simp [key]
    have hr : rat a.2 = single 0 (a.2 : ℝ) := rfl
    simp only [part, Poly.eval, expand, Poly.subAt] at ih ⊢
    rw [List.map_cons, List.sum_cons, coeff_add, Finsupp.add_apply, ih, hr]
    simp only [single_pow, single_mul_single, zero_add, ← e, coeff_single, Finsupp.single_apply, List.filter_cons, beq_iff_eq]
    by_cases h : k.order a.1 = o <;> simp [eq, h]

private theorem expand_zero (k : Clocks) (g : ℝ × ℝ) (p : Poly) :
    expand k g p = 0 ↔ ∀ o, (k.part p o).eval g = 0 := by
  simp_rw [← coeff_expand]
  refine ⟨fun h o => by simp [h], fun h => ?_⟩
  apply AddMonoidAlgebra.ext
  ext ⟨b,s⟩
  exact h ⟨b,s⟩

private def axes : Clocks := ⟨⟨1,0⟩,⟨0,1⟩,none⟩

private theorem axes_zero (p : Poly) : expand axes (1,1) p = 0 ↔ p.normal = [] := by
  constructor
  · rw [expand_zero, Poly.normal, List.filterMap_eq_nil_iff]
    intro h i _
    have hi (a : (ℕ × ℕ) × ℚ) : (axes.order a.1 == axes.order i) = (a.1 == i) := by
      apply Bool.eq_iff_iff.mpr
      simp [axes, order, Order.add, Order.smul, Prod.ext_iff]
    have hz := h (axes.order i)
    simp only [part, hi, Poly.eval, one_pow, mul_one] at hz
    have e : ((p.filter (·.1 == i)).map Prod.snd).sum = 0 := by
      have hh : (((p.filter (·.1 == i)).map Prod.snd).sum : ℝ) = 0 := by
        simpa [Rat.cast_list_sum, Function.comp_def] using hz
      exact_mod_cast hh
    simp [e]
  · intro h
    unfold expand
    rw [← Poly.subAt_normal, h]
    simp [Poly.subAt]

variable {k : Clocks} {c : ℝ × ℝ} {p : Poly}

private noncomputable def formal (k : Clocks) (c : ℝ × ℝ) : Poly → Powers :=
  if k.base = none then expand axes (1,1) else expand k c

private theorem formal_zero (hc : k.Base c) : formal k c p = 0 ↔ k.parts p.normal = [] := by
  unfold formal Base at *
  rw [parts_eq, List.filterMap_eq_nil_iff]
  cases he : k.base with
  | none =>
    rw [ite_eq_left rfl, axes_zero]
    simp [List.mem_eraseDups, partLead, he, List.eq_nil_iff_forall_not_mem]
    grind
  | some g =>
    rw [he] at hc
    rw [ite_eq_right (by simp)]
    have e : expand k c p = expand k c p.normal := (Poly.subAt_normal ..).symm
    rw [e, expand_zero]
    simp only [partLead, he, List.mem_eraseDups, List.mem_map, hc.1, Poly.eval_base, Rat.cast_eq_zero]
    constructor
    · intro h o _
      simp [h]
    · intro h o
      by_cases hm : ∃ a ∈ p.normal, k.order a.1 = o
      · specialize h o hm
        split at h
        · assumption
        · contradiction
      · have : k.part p.normal o = [] := by
          simp [part, List.eq_nil_iff_forall_not_mem]
          grind
        simp [this, Poly.atBase]

private theorem formal_add (k : Clocks) (c : ℝ × ℝ) (p q : Poly) :
    formal k c (p.add q) = formal k c p + formal k c q := by
  unfold formal expand
  split <;> exact Poly.subAt_add ..

private theorem formal_mul (k : Clocks) (c : ℝ × ℝ) (p q : Poly) :
    formal k c (p.mul q) = formal k c p * formal k c q := by
  unfold formal expand
  split <;> exact Poly.subAt_mul ..

private theorem formal_neg (k : Clocks) (c : ℝ × ℝ) (p : Poly) :
    formal k c p.neg = -formal k c p := by
  unfold formal expand
  split <;> induction p <;> simp_all [Poly.neg, Poly.subAt, add_comm]

private theorem formal_eval (hc : k.Base c) (h : formal k c p = 0) :
    ∀ B > 0, ∀ K > 0, p.eval (k.gaps c B K) = 0 :=
  polyLead_zero hc (by rw [polyLead, (formal_zero hc).mp h])

private def Represents (k : Clocks) (c : ℝ × ℝ) (x : Gaps) (f : ℝ → ℝ → ℝ) : Prop :=
  ∃ y : Gaps, formal k c x.num * formal k c y.den = formal k c x.den * formal k c y.num ∧
    Late fun B K => y.den.eval (k.gaps c B K) ≠ 0 ∧ y.eval (k.gaps c B K) = f B K

private theorem represents_zero (k : Clocks) (c : ℝ × ℝ) :
    Represents k c (.const 0) (fun _ _ => 0) :=
  ⟨.const 0, mul_comm .., Late.of_all fun _ _ _ _ => by simp [Gaps.const, Gaps.eval, Poly.eval]⟩

private theorem represents_lead (hc : k.Base c) {x : Gaps} {l : Option Lead} (h : k.lead x = .ok l) :
    Represents k c x (fun B K => x.eval (k.gaps c B K)) := by
  cases l with
  | some l => exact ⟨x, mul_comm .., (den_ne hc h).mono fun _ _ _ _ e => ⟨e, rfl⟩⟩
  | none =>
    have e := (formal_zero hc).mpr (polyLead_nil (lead_none h).2)
    have z : formal k c (Gaps.const 0).num = 0 := by
      unfold formal expand
      split <;> simp [Gaps.const, Poly.subAt]
    refine ⟨.const 0, by rw [e, z, zero_mul, mul_zero], Late.of_all fun B hb K hk => ?_⟩
    dsimp only
    rw [lead_zero hc h B (by linarith) K (by linarith)]
    simp [Gaps.const, Gaps.eval, Poly.eval]

private theorem Represents.add {x y : Gaps} {f g : ℝ → ℝ → ℝ}
    (hx : Represents k c x f) (hy : Represents k c y g) :
    Represents k c (x.add y) fun B K => f B K + g B K := by
  obtain ⟨a, ha, ea⟩ := hx
  obtain ⟨b, hb, eb⟩ := hy
  refine ⟨⟨(a.num.mul b.den).add (b.num.mul a.den), a.den.mul b.den⟩, ?_, ?_⟩
  · unfold Gaps.add
    split
    · rename_i h
      simp only [formal_mul, formal_add, beq_iff_eq.mp h]
      rw [beq_iff_eq.mp h] at ha
      linear_combination formal k c b.den * ha + formal k c a.den * hb
    · simp only [formal_mul, formal_add]
      linear_combination formal k c y.den * formal k c b.den * ha + formal k c x.den * formal k c a.den * hb
  · refine (ea.and eb).mono fun B _ K _ h => ?_
    simp only [← h.1.2, ← h.2.2, Gaps.eval, Poly.eval_mul, Poly.eval_add]
    refine ⟨mul_ne_zero h.1.1 h.2.1, ?_⟩
    rw [div_add_div _ _ h.1.1 h.2.1, mul_comm (b.num.eval _)]

private theorem Represents.eval (hc : k.Base c) {x : Gaps} {f : ℝ → ℝ → ℝ}
    (hx : Represents k c x f) {l : Option Lead} (h : k.lead x = .ok l) :
    Late fun B K => x.eval (k.gaps c B K) = f B K := by
  obtain ⟨a, ha, ea⟩ := hx
  cases l with
  | some l =>
    have eq : formal k c ((x.num.mul a.den).add (x.den.mul a.num).neg) = 0 := by
      rw [formal_add, formal_neg, formal_mul, formal_mul, ha, add_neg_cancel]
    refine ((den_ne hc h).and ea).mono fun B hb K hk e => ?_
    have he := formal_eval hc eq B (by linarith) K (by linarith)
    rw [Poly.eval_add, Poly.eval_neg, Poly.eval_mul, Poly.eval_mul, ← sub_eq_add_neg, sub_eq_zero] at he
    rw [← e.2.2, Gaps.eval, Gaps.eval, div_eq_div_iff e.1 e.2.1, he, mul_comm]
  | none =>
    obtain ⟨⟨d, hd⟩, hn⟩ := lead_none h
    have nd : formal k c x.den ≠ 0 := by
      intro hz
      rw [polyLead, (formal_zero hc).mp hz] at hd
      cases hd
    rw [(formal_zero hc).mpr (polyLead_nil hn), zero_mul] at ha
    have z := formal_eval hc ((mul_eq_zero.mp ha.symm).resolve_left nd)
    refine ea.mono fun B hb K hk e => ?_
    rw [lead_zero hc h B (by linarith) K (by linarith), ← e.2, Gaps.eval, z B (by linarith) K (by linarith), zero_div]

theorem heads_eval (hc : k.Base c) {xs : List Gaps} (hx : ∀ x ∈ xs, ∃ l, k.lead x = .ok l)
    {l : Option Lead} (h : k.lead (xs.foldl Gaps.add (.const 0)) = .ok l) :
    Late fun B K => (xs.foldl Gaps.add (.const 0)).eval (k.gaps c B K) =
      (xs.map fun x => x.eval (k.gaps c B K)).sum := by
  suffices ∀ (y : Gaps) (f : ℝ → ℝ → ℝ), Represents k c y f → Represents k c (xs.foldl Gaps.add y)
      (fun B K => f B K + (xs.map fun x => x.eval (k.gaps c B K)).sum) by
    simpa using (this _ _ (represents_zero k c)).eval hc h
  clear h
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.forall_mem_cons] at hx
    obtain ⟨l, hl⟩ := hx.1
    intro y f hy
    simpa [add_assoc] using ih hx.2 _ _ (hy.add (represents_lead hc hl))

end Clocks
end TensorEngine.Core.Time
