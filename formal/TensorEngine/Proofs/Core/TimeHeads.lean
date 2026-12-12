/- Evaluation of gap functions and eventual definedness of a sum of accepted coefficients. -/
import TensorEngine.Proofs.Core.TimePoly

namespace TensorEngine.Core.Time

theorem Clocks.den_ne {k : Clocks} {c : ℝ × ℝ} (hc : k.Base c) {f : Gaps} {x : Option Lead}
    (h : k.lead f = .ok x) : Late fun B K => f.den.eval (k.gaps c B K) ≠ 0 := by
  have hh : ∃ d, k.polyLead f.den = .ok (some d) ∧ d.sign.exact := by
    cases x with
    | none => exact (lead_none h).1
    | some l =>
      obtain ⟨d,n,hd,_,e⟩ := lead_some h
      unfold Lead.div at e
      split at e
      · exact ⟨d, hd, by assumption⟩
      · contradiction
  obtain ⟨d, hd, he⟩ := hh
  obtain ⟨a, ha, hb⟩ := (polyLead_reads hc hd).lower he
  exact hb.mono fun B hB K hK e => abs_pos.mp ((mul_pos ha (d.order.val_pos hB hK)).trans_le e)

namespace Gaps

variable {x y : Gaps} {g : ℝ × ℝ}

@[simp] theorem eval_const (a : ℚ) (g : ℝ × ℝ) : (const a).eval g = a := by
  simp [eval, const, Poly.eval]

@[simp] theorem den_const (a : ℚ) (g : ℝ × ℝ) : (const a).den.eval g = 1 := by
  simp [const, Poly.eval]

theorem eval_mul (x y : Gaps) (g : ℝ × ℝ) : (x.mul y).eval g = x.eval g * y.eval g := by
  simp only [eval, mul, Poly.eval_mul, div_mul_div_comm]

theorem eval_pow (x : Gaps) (n : ℕ) (g : ℝ × ℝ) : (x.pow n).eval g = x.eval g ^ n := by
  induction n <;> simp_all [pow, eval_mul, pow_succ]

theorem den_pow (hx : x.den.eval g ≠ 0) (n : ℕ) : (x.pow n).den.eval g ≠ 0 := by
  induction n <;> simp_all [pow, mul, Poly.eval_mul]

theorem eval_complement (hx : x.den.eval g ≠ 0) : x.complement.eval g = 1 - x.eval g := by
  simp only [eval, complement, Poly.eval_add, Poly.eval_neg]
  rw [add_div, div_self hx, neg_div, sub_eq_add_neg]

theorem eval_div (x y : Gaps) (g : ℝ × ℝ) : (x.div y).eval g = x.eval g / y.eval g := by
  simp only [eval, div, Poly.eval_mul, div_eq_mul_inv, mul_inv_rev, inv_inv]
  ring

private theorem add_spec (hx : x.den.eval g ≠ 0) (hy : y.den.eval g ≠ 0) :
    (x.add y).den.eval g ≠ 0 ∧ (x.add y).eval g = x.eval g + y.eval g := by
  unfold add
  split
  · rename_i h
    simp [eval, Poly.eval_add, beq_iff_eq.mp h, hy, add_div]
  · simp only [eval, Poly.eval_add, Poly.eval_mul]
    refine ⟨mul_ne_zero hx hy, ?_⟩
    rw [div_add_div _ _ hx hy, mul_comm (y.num.eval _)]

theorem eval_sum {xs : List Gaps} (hx : ∀ x ∈ xs, x.den.eval g ≠ 0) :
    (xs.foldl Gaps.add (.const 0)).eval g = (xs.map fun x => x.eval g).sum := by
  suffices ∀ y : Gaps, y.den.eval g ≠ 0 →
      (xs.foldl Gaps.add y).eval g = y.eval g + (xs.map fun x => x.eval g).sum by
    simpa using this (.const 0) (by simp)
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.forall_mem_cons] at hx
    intro y hy
    rw [List.foldl_cons, ih hx.2 _ (add_spec hy hx.1).1, (add_spec hy hx.1).2]
    simp [add_assoc]

end Gaps

theorem late_all {α : Type} {xs : List α} {P : α → ℝ → ℝ → Prop} (h : ∀ x ∈ xs, Late (P x)) :
    Late fun B K => ∀ x ∈ xs, P x B K := by
  induction xs with
  | nil => exact Late.of_all fun _ _ _ _ => by simp
  | cons x xs ih =>
    rw [List.forall_mem_cons] at h
    exact (h.1.and (ih h.2)).mono fun _ _ _ _ e => List.forall_mem_cons.mpr e

end TensorEngine.Core.Time
