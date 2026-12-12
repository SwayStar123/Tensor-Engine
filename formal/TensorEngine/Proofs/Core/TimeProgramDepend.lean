/- A first-gap witness is symbolic dependence of a live head or coalesced tail.
   It need not survive restricting the two gaps to a single path. -/
import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.Algebra.Polynomial.Roots
import TensorEngine.Proofs.Core.TimeFilter
import TensorEngine.Core.TimeProgram

namespace TensorEngine.Core.Time.Program

open Polynomial

private noncomputable def line (p : Poly) (y : ℝ) : ℝ[X] :=
  (p.map fun t => C ((t.2 : ℝ) * y ^ t.1.2) * X ^ t.1.1).sum

private noncomputable def column (p : Poly) (i : ℕ) : ℝ[X] :=
  (p.map fun t => if t.1.1 = i then C (t.2 : ℝ) * X ^ t.1.2 else 0).sum

private theorem line_eval (p : Poly) (x y : ℝ) : (line p y).eval x = p.eval (x,y) := by
  induction p <;> simp_all [line, Poly.eval, mul_right_comm]

private theorem column_eval (p : Poly) (i : ℕ) (y : ℝ) : (column p i).eval y = (line p y).coeff i := by
  induction p with
  | nil => simp [column,line]
  | cons a p ih =>
    simp only [column,line,List.map_cons,List.sum_cons,eval_add,coeff_add,coeff_C_mul_X_pow] at ih ⊢
    by_cases h : a.1.1 = i <;> simp [h,ih]
    grind

private theorem column_coeff (p : Poly) (k : ℕ × ℕ) :
    (column p k.1).coeff k.2 = (((p.filter (·.1 == k)).map (·.2)).sum : ℚ) := by
  induction p with
  | nil => simp [column]
  | cons a p ih =>
    simp only [column] at ih ⊢
    rw [List.filter_cons,List.map_cons,List.sum_cons,coeff_add,ih]
    simp only [beq_iff_eq,Prod.ext_iff]
    split_ifs <;> simp <;> grind

private theorem on_interval {p q : ℝ[X]} (h : ∀ x ∈ Set.Ioo (0:ℝ) 1, p.eval x = q.eval x) : p = q :=
  p.eq_of_infinite_eval_eq q ((Set.Ioo_infinite zero_lt_one).mono h)

private theorem vanishes {p : Poly} :
    p.normal = [] ↔ ∀ x y, x ∈ Set.Ioo (0:ℝ) 1 → y ∈ Set.Ioo (0:ℝ) 1 → p.eval (x,y) = 0 := by
  constructor
  · intro h x y _ _
    rw [← Poly.eval_normal,h]
    rfl
  · intro h
    have hz (y : ℝ) (hy : y ∈ Set.Ioo (0:ℝ) 1) : line p y = 0 :=
      on_interval fun x hx => by rw [line_eval, h x y hx hy, eval_zero]
    have hc (i : ℕ) : column p i = 0 :=
      on_interval fun y hy => by rw [column_eval, hz y hy, coeff_zero, eval_zero]
    rw [Poly.normal,List.filterMap_eq_nil_iff]
    intro k _
    have he := column_coeff p k
    rw [hc,coeff_zero] at he
    simp [show ((p.filter (·.1 == k)).map (·.2)).sum = 0 by exact_mod_cast he.symm]

private def diff (p : Poly) : Poly :=
  p.filterMap fun ((a,b),q) => if a == 0 then none else some ((a - 1,b),q*a)

private theorem diff_line (p : Poly) (y : ℝ) : line (diff p) y = derivative (line p y) := by
  induction p with
  | nil => simp [diff,line]
  | cons a p ih =>
    rcases a with ⟨⟨i,j⟩,q⟩
    simp only [diff,line,beq_iff_eq] at ih ⊢
    cases i <;> simp only [List.filterMap_cons,List.map_cons,List.sum_cons,map_add,derivative_C_mul_X_pow,
      Nat.succ_ne_zero, ite_true, ite_false, ih] <;> simp [mul_right_comm]

/-- At two interior points differing only in the first coordinate, both values exist and differ. -/
def Depends (f : Gaps) : Prop :=
  ∃ x ∈ Set.Ioo (0:ℝ) 1, ∃ z ∈ Set.Ioo (0:ℝ) 1, ∃ y ∈ Set.Ioo (0:ℝ) 1,
    f.den.eval (x,y) ≠ 0 ∧ f.den.eval (z,y) ≠ 0 ∧ f.eval (x,y) ≠ f.eval (z,y)

private theorem derivative_zero {p q : ℝ[X]}
    (h : ∀ x ∈ Set.Ioo (0:ℝ) 1, ∀ z ∈ Set.Ioo (0:ℝ) 1, q.eval x ≠ 0 → q.eval z ≠ 0 →
      p.eval x / q.eval x = p.eval z / q.eval z) :
    derivative p * q - p * derivative q = 0 := by
  by_cases hq : q = 0
  · simp [hq]
  obtain ⟨x,hx,hne⟩ : ∃ x ∈ Set.Ioo (0:ℝ) 1, q.eval x ≠ 0 := by
    by_contra! hz
    exact hq (on_interval fun x hx => by rw [hz x hx, eval_zero])
  have he : p * q = C (p.eval x / q.eval x) * q * q := by
    apply on_interval
    intro z hz
    simp only [eval_mul,eval_C]
    by_cases he : q.eval z = 0
    · simp [he]
    rw [h x hx z hz hne he, div_mul_cancel₀ _ he]
  rw [mul_right_cancel₀ hq he, derivative_C_mul]
  ring

theorem varies_depends {f : Gaps} (h : varies f) : Depends f := by
  by_contra hn
  rw [varies,Bool.not_eq_true'] at h
  apply Bool.false_ne_true
  rw [← h]
  apply List.isEmpty_iff.mpr
  unfold Poly.add
  apply vanishes.mpr
  intro x y _ hy
  have he : derivative (line f.num y) * line f.den y - line f.num y * derivative (line f.den y) = 0 := by
    apply derivative_zero
    intro u hu v hv
    simp only [line_eval]
    exact fun a b => by_contra fun hne => hn ⟨u,hu,v,hv,y,hy,a,b,hne⟩
  have hh := congrArg (Polynomial.eval x) he
  simp only [← diff_line, eval_sub, eval_mul, eval_zero, line_eval] at hh
  change Poly.eval (((diff f.num).mul f.den) ++ (f.num.mul (diff f.den)).neg) (x,y) = 0
  rw [← Poly.eval_normal, ← Poly.add, Poly.eval_add, Poly.eval_neg, Poly.eval_mul, Poly.eval_mul, ← sub_eq_add_neg]
  exact hh

def sameRatio (r s : Gaps) : Prop :=
  ∀ x y, x ∈ Set.Ioo (0:ℝ) 1 → y ∈ Set.Ioo (0:ℝ) 1 →
    r.num.eval (x,y) * s.den.eval (x,y) = s.num.eval (x,y) * r.den.eval (x,y)

def combined (f : Filter) (r : Gaps) : Gaps :=
  let same := f.tails.filter fun (_, s) => ((r.num.mul s.den).add (s.num.mul r.den).neg).isEmpty
  same.foldl (fun x p => x.add p.1) (Gaps.const 0)

noncomputable def tied (f : Filter) (r : Gaps) : List Filter.Raw :=
  open Classical in f.tails.filter fun x => decide (sameRatio r x.2)

private theorem combined_eval {g : ℝ × ℝ} {f : Filter} (r : Gaps) (h : ∀ t ∈ f.tails, t.1.den.eval g ≠ 0) :
    (combined f r).eval g = ((tied f r).map fun x => x.1.eval g).sum := by
  classical
  have eq (s : Gaps) :
      ((r.num.mul s.den).add (s.num.mul r.den).neg).isEmpty = decide (sameRatio r s) := by
    apply Bool.eq_iff_iff.mpr
    rw [List.isEmpty_iff,decide_eq_true_eq,Poly.add,vanishes]
    unfold sameRatio
    refine forall_congr' fun x => forall_congr' fun y => ?_
    rw [← Poly.eval_normal, ← Poly.add, Poly.eval_add, Poly.eval_neg, Poly.eval_mul, Poly.eval_mul,
      ← sub_eq_add_neg, sub_eq_zero]
  have hxs : ∀ x ∈ (tied f r).map Prod.fst, x.den.eval g ≠ 0 := by
    intro x hx
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hx
    exact h t (List.mem_filter.mp ht).1
  simpa only [combined, eq, tied, List.foldl_map, List.map_map,Function.comp_def] using Gaps.eval_sum hxs

def Live (c : Clocks) (b : ℝ × ℝ) (x : Gaps) := Late fun B K => x.eval (c.gaps b B K) ≠ 0

def UsesFirst (c : Clocks) (b : ℝ × ℝ) (f : Filter) : Prop :=
  (∃ h ∈ f.heads, Live c b h ∧ Depends h) ∨ ∃ t ∈ f.tails,
    Live c b t.2 ∧ Live c b (combined f t.2) ∧ (Depends (combined f t.2) ∨ Depends t.2) ∧
    Late fun B K => (combined f t.2).eval (c.gaps b B K) =
      ((tied f t.2).map fun y => y.1.eval (c.gaps b B K)).sum

private theorem live_of_exact {c : Clocks} {b : ℝ × ℝ} (hb : c.Base b) {x : Gaps}
    (h : (c.lead x).toOption.join.any (·.sign.exact)) : Live c b x := by
  cases he : c.lead x with
  | error => simp [he,Except.toOption] at h
  | ok o =>
    cases o with
    | none => simp [he,Except.toOption] at h
    | some l =>
      simp [he,Except.toOption] at h
      obtain ⟨a,ha,hl⟩ := (Clocks.lead_reads hb he).lower h
      exact hl.mono fun B hB K hK e => abs_pos.mp ((mul_pos ha (l.order.val_pos hB hK)).trans_le e)

theorem follows_live {c : Clocks} {b : ℝ × ℝ} {f : Filter} {p} (hb : c.Base b)
    (hr : Filter.report c f = .ok p) (h : follows c f) : UsesFirst c b f := by
  simp only [follows,Bool.or_eq_true,List.any_eq_true,Bool.and_eq_true] at h
  rcases h with ⟨a,ha,hx,hv⟩ | ⟨t,ht,⟨h1,h2⟩,hd⟩
  · exact Or.inl ⟨a,ha,live_of_exact hb hx,varies_depends hv⟩
  refine Or.inr ⟨t, ht,live_of_exact hb h1,live_of_exact hb h2,
    hd.imp varies_depends varies_depends,?_⟩
  exact (Filter.report_defined hb hr).mono fun _ _ _ _ e => combined_eval _ fun t ht => (e.2 t ht).1

end TensorEngine.Core.Time.Program
