import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.Induction
import Mathlib.Tactic.Ring
import TensorEngine.Core.SlotPolynomial

/- At an output coordinate of an arithmetic DAG each broadcast port denotes the
   corresponding entry. A coefficient is considered after collection, never per
   path. Gate incidence is in the formal polynomial of these independent ports. -/
namespace TensorEngine.Core.Slots.Poly
open Scalar

variable (x : Nat → ℝ)
noncomputable def mon (z : Term) := (z.2 : ℝ) * (z.1.map x).prod
noncomputable def eval (f : Form) := (f.map (mon x)).sum

lemma insert_eval (z : Term) (f : Form) : eval x (insert z f) = mon x z + eval x f := by
  induction f with
  | nil => simp [eval, insert]
  | cons y ys ih =>
    rw [insert]
    split
    · rename_i h
      simp [eval, mon, beq_iff_eq.mp h, add_mul, add_assoc]
    · simp [eval] at ih ⊢
      rw [ih, add_left_comm]

lemma collect_eval (f : Form) : eval x (collect f) = eval x f := by
  have dropZero (l : Form) : eval x (l.filter (·.2 != 0)) = eval x l := by
    induction l with
    | nil => rfl
    | cons h t ih =>
      by_cases he : h.2 = 0 <;> simp [eval, mon, he] at ih ⊢ <;> assumption
  unfold collect
  rw [dropZero]
  induction f with
  | nil => rfl
  | cons h t ih => rw [List.foldr_cons, insert_eval, ih]; simp [eval]

lemma times_eval (f g : Form) : eval x (times f g) = eval x f * eval x g := by
  have h (u v : Term) : mon x ((u.1 ++ v.1).mergeSort, u.2 * v.2) = mon x u * mon x v := by
    have e := ((List.mergeSort_perm (u.1 ++ v.1) (fun a b => decide (a ≤ b))).map x).prod_eq
    simp [mon, e]
    ac_rfl
  have aux (u : Term) : eval x (g.map fun v => ((u.1 ++ v.1).mergeSort, u.2*v.2)) = mon x u * eval x g := by
    induction g with
    | nil => simp [eval]
    | cons v vs ih =>
      simp only [eval, List.map_cons, List.sum_cons, mul_add] at ih ⊢
      rw [h, ih]
  induction f with
  | nil => simp [eval, times]
  | cons u us ih =>
    have app (a b : Form) : eval x (a ++ b) = eval x a + eval x b := by simp [eval]
    rw [times, List.flatMap_cons, app, aux, ← times, ih, ← add_mul]
    simp [eval]

noncomputable def value (read : Nat → ℝ) (n : Node) : ℝ :=
  let u := read (n.args.getD 0 0)
  let v := read (n.args.getD 1 0)
  match n.op with
  | .input i _ | .param i _ => x i
  | .const c => c
  | .co "add" => u + v
  | .co "sub" => u - v
  | .co "neg" => -u
  | .co "mul" | .sharedMul => u * v
  | .co "sq" => u * u
  | _ => u

lemma neg_eval (f : Form) : eval x (f.map fun z => (z.1,-z.2)) = -eval x f := by
  induction f with
  | nil => simp [eval]
  | cons u us ih => simp [eval, mon] at ih ⊢; rw [ih, add_comm]

lemma compute_eval (r : Nat → Form) (n : Node) :
    eval x (compute r n) = value x (eval x ∘ r) n := by
  have app (a b : Form) : eval x (a ++ b) = eval x a + eval x b := by simp [eval]
  simp only [compute, value, Function.comp_apply]
  split <;> simp_all [neg_eval, times_eval, sub_eq_add_neg] <;> simp [eval, mon]

noncomputable def values (ns : List Node) :=
  ns.foldl (fun (st : Array ℝ) n => st.push (value x (fun i => st[i]?.getD 0) n)) #[]

theorem forms_eval {ns st} (h : forms ns = some st) : st.map (eval x) = values x ns := by
  induction ns using List.reverseRecOn generalizing st with
  | nil => cases h; simp [values]
  | append_singleton pre n ih =>
    simp only [forms, List.foldlM_append, List.foldlM_cons, List.foldlM_nil] at h
    cases he : pre.foldlM push #[] with
    | none => simp [he] at h
    | some s =>
      simp [he, push, guard, Option.bind_eq_some_iff] at h
      obtain ⟨_,_,_,rfl⟩ := h
      have read (i : Nat) : ((s.map (eval x))[i]?).getD 0 = eval x (s[i]?.getD []) := by
        simp only [Array.getElem?_map]
        cases s[i]? <;> simp [eval]
      rw [Array.map_push, collect_eval, compute_eval]
      have hv := ih he
      simp only [values, List.foldl_append, List.foldl_cons, List.foldl_nil] at hv ⊢
      rw [← hv]
      simp only [Function.comp_def, read]

theorem output_sound {p f} (h : output p = some f) :
    (values x p.nodes).back? = some (eval x f) := by
  obtain ⟨st,hs,hf⟩ := Option.bind_eq_some_iff.mp h
  rw [← forms_eval x hs]
  simp [Array.back?_eq_getElem?] at hf ⊢
  simp [hf]

theorem pairs_iff {p : Program} {f i j} :
    (i,j) ∈ pairs f p.arity ↔
      i < p.arity ∧ j < p.arity ∧ i ≠ j ∧ (∀ z ∈ f, z.1.count i ≤ 1) ∧
      ∃ z ∈ f, i ∈ z.1 ∧ j ∈ z.1 ∧ z.2 ≠ 0 := by
  simp [pairs, mixed, affine, and_assoc, and_left_comm, and_comm]

theorem gates_iff {f i n} :
    i ∈ gates f n ↔ i < n ∧ ∃ z ∈ f, i ∈ z.1 ∧ n ∈ z.1 ∧ z.2 ≠ 0 := by
  simp [gates, mixed, and_assoc]

lemma insert_keys (u : Term) (f : Form) (k : Power) :
    k ∈ (insert u f).map Prod.fst ↔ k = u.1 ∨ k ∈ f.map Prod.fst := by
  induction f with
  | nil => simp [insert]
  | cons v vs ih =>
    rw [insert]
    split
    · rename_i h
      simp [beq_iff_eq.mp h]
    · simp only [List.map_cons, List.mem_cons, ih]
      rw [or_left_comm]

lemma collect_distinct (f : Form) : ((collect f).map Prod.fst).Nodup := by
  have aux (l : Form) : ((l.foldr insert []).map Prod.fst).Nodup := by
    induction l with
    | nil => simp
    | cons h t ih =>
      rw [List.foldr_cons]
      generalize t.foldr insert [] = u at *
      induction u with
      | nil => simp [insert]
      | cons v vs hv =>
        simp only [List.map_cons, List.nodup_cons] at ih
        rw [insert]
        split
        · rename_i e
          simpa [beq_iff_eq.mp e] using ih
        · simp only [List.map_cons, List.nodup_cons, insert_keys]
          rename_i e
          exact ⟨not_or.mpr ⟨Ne.symm (by simpa using e), ih.1⟩, hv ih.2⟩
  exact (aux f).sublist ((List.filter_sublist).map _)

lemma affineMon (i : Nat) (m : Power) (h : m.count i ≤ 1) :
    ∃ a b : ℝ, ∀ t : ℝ, (m.map (fun j => if j = i then t else x j)).prod = a + t*b := by
  induction m with
  | nil => exact ⟨1,0,fun _ => by simp⟩
  | cons j js ih =>
    by_cases hj : j = i
    · subst j
      have free : i ∉ js := by simpa [List.count_cons, List.count_eq_zero] using h
      refine ⟨0, (js.map x).prod, fun t => ?_⟩
      have eq : js.map (fun k => if k = i then t else x k) = js.map x := by
        apply List.map_congr_left
        intro k hk
        exact ite_eq_right (by rintro rfl; contradiction)
      simp [eq]
    · obtain ⟨a,b,e⟩ := ih (by simpa [List.count_cons, hj] using h)
      refine ⟨x j*a, x j*b, fun t => ?_⟩
      simp only [List.map_cons, List.prod_cons, ite_eq_right hj, e]
      ring

theorem affine_value {p f i j} (hf : output p = some f) (pair : (i,j) ∈ pairs f p.arity) :
    ∃ a b : ℝ, ∀ t : ℝ, (values (fun k => if k = i then t else x k) p.nodes).back? = some (a+t*b) := by
  have ok := ((pairs_iff (p := p)).mp pair).2.2.2.1
  simp only [output_sound _ hf, Option.some.injEq]
  clear pair hf
  induction f with
  | nil => exact ⟨0,0, fun _ => by simp [eval]⟩
  | cons z zs ih =>
    obtain ⟨a,b,e⟩ := affineMon x i z.1 (ok z (by simp))
    obtain ⟨c,d,u⟩ := ih (fun y hy => ok y (by simp [hy]))
    refine ⟨z.2*a+c,z.2*b+d,fun t => ?_⟩
    rw [show ∀ x, eval x (z :: zs) = mon x z + eval x zs from fun _ => by simp [eval], u]
    unfold mon
    rw [e]
    ring

lemma testAt_real (f : Form) (v : Nat → Rat) :
    (testAt f v : ℝ) = eval (fun k => (v k : ℝ)) f := by
  have prod (m : Power) : ((m.map v).prod : ℝ) = (m.map fun k => (v k : ℝ)).prod := by
    induction m with
    | nil => simp
    | cons h t ih => simp [ih]
  induction f with
  | nil => simp [testAt, eval]
  | cons h t ih => simp [testAt, eval, mon, prod] at ih ⊢; exact ih

theorem moves_sound {p f i j} (out : output p = some f) (h : witnessed f p.arity = true)
    (reported : (i,j) ∈ pairs f p.arity ∨ (i ∈ gates f p.arity ∧ j = p.arity)) :
    ∃ s : Rat, ∃ y : Bool → Bool → ℝ,
      (∀ a b, (values (fun k => (corner i j s a b k : ℝ)) p.nodes).back? = some (y a b)) ∧
      y true true - y false true ≠ y true false - y false false := by
  unfold witnessed at h
  obtain ⟨hg,hp⟩ := Bool.and_eq_true_iff.mp h
  have moving : moves f i j = true := by
    rcases reported with pair | ⟨gate,rfl⟩
    · have hpair := List.all_eq_true.mp hp (i,j) pair
      exact hpair
    · exact List.all_eq_true.mp hg i gate
  unfold moves at moving
  obtain ⟨s,_,ne⟩ := List.any_eq_true.mp moving
  refine ⟨s, fun a b => (testAt f (corner i j s a b) : ℝ), ?_, ?_⟩
  · intro a b
    dsimp only
    rw [testAt_real, output_sound _ out]
  · have nz := bne_iff_ne.mp ne
    dsimp only at nz ⊢
    exact_mod_cast nz

end TensorEngine.Core.Slots.Poly
#print axioms TensorEngine.Core.Slots.Poly.output_sound
#print axioms TensorEngine.Core.Slots.Poly.pairs_iff
#print axioms TensorEngine.Core.Slots.Poly.gates_iff
#print axioms TensorEngine.Core.Slots.Poly.affine_value
#print axioms TensorEngine.Core.Slots.Poly.collect_distinct
#print axioms TensorEngine.Core.Slots.Poly.moves_sound
