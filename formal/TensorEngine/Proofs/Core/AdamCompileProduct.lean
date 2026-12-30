/- A scalar product at the root of any evaluable valued DAG. The inputs
   and labels need not be numbered in any particular order. A dead
   subgraph may receive zero reverse seeds; it cannot change the result. -/
import TensorEngine.Core.AdamCompile
import TensorEngine.Proofs.Core.NetsorTermBwd

noncomputable section

namespace TensorEngine.Core.AdamCompile.Product

open Term Term.Valued
variable {t : Valued} (h : Product t) (env : Env ℝ) (dy : Tensor ℝ)

private abbrev Bank := Array (Tensor ℝ)
private def push (cs : Bank) (x : Nat × Tensor ℝ) := addAt cs x.1 x.2

private lemma noChange (cs : Bank) (xs : List (Nat × Tensor ℝ))
    (hz : ∀ x ∈ xs, ∀ c, x.2 c = 0) : xs.foldl push cs = cs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have he : push cs x = cs := by
      apply Array.ext (by simp [push, addAt])
      intro i hi hi'
      rw [Array.getElem_eq_getD (fun _ => 0), Array.getElem_eq_getD (fun _ => 0)]
      unfold push
      rw [addAt_getD]
      split
      · exact funext fun c => by simp [hz x List.mem_cons_self c]
      · rfl
    rw [List.foldl_cons, he]
    exact ih fun a ha => hz a (List.mem_cons_of_mem _ ha)

private def stepBack (t : Valued) (env : Env ℝ) (j : Nat) (cs : Bank) :=
  (t.send env (t.v env) j (cs.getD j fun _ => 0)).foldl push cs

private def labels (h : Product t) := [h.batch,h.pos,h.feature]

private lemma bounds : h.a < t.term.root ∧ h.b < t.term.root := by
  have he := (t.evaluable_node h.valid (t.evaluable_root h.valid)).2.1
  simp [h.root, Node.operands] at he
  exact he

private lemma distinct : h.a ≠ h.b := by
  intro eq
  have l := h.lhs
  rw [eq, h.rhs] at l
  have hu := (Node.input.inj l).1
  cases e : h.swap <;> simp [e] at hu

private lemma rootSend :
    t.send env (t.v env) t.term.root dy =
      [(h.a, fun c => dy c * env.input (!h.swap).toNat (h.labels.map c)),
       (h.b, fun c => dy c * env.input h.swap.toNat (h.labels.map c))] := by
  have ha := h.bounds.1.trans (t.evaluable_root h.valid)
  have hb := h.bounds.2.trans (t.evaluable_root h.valid)
  have xa : t.v env h.a = fun c => env.input h.swap.toNat (h.labels.map c) := by
    rw [t.v_fix h.valid env ha, step, h.lhs]; rfl
  have xb : t.v env h.b = fun c => env.input (!h.swap).toNat (h.labels.map c) := by
    rw [t.v_fix h.valid env hb, step, h.rhs]; rfl
  rw [Netsor.send_co_eq h.root (f := .mul) (by rfl)]
  have l : t.labelsOf h.a = h.labels := by rw [labelsOf, h.lhs]; rfl
  have r : t.labelsOf h.b = h.labels := by rw [labelsOf, h.rhs]; rfl
  simp [List.zipIdx, l, r, xa, xb, labels, Fn.partial]

private lemma sweep :
    let cs := t.cotangents env dy
    (cs.getD h.a (fun _ => 0) = fun c => dy c * env.input (!h.swap).toNat (h.labels.map c)) ∧
    (cs.getD h.b (fun _ => 0) = fun c => dy c * env.input h.swap.toNat (h.labels.map c)) := by
  let z : Tensor ℝ := fun _ => 0
  let seed : Bank := (Array.replicate t.term.nodes.size z).set! t.term.root dy
  let A := fun c => dy c * env.input (!h.swap).toNat (h.labels.map c)
  let B := fun c => dy c * env.input h.swap.toNat (h.labels.map c)
  let sent := addAt (addAt seed h.a A) h.b B
  have hr := t.evaluable_root h.valid
  have hs : seed.size = t.term.nodes.size := by simp [seed]
  have se (j : Nat) : seed.getD j z = if t.term.root = j then dy else z := by
    unfold seed
    rw [Netsor.getD_set! _ (by simpa using hr)]
    simp [Array.getElem?_replicate]
    split_ifs <;> rfl
  have first : stepBack t env t.term.root seed = sent := by
    change (t.send env (t.v env) t.term.root (seed.getD t.term.root z)).foldl push seed = sent
    rw [se, ite_eq_left rfl, h.rootSend]
    rfl
  have atRest (j : Nat) (hj : j < t.term.root) :
      sent.getD j z = if h.b = j then B else if h.a = j then A else z := by
    change (addAt (addAt seed h.a A) h.b B).getD j (fun _ => 0) = _
    rw [addAt_getD, addAt_getD, addAt_size, hs]
    have hn := hj.trans hr
    change (if _ then fun c => (if _ then fun u => seed.getD j z u + A u else seed.getD j z) c + B c
      else if _ then fun u => seed.getD j z u + A u else seed.getD j z) = _
    rw [se]
    by_cases he : h.b = j
    · subst j; simp [h.distinct, hn, hj.ne', z]
    · simp [he, hn, hj.ne', z]
  have rest : (List.range t.term.root).foldr (stepBack t env) sent = sent := by
    refine Term.foldr_range_inv (fun _ cs => cs = sent) _ _ _ rfl ?_
    rintro j hj _ rfl
    unfold stepBack
    apply noChange
    by_cases ha : h.a = j
    · subst j; simp [Valued.send, h.lhs]
    by_cases hb : h.b = j
    · subst j; simp [Valued.send, h.rhs]
    have hz : sent.getD j z = z := by simp [atRest j hj, ha, hb]
    exact Netsor.send_zero (t := t) env (t.v env) j (fun c => congrFun hz c)
  have eq : t.cotangents env dy = sent := by
    change (List.range t.term.nodes.size).foldr (stepBack t env) seed = _
    have ns : t.term.root + 1 = t.term.nodes.size := by
      have hv := h.valid
      simp only [evaluable, Bool.and_eq_true, beq_iff_eq] at hv
      exact hv.1.2
    rw [← ns, List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil, first, rest]
  rw [eq]
  change sent.getD h.a z = A ∧ sent.getD h.b z = B
  simp [atRest _ h.bounds.1, atRest _ h.bounds.2, h.distinct.symm]

def coord (u x k : ℕ) := Coord.put (fun _ => 0) h.labels [u,x,k]

lemma coordinates (u x k : ℕ) :
    h.coord u x k h.batch = u ∧ h.coord u x k h.pos = x ∧ h.coord u x k h.feature = k := by
  have nd := (t.evaluable_node h.valid (t.evaluable_root h.valid)).2.2
  simp [labelsOf, h.root, Node.labels] at nd
  simp [coord, labels, Coord.put, Coord.set, nd]

/-- The actual term evaluator, in either operand order. -/
theorem vjp (u x k : ℕ) (b : Bool) :
    t.vjpInput env dy b.toNat [u,x,k] =
      Ops.mulElem (dy (h.coord u x k)) (env.input (!b).toNat [u,x,k]) := by
  have eq : h.labels.map (h.coord u x k) = [u,x,k] := by
    simp [labels, (h.coordinates u x k).1, (h.coordinates u x k).2.1, (h.coordinates u x k).2.2]
  have ha := h.bounds.1.trans (t.evaluable_root h.valid)
  have hb := h.bounds.2.trans (t.evaluable_root h.valid)
  rcases show b = h.swap ∨ b = !h.swap by cases b <;> cases h.swap <;> simp with rfl | rfl
  · rw [t.vjpInput_eq h.valid env dy ha h.lhs, (h.sweep env dy).1]
    exact congrArg (fun vs => dy (h.coord u x k) * env.input (!h.swap).toNat vs) eq
  · rw [t.vjpInput_eq h.valid env dy hb h.rhs, (h.sweep env dy).2, Bool.not_not]
    exact congrArg (fun vs => dy (h.coord u x k) * env.input h.swap.toNat vs) eq

end TensorEngine.Core.AdamCompile.Product
