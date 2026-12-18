/- The accepted spine executes Ops.sinkhorn. Every step commutes with independent row and
   column permutations; identical slices therefore stay identical, including on leading
   axes (the same map on each matrix). Uniformity additionally forgets the leading index. -/
import TensorEngine.Core.Alternating
import TensorEngine.Proofs.HyperFeedback.Sinkhorn
import TensorEngine.Proofs.StreamMix

namespace TensorEngine.Core.Alternating

open Ops

private abbrev Mat (n : ℕ) := Fin n → Fin n → ℝ
variable {n : ℕ}

noncomputable def applyStep (e : ℝ) (x : Mat n) : Step → Mat n
  | .softmax => fun i => softmaxRow (x i)
  | .shift => fun i j => x i j + e
  | .rows => sinkhornRows e x
  | .cols => sinkhornCols e x

noncomputable def run (s : List Step) (e : ℝ) (x : Mat n) := s.foldl (applyStep e) x

private theorem executed (k : ℕ) (e : ℝ) (x : Mat n) :
    run (schedule k) e x = sinkhorn k e x := by
  suffices ∀ (r : ℕ) (y : Mat n), run (rounds r) e y = sinkhornRounds e r y from
    this (k - 1) (sinkhornCols e (sinkhornSoftmax e x))
  intro r
  induction r with
  | zero => exact fun _ => rfl
  | succ r ih => exact fun y => ih (sinkhornCols e (sinkhornRows e y))

def perm (p q : Equiv.Perm (Fin n)) (x : Mat n) : Mat n := fun i j => x (p i) (q j)

private theorem commutes (s : List Step) (e : ℝ) (p q : Equiv.Perm (Fin n)) (x : Mat n) :
    run s e (perm p q x) = perm p q (run s e x) := by
  induction s generalizing x with
  | nil => rfl
  | cons a s ih =>
    have step : applyStep e (perm p q x) a = perm p q (applyStep e x a) := by
      funext i j
      cases a with
      | shift => rfl
      | softmax =>
        simp only [perm, applyStep, HyperFeedback.softmaxRow_eq_exp_div]
        rw [Equiv.sum_comp q (fun k => Real.exp (x (p i) k))]
      | rows =>
        simp only [perm, applyStep, sinkhornRows_apply]
        rw [Equiv.sum_comp q (x (p i))]
      | cols =>
        simp only [perm, applyStep, sinkhornCols_apply]
        rw [Equiv.sum_comp p (fun k => x k (q j))]
    change run s e (applyStep e (perm p q x) a) = _
    rw [step]
    exact ih _

private theorem constantRatio (x : Fin n → ℝ) (same : ∀ i j, x i = x j) (i : Fin n)
    (pos : 0 < x i) : x i / ∑ j, x j = 1 / (n : ℝ) := by
  rw [Finset.sum_congr rfl (fun j _ => same j i)]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_comm (n : ℝ), ← div_div, div_self pos.ne']

private theorem flat (k : ℕ) (e : ℝ) (x : Mat n)
    (h : (∀ i j l, x i j = x i l) ∨ (∀ i l j, x i j = x l j) ∧ e = 0) :
    ∀ i j, sinkhorn k e x i j =
      sinkhornRounds e (k - 1) (sinkhornCols e (fun _ _ : Fin n => 1 / (n : ℝ) + e)) i j := by
  rcases h with hc | ⟨hr, rfl⟩
  · have eq : sinkhornSoftmax e x = fun _ _ => 1 / (n : ℝ) + e := by
      funext i j
      simp only [sinkhornSoftmax, HyperFeedback.softmaxRow_eq_exp_div]
      rw [constantRatio (fun l => Real.exp (x i l)) (fun l m => congrArg Real.exp (hc i l m)) j (Real.exp_pos _)]
    simp only [sinkhorn, eq, implies_true]
  · have eq : sinkhornCols 0 (sinkhornSoftmax 0 x) = sinkhornCols 0 (fun _ _ => 1 / (n : ℝ) + 0) := by
      funext i j
      have hn : (0 : ℝ) < n := by exact_mod_cast Nat.zero_lt_of_lt i.isLt
      simp only [sinkhornCols_apply, add_zero]
      rw [constantRatio (fun l => sinkhornSoftmax 0 x l j)
            (fun l m => by simp only [sinkhornSoftmax, show x l = x m from funext (hr l m)])
            i (sinkhornSoftmax_pos 0 le_rfl x i j),
          constantRatio (fun _ => 1 / (n : ℝ)) (fun _ _ => rfl) i (by positivity)]
    simp only [sinkhorn, eq, implies_true]

/-- Values at one leading index, broadcasting statistics across the reduced axis.
    Only the operations and shapes in the accepted program need a denotation. -/
noncomputable def push (x : Mat n) (e : ℝ) (stack : List (Mat n)) (node : Node) : List (Mat n) :=
  let get : ℕ → Mat n
    | 0 => fun _ _ => e
    | i + 1 => stack[i]?.getD 0
  let value : Mat n := match node.2 with
    | .input 0 => x
    | .stop a => get a
    | .co "sub" [a,b] => fun i j => get a i j - get b i j
    | .co "exp" [a] => fun i j => Scalar.exp (get a i j)
    | .co "add" [a,b] => fun i j => get a i j + get b i j
    | .co "div" [a,b] => fun i j => get a i j / get b i j
    | .red "max" 1 1 false a => fun i _ => maxFin n (get a i)
    | .red "sum" 1 1 false a => fun i _ => sumFin n (get a i)
    | .red "sum" 2 1 false a => fun _ j => sumFin n (fun k => get a k j)
    | _ => 0
  value :: stack

noncomputable def eval (nodes : List Node) (e : ℝ) (x : Mat n) :=
  (nodes.foldl (push x e) []).headD 0

private theorem program_eval (k : ℕ) (e : ℝ) (x : Mat n) :
    eval (program k) e x = run (schedule k) e x := by
  suffices ∀ (s : List Step) (y : Mat n) (stack : List (Mat n)),
      ((s.flatMap lower).foldl (push x e) (y :: stack)).headD 0 = run s e y from
    this (schedule k) x []
  intro s
  induction s with
  | nil => exact fun _ _ => rfl
  | cons a s ih =>
    intro y stack
    rw [List.flatMap_cons, List.foldl_append]
    have step : ∃ rest, (lower a).foldl (push x e) (y :: stack) = applyStep e y a :: rest := by
      cases a <;> exact ⟨_, rfl⟩
    obtain ⟨rest, h⟩ := step
    rw [h, ih]
    rfl

/-- At every transferred epsilon (a positive multiple of the base), including at zero.
    The uniform result is independent of the logits and of the choice of entry. -/
theorem check_sound {s : List Node} {k : ℕ} {base : ℚ} {rows cols : Bool} {f : Facts}
    (ok : check s k base rows cols = some f) (t : ℝ) (ht : 0 < t) (x : Mat n) :
    let e := (base : ℝ) * t
    0 < k ∧ s = program k ∧ eval s e x = sinkhorn k e x ∧
    (∀ i j, 0 < eval s e x i j) ∧
    (f.fixed → e = 0 ∧ ∀ j, ∑ i, eval s e x i j = 1) ∧
    (!f.fixed → 0 < e) ∧
    (∀ p q, eval s e (perm p q x) = perm p q (eval s e x)) ∧
    ((∀ i l j, x i j = x l j) → ∀ i l j, eval s e x i j = eval s e x l j) ∧
    ((∀ i j l, x i j = x i l) → ∀ i j l, eval s e x i j = eval s e x i l) ∧
    (f.uniform → (rows → ∀ i l j, x i j = x l j) → (cols → ∀ i j l, x i j = x i l) →
      ∀ i j a b, eval s e x i j = sinkhorn k e (0 : Mat n) a b) := by
  simp [check] at ok
  obtain ⟨⟨hk, hb, rfl⟩, rfl⟩ := ok
  let e := (base : ℝ) * t
  have he : 0 ≤ e := mul_nonneg (by exact_mod_cast hb) ht.le
  have zero (h : decide (base = 0) = true) : e = 0 := by simp [e, of_decide_eq_true h]
  obtain ⟨pos, _, fixed⟩ := sinkhorn_exec_defect e he k x
  simp only [program_eval]
  refine ⟨hk, trivial, executed .., ?_, ?_, ?_, fun p q => commutes .., ?_, ?_, ?_⟩
  · rwa [executed]
  · intro h
    rw [executed]
    exact ⟨zero h, fixed (zero h)⟩
  · intro positive
    have ne : base ≠ 0 := by simpa using positive
    exact mul_pos (by exact_mod_cast lt_of_le_of_ne hb (Ne.symm ne)) ht
  · intro same i l j
    have eq := commutes (schedule k) e (Equiv.swap i l) 1 x
    rw [show perm (Equiv.swap i l) 1 x = x from funext fun _ => funext fun _ => same _ _ _] at eq
    simpa [perm] using congrFun (congrFun eq i) j
  · intro same i j l
    have eq := commutes (schedule k) e 1 (Equiv.swap j l) x
    rw [show perm 1 (Equiv.swap j l) x = x from funext fun _ => funext fun _ => same _ _ _] at eq
    simpa [perm] using congrFun (congrFun eq i) j
  · intro uniform hr hc i j a b
    have eq := commutes (schedule k) e (Equiv.swap i a) (Equiv.swap j b) (0 : Mat n)
    rw [show perm (Equiv.swap i a) (Equiv.swap j b) (0 : Mat n) = 0 from rfl, executed] at eq
    have entry := congrFun (congrFun eq i) j
    simp only [perm, Equiv.swap_apply_left] at entry
    rw [executed, ← entry]
    have h := flat k e (0 : Mat n) (.inl (fun _ _ _ => rfl)) i j
    apply Eq.trans _ h.symm
    apply flat
    rcases Bool.or_eq_true_iff.mp uniform with h | h
    · exact .inl (hc h)
    · exact .inr ⟨hr (Bool.and_eq_true_iff.mp h).1, zero (Bool.and_eq_true_iff.mp h).2⟩

end TensorEngine.Core.Alternating

#print axioms TensorEngine.Core.Alternating.check_sound
