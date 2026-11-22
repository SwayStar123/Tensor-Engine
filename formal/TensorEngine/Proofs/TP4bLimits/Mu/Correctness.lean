import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Outer.Embed
import TensorEngine.Proofs.TP4bLimits.Mu.Training

noncomputable section

namespace TensorEngine.Programs.Mu

variable {M V S B n : ℕ}

def PairKernel.entry (p : PairKernel (Row M V S)) (w : Weights M V S n) (i j : Fin n) : ℝ :=
  p.value (fun k => (p.rows k).eval w i) (fun k => (p.rows k).eval w j)

def Represents (A : Fields M V S) (w₀ w : Weights M V S n) : Prop :=
  (∀ m i j, w.matrix m i j = w₀.matrix m i j + (A.matrix m).entry w₀ i j / n) ∧
  (∀ v i, (A.vector v).eval w₀ i = w.vector v i) ∧
  (∀ s i, (A.scalar s).eval w₀ i = w.scalar s)

def GradientRep (g : Fields M V S) (w₀ h : Weights M V S n) : Prop :=
  (∀ m i j, (g.matrix m).entry w₀ i j = h.matrix m i j) ∧
  (∀ v i, (g.vector v).eval w₀ i = h.vector v i) ∧
  (∀ s i, (g.scalar s).eval w₀ i = h.scalar s)

/-- Both executable orientations sum over the operand's row index. -/
private theorem eval_mul_sum (m : Fin M) (tr : Bool) (e : Row M V S)
    (w : Weights M V S n) (i : Fin n) :
    (.mul m tr e : Row M V S).eval w i =
      ∑ j, (if tr then w.matrix m j i else w.matrix m i j) * e.eval w j := by
  cases tr with
  | false => simp only [Row.eval, Bool.false_eq_true, if_false, Ops.linear_apply, mul_one]
  | true =>
    simp only [Row.eval, if_true, Ops.linearT_apply, mul_one]
    exact Finset.sum_congr rfl fun j _ => mul_comm (e.eval w j) (w.matrix m j i)

/-- An order-zero kernel reads only the anchor row. -/
private theorem eval_point {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row M V S)
    (w : Weights M V S n) (i : Fin n) :
    (Row.point f es).eval w i = f (fun j => (es j).eval w i) := by
  simp only [Row.point, Row.eval, Fin.cases_zero, Fintype.sum_unique, pow_zero, div_one]

/-- The correction averages over the operand index in either orientation. -/
private theorem eval_applyTo (p : PairKernel (Row M V S)) (tr : Bool) (e : Row M V S)
    (w : Weights M V S n) (i : Fin n) :
    (p.applyTo tr e).eval w i =
      (∑ j, (if tr then p.entry w j i else p.entry w i j) * e.eval w j) / (n : ℝ) := by
  have hinner (b : Fin 1 → Fin n) : Fin.cases i b (1 : Fin 2) = b 0 :=
    Fin.cases_succ (zero := i) (succ := b) (0 : Fin 1)
  simp only [PairKernel.applyTo, Row.eval, Fin.cases_zero, hinner, Fin.snoc_castSucc,
    Fin.snoc_last, pow_one, PairKernel.entry]
  exact congrArg (fun x : ℝ => x / (n : ℝ)) (Outer.sum_fin_one rfl (fun j : Fin n =>
    (if tr then p.entry w j i else p.entry w i j) * e.eval w j))

/-- Algebraic substitution of the learned matrix and its transpose [TP4b:1310-1311]. -/
theorem subst_eval {A : Fields M V S} {w₀ w : Weights M V S n} (h : Represents A w₀ w)
    (e : Row M V S) (i : Fin n) : (A.subst e).eval w₀ i = e.eval w i := by
  revert i
  induction e with
  | vector v => simpa only [Fields.subst, Row.eval] using h.2.1 v
  | scalar s => simpa only [Fields.subst, Row.eval] using h.2.2 s
  | mul m tr e ih =>
    intro i
    rw [Fields.subst, Fields.matVec, Row.plusScaled, eval_point]
    change (Row.mul m tr (A.subst e)).eval w₀ i +
      1 * ((A.matrix m).applyTo tr (A.subst e)).eval w₀ i = (Row.mul m tr e).eval w i
    simp only [one_mul, eval_mul_sum, eval_applyTo, Finset.sum_div, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rw [ih j]
    cases tr with
    | false =>
      simp only [Bool.false_eq_true, if_false]
      rw [h.1 m i j, add_mul, div_mul_eq_mul_div₀]
    | true =>
      simp only [if_true]
      rw [h.1 m j i, add_mul, div_mul_eq_mul_div₀]
  | @outer r k f es ih =>
    intro i
    simp only [Fields.subst, Row.eval]
    apply congrArg (fun x : ℝ => x / (n : ℝ) ^ r)
    apply Finset.sum_congr rfl
    intro b _
    exact congrArg f (funext fun a => funext fun j => ih j (Fin.cases i b a))

def PullCorrect (e : Row M V S) : Prop :=
  ∀ {n : ℕ}, 0 < n → ∀ (w₀ w : Weights M V S n) (A : Fields M V S), Represents A w₀ w →
    ∀ bar : Row M V S, GradientRep (pull A e bar) w₀ (coordinateGradient
      (fun v => (∑ i, bar.eval w₀ i * e.eval v i) / n) w)

/-- A broadcast average ignores the anchor. -/
private theorem eval_avg (e : Row M V S) (w : Weights M V S n) (i : Fin n) :
    e.avg.eval w i = (∑ j, e.eval w j) / (n : ℝ) := by
  have hinner (b : Fin 1 → Fin n) : Fin.cases i b (1 : Fin 2) = b 0 :=
    Fin.cases_succ (zero := i) (succ := b) (0 : Fin 1)
  simp only [Row.avg, Row.eval, hinner, pow_one]
  exact congrArg (fun x : ℝ => x / (n : ℝ)) (Outer.sum_fin_one rfl (e.eval w))

/-- Only the bumped rows contribute to the derivative of a held-cotangent mean. -/
private theorem hasDerivAt_weighted_bump (bar x : Fin n → ℝ) (p : Fin n → Prop)
    [DecidablePred p] :
    HasDerivAt (fun t : ℝ => (∑ l, bar l * (x l + (if p l then t else 0))) / (n : ℝ))
      ((∑ l, if p l then bar l else 0) / (n : ℝ)) 0 := by
  have hterm (l : Fin n) :
      HasDerivAt (fun t : ℝ => bar l * (x l + (if p l then t else 0)))
        (if p l then bar l else 0) 0 := by
    by_cases hl : p l
    · simpa only [if_pos hl, zero_add, mul_one] using
        (((hasDerivAt_const (0 : ℝ) (x l)).add (hasDerivAt_id (0 : ℝ))).const_mul (bar l))
    · simpa only [if_neg hl] using (hasDerivAt_const (0 : ℝ) (bar l * (x l + 0)))
  exact (HasDerivAt.fun_sum (u := Finset.univ) fun l _ => hterm l).div_const (n : ℝ)

/-- Differentiate the held cotangent against an initial parameter [TP4b:1908-1955]. -/
theorem pull_inputs : (∀ v, PullCorrect (.vector v : Row M V S)) ∧
    (∀ s, PullCorrect (.scalar s : Row M V S)) := by
  constructor
  · intro v n hn w₀ w A _ bar
    have hn₀ : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    refine ⟨?_, ?_, ?_⟩
    · intro m i j
      simp only [pull, Fields.zero, PairKernel.entry, PairKernel.zero, coordinateGradient,
        Row.eval, deriv_const, mul_zero]
    · intro j i
      change (if j = v then bar else Row.const 0).eval w₀ i =
        (n : ℝ) * deriv (fun t : ℝ => (∑ l : Fin n,
          bar.eval w₀ l * (w.vector v l + (if (v, l) = (j, i) then t else 0))) / (n : ℝ)) 0
      have hd := hasDerivAt_weighted_bump (bar.eval w₀) (w.vector v) (fun l => (v, l) = (j, i))
      rw [hd.deriv, mul_div_cancel₀ _ hn₀]
      by_cases hv : j = v
      · subst j
        have hpair (l : Fin n) : ((v, l) = (v, i)) ↔ l = i :=
          ⟨fun e => congrArg Prod.snd e, fun e => congrArg (fun k : Fin n => (v, k)) e⟩
        simp only [if_pos rfl, hpair, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      · have hp (l : Fin n) : (v, l) ≠ (j, i) := fun e => hv (congrArg Prod.fst e).symm
        simp only [hv, hp, if_false, Row.const, eval_point, Finset.sum_const_zero]
    · intro j i
      simp only [pull, Fields.zero, Row.const, eval_point, coordinateGradient, Row.eval,
        deriv_const]
  · intro s n _ w₀ w A _ bar
    refine ⟨?_, ?_, ?_⟩
    · intro m i j
      simp only [pull, Fields.zero, PairKernel.entry, PairKernel.zero, coordinateGradient,
        Row.eval, deriv_const, mul_zero]
    · intro j i
      simp only [pull, Fields.zero, Row.const, eval_point, coordinateGradient, Row.eval,
        deriv_const, mul_zero]
    · intro j i
      change (if j = s then bar.avg else Row.const 0).eval w₀ i =
        deriv (fun t : ℝ => (∑ l : Fin n,
          bar.eval w₀ l * (w.scalar s + (if s = j then t else 0))) / (n : ℝ)) 0
      have hd := hasDerivAt_weighted_bump (bar.eval w₀) (fun _ => w.scalar s) (fun _ => s = j)
      rw [hd.deriv]
      by_cases hs : j = s
      · subst j
        simp only [if_pos rfl, eval_avg]
      · have hne : s ≠ j := Ne.symm hs
        simp only [hs, hne, if_false, Row.const, eval_point, Finset.sum_const_zero, zero_div]

/-- Along an entry perturbation every smooth expression admits the ordinary chain rule. -/
theorem eval_line_differentiable (e : Row M V S) (he : e.kernels SmoothKernel)
    (w h : Weights M V S n) (i : Fin n) :
    Differentiable ℝ (fun t : ℝ => e.eval
      ⟨fun m l j => w.matrix m l j + t * h.matrix m l j,
       fun v l => w.vector v l + t * h.vector v l, fun s => w.scalar s + t * h.scalar s⟩ i) := by
  let weightLine (t : ℝ) : Weights M V S n :=
    ⟨fun m l j => w.matrix m l j + t * h.matrix m l j,
     fun v l => w.vector v l + t * h.vector v l, fun s => w.scalar s + t * h.scalar s⟩
  change Differentiable ℝ (fun t => e.eval (weightLine t) i)
  have affine (a b : ℝ) : Differentiable ℝ (fun t : ℝ => a + t * b) :=
    (differentiable_const a).add (differentiable_id.mul_const b)
  revert he i
  induction e with
  | vector v =>
    intro _ i
    exact affine (w.vector v i) (h.vector v i)
  | scalar s =>
    intro _ _
    exact affine (w.scalar s) (h.scalar s)
  | mul m tr e ih =>
    intro he i
    simp only [Row.kernels] at he
    simp only [eval_mul_sum]
    refine Differentiable.fun_sum (u := Finset.univ) fun j _ => ?_
    cases tr with
    | false => exact (affine (w.matrix m i j) (h.matrix m i j)).mul (ih he j)
    | true => exact (affine (w.matrix m j i) (h.matrix m j i)).mul (ih he j)
  | @outer r k f es ih =>
    intro he i
    simp only [Row.kernels] at he
    simp only [Row.eval]
    apply Differentiable.div_const
    refine Differentiable.fun_sum (u := Finset.univ) fun b _ => ?_
    have hargs : Differentiable ℝ (fun t : ℝ => fun a : Fin (r + 1) => fun j : Fin k =>
        (es j).eval (weightLine t) (Fin.cases i b a)) := by
      apply differentiable_pi.2
      intro a
      apply differentiable_pi.2
      intro j
      exact ih j (he.2 j) (Fin.cases i b a)
    exact he.1.1.comp hargs

/-- The local matrix derivative adds an outer product in the orientation of the parameter. -/
theorem pull_matMul (m : Fin M) (tr : Bool) (e : Row M V S) (he : e.kernels SmoothKernel)
    (ih : PullCorrect e) : PullCorrect (.mul m tr e) := by
  sorry

/-- Exchanging anchor and differentiated slot transposes the empirical OuterNonlin Jacobian. -/
theorem outer_adjoint_sum {k r : ℕ} (f : (Fin (r+1) → Fin k → ℝ) → ℝ)
    (es : Fin k → Row M V S) (bar : Row M V S) (w : Weights M V S n)
    (v : Fin k → Fin n → ℝ) :
    (∑ i, bar.eval w i * ((∑ b : Fin r → Fin n,
      ∑ a : Fin (r+1), ∑ j, slotPartial f a j (fun l h => (es h).eval w (Fin.cases i b l)) *
        v j (Fin.cases i b a)) / (n : ℝ)^r)) =
    ∑ j, ∑ i, (outerAdjoint f es bar j).eval w i * v j i := by
  sorry

/-- Reverse the outer node by the finite chain rule [defn:backpropagation, TP4b:1908-1955]. -/
theorem pull_outer {k r : ℕ} (f : (Fin (r+1) → Fin k → ℝ) → ℝ) (hf : SmoothKernel f)
    (es : Fin k → Row M V S) (hs : ∀ j, (es j).kernels SmoothKernel)
    (ih : ∀ j, PullCorrect (es j)) : PullCorrect (.outer f es) := by
  sorry

theorem pull_correct : (e : Row M V S) → e.kernels SmoothKernel → PullCorrect e
  | .vector v, _ => pull_inputs.1 v
  | .scalar s, _ => pull_inputs.2 s
  | .mul m tr e, he => pull_matMul m tr e he (pull_correct e he)
  | .outer f es, he => pull_outer f he.1 es he.2 (fun j => pull_correct (es j) (he.2 j))

/-- Contract output and example indices before applying the history map [eqn:ket_outer_product_general]. -/
theorem reverseBatch_correct (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) (hn : 0 < n)
    {w₀ w : Weights M V S n} {A : Fields M V S} (ha : Represents A w₀ w) :
    GradientRep (reverseBatch u o t A) w₀ (gradient o w (u.error t (logits o w))) := by
  sorry

/-- From a matching chronological history, one symbolic update gives the executed abcd step. -/
theorem update_correct (u : Routine M V S B) (t : ℕ) (hn : 0 < n) {w₀ w : Weights M V S n}
    {A : Fields M V S} (ha : Represents A w₀ w) (gs : Fin (t+1) → Fields M V S)
    (g : Fin (t+1) → Weights M V S n) (hg : ∀ j, GradientRep (gs j) w₀ (g j)) :
    Represents (update u t A gs) w₀ (step u t w g) := by
  sorry

/-- The entire forward and reverse assignment uses the same finite weights as training. -/
theorem assignments_correct (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (w₀ : Weights M V S n) (hn : 0 < n) (t : ℕ) :
    Represents (assignments u o t).1 w₀ (run u o w₀ t).1 ∧
    ∀ j, GradientRep ((assignments u o t).2 j) w₀ ((run u o w₀ t).2 j) := by
  sorry

end TensorEngine.Programs.Mu
