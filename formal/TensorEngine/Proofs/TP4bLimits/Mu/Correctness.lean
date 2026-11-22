import TensorEngine.Proofs.TP4bLimits.Mu.Training
import TensorEngine.Proofs.Programs.Outer.Embed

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

/-- Algebraic substitution of the learned matrix and its transpose [TP4b:1310-1311]. -/
theorem subst_eval {A : Fields M V S} {w₀ w : Weights M V S n} (h : Represents A w₀ w)
    (e : Row M V S) (i : Fin n) : (A.subst e).eval w₀ i = e.eval w i := by
  sorry

def PullCorrect (e : Row M V S) : Prop :=
  ∀ {n : ℕ}, 0 < n → ∀ (w₀ w : Weights M V S n) (A : Fields M V S), Represents A w₀ w →
    ∀ bar : Row M V S, GradientRep (pull A e bar) w₀ (coordinateGradient
      (fun v => (∑ i, bar.eval w₀ i * e.eval v i) / n) w)

/-- Differentiate the held cotangent against an initial parameter [TP4b:1908-1955]. -/
theorem pull_inputs : (∀ v, PullCorrect (.vector v : Row M V S)) ∧
    (∀ s, PullCorrect (.scalar s : Row M V S)) := by
  sorry

/-- Along an entry perturbation every smooth expression admits the ordinary chain rule. -/
theorem eval_line_differentiable (e : Row M V S) (he : e.kernels SmoothKernel)
    (w h : Weights M V S n) (i : Fin n) :
    Differentiable ℝ (fun t : ℝ => e.eval
      ⟨fun m l j => w.matrix m l j + t * h.matrix m l j,
       fun v l => w.vector v l + t * h.vector v l, fun s => w.scalar s + t * h.scalar s⟩ i) := by
  sorry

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

/-- An order-zero node evaluates on the anchor alone. -/
private theorem eval_point {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row M V S)
    (w : Weights M V S n) (i : Fin n) :
    (Row.point f es).eval w i = f (fun j => (es j).eval w i) := by
  change (∑ _ : Fin 0 → Fin n, f (fun j => (es j).eval w i)) / (n : ℝ) ^ 0 = _
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
    pow_zero, one_nsmul, div_one]

/-- The average register broadcasts the same mean to every row. -/
private theorem eval_avg (e : Row M V S) (w : Weights M V S n) (i : Fin n) :
    e.avg.eval w i = e.mean w := by
  change (∑ b : Fin 1 → Fin n, e.eval w (b 0)) / (n : ℝ) ^ 1 =
    (∑ j, e.eval w j) / (n : ℝ)
  rw [pow_one, Outer.sum_fin_one rfl (e.eval w)]

/-- Gathering each kernel's slots recovers its value at the same pair of indices. -/
private theorem entry_point {k : ℕ} (f : (Fin k → ℝ) → ℝ)
    (es : Fin k → PairKernel (Row M V S)) (w : Weights M V S n) (i j : Fin n) :
    (PairKernel.point f es).entry w i j = f (fun b => (es b).entry w i j) := by
  let I := (b : Fin k) × Fin (es b).arity
  let ix := Fintype.equivFin I
  have hrow (a : Fin n) (q : I) :=
    congrArg (fun p : I => ((es p.1).rows p.2).eval w a) (ix.symm_apply_apply q)
  simp only [PairKernel.entry, PairKernel.point]
  apply congrArg f
  funext b
  exact congrArg₂ (es b).value (funext fun l => hrow i ⟨b, l⟩)
    (funext fun l => hrow j ⟨b, l⟩)

/-- The held error is a constant coefficient when differentiating the sum of logits. -/
private theorem deriv_fixed_error_sum (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (w d : Weights M V S n) (χ : Fin B → ℝ) :
    let p : ℝ → Weights M V S n := fun a =>
      ⟨fun m i j => w.matrix m i j + a * d.matrix m i j,
       fun v i => w.vector v i + a * d.vector v i, fun s => w.scalar s + a * d.scalar s⟩
    deriv (fun a => ∑ b, χ b * logits o (p a) b) 0 =
      ∑ b, deriv (fun a => χ b * logits o (p a) b) 0 := by
  intro p
  apply deriv_fun_sum
  intro b _
  have hi (i : Fin n) : HasDerivAt (fun a => (o b).eval (p a) i)
      (deriv (fun a => (o b).eval (p a) i) 0) 0 :=
    (eval_line_differentiable (o b) (ho b) w d i).differentiableAt.hasDerivAt
  have hs := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hi i
  change DifferentiableAt ℝ (fun a => χ b * ((∑ i, (o b).eval (p a) i) / (n : ℝ))) 0
  exact ((hs.div_const (n : ℝ)).const_mul (χ b)).differentiableAt

/-- Contract output and example indices before applying the history map [eqn:ket_outer_product_general]. -/
theorem reverseBatch_correct (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) (hn : 0 < n)
    {w₀ w : Weights M V S n} {A : Fields M V S} (ha : Represents A w₀ w) :
    GradientRep (reverseBatch u o t A) w₀ (gradient o w (u.error t (logits o w))) := by
  let χ := u.error t (logits o w)
  let bar (b : Fin B) := Row.point (fun z => u.error t z b) (fun l => (A.subst (o l)).avg)
  let F (b : Fin B) (v : Weights M V S n) := χ b * logits o v b
  have hp (b : Fin B) :
      GradientRep (pull A (o b) (bar b)) w₀ (coordinateGradient (F b) w) := by
    have hbar (i : Fin n) : (bar b).eval w₀ i = χ b := by
      simp only [bar, eval_point, eval_avg, χ, logits, Row.mean, subst_eval ha]
    have hF : (fun v : Weights M V S n =>
        (∑ i, (bar b).eval w₀ i * (o b).eval v i) / (n : ℝ)) = F b := by
      funext v
      simp only [hbar, F, logits, Row.mean, ← Finset.mul_sum, mul_div_assoc]
    rw [← hF]
    exact pull_correct (o b) (ho b) hn w₀ w A ha (bar b)
  refine ⟨?_, ?_, ?_⟩
  · intro m i j
    simp only [reverseBatch, Fields.combine, entry_point]
    calc
      (∑ b, ((pull A (o b) (bar b)).matrix m).entry w₀ i j) =
          ∑ b, (coordinateGradient (F b) w).matrix m i j :=
        Finset.sum_congr rfl fun b _ => (hp b).1 m i j
      _ = _ := by
        have hd := deriv_fixed_error_sum o ho w
          ⟨fun k l h => if (k, l, h) = (m, i, j) then 1 else 0, fun _ _ => 0, fun _ => 0⟩ χ
        simp only [mul_ite, mul_one, mul_zero, add_zero] at hd
        simpa only [coordinateGradient, gradient, F, χ, Finset.mul_sum] using
          (congrArg (fun x : ℝ => (n : ℝ) * x) hd).symm
  · intro v i
    simp only [reverseBatch, Fields.combine, eval_point]
    calc
      (∑ b, ((pull A (o b) (bar b)).vector v).eval w₀ i) =
          ∑ b, (coordinateGradient (F b) w).vector v i :=
        Finset.sum_congr rfl fun b _ => (hp b).2.1 v i
      _ = _ := by
        have hd := deriv_fixed_error_sum o ho w
          ⟨fun _ _ _ => 0, fun j l => if (j, l) = (v, i) then 1 else 0, fun _ => 0⟩ χ
        simp only [mul_ite, mul_one, mul_zero, add_zero] at hd
        simpa only [coordinateGradient, gradient, F, χ, Finset.mul_sum] using
          (congrArg (fun x : ℝ => (n : ℝ) * x) hd).symm
  · intro s i
    simp only [reverseBatch, Fields.combine, eval_point]
    calc
      (∑ b, ((pull A (o b) (bar b)).scalar s).eval w₀ i) =
          ∑ b, (coordinateGradient (F b) w).scalar s :=
        Finset.sum_congr rfl fun b _ => (hp b).2.2 s i
      _ = _ := by
        have hd := deriv_fixed_error_sum o ho w
          ⟨fun _ _ _ => 0, fun _ _ => 0, fun j => if j = s then 1 else 0⟩ χ
        simp only [mul_ite, mul_one, mul_zero, add_zero] at hd
        simpa only [coordinateGradient, gradient, F, χ] using hd.symm

/-- From a matching chronological history, one symbolic update gives the executed abcd step. -/
theorem update_correct (u : Routine M V S B) (t : ℕ) (hn : 0 < n) {w₀ w : Weights M V S n}
    {A : Fields M V S} (ha : Represents A w₀ w) (gs : Fin (t+1) → Fields M V S)
    (g : Fin (t+1) → Weights M V S n) (hg : ∀ j, GradientRep (gs j) w₀ (g j)) :
    Represents (update u t A gs) w₀ (step u t w g) := by
  refine ⟨?_, ?_, ?_⟩
  · intro m i j
    have hh : (fun s => ((gs s).matrix m).entry w₀ i j) = fun s => (g s).matrix m i j :=
      funext fun s => (hg s).1 m i j
    simp only [step, update, entry_point, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hh, ha.1 m i j]
    ring
  · intro v i
    have hh : (fun s => ((gs s).vector v).eval w₀ i) = fun s => (g s).vector v i :=
      funext fun s => (hg s).2.1 v i
    simp only [step, update, Row.plusScaled, eval_point, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hh, ha.2.1 v i, neg_mul, sub_eq_add_neg]
  · intro s i
    have hh : (fun j => ((gs j).scalar s).eval w₀ i) = fun j => (g j).scalar s :=
      funext fun j => (hg j).2.2 s i
    simp only [step, update, Row.plusScaled, eval_point, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hh, ha.2.2 s i, neg_mul, sub_eq_add_neg]

/-- The entire forward and reverse assignment uses the same finite weights as training. -/
theorem assignments_correct (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (w₀ : Weights M V S n) (hn : 0 < n) (t : ℕ) :
    Represents (assignments u o t).1 w₀ (run u o w₀ t).1 ∧
    ∀ j, GradientRep ((assignments u o t).2 j) w₀ ((run u o w₀ t).2 j) := by
  induction t with
  | zero =>
    simp only [assignments, run]
    refine ⟨⟨?_, ?_, ?_⟩, fun j => Fin.elim0 j⟩
    · intro m i j
      change w₀.matrix m i j = w₀.matrix m i j + (0 : ℝ) / n
      rw [zero_div, add_zero]
    · intro v i
      rfl
    · intro s i
      rfl
  | succ t ih =>
    simp only [assignments, run]
    generalize assignments u o t = a at ih ⊢
    generalize run u o w₀ t = r at ih ⊢
    obtain ⟨A, past⟩ := a
    obtain ⟨w, history⟩ := r
    let gs := Fin.snoc (α := fun _ => Fields M V S) past (reverseBatch u o t A)
    let g := Fin.snoc (α := fun _ => Weights M V S n) history
      (gradient o w (u.error t (logits o w)))
    have hg (j : Fin (t+1)) : GradientRep (gs j) w₀ (g j) := by
      refine Fin.lastCases ?_ (fun l => ?_) j
      · simpa only [gs, g, Fin.snoc_last] using reverseBatch_correct u o ho t hn ih.1
      · simpa only [gs, g, Fin.snoc_castSucc] using ih.2 l
    exact ⟨update_correct u t hn ih.1 gs g hg, hg⟩

end TensorEngine.Programs.Mu
