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
