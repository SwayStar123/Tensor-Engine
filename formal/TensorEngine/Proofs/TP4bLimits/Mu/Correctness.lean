import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Outer.Embed
import TensorEngine.Proofs.TP4bLimits.Mu.Training
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Prod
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

/-- An affine perturbation of the physical weights. -/
private def weightLine (w d : Weights M V S n) (t : ℝ) : Weights M V S n :=
  ⟨fun m i j => w.matrix m i j + t * d.matrix m i j,
   fun v i => w.vector v i + t * d.vector v i, fun s => w.scalar s + t * d.scalar s⟩

/-- The matrix coordinate direction in the physical gauge. -/
private def matrixDirection (m : Fin M) (i j : Fin n) : Weights M V S n :=
  ⟨fun a l h => if (a,l,h) = (m,i,j) then 1 else 0, fun _ _ => 0, fun _ => 0⟩

/-- The direction of one vector entry. -/
private def vectorDirection (v : Fin V) (i : Fin n) : Weights M V S n :=
  ⟨fun _ _ _ => 0, fun a l => if (a,l) = (v,i) then 1 else 0, fun _ => 0⟩

/-- The direction of one shared scalar. -/
private def scalarDirection (n : ℕ) (s : Fin S) : Weights M V S n :=
  ⟨fun _ _ _ => 0, fun _ _ => 0, fun a => if a = s then 1 else 0⟩

/-- Cancel the readout normalization against the matrix and vector gradient scaling. -/
private theorem gradientRep_iff_deriv (hn : 0 < n) (g : Fields M V S) (w₀ w : Weights M V S n)
    (F : Weights M V S n → ℝ) :
    GradientRep g w₀ (coordinateGradient (fun v => F v / n) w) ↔
      (∀ m i j, (g.matrix m).entry w₀ i j =
        deriv (fun t => F (weightLine w (matrixDirection m i j) t)) 0) ∧
      (∀ v i, (g.vector v).eval w₀ i =
        deriv (fun t => F (weightLine w (vectorDirection v i) t)) 0) ∧
      (∀ s i, (g.scalar s).eval w₀ i * (n : ℝ) =
        deriv (fun t => F (weightLine w (scalarDirection n s) t)) 0) := by
  have hn₀ : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  cases w
  simp only [GradientRep, coordinateGradient, weightLine, matrixDirection, vectorDirection,
    scalarDirection, mul_ite, mul_one, mul_zero, add_zero, deriv_div_const,
    ← mul_div_assoc, mul_div_cancel_left₀ _ hn₀, eq_div_iff hn₀]

/-- At zero the perturbation has the original weights. -/
private theorem weightLine_zero (w d : Weights M V S n) : weightLine w d 0 = w := by
  cases w
  simp only [weightLine, zero_mul, add_zero]

/-- Use the differentiability hypothesis on an affine weight line. -/
private theorem eval_line_hasDerivAt (e : Row M V S) (he : e.kernels SmoothKernel)
    (w d : Weights M V S n) (i : Fin n) :
    HasDerivAt (fun t => e.eval (weightLine w d t) i)
      (deriv (fun t => e.eval (weightLine w d t) i) 0) 0 :=
  ((eval_line_differentiable e he w d i).differentiableAt).hasDerivAt

/-- A pointwise node has exactly one empty inner index tuple. -/
private theorem eval_point {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row M V S)
    (w : Weights M V S n) (i : Fin n) : (Row.point f es).eval w i = f (fun j => (es j).eval w i) := by
  simp only [Row.point, Row.eval, Fin.cases_zero, pow_zero, div_one]
  rw [Finset.sum_eq_single (Fin.elim0 : Fin 0 → Fin n)]
  · intro b _ hb
    exact (hb (funext fun j => Fin.elim0 j)).elim
  · simp

/-- Evaluate a pointwise combination of matrix corrections. -/
private theorem combine_matrix_entry {k : ℕ} (f : (Fin k → ℝ) → ℝ) (gs : Fin k → Fields M V S)
    (w : Weights M V S n) (m : Fin M) (i j : Fin n) :
    ((Fields.combine f gs).matrix m).entry w i j = f (fun a => ((gs a).matrix m).entry w i j) := by
  simp only [Fields.combine, PairKernel.entry, PairKernel.point, Equiv.symm_apply_apply]

/-- The entry seen from the output row of a matrix application. -/
private def oriented (tr : Bool) (W : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  if tr then W j i else W i j

/-- Write the two executed matrix orientations with the same summation order. -/
private theorem eval_mul (m : Fin M) (tr : Bool) (e : Row M V S) (w : Weights M V S n) (i : Fin n) :
    (Row.mul m tr e).eval w i = ∑ j, oriented tr (w.matrix m) i j * e.eval w j := by
  cases tr <;> simp [Row.eval, oriented, Ops.linear_apply, Ops.linearT_apply, mul_comm]

/-- Apply the learned matrix to a row already expressed at the initial weights. -/
private theorem matVec_eval {A : Fields M V S} {w₀ w : Weights M V S n} (ha : Represents A w₀ w)
    (m : Fin M) (tr : Bool) (e : Row M V S) (i : Fin n) :
    (A.matVec m tr e).eval w₀ i = ∑ j, oriented tr (w.matrix m) i j * e.eval w₀ j := by
  let p := A.matrix m
  let index : (Fin 1 → Fin n) ≃ Fin n :=
    ⟨fun b => b 0, fun j _ => j,
      fun b => funext fun a => congrArg b (Subsingleton.elim 0 a), fun _ => rfl⟩
  have correction : (p.applyTo tr e).eval w₀ i =
      (∑ j, oriented tr (p.entry w₀) i j * e.eval w₀ j) / (n : ℝ) := by
    unfold PairKernel.applyTo
    rw [Row.eval, pow_one]
    apply congrArg (fun z : ℝ => z / n)
    calc
      _ = ∑ b : Fin 1 → Fin n, oriented tr (p.entry w₀) i (b 0) * e.eval w₀ (b 0) := by
        apply Finset.sum_congr rfl
        intro b _
        have h : Fin.cases i b (1 : Fin 2) = b 0 := by
          change Fin.cases i b (Fin.succ (0 : Fin 1)) = b 0
          rw [Fin.cases_succ]
        cases tr <;> simp [oriented, PairKernel.entry, Fin.cases_zero, Fin.snoc_last, Fin.snoc_castSucc, h]
      _ = _ := Equiv.sum_comp index (fun j => oriented tr (p.entry w₀) i j * e.eval w₀ j)
  rw [Fields.matVec, Row.plusScaled, eval_point]
  change (Row.mul m tr e).eval w₀ i + 1 * (p.applyTo tr e).eval w₀ i = _
  rw [one_mul, eval_mul, correction, Finset.sum_div, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  have hij : oriented tr (w.matrix m) i j =
      oriented tr (w₀.matrix m) i j + oriented tr (p.entry w₀) i j / n := by
    cases tr
    · exact ha.1 m i j
    · exact ha.1 m j i
  rw [hij]
  ring

/-- The local matrix derivative adds an outer product in the orientation of the parameter. -/
theorem pull_matMul (m : Fin M) (tr : Bool) (e : Row M V S) (he : e.kernels SmoothKernel)
    (ih : PullCorrect e) : PullCorrect (.mul m tr e) := by
  intro n hn w₀ w A ha bar
  let x := A.subst e
  let c := bar.eval w₀
  let adj := A.matVec m (!tr) bar
  let localTerm : Fields M V S := { Fields.zero with matrix := fun a =>
    if a = m then (if tr then .tensor x bar else .tensor bar x) else .zero }
  let gs : Fin 2 → Fields M V S := ![localTerm, pull A e adj]
  let direct (i j : Fin n) := if tr then e.eval w i * c j else c i * e.eval w j
  let F (v : Weights M V S n) := ∑ i, c i * (Row.mul m tr e).eval v i
  let G (v : Weights M V S n) := ∑ j, adj.eval w₀ j * e.eval v j
  change GradientRep (Fields.combine (fun u => u 0 + u 1) gs) w₀
    (coordinateGradient (fun v => F v / n) w)
  have pair_adjoint (u : Fin n → ℝ) :
      (∑ i, c i * ∑ j, oriented tr (w.matrix m) i j * u j) = ∑ j, adj.eval w₀ j * u j := by
    have h (j : Fin n) : adj.eval w₀ j = ∑ i, oriented tr (w.matrix m) i j * c i := by
      change (A.matVec m (!tr) bar).eval w₀ j = _
      rw [matVec_eval ha]
      cases tr <;> rfl
    simp only [h, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  have pair_direct (d : Weights M V S n) :
      (∑ i, c i * ∑ j, oriented tr (d.matrix m) i j * e.eval w j) =
        ∑ i, ∑ j, direct i j * d.matrix m i j := by
    cases tr
    · simp [oriented, direct, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    · simp [oriented, direct, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have reverse (d : Weights M V S n) : deriv (fun t => F (weightLine w d t)) 0 =
      (∑ i, ∑ j, direct i j * d.matrix m i j) + deriv (fun t => G (weightLine w d t)) 0 := by
    let v (j : Fin n) := deriv (fun t => e.eval (weightLine w d t) j) 0
    have hW (i j : Fin n) : HasDerivAt (fun t => oriented tr ((weightLine w d t).matrix m) i j)
        (oriented tr (d.matrix m) i j) 0 := by
      have h (a b : Fin n) := ((hasDerivAt_id (0 : ℝ)).mul_const (d.matrix m a b)).const_add
        (w.matrix m a b)
      cases tr
      · simpa [oriented, weightLine] using h i j
      · simpa [oriented, weightLine] using h j i
    have hrow (i : Fin n) : HasDerivAt (fun t => (Row.mul m tr e).eval (weightLine w d t) i)
        (∑ j, oriented tr (d.matrix m) i j * e.eval w j + oriented tr (w.matrix m) i j * v j) 0 := by
      have h := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
        (hW i j).mul (eval_line_hasDerivAt e he w d j)
      simpa only [eval_mul, weightLine_zero, v] using h
    have hF := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (hrow i).const_mul (c i)
    have hG := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
      (eval_line_hasDerivAt e he w d j).const_mul (adj.eval w₀ j)
    change deriv (fun t => ∑ i, c i * (Row.mul m tr e).eval (weightLine w d t) i) 0 =
      _ + deriv (fun t => ∑ j, adj.eval w₀ j * e.eval (weightLine w d t) j) 0
    rw [hF.deriv, hG.deriv]
    simp only [Finset.sum_add_distrib, mul_add]
    rw [pair_direct d, pair_adjoint v]
  have local_entry (a : Fin M) (i j : Fin n) : (localTerm.matrix a).entry w₀ i j =
      if a = m then direct i j else 0 := by
    by_cases ham : a = m
    · cases tr <;> simp [localTerm, ham, PairKernel.entry, PairKernel.tensor,
        direct, c, x, subst_eval ha]
    · simp [localTerm, ham, PairKernel.entry, PairKernel.zero]
  have child := (gradientRep_iff_deriv hn (pull A e adj) w₀ w G).mp (ih hn w₀ w A ha adj)
  apply (gradientRep_iff_deriv hn _ w₀ w F).mpr
  refine ⟨?_, ?_, ?_⟩
  · intro a i j
    rw [combine_matrix_entry, reverse]
    change (localTerm.matrix a).entry w₀ i j + ((pull A e adj).matrix a).entry w₀ i j = _
    rw [local_entry, child.1 a i j]
    congr 1
    by_cases ham : a = m
    · subst a
      rw [if_pos rfl, Finset.sum_eq_single i]
      · rw [Finset.sum_eq_single j]
        · simp [matrixDirection]
        · intro l _ hl
          simp [matrixDirection, Prod.mk.injEq, hl]
        · simp
      · intro l _ hl
        simp [matrixDirection, Prod.mk.injEq, hl]
      · simp
    · simp [matrixDirection, Prod.mk.injEq, Ne.symm ham, ham]
  · intro a i
    change (Row.point (fun u => u 0 + u 1) (fun j => (gs j).vector a)).eval w₀ i = _
    rw [eval_point, reverse]
    change (Row.const 0).eval w₀ i + ((pull A e adj).vector a).eval w₀ i = _
    simp only [Row.const, eval_point, zero_add, vectorDirection, mul_zero, Finset.sum_const_zero,
      child.2.1 a i]
  · intro a i
    change (Row.point (fun u => u 0 + u 1) (fun j => (gs j).scalar a)).eval w₀ i * (n : ℝ) = _
    rw [eval_point, reverse]
    change ((Row.const 0).eval w₀ i + ((pull A e adj).scalar a).eval w₀ i) * (n : ℝ) = _
    simp only [Row.const, eval_point, zero_add, scalarDirection, mul_zero, Finset.sum_const_zero,
      child.2.2 a i]

/-- Exchanging anchor and differentiated slot transposes the empirical OuterNonlin Jacobian. -/
theorem outer_adjoint_sum {k r : ℕ} (f : (Fin (r+1) → Fin k → ℝ) → ℝ)
    (es : Fin k → Row M V S) (bar : Row M V S) (w : Weights M V S n)
    (v : Fin k → Fin n → ℝ) :
    (∑ i, bar.eval w i * ((∑ b : Fin r → Fin n,
      ∑ a : Fin (r+1), ∑ j, slotPartial f a j (fun l h => (es h).eval w (Fin.cases i b l)) *
        v j (Fin.cases i b a)) / (n : ℝ)^r)) =
    ∑ j, ∑ i, (outerAdjoint f es bar j).eval w i * v j i := by
  let rows : (Fin n × (Fin r → Fin n)) ≃ (Fin (r+1) → Fin n) :=
    { toFun := fun p => Fin.cases p.1 p.2
      invFun := fun β => (β 0, fun a => β a.succ)
      left_inv := by
        rintro ⟨i, b⟩
        simp only [Fin.cases_zero, Fin.cases_succ]
      right_inv := by
        intro β
        funext a
        refine Fin.cases ?_ (fun l => ?_) a <;> simp only [Fin.cases_zero, Fin.cases_succ] }
  have sum_rows (g : (Fin (r+1) → Fin n) → ℝ) :
      (∑ i, ∑ b : Fin r → Fin n, g (Fin.cases i b)) = ∑ β, g β :=
    (Fintype.sum_prod_type (fun p => g (rows p))).symm.trans (Equiv.sum_comp rows g)
  let term (β : Fin (r+1) → Fin n) (a : Fin (r+1)) (j : Fin k) :=
    bar.eval w (β 0) * (slotPartial f a j (fun l h => (es h).eval w (β l)) * v j (β a))
  let swapped (β : Fin (r+1) → Fin n) (a : Fin (r+1)) (j : Fin k) :=
    let perm := Equiv.swap 0 a
    (bar.eval w (β (perm 0)) * slotPartial f a j (fun l h => (es h).eval w (β (perm l)))) * v j (β 0)
  have swap_sum (a : Fin (r+1)) (j : Fin k) : (∑ β, term β a j) = ∑ β, swapped β a j := by
    let perm := Equiv.swap 0 a
    let reindex : (Fin (r+1) → Fin n) ≃ (Fin (r+1) → Fin n) :=
      ⟨fun β l => β (perm l), fun β l => β (perm l),
        fun β => funext fun l => congrArg β (Equiv.swap_apply_self 0 a l),
        fun β => funext fun l => congrArg β (Equiv.swap_apply_self 0 a l)⟩
    calc
      _ = ∑ β, term (reindex β) a j := (Equiv.sum_comp reindex (fun β => term β a j)).symm
      _ = _ := by
        apply Finset.sum_congr rfl
        intro β _
        simp only [term, swapped, reindex, perm, Equiv.swap_apply_right, mul_assoc]
  calc
    _ = (∑ i, ∑ b : Fin r → Fin n, ∑ a, ∑ j, term (Fin.cases i b) a j) / (n : ℝ)^r := by
      simp only [← mul_div_assoc, Finset.mul_sum, ← Finset.sum_div, term, Fin.cases_zero]
    _ = (∑ β, ∑ a, ∑ j, term β a j) / (n : ℝ)^r :=
      congrArg (fun z : ℝ => z / (n : ℝ)^r) (sum_rows fun β => ∑ a, ∑ j, term β a j)
    _ = (∑ a, ∑ β, ∑ j, term β a j) / (n : ℝ)^r := by rw [Finset.sum_comm]
    _ = (∑ a, ∑ j, ∑ β, term β a j) / (n : ℝ)^r := by
      apply congrArg (fun z : ℝ => z / (n : ℝ)^r)
      exact Finset.sum_congr rfl fun a _ => Finset.sum_comm
    _ = (∑ j, ∑ a, ∑ β, swapped β a j) / (n : ℝ)^r := by
      rw [Finset.sum_comm]
      simp only [swap_sum]
    _ = (∑ j, ∑ i, ∑ b : Fin r → Fin n, ∑ a, swapped (Fin.cases i b) a j) / (n : ℝ)^r := by
      apply congrArg (fun z : ℝ => z / (n : ℝ)^r)
      apply Finset.sum_congr rfl
      intro j _
      rw [Finset.sum_comm]
      exact (sum_rows fun β => ∑ a, swapped β a j).symm
    _ = _ := by
      simp only [outerAdjoint, Row.eval, Fin.snoc_last, Fin.snoc_castSucc, div_mul_eq_mul_div,
        Finset.sum_mul, ← Finset.sum_div, swapped, Fin.cases_zero]

/-- Expand a continuous linear derivative on the separate slot and argument coordinates. -/
private theorem fderiv_apply_slots {k r : ℕ} (f : (Fin (r+1) → Fin k → ℝ) → ℝ)
    (x v : Fin (r+1) → Fin k → ℝ) :
    fderiv ℝ f x v = ∑ a, ∑ j, slotPartial f a j x * v a j := by
  let basis (a : Fin (r+1)) (j : Fin k) (b : Fin (r+1)) (l : Fin k) : ℝ :=
    if b = a ∧ l = j then 1 else 0
  have expand : (∑ a, ∑ j, v a j • basis a j) = v := by
    funext b l
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, basis]
    rw [Finset.sum_eq_single b]
    · rw [Finset.sum_eq_single l]
      · simp
      · intro j _ hj
        simp [Ne.symm hj]
      · simp
    · intro a _ ha
      simp [Ne.symm ha]
    · simp
  calc
    _ = fderiv ℝ f x (∑ a, ∑ j, v a j • basis a j) := congrArg _ expand.symm
    _ = _ := by
      simp only [map_sum, map_smul, smul_eq_mul, slotPartial, basis, mul_comm]

/-- Reverse the outer node by the finite chain rule [defn:backpropagation, TP4b:1908-1955]. -/
theorem pull_outer {k r : ℕ} (f : (Fin (r+1) → Fin k → ℝ) → ℝ) (hf : SmoothKernel f)
    (es : Fin k → Row M V S) (hs : ∀ j, (es j).kernels SmoothKernel)
    (ih : ∀ j, PullCorrect (es j)) : PullCorrect (.outer f es) := by
  intro n hn w₀ w A ha bar
  let adj (j : Fin k) := outerAdjoint f (fun l => A.subst (es l)) bar j
  let gs (j : Fin k) := pull A (es j) (adj j)
  let F (z : Weights M V S n) := ∑ i, bar.eval w₀ i * (Row.outer f es).eval z i
  let G (j : Fin k) (z : Weights M V S n) := ∑ i, (adj j).eval w₀ i * (es j).eval z i
  change GradientRep (Fields.combine (fun u => ∑ j, u j) gs) w₀
    (coordinateGradient (fun z => F z / n) w)
  have reverse (d : Weights M V S n) : deriv (fun t => F (weightLine w d t)) 0 =
      ∑ j, deriv (fun t => G j (weightLine w d t)) 0 := by
    let v (j : Fin k) (i : Fin n) := deriv (fun t => (es j).eval (weightLine w d t) i) 0
    let args (z : Weights M V S n) (i : Fin n) (b : Fin r → Fin n) (a : Fin (r+1)) (j : Fin k) :=
      (es j).eval z (Fin.cases i b a)
    have hterm (i : Fin n) (b : Fin r → Fin n) :
        HasDerivAt (fun t => f (args (weightLine w d t) i b))
          (∑ a, ∑ j, slotPartial f a j (args w i b) * v j (Fin.cases i b a)) 0 := by
      have hargs : HasDerivAt (fun t => args (weightLine w d t) i b)
          (fun a j => v j (Fin.cases i b a)) 0 :=
        hasDerivAt_pi.2 fun a => hasDerivAt_pi.2 fun j =>
          eval_line_hasDerivAt (es j) (hs j) w d (Fin.cases i b a)
      have h := (hf.1 (args w i b)).hasFDerivAt.comp_hasDerivAt_of_eq hargs
        (congrArg (fun z => args z i b) (weightLine_zero w d).symm)
      simpa only [Function.comp_def, fderiv_apply_slots] using h
    have hrow (i : Fin n) : HasDerivAt (fun t => (Row.outer f es).eval (weightLine w d t) i)
        ((∑ b : Fin r → Fin n, ∑ a, ∑ j, slotPartial f a j (args w i b) * v j (Fin.cases i b a)) /
          (n : ℝ)^r) 0 :=
      (HasDerivAt.fun_sum (u := Finset.univ) fun b _ => hterm i b).div_const ((n : ℝ)^r)
    have hF := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (hrow i).const_mul (bar.eval w₀ i)
    have hG (j : Fin k) : HasDerivAt (fun t => G j (weightLine w d t))
        (∑ i, (adj j).eval w₀ i * v j i) 0 :=
      HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
        (eval_line_hasDerivAt (es j) (hs j) w d i).const_mul ((adj j).eval w₀ i)
    change deriv (fun t => ∑ i, bar.eval w₀ i * (Row.outer f es).eval (weightLine w d t) i) 0 = _
    rw [hF.deriv]
    calc
      _ = ∑ j, ∑ i, (adj j).eval w₀ i * v j i := by
        simpa only [args, adj, subst_eval ha] using
          (outer_adjoint_sum f (fun j => A.subst (es j)) bar w₀ v)
      _ = _ := Finset.sum_congr rfl fun j _ => (hG j).deriv.symm
  have children (j : Fin k) :=
    (gradientRep_iff_deriv hn (gs j) w₀ w (G j)).mp (ih j hn w₀ w A ha (adj j))
  apply (gradientRep_iff_deriv hn _ w₀ w F).mpr
  refine ⟨?_, ?_, ?_⟩
  · intro m i l
    rw [combine_matrix_entry, reverse]
    exact Finset.sum_congr rfl fun j _ => (children j).1 m i l
  · intro a i
    change (Row.point (fun u => ∑ j, u j) (fun j => (gs j).vector a)).eval w₀ i = _
    rw [eval_point, reverse]
    exact Finset.sum_congr rfl fun j _ => (children j).2.1 a i
  · intro a i
    change (Row.point (fun u => ∑ j, u j) (fun j => (gs j).scalar a)).eval w₀ i * (n : ℝ) = _
    rw [eval_point, Finset.sum_mul, reverse]
    exact Finset.sum_congr rfl fun j _ => (children j).2.2 a i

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
