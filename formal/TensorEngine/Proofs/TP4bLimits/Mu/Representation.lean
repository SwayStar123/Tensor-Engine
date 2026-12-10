import TensorEngine.Proofs.TP4bLimits.Mu.Limit

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS

variable {M V S d B D T : ℕ}

/-- Flatten the scalar tuple and the joint vector/register prefix into the slots of one node. -/
def instructionKernel {J : ℕ} (P : PrimitiveProgram M V J) (k : ℕ)
    (z : Fin (P.order k + 1) → Fin ((k+k)+J) → ℝ) : ℝ :=
  let c := fun j : Fin J => z 0 (Fin.natAdd (k+k) j)
  P.lineKernel c k (fun j => z 0 (Fin.castAdd J j))
    (fun a j => z a.succ (Fin.castAdd J j))

/-- Expand the existing G10 G-var/register layout at an arbitrary external input [defn:representable_architecture]. -/
def prefixRows (P : PrimitiveProgram M V (S+d)) (ξ : Fin d → ℝ) :
    (k : ℕ) → Fin (k+k) → Row M V S
  | 0 => Fin.elim0
  | k+1 =>
    let prev := prefixRows P ξ k
    let scalars := Fin.append (Row.scalar : Fin S → Row M V S) (fun j => Row.const (ξ j))
    let h := Row.outer (instructionKernel P k) (Fin.append prev scalars)
    let g : Row M V S := match P.step k with
      | .input v => .vector v
      | .register => .const 0
      | .matMul m tr s => .mul m tr (Row.point (k := 1) (fun z => s * z 0) (fun _ => h))
    Fin.append (Fin.snoc (α := fun _ => Row M V S) (fun j : Fin k => prev (Fin.castAdd k j)) g)
      (Fin.snoc (α := fun _ => Row M V S) (fun j : Fin k => prev (Fin.natAdd k j)) h)

/-- Undo the primitive MatMul normalization when evaluating a program at trained physical weights. -/
def Weights.toPrimitiveDraw {n : ℕ} (w : Weights M V S n) : PrimitiveDraw M V n :=
  (fun i v => w.vector v i, fun a => Real.sqrt n * w.matrix a.1 a.2.1 a.2.2)

/-- An order-zero node evaluates on the anchor row. -/
private lemma eval_point {k n : ℕ} (w : Weights M V S n) (i : Fin n)
    (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row M V S) :
    (Row.point f es).eval w i = f (fun j => (es j).eval w i) := by
  simp only [Row.point, Row.eval, Fin.cases_zero, pow_zero, div_one]
  rw [Finset.sum_eq_single (Fin.elim0 : Fin 0 → Fin n)]
  · intro b _ hb
    exact (hb (funext fun a => Fin.elim0 a)).elim
  · intro hb
    exact (hb (Finset.mem_univ _)).elim

theorem prefix_eval (P : PrimitiveProgram M V (S+d)) (ξ : Fin d → ℝ) (k : ℕ) {n : ℕ}
    (w : Weights M V S n) (i : Fin n) (j : Fin (k+k)) :
    (prefixRows P ξ k j).eval w i = P.rows k (Fin.append w.scalar ξ) w.toPrimitiveDraw i j := by
  revert i j
  induction k with
  | zero =>
    intro _ j
    exact Fin.elim0 j
  | succ k ih =>
    intro i j
    let c := Fin.append w.scalar ξ
    let x := w.toPrimitiveDraw
    let G := P.gvars c x k
    let scalars := Fin.append (Row.scalar : Fin S → Row M V S) (fun j => Row.const (ξ j))
    let es := Fin.append (prefixRows P ξ k) scalars
    let H := Row.outer (instructionKernel P k) es
    have hargs (a : Fin n) (l : Fin ((k+k)+(S+d))) :
        (es l).eval w a = Fin.append (P.rows k c x a) c l := by
      refine Fin.addCases (fun l => ?_) (fun l => ?_) l
      · simpa only [es, Fin.append_left] using ih a l
      · simp only [es, Fin.append_right]
        refine Fin.addCases (fun l => ?_) (fun l => ?_) l
        · simp only [scalars, c, Fin.append_left, Row.eval]
        · simp only [scalars, c, Fin.append_right, Row.const, eval_point]
    have hH (a : Fin n) : H.eval w a = Outer.reg P.order (P.lineKernel c) G k a := by
      rw [Outer.reg_of_le P.order (P.lineKernel c) G le_rfl a]
      simp only [H, Row.eval, instructionKernel, hargs, Fin.append_left, Fin.append_right,
        Fin.cases_zero, Fin.cases_succ]
      rfl
    let g : Row M V S := match P.step k with
      | .input v => .vector v
      | .register => .const 0
      | .matMul m tr s => .mul m tr (Row.point (k := 1) (fun z => s * z 0) (fun _ => H))
    let z : Fin n → ℝ := fun a => P.gvars c x (k+1) a (Fin.last k)
    have hg : g.eval w i = z i := by
      simp only [z, PrimitiveProgram.gvars, Fin.snoc_last]
      cases hs : P.step k with
      | input v => simp only [g, hs, stepValue, Row.eval, x, Weights.toPrimitiveDraw]
      | register => simp only [g, hs, stepValue, Row.const, eval_point, Pi.zero_apply]
      | matMul m tr s =>
        have hu : (Row.point (k := 1) (fun v => s * v 0) (fun _ => H)).eval w =
            fun a => s * Outer.reg P.order (P.lineKernel c) G k a := by
          funext a
          simp only [eval_point, hH]
        have hroot : Real.sqrt (n : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast i.pos)
        have hcancel (p q : ℝ) : (Real.sqrt (n : ℝ) * p * q) * (1 / Real.sqrt n) = p * q := by
          calc
            _ = (p * q) * (Real.sqrt (n : ℝ) * (1 / Real.sqrt n)) := by ring
            _ = p * q := by rw [mul_one_div, div_self hroot, mul_one]
        simp only [g, hs, stepValue]
        rw [Row.eval, hu]
        cases tr with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, mul_one,
            blk, x, G, Weights.toPrimitiveDraw, Finset.sum_mul, hcancel]
        | true =>
          simp only [↓reduceIte, Ops.linearT_apply, mul_one,
            blk, x, G, Weights.toPrimitiveDraw, Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro a _
          let q := s * Outer.reg P.order (P.lineKernel c) G k a
          change q * w.matrix m a i = (q * (Real.sqrt (n : ℝ) * w.matrix m a i)) * (1 / Real.sqrt n)
          calc
            _ = w.matrix m a i * q := mul_comm _ _
            _ = ((Real.sqrt (n : ℝ) * w.matrix m a i) * q) * (1 / Real.sqrt n) := (hcancel _ _).symm
            _ = _ := congrArg (fun v : ℝ => v * (1 / Real.sqrt n)) (mul_comm _ _)
    have hG : P.gvars c x (k+1) = fun a => Fin.snoc (α := fun _ => ℝ) (G a) (z a) := by
      funext a l
      refine Fin.lastCases ?_ (fun l => ?_) l
      · simp only [Fin.snoc_last, z]
      · simp only [Fin.snoc_castSucc, PrimitiveProgram.gvars, G]
    have hreg (b : ℕ) (hb : b ≤ k) :
        Outer.reg P.order (P.lineKernel c) (P.gvars c x (k+1)) b =
          Outer.reg P.order (P.lineKernel c) G b := by
      rw [hG]
      exact Outer.reg_snoc (r := P.order) (ψ := P.lineKernel c) G z b hb
    have row_g (K : ℕ) (a : Fin n) (l : Fin K) :
        P.rows K c x a (Fin.castAdd K l) = P.gvars c x K a l := by
      simp only [PrimitiveProgram.rows, Outer.row, Fin.append_left]
      rfl
    have row_r (K : ℕ) (a : Fin n) (l : Fin K) :
        P.rows K c x a (Fin.natAdd K l) = Outer.reg P.order (P.lineKernel c) (P.gvars c x K) l a := by
      simp only [PrimitiveProgram.rows, Outer.row, Fin.append_right]
    have hpre : prefixRows P ξ (k+1) = Fin.append
        (Fin.snoc (α := fun _ => Row M V S) (fun j : Fin k => prefixRows P ξ k (Fin.castAdd k j)) g)
        (Fin.snoc (α := fun _ => Row M V S) (fun j : Fin k => prefixRows P ξ k (Fin.natAdd k j)) H) := rfl
    rw [hpre]
    refine Fin.addCases (fun l => ?_) (fun l => ?_) j
    · rw [Fin.append_left, row_g, hG]
      beta_reduce
      refine Fin.lastCases ?_ (fun l => ?_) l
      · rw [Fin.snoc_last, Fin.snoc_last]
        exact hg
      · rw [Fin.snoc_castSucc, Fin.snoc_castSucc, ih i (Fin.castAdd k l), row_g]
    · rw [Fin.append_right, row_r]
      refine Fin.lastCases ?_ (fun l => ?_) l
      · rw [Fin.snoc_last]
        exact (hH i).trans (congrFun (hreg k le_rfl) i).symm
      · rw [Fin.snoc_castSucc, ih i (Fin.natAdd k l), row_r]
        exact (congrFun (hreg l l.isLt.le) i).symm

/-- A broadcast constant has no input coordinates. -/
private lemma kernels_const (a : ℝ) : (Row.const a : Row M V S).kernels SmoothKernel := by
  change SmoothKernel (fun _ : Fin 1 → Fin 0 → ℝ => a) ∧
    ∀ j : Fin 0, (Fin.elim0 j : Row M V S).kernels SmoothKernel
  exact ⟨⟨differentiable_const a, fun _ j => Fin.elim0 j⟩, fun j => Fin.elim0 j⟩

/-- A scaled coordinate has constant partial derivatives. -/
private lemma smooth_scaled_coord (s : ℝ) :
    SmoothKernel (fun z : Fin 1 → Fin 1 → ℝ => s * z 0 0) := by
  let outer : (Fin 1 → Fin 1 → ℝ) →L[ℝ] (Fin 1 → ℝ) := ContinuousLinearMap.proj 0
  let inner : (Fin 1 → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj 0
  let L := s • inner.comp outer
  change SmoothKernel (fun z => L z)
  refine ⟨L.differentiable, fun a j => ⟨0, 0, ?_⟩⟩
  intro x y
  simp only [slotPartial, L.fderiv, sub_self, abs_zero, zero_mul, le_refl]

theorem prefix_smooth (P : PrimitiveProgram M V (S+d)) (ξ : Fin d → ℝ) (k : ℕ)
    (h : ∀ j < k, SmoothKernel (instructionKernel P j)) (j : Fin (k+k)) :
    (prefixRows P ξ k j).kernels SmoothKernel := by
  revert h j
  induction k with
  | zero =>
    intro _ j
    exact Fin.elim0 j
  | succ k ih =>
    intro h j
    have hprev (l : Fin (k+k)) : (prefixRows P ξ k l).kernels SmoothKernel :=
      ih (fun b hb => h b (Nat.lt_trans hb (Nat.lt_succ_self k))) l
    let scalars := Fin.append (Row.scalar : Fin S → Row M V S) (fun j => Row.const (ξ j))
    let H := Row.outer (instructionKernel P k) (Fin.append (prefixRows P ξ k) scalars)
    have hH : H.kernels SmoothKernel := by
      refine ⟨h k (Nat.lt_succ_self k), fun l => ?_⟩
      refine Fin.addCases (fun l => ?_) (fun l => ?_) l
      · simpa only [Fin.append_left] using hprev l
      · simp only [Fin.append_right]
        refine Fin.addCases (fun l => ?_) (fun l => ?_) l
        · simp only [scalars, Fin.append_left, Row.kernels]
        · simpa only [scalars, Fin.append_right] using kernels_const (M := M) (V := V) (S := S) (ξ l)
    rw [prefixRows]
    refine Fin.addCases (fun l => ?_) (fun l => ?_) j
    · simp only [Fin.append_left]
      refine Fin.lastCases ?_ (fun l => ?_) l
      · rw [Fin.snoc_last]
        cases hs : P.step k with
        | input v => simp only [hs, Row.kernels]
        | register => simpa only [hs] using kernels_const (M := M) (V := V) (S := S) 0
        | matMul m tr s =>
          simp only [hs, Row.kernels, Row.point]
          exact ⟨smooth_scaled_coord s, fun _ => hH⟩
      · simpa only [Fin.snoc_castSucc] using hprev (Fin.castAdd k l)
    · simp only [Fin.append_right]
      refine Fin.lastCases ?_ (fun l => ?_) l
      · simpa only [Fin.snoc_last] using hH
      · simpa only [Fin.snoc_castSucc] using hprev (Fin.natAdd k l)

/-- Convergence for a supplied NE⊗OR⊤ representation at its input/output slots [thm:mulimit_anyarch].
    Identification with the printed operator recursion is open. -/
theorem primitive_architecture_mu_limit.{w} (P : PrimitiveProgram M V (S+d)) (k : ℕ)
    (hs : ∀ j < k, SmoothKernel (instructionKernel P j)) (ξ : Fin B → Fin d → ℝ)
    (out : Fin B → Fin (k+k)) (u : Routine M V S B) (hu : u.Regular)
    (q : Selection M V S T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    (∀ {n} (w : Weights M V S n) (b : Fin B),
      logits (fun a => prefixRows P (ξ a) k (out a)) w b =
        P.avg (fun z => z (out b)) (Fin.append w.scalar (ξ b)) w.toPrimitiveDraw) ∧
      MuLimit.{w} u (fun b => prefixRows P (ξ b) k (out b)) q := by
  constructor
  · intro n w b
    simp only [logits, Row.mean, PrimitiveProgram.avg, prefix_eval]
  · exact architecture_mu_limit u hu _ (fun b => prefix_smooth P (ξ b) k hs (out b)) q hq

end TensorEngine.Programs.Mu
