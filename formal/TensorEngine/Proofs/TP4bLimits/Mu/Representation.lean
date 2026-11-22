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

theorem prefix_eval (P : PrimitiveProgram M V (S+d)) (ξ : Fin d → ℝ) (k : ℕ) {n : ℕ}
    (w : Weights M V S n) (i : Fin n) (j : Fin (k+k)) :
    (prefixRows P ξ k j).eval w i = P.rows k (Fin.append w.scalar ξ) w.toPrimitiveDraw i j := by
  sorry

theorem prefix_smooth (P : PrimitiveProgram M V (S+d)) (ξ : Fin d → ℝ) (k : ℕ)
    (h : ∀ j < k, SmoothKernel (instructionKernel P j)) (j : Fin (k+k)) :
    (prefixRows P ξ k j).kernels SmoothKernel := by
  sorry

/-- Theorem 2.9.25 for a supplied NE⊗OR⊤ representation and its actual input/output slots [thm:mulimit_anyarch]. -/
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
