/- Resampling and Cholesky limit definitions. -/
import TensorEngine.Proofs.Programs.CoreDefs

open MeasureTheory ProbabilityTheory
noncomputable section
namespace TensorEngine.Programs

/-- Cholesky / Gram-Schmidt coefficients of a Gram matrix Γ, within the instructions of one matrix
    (division by 0 is 0):
    L k s = (Γ k s − Σ_{t<s, mat t = mat k} L s t · L k t) / L s s   (s < k, mat s = mat k),
    L k k = √(Γ k k − Σ_{t<k, mat t = mat k} (L k t)²),  and 0 otherwise. -/
def cholRec {M : ℕ} (mat : ℕ → Fin M) (Γ : ℕ → ℕ → ℝ) (k s : ℕ) : ℝ :=
  if h : s < k then
    if mat s = mat k then
      (Γ k s - ∑ t : Fin s, if mat t = mat k then cholRec mat Γ s t * cholRec mat Γ k t else 0)
        / cholRec mat Γ s s
    else 0
  else if h' : s = k then
    Real.sqrt (Γ k k - ∑ t : Fin k, if mat t = mat k then cholRec mat Γ k t ^ 2 else 0)
  else 0
termination_by (k, s)
decreasing_by
  all_goals first
    | exact Prod.Lex.left _ _ h
    | exact Prod.Lex.right _ (t.isLt.trans_le le_rfl)
    | exact Prod.Lex.right _ t.isLt
    | (subst h'; exact Prod.Lex.right _ t.isLt)

/-- The resampled program: column t of E is a fresh N(0, I_n) vector for instruction t, and
    g^k = Σ_{t ≤ k} L k t · e^t with L the Cholesky coefficients of the inputs' empirical Gram matrix. -/
def resG {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    (k : ℕ) → (Fin n → Fin k → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun E i =>
      Fin.snoc (α := fun _ => ℝ) (resG mat σ φ n k (fun i' => Fin.init (E i')) i)
        (∑ t : Fin (k + 1),
          cholRec mat (empGram σ φ (resG mat σ φ n k (fun i' => Fin.init (E i')))) k t * E i t)

/-- Limit Gram matrix of the inputs when the first k G-vars are A ξ, ξ ~ N(0, I_k). -/
def limGram (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {k : ℕ} (A : Fin k → Fin k → ℝ) (a b : ℕ) : ℝ :=
  ∫ ξ, inp σ φ k a (mv A ξ) * inp σ φ k b (mv A ξ) ∂(stdPi k)

/-- The limit coefficient matrix after k instructions (lower triangular): the limit of the first k G-vars is
    `mv (limStage k) ξ`, ξ ~ N(0, I_k). Row k is the Cholesky row of the stage-k limit Gram matrix. -/
def limStage {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) :
    (k : ℕ) → Fin k → Fin k → ℝ
  | 0 => fun a => Fin.elim0 a
  | k + 1 => fun a t => Fin.lastCases (motive := fun _ => ℝ)
      (cholRec mat (limGram σ φ (limStage mat σ φ k)) k t)
      (fun a' => if h : (t : ℕ) < k then limStage mat σ φ k a' ⟨t, h⟩ else 0) a

/-- Nondegeneracy of the first K instructions (a hypothesis of this proof, not of the theorem in general):
    every limit pivot that a later use (before K) of the same matrix divides by is nonzero. Vacuous when the
    first K instructions use distinct matrices. -/
def NonDegenerate {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ j s, s < j → j < K → mat s = mat j → cholRec mat (limGram σ φ (limStage mat σ φ j)) s s ≠ 0

end TensorEngine.Programs
