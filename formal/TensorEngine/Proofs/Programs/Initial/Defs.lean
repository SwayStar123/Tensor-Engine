/- NETSOR⊤+ programs with initial vectors (TP4 Setup 7.2): d initial vectors whose rows v_j are iid N(μ, S)
   (Mathlib's `multivariateGaussian`, S possibly singular), independent of the matrices, read by every input and
   moment together with the earlier G-vars; and their encoding as a `GenX` program whose first d instructions
   are G-vars of d fresh matrices on the constant input 1 (iid N(0, 1) rows ξ_j), the later inputs and moments
   reading v_j = μ + A ξ_j (`encRow`). Imported by `Generated/ProgramsAS.lean`. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Programs.IV

open GenX

variable {M d n : ℕ}

/-- The moments with initial vectors V: m_b = (1/n) Σ_j ψ_b(m_(<b); v_j, g^(<b)_j) (0 beyond the array). -/
def momV (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (V : Fin n → Fin d → ℝ) {a : ℕ}
    (G : Fin n → Fin a → ℝ) (b : ℕ) : ℝ :=
  if h : b ≤ a then
    (∑ j, ψ b (fun c : Fin b => momV ψ V G c) (Fin.append (V j) fun c => G j (Fin.castLE h c))) / n
  else 0
termination_by b
decreasing_by exact c.isLt

/-- The input of instruction k: x̃^k_j = σ_k φ_k(m_(<k); v_j, g^(<k)_j). -/
def inpV (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (V : Fin n → Fin d → ℝ) {k : ℕ}
    (G : Fin n → Fin k → ℝ) : Fin n → ℝ :=
  fun j => σ k * φ k (fun b : Fin k => momV ψ V G b) (Fin.append (V j) (G j))

/-- The executed program with initial vectors V: g^k = (1/√n) W_(mat k) x̃^k, or (1/√n) Wᵀ x̃^k when `tr k`. -/
def gvarsV (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
    (n : ℕ) (V : Fin n → Fin d → ℝ) : (k : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsV mat tr σ φ ψ n V k Ws i)
      ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (inpV σ φ ψ V (gvarsV mat tr σ φ ψ n V k Ws))
        else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (inpV σ φ ψ V (gvarsV mat tr σ φ ψ n V k Ws))) i)

/-- φ is pseudo-Lipschitz jointly in (moments, initial-vector row, G-var row). -/
def JointPLV (φ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) : Prop :=
  ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz
    (fun w : Fin (k + (d + k)) → ℝ => φ k (fun b => w (Fin.castAdd (d + k) b)) fun c => w (Fin.natAdd k c)) L p

/-- The law N(μ, S) of one row of the initial vectors. -/
def ivRow (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) : Measure (Fin d → ℝ) :=
  (multivariateGaussian (WithLp.toLp 2 μ) S).map WithLp.ofLp

/-- Initial vectors with iid N(μ, S) rows, independent of M matrices with iid N(0, 1) entries. -/
def ivLaw (M n : ℕ) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) :
    Measure ((Fin n → Fin d → ℝ) × (Idx M n → ℝ)) :=
  (Measure.pi fun _ : Fin n => ivRow μ S).prod (matsLaw M n)

instance (M n : ℕ) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) : IsProbabilityMeasure (ivLaw M n μ S) := by
  haveI : IsProbabilityMeasure (ivRow μ S) := by
    unfold ivRow
    exact (Measure.isProbabilityMeasure_map_iff (WithLp.measurable_ofLp 2 (Fin d → ℝ)).aemeasurable).2 inferInstance
  unfold ivLaw
  infer_instance

/-! ### The encoding -/

/-- Instruction k < d uses the fresh matrix M + k; instruction d + k uses `mat k`. -/
def encMat (mat : ℕ → Fin M) (d k : ℕ) : Fin (M + d) :=
  if h : k < d then ⟨M + k, by omega⟩ else Fin.castAdd d (mat (k - d))

/-- The first d instructions are forward. -/
def encTr (tr : ℕ → Bool) (d k : ℕ) : Bool := if k < d then false else tr (k - d)

/-- The first d instructions have σ = 1. -/
def encSig (σ : ℕ → ℝ) (d k : ℕ) : ℝ := if k < d then 1 else σ (k - d)

/-- The row (μ + A ξ, g^(<k)) of the program with initial vectors, read from a row u = (ξ, g, ...) of the
    encoding. -/
def encRow (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) {a : ℕ} (u : Fin a → ℝ) (k : ℕ) : Fin (d + k) → ℝ :=
  fun c => if h : (c : ℕ) < d then μ ⟨c, h⟩ + ∑ l : Fin d, A ⟨c, h⟩ l * eg u l else eg u c

/-- The encoded inputs: 1 for the first d instructions, then φ at the shifted moments and the row `encRow`. -/
def encPhi (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) :
    (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun a m u => if d ≤ a then φ (a - d) (fun c => eg m (d + c)) (encRow μ A u (a - d)) else 1

/-- The encoded moments: 0 for the first d, then ψ at the shifted moments and the row `encRow`. -/
def encPsi (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) :
    (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun a m u => if d ≤ a then ψ (a - d) (fun c => eg m (d + c)) (encRow μ A u (a - d)) else 0

/-- The G-vars of the fresh matrices on the constant input 1: ξ_ji = (1/√n) Σ_l W_(M+i) j l. -/
def xiOf (Ws : Idx (M + d) n → ℝ) (j : Fin n) (i : Fin d) : ℝ :=
  Ops.linear (1 / Real.sqrt n) (blk Ws (Fin.natAdd M i)) (fun _ => 1) j

/-- The initial vectors of the encoding: v_j = μ + A ξ_j. -/
def vOf (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (Ws : Idx (M + d) n → ℝ) : Fin n → Fin d → ℝ :=
  fun j => μ + A *ᵥ xiOf Ws j

/-- The first M matrices. -/
def restr (Ws : Idx (M + d) n → ℝ) : Idx M n → ℝ := fun c => Ws (Fin.castAdd d c.1, c.2)

/-- The limit parameters of the encoding (horizon d + K) at stage b. -/
abbrev thetaV (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
    (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (K b : ℕ) : GenX.ParG b :=
  GenX.thetaStarG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) b

/-- The limit row (v, g^(<K)) of the program with initial vectors, as a function of ξ ~ N(0, I_(d+K)). -/
def zV (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
    (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (K : ℕ) (ξ : Fin (d + K) → ℝ) : Fin (d + K) → ℝ :=
  encRow μ A (GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (d + K) (thetaV mat tr σ φ ψ μ A K (d + K)) ξ) K

/-- The limit of moment b: E ψ_b(m*_(<b); Z^(b)) at the limit row of stage d + b. -/
def momLimV (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
    (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (K b : ℕ) : ℝ :=
  ∫ ξ, encPsi μ A ψ (d + b) (fun c => GenX.pg (thetaV mat tr σ φ ψ μ A K (d + b)) 4 c c)
    (GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (d + b) (thetaV mat tr σ φ ψ μ A K (d + b)) ξ)
    ∂(stdPi (d + b))

end TensorEngine.Programs.IV
