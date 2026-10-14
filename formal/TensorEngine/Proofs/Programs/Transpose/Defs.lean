/- Definitions for NETSOR⊤ programs (Tensor Programs II/III: transposed uses of a matrix), the minimal class in
   which every matrix is used at most once forward and at most once transposed, the forward use first (one
   forward pass followed by one backward pass at init). Imported by `Generated/Programs.lean`.

   * `gvarsT`: the executed program; instruction k computes `Ops.linear (σ k/√n) W_(mat k) x^k` or, when
     `tr k`, `Ops.linearT (σ k/√n) W_(mat k) x^k` = (σ k/√n) Wᵀ x^k.
   * `resT`: the resampled program (exact in law at every n): a transposed use of a matrix whose forward use was
     instruction s produces g^k = b̂_k x̃^s + â_k e^k with â_k = ‖x̃^k‖_n and
     b̂_k = (⟨g^s, x̃^k⟩_n − â_k ⟨x̃^s, e^k⟩_n) / ‖x̃^s‖_n² (b̂_k x̃^s is the finite-n "Ż" term); every other use
     produces â_k e^k.
   * `phiT`, `thetaStar`: the limit: Z = phiT k θ* ξ, ξ ~ N(0, I_k), θ*_k = (a*_k, b*_k),
     a*_k = √(E x̃^k(Z)²), b*_k = E[Z_s x̃^k(Z)] / E[x̃^s(Z)²] (the Ż coefficient; 0 for forward uses). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ}

/-- The executed program with transposes: `gvarsT … k Ws i = (g^0_i, ..., g^(k-1)_i)`. -/
def gvarsT (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    (k : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr σ φ n k Ws i)
      ((if tr k then Ops.linearT (σ k / Real.sqrt n) (blk Ws (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k Ws j))
        else Ops.linear (σ k / Real.sqrt n) (blk Ws (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k Ws j))) i)

/-- Among the first K instructions every matrix is used at most once forward and at most once transposed, the
    forward use first: for two uses s < k < K of one matrix, s is forward and k transposed. -/
def FwdThenBwd (mat : ℕ → Fin M) (tr : ℕ → Bool) (K : ℕ) : Prop :=
  ∀ s k, s < k → k < K → mat s = mat k → tr s = false ∧ tr k = true

/-- The input of the earlier use of instruction k's matrix (0 if none), read from a row u. -/
def partIn (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  ∑ s : Fin k, if mat s = mat k then inp σ φ k s u else 0

/-- The output of the earlier use of instruction k's matrix (0 if none), read from a row u. -/
def partOut (mat : ℕ → Fin M) (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  ∑ s : Fin k, if mat s = mat k then u s else 0

/-- â_k = ‖x̃^k‖_n. -/
def aHat (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n k : ℕ} (G : Fin n → Fin k → ℝ) : ℝ :=
  Real.sqrt ((∑ i, inp σ φ k k (G i) ^ 2) / n)

/-- b̂_k = (⟨g^s, x̃^k⟩_n − â_k ⟨x̃^s, e⟩_n) / ‖x̃^s‖_n² for a transposed use (0 for a forward use). -/
def bHat (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n k : ℕ}
    (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) : ℝ :=
  if tr k then
    ((∑ i, partOut mat k (G i) * inp σ φ k k (G i)) / n
        - aHat σ φ G * ((∑ i, partIn mat σ φ k (G i) * e i) / n))
      / ((∑ i, partIn mat σ φ k (G i) ^ 2) / n)
  else 0

/-- The resampled program: column t of E is a fresh N(0, I_n) vector for instruction t. -/
def resT (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    (k : ℕ) → (Fin n → Fin k → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun E i =>
      Fin.snoc (α := fun _ => ℝ) (resT mat tr σ φ n k (fun i' => Fin.init (E i')) i)
        (bHat mat tr σ φ (resT mat tr σ φ n k (fun i' => Fin.init (E i'))) (fun i' => E i' (Fin.last k))
            * partIn mat σ φ k (resT mat tr σ φ n k (fun i' => Fin.init (E i')) i)
          + aHat σ φ (resT mat tr σ φ n k (fun i' => Fin.init (E i'))) * E i (Fin.last k))

/-- The row map: coordinate k of the program as a function of the parameters θ_t = (a_t, b_t) and a row e:
    Z_k = b_k x̃^s(Z) + a_k e_k. -/
def phiT (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) :
    (k : ℕ) → (Fin k → ℝ × ℝ) → (Fin k → ℝ) → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun θ e => Fin.snoc (α := fun _ => ℝ) (phiT mat σ φ k (Fin.init θ) (Fin.init e))
      ((θ (Fin.last k)).2 * partIn mat σ φ k (phiT mat σ φ k (Fin.init θ) (Fin.init e))
        + (θ (Fin.last k)).1 * e (Fin.last k))

/-- The limit parameters: a*_k = √(E x̃^k(Z)²), b*_k = E[Z_s x̃^k(Z)] / E[x̃^s(Z)²] for a transposed use. -/
def thetaStar (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) :
    (k : ℕ) → Fin k → ℝ × ℝ
  | 0 => fun a => Fin.elim0 a
  | k + 1 => Fin.snoc (α := fun _ => ℝ × ℝ) (thetaStar mat tr σ φ k)
      (Real.sqrt (∫ ξ, inp σ φ k k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ^ 2 ∂(stdPi k)),
        if tr k then
          (∫ ξ, partOut mat k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ)
              * inp σ φ k k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k))
            / ∫ ξ, partIn mat σ φ k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ^ 2 ∂(stdPi k)
        else 0)

/-- Nondegeneracy of the first K instructions (a hypothesis of this proof): the forward input of a matrix that is
    later (before K) used transposed has nonzero limit mean square. -/
def NonDegenerateT (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ k, k < K → tr k = true → (∃ s < k, mat s = mat k) →
    ∫ ξ, partIn mat σ φ k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ^ 2 ∂(stdPi k) ≠ 0

end TensorEngine.Programs
