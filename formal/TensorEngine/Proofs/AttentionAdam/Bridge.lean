/- Rank-S gradient factors and matrix-action bridge for the executed attention Adam run. -/
import TensorEngine.Proofs.AttentionAdam.OuterExec
import TensorEngine.Proofs.AttentionAdam.Run

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam

open AttnNet

variable {S n : ℕ}

/-- The same identification when the supplied stream is only specified on the executed prefix. -/
theorem matrixRun_rankS_of_eq (c : AdamMlp.Cfg) {S t m n : ℕ} (lr : ℝ)
    (g : ℕ → Fin m → Fin n → ℝ)
    (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
    (W₀ : Fin m → Fin n → ℝ)
    (hg : ∀ r : Fin t, ∀ i j, g r i j = ∑ p, left r p i * right r p j) :
    (matrixRun c lr g W₀ t).weight = trained c W₀ left right lr := by
  funext i j
  rw [(matrixRun_invariant c lr g W₀ t).2.2 i j]
  unfold trained directions
  congr 2
  refine Finset.sum_congr rfl fun q _ ↦ ?_
  congr 1
  funext r
  unfold gradHist
  exact hg (Fin.castLE (Nat.succ_le_iff.mpr q.isLt) r) i j

/-- Instantiating the invariant with rank-S gradients identifies the executed matrix with `trained`. -/
theorem matrixRun_rankS (c : AdamMlp.Cfg) {S t m n : ℕ} (lr : ℝ)
    (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
    (W₀ : Fin m → Fin n → ℝ) :
    (matrixRun c lr (fun r i j => if h : r < t then ∑ p, left ⟨r, h⟩ p i * right ⟨r, h⟩ p j else 0) W₀ t).weight =
      trained c W₀ left right lr :=
  matrixRun_rankS_of_eq c lr _ left right W₀ fun r _ _ => dif_pos r.isLt

/-- The left and right factors of each attention matrix gradient. -/
def qLeft (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W : NW n) :=
  fun p i ↦ bQ dl W H p i * (1 / Real.sqrt n)

def kLeft (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W : NW n) :=
  fun p i ↦ bK dl W H p i * (1 / Real.sqrt n)

def vLeft (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W : NW n) :=
  fun p i ↦ bV dl W H p i * (1 / Real.sqrt n)

def oLeft (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W : NW n) :=
  fun p i ↦ bY dl W H p i * (1 / Real.sqrt n)

def readoutLeft (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W : NW n) :=
  fun p i ↦ dl p (nF W H p) * nY W H p i * (1 / (n : ℝ))

def unitRight : Fin S → Fin 1 → ℝ := fun _ _ ↦ 1

/-- Every executed attention gradient is exactly a sum of `S` outer products. -/
theorem gradient_rankS (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W : NW n) :
    (∀ i j, gWQ dl W H i j = ∑ p, qLeft dl H W p i * H p j) ∧
    (∀ i j, gWK dl W H i j = ∑ p, kLeft dl H W p i * H p j) ∧
    (∀ i j, gWV dl W H i j = ∑ p, vLeft dl H W p i * H p j) ∧
    (∀ i j, gWO dl W H i j = ∑ p, oLeft dl H W p i * nA W H p j) ∧
    (∀ i j, gv dl W H i = ∑ p, readoutLeft dl H W p i * unitRight p j) := by
  refine ⟨fun i j ↦ ?_, fun i j ↦ ?_, fun i j ↦ ?_, fun i j ↦ ?_, fun i j ↦ ?_⟩
  · unfold gWQ qLeft
    exact Finset.sum_congr rfl fun p _ ↦ by ring
  · unfold gWK kLeft
    exact Finset.sum_congr rfl fun p _ ↦ by ring
  · unfold gWV vLeft
    exact Finset.sum_congr rfl fun p _ ↦ by ring
  · unfold gWO oLeft
    exact Finset.sum_congr rfl fun p _ ↦ by ring
  · unfold gv readoutLeft unitRight
    exact Finset.sum_congr rfl fun p _ ↦ by ring

/-- At every step, all five executed parameters are their rank-S history formulas. -/
theorem run_weights_rankS (c : AdamMlp.Cfg) (lr eps : Fin 5 → ℝ)
    (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ) (W₀ : NW n) (t : ℕ) :
    let hist := fun r ↦ (run c lr eps dl H W₀ r).weights
    let current := run c lr eps dl H W₀ t
    current.WQ.weight = trained ({ c with ε := eps 0 }) W₀.WQ
      (fun r : Fin t ↦ qLeft dl H (hist r)) (fun _ : Fin t ↦ H) (lr 0) ∧
    current.WK.weight = trained ({ c with ε := eps 1 }) W₀.WK
      (fun r : Fin t ↦ kLeft dl H (hist r)) (fun _ : Fin t ↦ H) (lr 1) ∧
    current.WV.weight = trained ({ c with ε := eps 2 }) W₀.WV
      (fun r : Fin t ↦ vLeft dl H (hist r)) (fun _ : Fin t ↦ H) (lr 2) ∧
    current.WO.weight = trained ({ c with ε := eps 3 }) W₀.WO
      (fun r : Fin t ↦ oLeft dl H (hist r)) (fun r : Fin t ↦ nA (hist r) H) (lr 3) ∧
    current.v.weight = trained ({ c with ε := eps 4 }) (fun i _ ↦ W₀.v i)
      (fun r : Fin t ↦ readoutLeft dl H (hist r)) (fun _ : Fin t ↦ unitRight) (lr 4) := by
  dsimp only
  rcases run_matrix_invariant c lr eps dl H W₀ t with ⟨hQ, hK, hV, hO, hv⟩
  have factors (r : Fin t) := gradient_rankS dl H ((run c lr eps dl H W₀ r).weights)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [congrArg MatrixState.weight hQ]
    exact matrixRun_rankS_of_eq _ _ _ _ _ _ (fun r ↦ (factors r).1)
  · rw [congrArg MatrixState.weight hK]
    exact matrixRun_rankS_of_eq _ _ _ _ _ _ (fun r ↦ (factors r).2.1)
  · rw [congrArg MatrixState.weight hV]
    exact matrixRun_rankS_of_eq _ _ _ _ _ _ (fun r ↦ (factors r).2.2.1)
  · rw [congrArg MatrixState.weight hO]
    exact matrixRun_rankS_of_eq _ _ _ _ _ _ (fun r ↦ (factors r).2.2.2.1)
  · rw [congrArg MatrixState.weight hv]
    exact matrixRun_rankS_of_eq _ _ _ _ _ _ (fun r ↦ (factors r).2.2.2.2)

end TensorEngine.Programs.AttentionAdam
