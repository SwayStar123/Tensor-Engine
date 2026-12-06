/- A reusable execution invariant for one matrix updated by Adam. -/
import TensorEngine.Proofs.AttentionAdam.OuterExec
import TensorEngine.Proofs.Programs.Adam.History

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam

/-- Weight and the two entrywise EMA states of one matrix. -/
structure MatrixState (m n : ℕ) where
  weight : Fin m → Fin n → ℝ
  first : Fin m → Fin n → ℝ
  second : Fin m → Fin n → ℝ

/-- Zero-moment initialization of a matrix. -/
def matrixInit {m n : ℕ} (W₀ : Fin m → Fin n → ℝ) : MatrixState m n :=
  ⟨W₀, 0, 0⟩

/-- One Adam update, with epsilon outside the square root. -/
def matrixStep (c : AdamMlp.Cfg) {m n : ℕ} (lr : ℝ) (s : ℕ)
    (g : Fin m → Fin n → ℝ) (M : MatrixState m n) : MatrixState m n :=
  let first := fun i j => c.β₁ * M.first i j + (1 - c.β₁) * g i j
  let second := fun i j => c.β₂ * M.second i j + (1 - c.β₂) * (g i j * g i j)
  { weight := fun i j => M.weight i j - lr * Training.adamUpd c.β₁ c.β₂ c.ε (s + 1)
      (first i j) (second i j), first := first, second := second }

/-- Execute a prefix of a supplied gradient stream. -/
def matrixRun (c : AdamMlp.Cfg) {m n : ℕ} (lr : ℝ)
    (g : ℕ → Fin m → Fin n → ℝ) (W₀ : Fin m → Fin n → ℝ) : ℕ → MatrixState m n
  | 0 => matrixInit W₀
  | s + 1 => matrixStep c lr s (g s) (matrixRun c lr g W₀ s)

/-- One-matrix invariant: the carried moments are precisely the EMAs and the weight is the initial matrix minus
the sum of Adam directions. -/
theorem matrixRun_invariant (c : AdamMlp.Cfg) {m n : ℕ} (lr : ℝ)
    (g : ℕ → Fin m → Fin n → ℝ) (W₀ : Fin m → Fin n → ℝ) (s : ℕ) :
    let M := matrixRun c lr g W₀ s
    (∀ i j, M.first i j = AdamMlp.ema c.β₁ (fun r : Fin s => g r i j)) ∧
    (∀ i j, M.second i j = AdamMlp.ema c.β₂ (fun r : Fin s => g r i j * g r i j)) ∧
    (∀ i j, M.weight i j = W₀ i j - lr * ∑ q : Fin s,
      AdamMlp.adS c (fun r : Fin (q + 1) => g r i j)) := by
  have H (i : Fin m) (j : Fin n) := AdamMlp.entryTrace c lr (C := 1) zero_lt_one
    (fun s => (matrixRun c lr g W₀ s).weight i j)
    (fun s => (matrixRun c lr g W₀ s).first i j)
    (fun s => (matrixRun c lr g W₀ s).second i j)
    (fun s => g s i j) rfl rfl (t := s)
    (fun r _ => by simp only [matrixRun, matrixStep, div_one])
    (fun r _ => by simp only [matrixRun, matrixStep, div_one])
    (fun r _ => by simp only [matrixRun, matrixStep, div_one])
  refine ⟨fun i j => ?_, fun i j => ?_, fun i j => (H i j).2.2⟩
  · simpa only [div_one] using (H i j).1
  · simpa only [one_pow, div_one] using (H i j).2.1

/-- Instantiating the invariant with rank-S gradients identifies the executed matrix with `trained`. -/
theorem matrixRun_rankS (c : AdamMlp.Cfg) {S t m n : ℕ} (lr : ℝ)
    (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
    (W₀ : Fin m → Fin n → ℝ) :
    (matrixRun c lr (fun r i j => if h : r < t then ∑ p, left ⟨r, h⟩ p i * right ⟨r, h⟩ p j else 0) W₀ t).weight =
      trained c W₀ left right lr := by
  funext i j
  rw [(matrixRun_invariant c lr _ W₀ t).2.2 i j]
  unfold trained directions
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  congr 1
  funext r
  unfold gradHist
  rw [dif_pos (by omega)]
  congr 2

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

/-! ### Width factors cancel -/

/-- A matrix run on gradients G/C with epsilon ε/C is the initial matrix minus lr times the Adam updates of G. -/
lemma weight_of_grad (a : AdamMlp.Cfg) {m k t : ℕ} (lr : ℝ) {C : ℝ} (hC : 0 < C) (W : Fin m → Fin k → ℝ)
    (g G : ℕ → Fin m → Fin k → ℝ) (hg : ∀ r < t, ∀ i j, g r i j = G r i j / C) (i : Fin m) (j : Fin k) :
    (matrixRun { a with ε := a.ε / C } lr g W t).weight i j =
      W i j - lr * ∑ s : Fin t, AdamMlp.adS a (fun r : Fin (s + 1) => G r i j) := by
  exact AdamMlp.entryWeight a lr hC
    (fun r => (matrixRun { a with ε := a.ε / C } lr g W r).weight i j)
    (fun r => (matrixRun { a with ε := a.ε / C } lr g W r).first i j)
    (fun r => (matrixRun { a with ε := a.ε / C } lr g W r).second i j)
    (fun r => g r i j) (fun r => G r i j)
    rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => hg r hr i j)

end TensorEngine.Programs.AttentionAdam
