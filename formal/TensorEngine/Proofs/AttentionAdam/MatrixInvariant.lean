/- A reusable execution invariant for one matrix updated by Adam. -/
import TensorEngine.Proofs.AttentionAdam.OuterExec
import TensorEngine.Proofs.Programs.Adam.Exec

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam

private lemma ema_succ (β : ℝ) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    AdamMlp.ema β g = β * AdamMlp.ema β (fun r : Fin t => g (Fin.castSucc r)) +
      (1 - β) * g (Fin.last t) := by
  unfold AdamMlp.ema
  rw [Fin.sum_univ_castSucc, Finset.mul_sum]
  simp only [Fin.coe_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [show t - (r : ℕ) = (t - 1 - (r : ℕ)) + 1 by omega, pow_succ]
  ring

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
  induction s with
  | zero => simp [matrixRun, matrixInit, AdamMlp.ema]
  | succ s ih =>
      rcases ih with ⟨hfirst, hsecond, hweight⟩
      refine ⟨fun i j => ?_, fun i j => ?_, fun i j => ?_⟩
      · simp only [matrixRun, matrixStep]
        rw [ema_succ, hfirst]
        rfl
      · simp only [matrixRun, matrixStep]
        rw [ema_succ, hsecond]
        rfl
      · simp only [matrixRun, matrixStep]
        have hup : Training.adamUpd c.β₁ c.β₂ c.ε (s + 1)
            (c.β₁ * (matrixRun c lr g W₀ s).first i j + (1 - c.β₁) * g s i j)
            (c.β₂ * (matrixRun c lr g W₀ s).second i j +
              (1 - c.β₂) * (g s i j * g s i j)) =
            AdamMlp.adS c (fun r : Fin (s + 1) => g r i j) := by
          rw [hfirst, hsecond]
          unfold AdamMlp.adS
          congr 2
          · exact (ema_succ c.β₁ (fun r : Fin (s + 1) => g r i j)).symm
          · exact (ema_succ c.β₂ (fun r : Fin (s + 1) => g r i j * g r i j)).symm
        rw [hup, hweight, Fin.sum_univ_castSucc]
        have hsum : (∑ q : Fin s, AdamMlp.adS c (fun r : Fin (q + 1) => g r i j)) =
            ∑ q : Fin s, AdamMlp.adS c (fun r : Fin (Fin.castSucc q + 1) => g r i j) := by
          refine Finset.sum_congr rfl fun q _ => ?_
          congr 1
        have hlast : AdamMlp.adS c (fun r : Fin (s + 1) => g r i j) =
            AdamMlp.adS c (fun r : Fin (Fin.last s + 1) => g r i j) := by
          congr 1
        rw [hsum, hlast]
        ring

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

/-- The scaled Adam update: width factors C of the gradient and of epsilon cancel. -/
lemma adS_scale (a : AdamMlp.Cfg) {C : ℝ} (hC : 0 < C) {t : ℕ} (g : Fin t → ℝ) :
    AdamMlp.adS { a with ε := a.ε / C } (fun r => g r / C) = AdamMlp.adS a g := by
  have e1 : AdamMlp.ema a.β₁ (fun r => g r / C) = AdamMlp.ema a.β₁ g / C := by
    unfold AdamMlp.ema
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun r _ => by ring
  have e2 : AdamMlp.ema a.β₂ (fun r => g r / C * (g r / C)) = AdamMlp.ema a.β₂ (fun r => g r * g r) / C ^ 2 := by
    unfold AdamMlp.ema
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun r _ => by field_simp
  unfold AdamMlp.adS
  rw [e1, e2]
  exact AdamMlp.adamUpd_scale' _ _ _ _ hC _ _

/-- A matrix run on gradients G/C with epsilon ε/C is the initial matrix minus lr times the Adam updates of G. -/
lemma weight_of_grad (a : AdamMlp.Cfg) {m k t : ℕ} (lr : ℝ) {C : ℝ} (hC : 0 < C) (W : Fin m → Fin k → ℝ)
    (g G : ℕ → Fin m → Fin k → ℝ) (hg : ∀ r < t, ∀ i j, g r i j = G r i j / C) (i : Fin m) (j : Fin k) :
    (matrixRun { a with ε := a.ε / C } lr g W t).weight i j =
      W i j - lr * ∑ s : Fin t, AdamMlp.adS a (fun r : Fin (s + 1) => G r i j) := by
  rw [(matrixRun_invariant _ lr g W t).2.2 i j]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [← adS_scale a hC]
  congr 1
  funext r
  exact hg r (by have := r.isLt; have := s.isLt; omega) i j

end TensorEngine.Programs.AttentionAdam
