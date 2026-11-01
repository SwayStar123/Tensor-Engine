/- Time-varying sample losses executed by the GenX SGD operations, with fixed nonzero features. -/
import TensorEngine.Proofs.LongTraining.ConstantExec
import TensorEngine.Proofs.LongTraining.ContractProbability

open Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

/-- Executed SGD with constant activation one and a time-varying linear loss. -/
def noisyState (α : ℝ) (g : ℕ → ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) :
    ℕ → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => tState (fun _ => 1) (fun _ => 0) (fun _ => g 0) α T Ws 0
  | t + 1 =>
      (netStepU (fun _ => 1) (fun _ => 0) (fun _ => g t) α
        (noisyState α g T Ws t).2.1 (noisyState α g T Ws t).1 (noisyState α g T Ws t).2.2 ![1, 0],
       netStepW (fun _ => 1) (fun _ => 0) (fun _ => g t) α
        (noisyState α g T Ws t).2.1 (noisyState α g T Ws t).1 (noisyState α g T Ws t).2.2 ![1, 0],
       netStepV (fun _ => 1) (fun _ => g t) α
        (noisyState α g T Ws t).2.1 (noisyState α g T Ws t).1 (noisyState α g T Ws t).2.2 ![1, 0])

def noisyOut (α : ℝ) (g : ℕ → ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) : ℝ :=
  netOut (fun _ => 1) (noisyState α g T Ws t).2.1 (noisyState α g T Ws t).1
    (noisyState α g T Ws t).2.2 ![1, 0]

lemma noisyOut_step (α : ℝ) (g : ℕ → ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    noisyOut α g T Ws (t + 1) = noisyOut α g T Ws t - α * g t := by
  unfold noisyOut
  rw [noisyState]
  simpa only [one_pow, mul_one] using netOut_constant_step 1 (fun _ => 0) (fun _ => g t) α hn
    (noisyState α g T Ws t).2.1 (noisyState α g T Ws t).1 (noisyState α g T Ws t).2.2 ![1, 0]

lemma noisyOut_sum (α : ℝ) (g : ℕ → ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    noisyOut α g T Ws t = initOutput (fun _ => 0) (fun _ => g 0) α T Ws - α * ∑ s ∈ range t, g s := by
  induction t with
  | zero => simp [noisyOut, noisyState, initOutput]
  | succ t ih =>
    rw [noisyOut_step α g T hn Ws t, ih, sum_range_succ]
    ring

/-- Independent coordinates for all initial weights and every individual minibatch sample. -/
abbrev noiseIndex (n T B : ℕ) := Sum (Idx (tK T + 1) n) (Fin T × Fin B)

def initCoeff (n T : ℕ) (k : Idx (tK T + 1) n) : ℝ :=
  if k.1 = (⟨2, by have := tK_ge T; omega⟩ : Fin (tK T + 1)) then 1 / (Real.sqrt n * n) else 0

def noiseSample {n T B : ℕ} (z : noiseIndex n T B → ℝ) (t : ℕ) (b : Fin B) : ℝ :=
  if ht : t < T then z (Sum.inr (⟨t, ht⟩, b)) else 0

/-- The sample loss derivative has weak mean force and an ordinary average of B samples. -/
def noisyGradient (φ : ℝ) {n T B : ℕ} (z : noiseIndex n T B → ℝ) (t : ℕ) : ℝ :=
  -(φ / (Real.sqrt B * Real.sqrt T)) - (∑ b, noiseSample z t b) / B

/-- Terminal output at learning rate η√(B/T), on T minibatches of size B. -/
def noisyTerminal (η φ : ℝ) (n T B : ℕ) (z : noiseIndex n T B → ℝ) : ℝ :=
  noisyOut (η * Real.sqrt B / Real.sqrt T) (noisyGradient φ z) T (fun k => z (Sum.inl k)) T

lemma noiseSample_sum {n T B : ℕ} (z : noiseIndex n T B → ℝ) :
    (∑ t ∈ range T, ∑ b, noiseSample z t b) = ∑ p : Fin T × Fin B, z (Sum.inr p) := by
  rw [← Fin.sum_univ_eq_sum_range, Fintype.sum_prod_type]
  apply sum_congr rfl
  intro t ht
  simp [noiseSample, t.isLt]

/-- Exact affine functional of the initial Gaussian weights and the individual sample noises. -/
theorem noisyTerminal_eq_linear (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B)
    (z : noiseIndex n T B → ℝ) :
    noisyTerminal η φ n T B z = η * φ + (∑ k, z (Sum.inl k) * initCoeff n T k) +
      (∑ p : Fin T × Fin B, z (Sum.inr p) * (η / (Real.sqrt B * Real.sqrt T))) := by
  rw [noisyTerminal, noisyOut_sum _ _ _ hn, initOutput_eq]
  change (∑ k, z (Sum.inl k) * initCoeff n T k) -
    η * Real.sqrt B / Real.sqrt T * (∑ s ∈ range T, noisyGradient φ z s) = _
  simp only [noisyGradient, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, ← sum_div]
  rw [noiseSample_sum, ← sum_mul]
  have hB0 : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  have hBs : Real.sqrt (B : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast hB)
  have hTs : Real.sqrt (T : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast hT)
  have hBsq := Real.sq_sqrt (Nat.cast_nonneg B)
  have hTsq := Real.sq_sqrt (Nat.cast_nonneg T)
  field_simp
  ring_nf
  simp only [hBsq, hTsq]
  ring

#print axioms noisyTerminal_eq_linear

end TensorEngine.LongTraining
