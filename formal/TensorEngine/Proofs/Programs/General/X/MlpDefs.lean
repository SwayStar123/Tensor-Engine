/- NETSOR⊤+ instance: definitions of the program of one μP SGD step of an MLP with an n x n hidden matrix (the
   statements are in `MlpStep.lean`, which documents the program). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.Programs.GenX

/-- A Lipschitz function ℝ → ℝ. -/
def Lip (g : ℝ → ℝ) : Prop := ∃ L, 0 ≤ L ∧ ∀ x y, |g x - g y| ≤ L * |x - y|

lemma lip_relu : Lip Ops.relu :=
  ⟨1, zero_le_one, fun x y => by
    simpa [Ops.relu_real] using abs_max_sub_max_le_abs x y 0⟩

lemma lip_const_mul (r : ℝ) : Lip fun z => r * z :=
  ⟨|r|, abs_nonneg r, fun x y => by rw [← mul_sub, abs_mul]⟩

lemma lip_neg : Lip fun z : ℝ => -z :=
  ⟨1, zero_le_one, fun x y => by rw [neg_sub_neg, abs_sub_comm, one_mul]⟩

lemma Lip.continuous {g : ℝ → ℝ} (hg : Lip g) : Continuous g := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine Metric.continuous_iff.2 fun x ε hε => ⟨ε / (L + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  calc |g y - g x| ≤ L * |y - x| := hL y x
    _ ≤ L * (ε / (L + 1)) := mul_le_mul_of_nonneg_left hy.le hL0
    _ < ε := by
        rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith

/-- The squared loss's derivative f − y is Lipschitz. -/
lemma lip_sub (y : ℝ) : Lip fun f : ℝ => f - y := ⟨1, zero_le_one, fun x z => by simp⟩

/-- A constant times a finite sum of Lipschitz functions is Lipschitz. -/
lemma lip_const_mul_sum {ι : Type*} (S : Finset ι) (c : ℝ) {g : ι → ℝ → ℝ} (hg : ∀ i, Lip (g i)) :
    Lip fun x => c * ∑ i ∈ S, g i x := by
  choose L hL0 hL using hg
  refine ⟨|c| * ∑ i ∈ S, L i, mul_nonneg (abs_nonneg c) (Finset.sum_nonneg fun i _ => hL0 i), fun x y => ?_⟩
  rw [← mul_sub, ← Finset.sum_sub_distrib, abs_mul, mul_assoc, Finset.sum_mul]
  gcongr
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hL i x y)

section Mlp

variable (act dact dl : ℝ → ℝ) (ρ s η : ℝ)

/-- Matrices: 0 = A, 1 = B (the input layer on ξ, ξ̄), 2 = C (readout weights), 3 = W (the n x n hidden matrix,
    used at instructions 3 (forward), 5 (transposed), 6 (forward)), 4 = D (placeholder). -/
def mlpMat (k : ℕ) : Fin 5 := if k = 5 ∨ k = 6 then 3 else if h : k < 5 then ⟨k, h⟩ else 4

/-- Instruction 5 is the transposed use. -/
def mlpTr (k : ℕ) : Bool := decide (k = 5)

/-- The first-layer pre-activation on ξ̄ after the step: h̄1' = ρ h1 + s g1 − η ρ g5 act'(h1). -/
def hbarNew (u0 u1 u5 : ℝ) : ℝ := ρ * u0 + s * u1 - η * ρ * u5 * dact u0

/-- The inputs: x^3 = act(g0), x^5 = δh2 = ℓ'(m4) g2 act'(g3), x^6 = act(h̄1'), constant 1 otherwise. -/
def mlpPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if k = 3 then act (eg u 0)
  else if k = 5 then dl (eg m 4) * eg u 2 * dact (eg u 3)
  else if k = 6 then act (hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5))
  else 1

/-- The moments: m4 = f, m5 = ms(δh2), m6 = ⟨act(h1), act(h̄1')⟩_n, m7 = f' (0 otherwise). -/
def mlpPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if k = 4 then eg u 2 * act (eg u 3)
  else if k = 5 then (dl (eg m 4) * eg u 2 * dact (eg u 3)) * (dl (eg m 4) * eg u 2 * dact (eg u 3))
  else if k = 6 then act (eg u 0) * act (hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5))
  else if k = 7 then (eg u 2 - η * dl (eg m 4) * act (eg u 3))
      * act (eg u 6 - η * eg m 6 * dl (eg m 4) * eg u 2 * dact (eg u 3))
  else 0

end Mlp

/-! ### The executed network and its SGD step

   x ∈ ℝ² is the input (the program uses x = (1, 0) for training and x̄ = (ρ, s) for evaluation). Weights
   U : n × 2, W : n × n, v : n. Forward: h1 = `Ops.linear 1 U x`, h2 = `Ops.linear (1/√n) W act(h1)`,
   f = `Ops.linear (1/n) [v] act(h2)`. Backward (the derivatives of ℓ ∘ f, `MlpNet.lean`):
   ∂L/∂v_i = ℓ'(f) act(h2_i)/n, ∂L/∂W_ij = δh2_i act(h1_j)/(n √n), ∂L/∂U_ij = δx1_i act'(h1_i) x_j / n with
   δh2 = ℓ'(f) v act'(h2) and δx1 = `Ops.linearT (1/√n) W δh2`. One SGD step: learning rate η n on every weight. -/

section Net

variable (act dact dl : ℝ → ℝ) {n : ℕ}

/-- First-layer pre-activation h1 = `Ops.linear 1 U x`. -/
def netH1 (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ := Ops.linear 1 U x

/-- Hidden pre-activation h2 = `Ops.linear (1/√n) W act(h1)`. -/
def netH2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) W (fun j => act (netH1 U x j))

/-- Output f = `Ops.linear (1/n) [v] act(h2)` (μP readout multiplier 1/n). -/
def netOut (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (fun i => act (netH2 act W U x i)) 0

/-- The backprop signal at h2, scaled by n: δh2 = ℓ'(f) v act'(h2) (so ∂L/∂h2 = δh2 / n). -/
def netDelta2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => dl (netOut act W U v x) * v i * dact (netH2 act W U x i)

/-- Backprop through Wᵀ: δx1 = `Ops.linearT (1/√n) W δh2` (so ∂L/∂act(h1) = δx1 / n). -/
def netDx1 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) W (netDelta2 act dact dl W U v x)

/-- ∂L/∂v_i = ℓ'(f) act(h2_i) / n. -/
def netGradV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => dl (netOut act W U v x) * (1 / (n : ℝ)) * act (netH2 act W U x i)

/-- ∂L/∂W_ij = δh2_i act(h1_j) / (n √n). -/
def netGradW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => 1 / (n : ℝ) * netDelta2 act dact dl W U v x i * act (netH1 U x j) * (1 / Real.sqrt n)

/-- ∂L/∂U_ij = δx1_i act'(h1_i) x_j / n. -/
def netGradU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin 2 → ℝ :=
  fun i j => 1 / (n : ℝ) * netDx1 act dact dl W U v x i * dact (netH1 U x i) * x j

variable (η : ℝ)

/-- U after one SGD step (learning rate η n). -/
def netStepU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin 2 → ℝ :=
  fun i j => U i j - η * n * netGradU act dact dl W U v x i j

/-- W after one SGD step (learning rate η n). -/
def netStepW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => W i j - η * n * netGradW act dact dl W U v x i j

/-- v after one SGD step (learning rate η n). -/
def netStepV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => v i - η * n * netGradV act dl W U v x i

end Net

/-! ### The program's arrays read as the network's weights -/

section NetProg

variable (act dact dl : ℝ → ℝ) (ρ s η : ℝ) {n : ℕ}

/-- The G-vars of the SGD-step program at width n. -/
def mlpG (Ws : Idx 5 n → ℝ) : Fin n → Fin 7 → ℝ :=
  gvarsT mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws

/-- The input weights U = [g0, g1] (so U (1, 0) = g0 = h1 and U (ρ, s) = ρ g0 + s g1 = h̄1). -/
def mlpNetU (G : Fin n → Fin 7 → ℝ) : Fin n → Fin 2 → ℝ := fun i => ![G i 0, G i 1]

/-- The readout weights v = g2. -/
def mlpNetV (G : Fin n → Fin 7 → ℝ) : Fin n → ℝ := fun i => G i 2

end NetProg

/-- The logistic loss ℓ(f) = log(1 + e^(−f)) (label +1). -/
def logistic (f : ℝ) : ℝ := Real.log (1 + Real.exp (-f))

/-- Its derivative ℓ'(f) = −(1 + e^f)⁻¹. -/
def dlogistic (f : ℝ) : ℝ := -(1 + Real.exp f)⁻¹

end TensorEngine.Programs.GenX
