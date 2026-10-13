/- Stage 4 (training), minimal version: one SGD step of a one-hidden-layer network (Tensor Programs IV,
   Section 3 / 6), executed with the engine's ops.

   Network at width n on an input ξ ∈ ℝ^d (d fixed):
     h = `Ops.linear (1/√d) U ξ`          U : n × d, entries N(0, 1) (so h_i ~ N(0, |ξ|²/d))
     f = `Ops.linear m [v] φ(h)`          v : n, entries N(0, 1); readout multiplier m (μP: m = 1/n)
   Loss gradient χ = ℓ'(f) (a fixed scalar function `dloss` of the output).
   The backward map (what torch autograd computes for these ops; `gradU_hasDerivAt`, `gradV_hasDerivAt`):
     ∂L/∂v_i  = χ m φ(h_i)
     ∂L/∂U_ij = χ m v_i φ'(h_i) ξ_j / √d
   One SGD step with learning rates lrU, lrV (μP: lrU = lrV = η n, i.e. the engine's lr ∝ n for the input
   weights and ∝ 1/n for the readout in its gauge where the readout multiplier is folded into the init).

   Probability space at width n: one iid N(0, 1) array E : n × (d + 1) (law `Limits.weightLaw n (d + 1)`);
   row i is (U_i, v_i): U i j = E i j.castSucc, v i = E i (last d). The rows are iid, so after one step every
   quantity is an average over rows of a function of the row and of the scalar χ: no Gaussian conditioning
   and no transposes are needed (the input weights have fixed fan-in d and there is no hidden n × n matrix). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Hidden pre-activation h = `Ops.linear (1/√d) U ξ`. -/
def hid {n d : ℕ} (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt d) U ξ

/-- Output f = `Ops.linear m [v] φ(h)` (one output row; m is the readout multiplier). -/
def out {n d : ℕ} (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ) : ℝ :=
  Ops.linear m (fun _ : Fin 1 => v) (fun i => φ (hid U ξ i)) 0

/-- Readout gradient ∂L/∂v_i = χ m φ(h_i), χ = ∂L/∂f. -/
def gradV {n d : ℕ} (φ : ℝ → ℝ) (m χ : ℝ) (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) : Fin n → ℝ :=
  fun i => χ * m * φ (hid U ξ i)

/-- Input-weight gradient ∂L/∂U_ij = χ m v_i φ'(h_i) ξ_j / √d. -/
def gradU {n d : ℕ} (φ' : ℝ → ℝ) (m χ : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ) :
    Fin n → Fin d → ℝ :=
  fun i j => χ * m * v i * φ' (hid U ξ i) * ξ j * (1 / Real.sqrt d)

/-- The loss gradient at the training input: χ = ℓ'(f(ξ)). -/
def chi {n d : ℕ} (φ : ℝ → ℝ) (dloss : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) : ℝ :=
  dloss (out φ m U v ξ)

/-- Input weights after one SGD step: U' = U − lrU ∇_U L. -/
def stepU {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (m lrU : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => U i j - lrU * gradU φ' m (chi φ dloss m U v ξ) U v ξ i j

/-- Readout after one SGD step: v' = v − lrV ∇_v L. -/
def stepV {n d : ℕ} (φ dloss : ℝ → ℝ) (m lrV : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) : Fin n → ℝ :=
  fun i => v i - lrV * gradV φ m (chi φ dloss m U v ξ) U ξ i

/-- Pre-activation after the step, on a (possibly new) input ξ̄: h̄' = `Ops.linear (1/√d) U' ξ̄`. -/
def hidAfter {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (m lrU : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ ξ' : Fin d → ℝ) : Fin n → ℝ :=
  hid (stepU φ φ' dloss m lrU U v ξ) ξ'

/-- Output after the step, on input ξ̄: f' = `Ops.linear m [v'] φ(h̄')`. -/
def outAfter {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (m lrU lrV : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ ξ' : Fin d → ℝ) : ℝ :=
  out φ m (stepU φ φ' dloss m lrU U v ξ) (stepV φ dloss m lrV U v ξ) ξ'

/-- The input Gram entry divided by the fan-in: ⟨ξ, ξ̄⟩ / d. -/
def gram {d : ℕ} (ξ ξ' : Fin d → ℝ) : ℝ := (∑ j, ξ j * ξ' j) / d

/-! ### Rows of the iid array -/

/-- Input weights of the width-n network from the array: U i j = E i j.castSucc. -/
def Ue {n d : ℕ} (E : Fin n → Fin (d + 1) → ℝ) : Fin n → Fin d → ℝ := fun i j => E i j.castSucc

/-- Readout of the width-n network from the array: v i = E i (last d). -/
def ve {n d : ℕ} (E : Fin n → Fin (d + 1) → ℝ) : Fin n → ℝ := fun i => E i (Fin.last d)

/-- The pre-activation of a row r = (U_i, v_i) on input ξ: (Σ_j r_j ξ_j) / √d. -/
def hrow {d : ℕ} (ξ : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := (∑ j, r j.castSucc * ξ j) * (1 / Real.sqrt d)

/-- The readout entry of a row. -/
def vrow {d : ℕ} (r : Fin (d + 1) → ℝ) : ℝ := r (Fin.last d)

/-- The limit map after one μP step (TP4): for a row r ~ N(0, I_(d+1)), with Z^h = hrow ξ r,
    Z^h̄ = hrow ξ̄ r, Z^v = vrow r (jointly Gaussian, covariance (input Gram)/d ⊕ 1, `rowZ_cov`):
    (Z^v − η χ φ(Z^h)) φ(Z^h̄ − η χ ⟨ξ,ξ̄⟩/d Z^v φ'(Z^h)). -/
def stepMap {d : ℕ} (φ φ' : ℝ → ℝ) (η χ : ℝ) (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  (vrow r - η * χ * φ (hrow ξ r)) * φ (hrow ξ' r - η * χ * gram ξ ξ' * (vrow r * φ' (hrow ξ r)))

/-- The TP4 limit of the output after one μP SGD step:
    f̊' = E[(Z^v − η χ̊ φ(Z^h)) φ(Z^h̄ − η χ̊ ⟨ξ,ξ̄⟩/d Z^v φ'(Z^h))], χ̊ = ℓ'(0). -/
def outLimit {d : ℕ} (φ φ' : ℝ → ℝ) (η χ : ℝ) (ξ ξ' : Fin d → ℝ) : ℝ :=
  ∫ r, stepMap φ φ' η χ ξ ξ' r ∂(stdPi (d + 1))

/-! ### The limit in Tensor Programs IV form -/

/-- The pre-activation of the input-weight part u ∈ ℝ^d of a row: (Σ_j u_j ξ_j)/√d. -/
def hinit {d : ℕ} (ξ : Fin d → ℝ) (u : Fin d → ℝ) : ℝ := (∑ j, u j * ξ j) * (1 / Real.sqrt d)

/-- Coefficients of the row triple: rows ξ/√d (on the U-part), ξ̄/√d, and the readout coordinate. -/
def zCoef {d : ℕ} (ξ ξ' : Fin d → ℝ) : Matrix (Fin 3) (Fin (d + 1)) ℝ :=
  ![Fin.snoc (fun j => ξ j * (1 / Real.sqrt d)) 0, Fin.snoc (fun j => ξ' j * (1 / Real.sqrt d)) 0,
    Pi.single (Fin.last d) 1]

/-- The row triple Z = (Z^h, Z^h̄, Z^v) as a linear map of the row. -/
def rowZ {d : ℕ} (ξ ξ' : Fin d → ℝ) : (Fin (d + 1) → ℝ) →ₗ[ℝ] (Fin 3 → ℝ) := Matrix.mulVecLin (zCoef ξ ξ')

/-- The covariance of the TP4 limit: (input Gram)/d on (Z^h, Z^h̄), Z^v ~ N(0, 1) independent. -/
def zCov {d : ℕ} (ξ ξ' : Fin d → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![gram ξ ξ, gram ξ ξ', 0; gram ξ' ξ, gram ξ' ξ', 0; 0, 0, 1]

/-- The TP4 limit map of Z = (Z^h, Z^h̄, Z^v). -/
def limF (φ φ' : ℝ → ℝ) (η χ g : ℝ) (z : Fin 3 → ℝ) : ℝ :=
  (z 2 - η * χ * φ (z 0)) * φ (z 1 - η * χ * g * (z 2 * φ' (z 0)))

/-! ### Several SGD steps (μP: m = 1/n, lrU = lrV = η n), single training input ξ -/

/-- The network after t μP SGD steps on ξ: (U^t, v^t), starting from the array's rows. -/
def traj {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) :
    ℕ → (Fin n → Fin d → ℝ) × (Fin n → ℝ)
  | 0 => (Ue E, ve E)
  | t + 1 =>
    ((stepU φ φ' dloss (1 / n) (η * n) (traj φ φ' dloss η ξ E t).1 (traj φ φ' dloss η ξ E t).2 ξ),
     (stepV φ dloss (1 / n) (η * n) (traj φ φ' dloss η ξ E t).1 (traj φ φ' dloss η ξ E t).2 ξ))

/-- The loss gradient at step t: χ_t = ℓ'(f_t(ξ)). -/
def chiHat {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) : ℝ :=
  chi φ dloss (1 / n) (traj φ φ' dloss η ξ E t).1 (traj φ φ' dloss η ξ E t).2 ξ

/-- The per-row state after t steps given the loss gradients θ 0, ..., θ (t-1):
    (h^t on ξ, h^t on ξ̄, v^t), the Tensor Programs IV recursion
    h^(t+1) = h^t − η θ_t (|ξ|²/d) v^t φ'(h^t),  h̄^(t+1) = h̄^t − η θ_t (⟨ξ,ξ̄⟩/d) v^t φ'(h^t),
    v^(t+1) = v^t − η θ_t φ(h^t). -/
def rs {d : ℕ} (φ φ' : ℝ → ℝ) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    ℕ → (ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ × ℝ × ℝ
  | 0, _, r => (hrow ξ r, hrow ξ' r, vrow r)
  | t + 1, θ, r =>
    ((rs φ φ' η ξ ξ' t θ r).1 - η * θ t * gram ξ ξ * ((rs φ φ' η ξ ξ' t θ r).2.2 * φ' (rs φ φ' η ξ ξ' t θ r).1),
     (rs φ φ' η ξ ξ' t θ r).2.1 - η * θ t * gram ξ ξ' * ((rs φ φ' η ξ ξ' t θ r).2.2 * φ' (rs φ φ' η ξ ξ' t θ r).1),
     (rs φ φ' η ξ ξ' t θ r).2.2 - η * θ t * φ (rs φ φ' η ξ ξ' t θ r).1)

/-- The summand of the training output f_t = (1/n) Σ_i v^t_i φ(h^t_i). -/
def fRow {d : ℕ} (φ φ' : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  (rs φ φ' η ξ ξ t θ r).2.2 * φ (rs φ φ' η ξ ξ t θ r).1

/-- The limit loss gradients (TP4): χ̊_t = ℓ'(f̊_t), f̊_t = E fRow t (χ̊_0, ..., χ̊_(t-1)) under N(0, I_(d+1)). -/
def thetaStar {d : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) (t : ℕ) : ℝ :=
  dloss (∫ r, fRow φ φ' η ξ t (fun s => if _h : s < t then thetaStar φ φ' dloss η ξ s else 0) r ∂(stdPi (d + 1)))
termination_by t

/-! ### One Adam step -/

/-- The shipped Adam direction at its first step (`calculus.Elementwise.execute` with t = 1, zero initial moments,
    bias correction): m = (1 − β₁) g, v = (1 − β₂) g², u = (m / (1 − β₁)) / (√(v / (1 − β₂)) + ε). -/
def adamFirst (β₁ β₂ ε g : ℝ) : ℝ := ((1 - β₁) * g / (1 - β₁)) / (Real.sqrt ((1 - β₂) * (g * g) / (1 - β₂)) + ε)

/-- The sign-like map x / (|x| + ε). -/
def adamDir (ε x : ℝ) : ℝ := x / (|x| + ε)

/-- Input weights after one Adam step (learning rate lr, epsilon eps, entrywise on the gradient). -/
def adamU {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (m lr eps β₁ β₂ : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => U i j - lr * adamFirst β₁ β₂ eps (gradU φ' m (chi φ dloss m U v ξ) U v ξ i j)

/-- Readout after one Adam step. -/
def adamV {n d : ℕ} (φ dloss : ℝ → ℝ) (m lr eps β₁ β₂ : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) : Fin n → ℝ :=
  fun i => v i - lr * adamFirst β₁ β₂ eps (gradV φ m (chi φ dloss m U v ξ) U ξ i)

/-- The per-row map after one μP Adam step (m = 1/n, lr = η, eps = ε/n on both tensors):
    (Z^v − η ψ(χ φ(Z^h))) φ(Z^h̄ − η (1/√d) Σ_j ξ̄_j ψ(χ Z^v φ'(Z^h) ξ_j/√d)), ψ = `adamDir ε`. -/
def adamMap {d : ℕ} (φ φ' : ℝ → ℝ) (η ε χ : ℝ) (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  (vrow r - η * adamDir ε (χ * φ (hrow ξ r)))
    * φ (hrow ξ' r - η * ((∑ j, adamDir ε (χ * (vrow r * φ' (hrow ξ r)) * (ξ j * (1 / Real.sqrt d))) * ξ' j)
        * (1 / Real.sqrt d)))

/-- The feature change of one μP Adam step on ξ̄: −η (1/√d) Σ_j ξ̄_j ψ(χ Z^v φ'(Z^h) ξ_j/√d). -/
def adamFeat {d : ℕ} (φ' : ℝ → ℝ) (η ε χ : ℝ) (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  -(η * ((∑ j, adamDir ε (χ * (vrow r * φ' (hrow ξ r)) * (ξ j * (1 / Real.sqrt d))) * ξ' j)
        * (1 / Real.sqrt d)))

/-! ### Row programs and batch SGD -/

/-- The limit of a row program (`Training/RowProg.lean`): θ*_p = g_p(E F_p(θ*_0, ..., θ*_(p-1))),
    the expectation under the row law N(0, I_k). -/
def progStar {k : ℕ} (g : ℕ → ℝ → ℝ) (F : ℕ → (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (p : ℕ) : ℝ :=
  g p (∫ r, F p (fun s => if _h : s < p then progStar g F s else 0) r ∂(stdPi k))
termination_by p

/-- The pre-activation of an input-weight row u on input x: (Σ_j u_j x_j)/√d. -/
def hu {d : ℕ} (u x : Fin d → ℝ) : ℝ := (∑ j, u j * x j) * (1 / Real.sqrt d)

/-- Input weights after one μP SGD step on the batch ξ_0, ..., ξ_(B-1) (gradient of the mean loss
    (1/B) Σ_b ℓ_b(f(ξ_b)), per-sample loss derivatives `dloss b`). -/
def stepUB {n d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (m lr : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => U i j - lr * ((∑ b ∈ Finset.range B, gradU φ' m (dloss b (out φ m U v (ξs b))) U v (ξs b) i j) / B)

/-- Readout after one μP SGD step on the batch. -/
def stepVB {n d : ℕ} (φ : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (m lr : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => v i - lr * ((∑ b ∈ Finset.range B, gradV φ m (dloss b (out φ m U v (ξs b))) U (ξs b) i) / B)

/-- The network after t μP SGD steps on the batch (m = 1/n, lr = η n). -/
def trajB {n d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) : ℕ → (Fin n → Fin d → ℝ) × (Fin n → ℝ)
  | 0 => (Ue E, ve E)
  | t + 1 =>
    (stepUB φ φ' dloss (1 / n) (η * n) B ξs (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2,
     stepVB φ dloss (1 / n) (η * n) B ξs (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2)

/-- The realised loss gradients, one per (step, sample): index p = t B + b. -/
def chiHatB {n d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ) : ℝ :=
  dloss (p % B) (out φ (1 / n) (trajB φ φ' dloss η B ξs E (p / B)).1 (trajB φ φ' dloss η B ξs E (p / B)).2
    (ξs (p % B)))

/-- The per-row state (input-weight row, readout) after t batch SGD steps given the loss gradients θ. -/
def rsB {d : ℕ} (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) :
    ℕ → (ℕ → ℝ) → (Fin (d + 1) → ℝ) → (Fin d → ℝ) × ℝ
  | 0, _, r => (Fin.init r, vrow r)
  | t + 1, θ, r =>
    (fun j => (rsB φ φ' η B ξs t θ r).1 j - η * ((∑ b ∈ Finset.range B, θ (t * B + b)
        * ((rsB φ φ' η B ξs t θ r).2 * φ' (hu (rsB φ φ' η B ξs t θ r).1 (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B),
     (rsB φ φ' η B ξs t θ r).2 - η * ((∑ b ∈ Finset.range B, θ (t * B + b)
        * φ (hu (rsB φ φ' η B ξs t θ r).1 (ξs b))) / B))

/-- The summand of the training output on sample p % B at step p / B. -/
def fRowB {d : ℕ} (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (p : ℕ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) : ℝ :=
  (rsB φ φ' η B ξs (p / B) θ r).2 * φ (hu (rsB φ φ' η B ξs (p / B) θ r).1 (ξs (p % B)))

/-- The limit loss gradients of batch SGD: χ̊_p = ℓ'_(p % B)(E fRowB p χ̊). -/
def thetaStarB {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) : ℕ → ℝ :=
  progStar (fun p => dloss (p % B)) (fRowB φ φ' η B ξs)

/-! ### Adam, T steps, batch -/

/-- The shipped Adam update (`calculus.Elementwise.execute`) at step count t from the moments m, w:
    (m / (1 − β₁^t)) / (√(w / (1 − β₂^t)) + ε). -/
def adamUpd (β₁ β₂ ε : ℝ) (t : ℕ) (m w : ℝ) : ℝ := (m / (1 - β₁ ^ t)) / (Real.sqrt (w / (1 - β₂ ^ t)) + ε)

/-- The executed network with its Adam moments (entrywise). -/
structure AdamNet (n d : ℕ) where
  U : Fin n → Fin d → ℝ
  mU : Fin n → Fin d → ℝ
  wU : Fin n → Fin d → ℝ
  v : Fin n → ℝ
  mv : Fin n → ℝ
  wv : Fin n → ℝ

/-- Batch gradient of the input weights (gradient of the mean loss). -/
def gradUB {n d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (m : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => (∑ b ∈ Finset.range B, gradU φ' m (dloss b (out φ m U v (ξs b))) U v (ξs b) i j) / B

/-- Batch gradient of the readout. -/
def gradVB {n d : ℕ} (φ : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (m : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => (∑ b ∈ Finset.range B, gradV φ m (dloss b (out φ m U v (ξs b))) U (ξs b) i) / B

/-- t μP Adam steps on the batch (readout multiplier 1/n, lr η, eps ε/n on both tensors, moments from 0). -/
def trajA {n d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) : ℕ → AdamNet n d
  | 0 => ⟨Ue E, fun _ _ => 0, fun _ _ => 0, ve E, fun _ => 0, fun _ => 0⟩
  | t + 1 =>
    let S := trajA φ φ' dloss η ε β₁ β₂ B ξs E t
    let gU := gradUB φ φ' dloss (1 / n) B ξs S.U S.v
    let gv := gradVB φ dloss (1 / n) B ξs S.U S.v
    let mU := fun i j => β₁ * S.mU i j + (1 - β₁) * gU i j
    let wU := fun i j => β₂ * S.wU i j + (1 - β₂) * (gU i j * gU i j)
    let mv := fun i => β₁ * S.mv i + (1 - β₁) * gv i
    let wv := fun i => β₂ * S.wv i + (1 - β₂) * (gv i * gv i)
    ⟨fun i j => S.U i j - η * adamUpd β₁ β₂ (ε / n) (t + 1) (mU i j) (wU i j), mU, wU,
     fun i => S.v i - η * adamUpd β₁ β₂ (ε / n) (t + 1) (mv i) (wv i), mv, wv⟩

/-- The realised loss gradients of the Adam run, index p = t B + b. -/
def chiHatA {n d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ) : ℝ :=
  dloss (p % B) (out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E (p / B)).U
    (trajA φ φ' dloss η ε β₁ β₂ B ξs E (p / B)).v (ξs (p % B)))

/-- The per-row Adam state, moments rescaled to Θ(1): m = n m_exec, N = n √w_exec. -/
structure AdamRow (d : ℕ) where
  u : Fin d → ℝ
  m : Fin d → ℝ
  N : Fin d → ℝ
  v : ℝ
  mv : ℝ
  Nv : ℝ

/-- The per-row Adam recursion given the loss gradients θ (index t B + b). -/
def rsA {d : ℕ} (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) :
    ℕ → (ℕ → ℝ) → (Fin (d + 1) → ℝ) → AdamRow d
  | 0, _, r => ⟨Fin.init r, fun _ => 0, fun _ => 0, vrow r, 0, 0⟩
  | t + 1, θ, r =>
    let S := rsA φ φ' η ε β₁ β₂ B ξs t θ r
    let gu := fun j => (∑ b ∈ Finset.range B, θ (t * B + b) * (S.v * φ' (hu S.u (ξs b)))
        * (ξs b j * (1 / Real.sqrt d))) / B
    let gv := (∑ b ∈ Finset.range B, θ (t * B + b) * φ (hu S.u (ξs b))) / B
    let m := fun j => β₁ * S.m j + (1 - β₁) * gu j
    let N := fun j => Real.sqrt (β₂ * S.N j ^ 2 + (1 - β₂) * gu j ^ 2)
    let mv := β₁ * S.mv + (1 - β₁) * gv
    let Nv := Real.sqrt (β₂ * S.Nv ^ 2 + (1 - β₂) * gv ^ 2)
    ⟨fun j => S.u j - η * ((m j / (1 - β₁ ^ (t + 1))) / (N j / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)), m, N,
     S.v - η * ((mv / (1 - β₁ ^ (t + 1))) / (Nv / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)), mv, Nv⟩

/-- The summand of the training output on sample p % B at step p / B (Adam run). -/
def fRowA {d : ℕ} (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (p : ℕ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) : ℝ :=
  (rsA φ φ' η ε β₁ β₂ B ξs (p / B) θ r).v * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs (p / B) θ r).u (ξs (p % B)))

/-- The limit loss gradients of the Adam run. -/
def thetaStarA {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) :
    ℕ → ℝ :=
  progStar (fun p => dloss (p % B)) (fRowA φ φ' η ε β₁ β₂ B ξs)

/-- The bound |m| ≤ K_t N of Adam's moments: K_0 = 0, K_(t+1) = β₁ K_t / √β₂ + (1 − β₁)/√(1 − β₂). -/
def momK (β₁ β₂ : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => β₁ * momK β₁ β₂ t / Real.sqrt β₂ + (1 - β₁) / Real.sqrt (1 - β₂)

end TensorEngine.Programs.Training
