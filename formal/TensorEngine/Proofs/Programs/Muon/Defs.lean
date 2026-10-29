/- NETSOR⊤+ program of T training steps of an MLP whose n x n hidden matrix W is trained by the executed Muon
   (Nesterov momentum, Frobenius normalisation with eps, `ks` Newton–Schulz steps, `Ops.orthogonalise`) while the
   input weights U and the readout v take μP SGD steps (learning rate η n, as in `MlpTDefs.lean`). Definitions;
   statements in `Exec.lean` (the program IS the executed training) and `Limit.lean`.

   Network x ↦ ⟨v, act(W act(U x)/√n)⟩_n on one input (x0 = (1, 0)); gradients as in `MlpDefs.lean`:
   ∂L/∂W = δh2 act(h1)ᵀ/(n√n). Muon on W (`tensor_engine/torch_precond.py::_muon`): M ← μ M + G, update direction
   O = orthogonalise(G + μ M, eps), W ← W − λ√n O, eps = ε0/√n (the engine's Muon lr and eps for this matrix in
   this gauge: W stored with multiplier 1/√n; equivalently lr λ and eps ε0 on the effective weight W/√n).

   With δ_s = δh2_s, x_s = act(h1_s), the Nesterov input at step w is Σ_(s≤w) c_s δ_s x_sᵀ/(n√n) with c_w = 1 + μ,
   c_s = μ^(w−s+1) (s < w), so by `orthogonalise_core` O_w = A R_w Bᵀ/n, A = [δ_0..δ_w], B = [x_0..x_w], and the core
   R_w (`core`) is a function of the moments ⟨δ_r, δ_s⟩_n, ⟨x_r, x_s⟩_n (r, s ≤ w). Hence
     h2_t = W_0 x_t/√n − λ Σ_(w<t) Σ_(s≤w) (Σ_(r≤w) R_w[s,r] ⟨x_r, x_t⟩_n) δ_s,
     δx1_t = W_0ᵀ δ_t/√n − λ Σ_(w<t) Σ_(r≤w) (Σ_(s≤w) R_w[s,r] ⟨δ_s, δ_t⟩_n) x_r,
   rows with moment coefficients: a NETSOR⊤+ program. Layout = `MlpTDefs.lean` (`tMat`, `tTr`, `tK`): block t hosts
   ⟨x_r, x_t⟩ at position r ≤ t (r < T), W forward on x_t, f_t, ⟨δ_r, δ_t⟩ at T + 2 + r (r ≤ t), W transposed on
   δ_t. The normalisation map nz (τ ↦ 1/(√τ + ε0) executed, `nzExec`) is a parameter of the program. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.Programs.General.X.MlpTDefs
import TensorEngine.Proofs.Programs.Muon.Core

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

section Row

variable (T : ℕ)

/-- Q̂_w: the Gram matrix ⟨x_r, x_s⟩_n (r, s ≤ w), read from the moments. -/
def gx (m : ℕ → ℝ) (w : ℕ) : Matrix (Fin (w + 1)) (Fin (w + 1)) ℝ :=
  Matrix.of fun r s => m (pIdx T (min (r : ℕ) s) (max (r : ℕ) s))

/-- P̂_w: the Gram matrix ⟨δ_r, δ_s⟩_n (r, s ≤ w), read from the moments. -/
def gd (m : ℕ → ℝ) (w : ℕ) : Matrix (Fin (w + 1)) (Fin (w + 1)) ℝ :=
  Matrix.of fun r s => m (qIdx T (min (r : ℕ) s) (max (r : ℕ) s))

/-- The Nesterov coefficients at step w: diag(c), c_w = 1 + μ, c_s = μ^(w − s + 1) for s < w. -/
def nest (μ : ℝ) (w : ℕ) : Matrix (Fin (w + 1)) (Fin (w + 1)) ℝ :=
  Matrix.diagonal fun s => if (s : ℕ) = w then 1 + μ else μ ^ (w - s + 1)

variable (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ)

/-- The core R_w of Muon's update at step w: O_w = A R_w Bᵀ/n. -/
def core (m : ℕ → ℝ) (w : ℕ) : Matrix (Fin (w + 1)) (Fin (w + 1)) ℝ :=
  coreIter ks nz (gd T m w) (gx T m w) (nest μ w)

variable (act dact dl : ℝ → ℝ) (η lam : ℝ)

/-- h1_t from the G-vars (by index, `u`) and the moments (`m`). -/
def h1M (u m : ℕ → ℝ) : ℕ → ℝ
  | 0 => u 0
  | t + 1 => h1M u m t
      - η * (u (bIdx T t) - lam * ∑ w : Fin t, ∑ r : Fin (w + 1),
          (∑ s : Fin (w + 1), core T μ ks nz m w s r * m (qIdx T s t)) * act (h1M u m r))
        * dact (h1M u m t)
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | omega

/-- h2_t (with v_s and δh2_s inlined). -/
def h2M (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u (fIdx T t) - lam * ∑ w : Fin t, ∑ s : Fin (w + 1),
    (∑ r : Fin (w + 1), core T μ ks nz m w s r * m (pIdx T r t))
      * (dl (m (outIdx T s)) * (u 1 - η * ∑ q : Fin s, dl (m (outIdx T q)) * act (h2M u m q))
        * dact (h2M u m s))
termination_by t
decreasing_by all_goals omega

/-- The readout weights at step t: v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s). -/
def vM (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u 1 - η * ∑ s : Fin t, dl (m (outIdx T s)) * act (h2M T μ ks nz act dact dl η lam u m s)

/-- δh2_t = ℓ'(f_t) v_t act'(h2_t). -/
def d2M (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  dl (m (outIdx T t)) * vM T μ ks nz act dact dl η lam u m t * dact (h2M T μ ks nz act dact dl η lam u m t)

/-- Inputs: x^(fIdx t) = act(h1_t), x^(bIdx t) = δh2_t (t < T), constant 1 otherwise. -/
def muPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ posOf T k = T then act (h1M T μ ks nz act dact η lam (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T then
    d2M T μ ks nz act dact dl η lam (eg u) (eg m) (stepOf T k)
  else 1

/-- Moments: ⟨x_r, x_t⟩ (r ≤ t, r < T), f_t = ⟨v_t, act(h2_t)⟩, ⟨δ_r, δ_t⟩ (r ≤ t, r < T), 0 otherwise. -/
def muPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ posOf T k < T ∧ posOf T k ≤ stepOf T k then
    act (h1M T μ ks nz act dact η lam (eg u) (eg m) (posOf T k))
      * act (h1M T μ ks nz act dact η lam (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ posOf T k = T + 1 then
    vM T μ ks nz act dact dl η lam (eg u) (eg m) (stepOf T k)
      * act (h2M T μ ks nz act dact dl η lam (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) ≤ stepOf T k then
    d2M T μ ks nz act dact dl η lam (eg u) (eg m) (posOf T k - (T + 2))
      * d2M T μ ks nz act dact dl η lam (eg u) (eg m) (stepOf T k)
  else 0

end Row

/-! ### The program's arrays and the executed training -/

section Exec

variable (T : ℕ) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact dl : ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (tK T + 1) n → ℝ)

/-- The program's input map. -/
abbrev muX : InMap := xM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muPsi T μ ks nz act dact dl η lam)

/-- The G-vars of the program at width n. -/
abbrev muG : Fin n → Fin (tK T) → ℝ := gvarsT (tMat T) (tTr T) (muX T μ ks nz act dact dl η lam) n (tK T) Ws

/-- The empirical moments, by index. -/
abbrev muMo : ℕ → ℝ := fun b => momF (muPsi T μ ks nz act dact dl η lam) (muG T μ ks nz act dact dl η lam Ws) b

/-- The row of the full array, by index. -/
abbrev muRw (j : Fin n) : ℕ → ℝ := eg (muG T μ ks nz act dact dl η lam Ws j)

/-- One executed Muon step on W from the gradient G and momentum buffer M (`calculus.Orthogonal.execute`, then
    `EngineOptimizer._step` with lr λ√n): M' = μ M + G, W' = W − λ√n orthogonalise(G + μ M', ε0/√n). -/
def muonStep (ε0 : ℝ) (W G M : Fin n → Fin n → ℝ) : (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ) :=
  (fun i j => W i j - lam * Real.sqrt n
      * Ops.orthogonalise ks (ε0 / Real.sqrt n) (fun i' j' => G i' j' + μ * (μ * M i' j' + G i' j')) i j,
   fun i j => μ * M i j + G i j)

/-- The executed network's weights (U, W, v) and Muon buffer M after t steps on x0 = (1, 0), starting from the
    program's arrays: U = [g0, 0], W = W_0 (matrix 0), v = g1, M = 0. U and v: μP SGD (`netStepU`, `netStepV`,
    learning rate η n); W: Muon (`muonStep`), the gradient `netGradW`. The program's normalisation is `nzExec ε0`. -/
def muState (ε0 : ℝ) :
    ℕ → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) × (Fin n → Fin n → ℝ)
  | 0 => (fun i => ![muRw T μ ks (nzExec ε0) act dact dl η lam Ws i 0, 0], blk Ws 0,
      fun i => muRw T μ ks (nzExec ε0) act dact dl η lam Ws i 1, fun _ _ => 0)
  | t + 1 =>
      let S := muState ε0 t
      let G := netGradW act dact dl S.2.1 S.1 S.2.2.1 ![1, 0]
      (netStepU act dact dl η S.2.1 S.1 S.2.2.1 ![1, 0], (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).1,
       netStepV act dl η S.2.1 S.1 S.2.2.1 ![1, 0], (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).2)

/-- The trained quantities after t steps as row functions: 0 = h1, 1 = h2, 2 = the readout weights. -/
def trainM (k : Fin 3) (t : ℕ) (u m : ℕ → ℝ) : ℝ :=
  ![h1M T μ ks nz act dact η lam u m t, h2M T μ ks nz act dact dl η lam u m t, vM T μ ks nz act dact dl η lam u m t] k

/-- The executed network's trained quantities after t steps at neuron i. -/
def trainQ (ε0 : ℝ) (k : Fin 3) (t : ℕ) (i : Fin n) : ℝ :=
  ![netH1 (muState T μ ks act dact dl η lam Ws ε0 t).1 ![1, 0] i,
    netH2 act (muState T μ ks act dact dl η lam Ws ε0 t).2.1 (muState T μ ks act dact dl η lam Ws ε0 t).1 ![1, 0] i,
    (muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 i] k

end Exec

/-! ### The clipped normalisation, the Frobenius moment τ_w and the limit moments -/

/-- The clipped normalisation τ ↦ 1/(√(max τ κ) + ε0): equal to the executed `nzExec ε0` for τ ≥ κ, and Lipschitz
    for κ > 0, ε0 ≥ 0 (`lip_nzClip`). -/
def nzClip (κ ε0 : ℝ) (τ : ℝ) : ℝ := (Real.sqrt (max τ κ) + ε0)⁻¹

/-- τ_w = tr(Cᵀ P̂ C Q̂) at step w from the moments: n ‖N_w‖_F² for the Nesterov input N_w (`orthogonalise_core`). -/
def tauM (T : ℕ) (μ : ℝ) (m : ℕ → ℝ) (w : ℕ) : ℝ := gramTr (gd T m w) (gx T m w) (nest μ w)

/-- The limit of moment b of the Muon program (the row-map integral of the NETSOR⊤+ master theorem). -/
def muMomStar (T : ℕ) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact dl : ℝ → ℝ) (η lam : ℝ) (b : ℕ) : ℝ :=
  ∫ ξ, muPsi T μ ks nz act dact dl η lam b
      (fun c : Fin b => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam)
        (muPsi T μ ks nz act dact dl η lam) (tK T) b) 4 c c)
      (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) b
        (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam)
          (muPsi T μ ks nz act dact dl η lam) (tK T) b) ξ) ∂(stdPi b)

end TensorEngine.Programs.GenX.Muon
