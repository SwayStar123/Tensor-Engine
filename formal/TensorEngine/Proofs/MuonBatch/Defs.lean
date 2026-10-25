/- NETSOR⊤+ program of T training steps with batch size B of an MLP whose n x n hidden matrix W is trained by the
   executed Muon (Nesterov momentum, Frobenius normalisation with eps, `ks` Newton–Schulz steps) while the input
   weights U (n x d) and the readout v take μP SGD steps (learning rate η n). Definitions; statements in `Exec.lean`
   (the program IS the executed training) and `Limit.lean`.

   Network x ↦ ⟨v, act(W act(U x)/√n)⟩_n on the fixed inputs x_0, .., x_(B−1) ∈ ℝ^d, loss = mean of ℓ_b(f(x_b))
   (per-sample loss derivatives ℓ'_b = `dl b`: labels, sample weights).
   Pseudo-column p = t B + b is the sample b of step t. With δ_p = δh2_p, x_p = act(h1_p) the Nesterov input of
   step w is Σ_(p < (w+1) B) c_p δ_p x_pᵀ/(n√n), c_p = (1/B)(1 + μ) for the step w and (1/B) μ^(w−step+1) before
   (`nestB`), so by round 3's `orthogonalise_core` (any number K of columns) the Muon direction of step w is
   A R_w Bᵀ/n, A = [δ_0 .. δ_((w+1)B−1)], B = [x_0 ..], and the core R_w (`coreB`) is a function of the moments
   ⟨δ_r, δ_s⟩_n, ⟨x_r, x_s⟩_n (r, s < (w+1) B). Hence
     h2_p = W_0 x_p/√n − λ Σ_(w < t) Σ_(s < N_w) (Σ_(r < N_w) R_w[s,r] ⟨x_r, x_p⟩_n) δ_s,
     δx1_p = W_0ᵀ δ_p/√n − λ Σ_(w < t) Σ_(r < N_w) (Σ_(s < N_w) R_w[s,r] ⟨δ_s, δ_p⟩_n) x_r,
     h1_(p) = U_0 x_b − (η/B) Σ_(w < t) Σ_(a < B) ⟨x_a, x_b⟩ δx1_(wB + a) act'(h1_(wB + a)),
     v_t = v_0 − (η/B) Σ_(s < tB) ℓ'_(s mod B)(f_s) act(h2_s),
   rows with moment coefficients: a NETSOR⊤+ program with the layout of `Layout.lean`. The normalisation map nz
   (τ ↦ 1/(√τ + ε0) executed, `nzExec`) is a parameter. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.MuonBatch.Layout
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.Muon.Core

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (coreIter nsCore gramTr gramN nzExec)

/-- The configuration: T steps of batch size B on the inputs x b ∈ ℝ^d (b < B). -/
structure Cfg where
  T : ℕ
  B : ℕ
  d : ℕ
  x : ℕ → Fin d → ℝ

namespace Cfg

variable (C : Cfg)

/-- The layout: d + 1 initial instructions (the columns of U, then v), S = T B training columns, S + B blocks. -/
def lay : Lay := ⟨C.d + 1, C.T * C.B, C.T * C.B + C.B⟩

/-- The input Gram matrix ⟨x_a, x_b⟩. -/
def ker (a b : ℕ) : ℝ := ∑ k, C.x a k * C.x b k

end Cfg

lemma step_bound {B p w : ℕ} (hw : w < p / B) : (w + 1) * B ≤ p :=
  (Nat.mul_le_mul_right B (Nat.succ_le_of_lt hw)).trans (Nat.div_mul_le_self p B)

lemma col_lt {B p w w' r : ℕ} (hw : w < p / B) (hw' : w' < w) (hr : r < (w' + 1) * B) : r < p := by
  have h1 : (w' + 1) * B ≤ w * B := Nat.mul_le_mul_right B (Nat.succ_le_of_lt hw')
  have h2 := step_bound hw
  have h3 : w * B ≤ (w + 1) * B := Nat.mul_le_mul_right B (Nat.le_succ w)
  omega

lemma col_lt' {B p w a : ℕ} (hw : w < p / B) (ha : a < B) : w * B + a < p := by
  have h2 := step_bound hw
  have : (w + 1) * B = w * B + B := by ring
  omega

lemma col_lt'' {B p s q : ℕ} (hs : s < p) (hq : q < (s / B) * B) : q < p := by
  have : (s / B) * B ≤ s := Nat.div_mul_le_self s B
  omega

lemma col_lt''' {B p w s : ℕ} (hw : w < p / B) (hs : s < (w + 1) * B) : s < p :=
  lt_of_lt_of_le hs (step_bound hw)

section Row

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ)

/-- Q̂: the Gram matrix ⟨x_r, x_s⟩_n (r, s < N), read from the moments. -/
def gxB (m : ℕ → ℝ) (N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun r s => m (C.lay.pIdx (min (r : ℕ) s) (max (r : ℕ) s))

/-- P̂: the Gram matrix ⟨δ_r, δ_s⟩_n (r, s < N), read from the moments. -/
def gdB (m : ℕ → ℝ) (N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun r s => m (C.lay.qIdx (min (r : ℕ) s) (max (r : ℕ) s))

/-- The Nesterov coefficients at step w over the first N columns: column p has coefficient
    (1/B)(1 + μ) when p is in step w and (1/B) μ^(w − step(p) + 1) before. -/
def nestB (w N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.diagonal fun s => (1 / (C.B : ℝ)) *
    (if (s : ℕ) / C.B = w then 1 + μ else μ ^ (w - (s : ℕ) / C.B + 1))

/-- The core R_w of Muon's update at step w: O_w = A R_w Bᵀ/n over the N_w = (w + 1) B columns. -/
def coreB (m : ℕ → ℝ) (w : ℕ) : Matrix (Fin ((w + 1) * C.B)) (Fin ((w + 1) * C.B)) ℝ :=
  coreIter ks nz (gdB C m ((w + 1) * C.B)) (gxB C m ((w + 1) * C.B)) (nestB C μ w ((w + 1) * C.B))

variable (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

/-- h1 of pseudo-column p = t B + b from the G-vars (by index, `u`) and the moments (`m`):
    U_0 x_b − (η/B) Σ_(w < t) Σ_(a < B) ⟨x_a, x_b⟩ δx1_(wB + a) act'(h1_(wB + a)). -/
def h1B (u m : ℕ → ℝ) : ℕ → ℝ
  | p => (∑ k : Fin C.d, C.x (p % C.B) k * u k)
      - η / C.B * ∑ w : Fin (p / C.B), ∑ a : Fin C.B, C.ker a (p % C.B) *
        ((u (C.lay.bIdx (w * C.B + a)) - lam * ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
            (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
              * act (h1B u m r))
          * dact (h1B u m (w * C.B + a)))
termination_by p => p
decreasing_by
  all_goals first
    | exact col_lt w.2 w'.2 r.2
    | exact col_lt' w.2 a.2

/-- h2 of pseudo-column p (with v_s and δh2_s inlined). -/
def h2B (u m : ℕ → ℝ) : ℕ → ℝ
  | p => u (C.lay.fIdx p) - lam * ∑ w : Fin (p / C.B), ∑ s : Fin ((w + 1) * C.B),
      (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz m w s r * m (C.lay.pIdx r p))
        * (dl ((s : ℕ) % C.B) (m (C.lay.outIdx s))
          * (u C.d - η / C.B * ∑ q : Fin ((s / C.B) * C.B), dl ((q : ℕ) % C.B) (m (C.lay.outIdx q)) * act (h2B u m q))
          * dact (h2B u m s))
termination_by p => p
decreasing_by
  all_goals first
    | exact col_lt'' (col_lt''' w.2 s.2) q.2
    | exact col_lt''' w.2 s.2

/-- The readout weights at step p / B: v = v_0 − (η/B) Σ_(s < (p/B) B) ℓ'_(s mod B)(f_s) act(h2_s). -/
def vB (u m : ℕ → ℝ) (p : ℕ) : ℝ :=
  u C.d - η / C.B * ∑ q : Fin ((p / C.B) * C.B),
    dl ((q : ℕ) % C.B) (m (C.lay.outIdx q)) * act (h2B C μ ks nz act dact dl η lam u m q)

/-- δh2_p = ℓ'_(p mod B)(f_p) v act'(h2_p). -/
def d2B (u m : ℕ → ℝ) (p : ℕ) : ℝ :=
  dl (p % C.B) (m (C.lay.outIdx p)) * vB C μ ks nz act dact dl η lam u m p
    * dact (h2B C μ ks nz act dact dl η lam u m p)

/-- Inputs: x^(fIdx p) = act(h1_p), x^(bIdx p) = δh2_p (p < S), constant 1 otherwise. -/
def muPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S then
    act (h1B C μ ks nz act dact η lam (eg u) (eg m) (C.lay.stepOf k))
  else if C.lay.e ≤ k ∧ C.lay.posOf k = 2 * C.lay.S + 2 ∧ C.lay.stepOf k < C.lay.S then
    d2B C μ ks nz act dact dl η lam (eg u) (eg m) (C.lay.stepOf k)
  else 1

/-- Moments: ⟨x_r, x_p⟩ (r ≤ p, r < S), f_p = ⟨v, act(h2_p)⟩, ⟨δ_r, δ_p⟩ (r ≤ p, r < S), 0 otherwise. -/
def muPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if C.lay.e ≤ k ∧ C.lay.posOf k < C.lay.S ∧ C.lay.posOf k ≤ C.lay.stepOf k then
    act (h1B C μ ks nz act dact η lam (eg u) (eg m) (C.lay.posOf k))
      * act (h1B C μ ks nz act dact η lam (eg u) (eg m) (C.lay.stepOf k))
  else if C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S + 1 then
    vB C μ ks nz act dact dl η lam (eg u) (eg m) (C.lay.stepOf k)
      * act (h2B C μ ks nz act dact dl η lam (eg u) (eg m) (C.lay.stepOf k))
  else if C.lay.e ≤ k ∧ C.lay.S + 2 ≤ C.lay.posOf k ∧ C.lay.posOf k < 2 * C.lay.S + 2
      ∧ C.lay.posOf k - (C.lay.S + 2) ≤ C.lay.stepOf k then
    d2B C μ ks nz act dact dl η lam (eg u) (eg m) (C.lay.posOf k - (C.lay.S + 2))
      * d2B C μ ks nz act dact dl η lam (eg u) (eg m) (C.lay.stepOf k)
  else 0

end Row

/-! ### The program's arrays -/

section Arrays

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

/-- The program's input map. -/
abbrev muX : InMap := xM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muPsi C μ ks nz act dact dl η lam)

/-- The G-vars of the program at width n. -/
abbrev muG : Fin n → Fin C.lay.tK → ℝ :=
  gvarsT C.lay.tMat C.lay.tTr (muX C μ ks nz act dact dl η lam) n C.lay.tK Ws

/-- The empirical moments, by index. -/
abbrev muMo : ℕ → ℝ := fun b => momF (muPsi C μ ks nz act dact dl η lam) (muG C μ ks nz act dact dl η lam Ws) b

/-- The row of the full array, by index. -/
abbrev muRw (j : Fin n) : ℕ → ℝ := eg (muG C μ ks nz act dact dl η lam Ws j)

end Arrays

/-- τ_w = tr(Cᵀ P̂ C Q̂) at step w from the moments: n ‖N_w‖_F² for the Nesterov input N_w. -/
def tauB (C : Cfg) (μ : ℝ) (m : ℕ → ℝ) (w : ℕ) : ℝ :=
  gramTr (gdB C m ((w + 1) * C.B)) (gxB C m ((w + 1) * C.B)) (nestB C μ w ((w + 1) * C.B))

/-- The limit of moment b of the program (the row-map integral of the NETSOR⊤+ master theorem). -/
def muMomStar (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) (b : ℕ) : ℝ :=
  ∫ ξ, muPsi C μ ks nz act dact dl η lam b
      (fun c : Fin b => pg (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
        (muPsi C μ ks nz act dact dl η lam) C.lay.tK b) 4 c c)
      (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) b
        (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
          (muPsi C μ ks nz act dact dl η lam) C.lay.tK b) ξ) ∂(stdPi b)

end TensorEngine.Programs.GenX.MuonBatch
