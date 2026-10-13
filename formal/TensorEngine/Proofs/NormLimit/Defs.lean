/- A normalised MLP as a NETSOR⊤+ program (definitions; statements in `Stab.lean`, `Limit.lean`, `Exec.lean`).

   Network (single input ξ, |ξ| = 1; the input weights are summed to the G-var h1 = U ξ):
     h1 = U ξ,   a = act(h1),   x1 = γ a / sqrt(ms(a) + ε)   (RMSNorm with gain γ, placed before W: the pre-norm
     placement of the engine),   h2 = W x1 / √n,   f = ⟨v, act(h2)⟩_n.
   With the learning rate η n on U, W, v (μP), W_t = W_0 − η Σ_(s<t) δh2_s x1_sᵀ/√n, v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s)
   and, through the executed norm backward `Ops.rmsnormVjp` (dA = u / r − a T / r³, u = γ δx1, T = ⟨u, a⟩_n, r = sqrt(ms(a) + ε)),
   h1_(t+1) = h1_t − η act'(h1_t) dA_t. Every quantity is a function of the G-vars of W_0 (forward on x1_t, transposed on
   δh2_t) and of scalar moments. The norm's scale `s(m) = 1/sqrt(m + ε)` enters the inputs as a coefficient continuous in the
   moment m = ms(act(h1_t)); the program is stated for an abstract Lipschitz s (`s` = (max m 0 + ε)^(-1/2) for ε > 0).

   Layout: instructions 0 (A 1: h1_0) and 1 (C 1: v), then T + 1 blocks of `bzN T = 2T + 7` instructions; block t starts at
   2 + t·bzN T; positions: 0 μ_t = ms(act(h1_t)); 1 + r (r < T) ⟨x1_r, x1_t⟩; T + 1 W forward on x1_t (`fI`); T + 2 f_t (`oI`);
   T + 3 + r ⟨δh2_r, δh2_t⟩; 2T + 3 W transposed on δh2_t (`bI`); 2T + 4 τ_t = ⟨u_t, a_t⟩_n (`tauI`); 2T + 5 υ_t = ms(u_t);
   2T + 6 D_t = ms(dA_t). Every instruction that is not a use of W has its own fresh matrix with the constant input 1 (a
   placeholder: a moment of one stage is visible only to the inputs of later stages). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.OpsReal.Norm

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Layout

variable (T : ℕ)

/-- Block size. -/
def bzN : ℕ := 2 * T + 7

/-- Instruction at position p of block t. -/
def idxN (t p : ℕ) : ℕ := 2 + (p + bzN T * t)

/-- Host of the moment μ_t = ms(act(h1_t)). -/
def muI (t : ℕ) : ℕ := idxN T t 0
/-- Host of ⟨x1_r, x1_t⟩. -/
def pI (r t : ℕ) : ℕ := idxN T t (1 + r)
/-- W forward on x1_t. -/
def fI (t : ℕ) : ℕ := idxN T t (T + 1)
/-- Host of the output moment f_t. -/
def oI (t : ℕ) : ℕ := idxN T t (T + 2)
/-- Host of ⟨δh2_r, δh2_t⟩. -/
def qI (r t : ℕ) : ℕ := idxN T t (T + 3 + r)
/-- W transposed on δh2_t. -/
def bI (t : ℕ) : ℕ := idxN T t (2 * T + 3)
/-- Host of τ_t = ⟨u_t, a_t⟩_n (the radial part of the norm's backward). -/
def tauI (t : ℕ) : ℕ := idxN T t (2 * T + 4)
/-- Host of υ_t = ms(u_t) (the gradient arriving at the norm's output, times the gain). -/
def upI (t : ℕ) : ℕ := idxN T t (2 * T + 5)
/-- Host of D_t = ms(dA_t) (the gradient leaving the norm). -/
def dI (t : ℕ) : ℕ := idxN T t (2 * T + 6)

/-- The number of instructions. -/
def kN : ℕ := 2 + bzN T * (T + 1)

/-- Block coordinates of an instruction k ≥ 2: step and position. -/
def stN (k : ℕ) : ℕ := (k - 2) / bzN T
def poN (k : ℕ) : ℕ := (k - 2) % bzN T

/-- The uses of W: forward on x1_t and transposed on δh2_t (every t ≤ T). -/
def isWN (k : ℕ) : Prop := 2 ≤ k ∧ (poN T k = T + 1 ∨ poN T k = 2 * T + 3)

instance (k : ℕ) : Decidable (isWN T k) := by unfold isWN; infer_instance

/-- Matrices: 0 = W; every other instruction k < kN has its own matrix k + 1. -/
def matN (k : ℕ) : Fin (kN T + 1) := if isWN T k then 0 else ⟨min (k + 1) (kN T), by omega⟩

/-- The transposed uses. -/
def trN (k : ℕ) : Bool := decide (2 ≤ k ∧ poN T k = 2 * T + 3)

end Layout

section Rows

variable (act dact dl : ℝ → ℝ) (s : ℝ → ℝ) (η γ : ℝ) (T : ℕ)

/-- h1_t from the G-vars (by index, `u`) and the moments (by index, `m`):
    h1_(t+1) = h1_t − η act'(h1_t) dA_t, dA_t = γ δx1_t s(μ_t) − act(h1_t) τ_t s(μ_t)³, δx1_t = g_(bI t) − η Σ_(r<t) q_rt x1_r,
    x1_r = γ act(h1_r) s(μ_r). -/
def h1N (u m : ℕ → ℝ) : ℕ → ℝ
  | 0 => u 0
  | t + 1 => h1N u m t - η * dact (h1N u m t) *
      (γ * (u (bI T t) - η * ∑ r : Fin t, m (qI T r t) * (γ * act (h1N u m r) * s (m (muI T r))))
          * s (m (muI T t))
        - act (h1N u m t) * m (tauI T t) * s (m (muI T t)) ^ 3)
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | exact Nat.lt_succ_of_lt (Fin.isLt _)

/-- The normalised activation x1_t = γ act(h1_t) s(μ_t) (the input of W at step t). -/
def x1N (u m : ℕ → ℝ) (t : ℕ) : ℝ := γ * act (h1N act dact s η γ T u m t) * s (m (muI T t))

/-- δx1_t = g_(bI t) − η Σ_(r<t) q_rt x1_r (the gradient at x1 after the weight updates, scaled by n). -/
def dxN (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u (bI T t) - η * ∑ r : Fin t, m (qI T r t) * x1N act dact s η γ T u m r

/-- The gradient leaving the norm, scaled by n: dA_t = γ δx1_t s(μ_t) − act(h1_t) τ_t s(μ_t)³ (`Ops.rmsnormVjp`). -/
def dAN (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  γ * dxN act dact s η γ T u m t * s (m (muI T t))
    - act (h1N act dact s η γ T u m t) * m (tauI T t) * s (m (muI T t)) ^ 3

lemma h1N_succ (u m : ℕ → ℝ) (t : ℕ) :
    h1N act dact s η γ T u m (t + 1)
      = h1N act dact s η γ T u m t - η * dact (h1N act dact s η γ T u m t) * dAN act dact s η γ T u m t := by
  rw [h1N]
  rfl

lemma h1N_zero (u m : ℕ → ℝ) : h1N act dact s η γ T u m 0 = u 0 := by rw [h1N]

/-- h2_t from the G-vars and the moments (with v_r = v_0 − η Σ_(s<r) ℓ'(f_s) act(h2_s) inside δh2_r). -/
def h2N (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u (fI T t) - η * ∑ r : Fin t, m (pI T r t) * (dl (m (oI T r))
      * (u 1 - η * ∑ s : Fin r, dl (m (oI T s)) * act (h2N u m s)) * dact (h2N u m r))
termination_by t
decreasing_by all_goals first | exact r.isLt | exact (Fin.isLt _).trans r.isLt

/-- The readout weights at step t: v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s). -/
def vN (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u 1 - η * ∑ s : Fin t, dl (m (oI T s)) * act (h2N act dact dl η T u m s)

/-- δh2_t = ℓ'(f_t) v_t act'(h2_t). -/
def d2N (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  dl (m (oI T t)) * vN act dact dl η T u m t * dact (h2N act dact dl η T u m t)

/-- The inputs: x^(fI t) = x1_t, x^(bI t) = δh2_t, constant 1 otherwise. -/
def phiN : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ poN T k = T + 1 then x1N act dact s η γ T (eg u) (eg m) (stN T k)
  else if 2 ≤ k ∧ poN T k = 2 * T + 3 then d2N act dact dl η T (eg u) (eg m) (stN T k)
  else 1

/-- Moments: μ_t, ⟨x1_r, x1_t⟩ (r < t), f_t = ⟨v_t, act(h2_t)⟩, ⟨δh2_r, δh2_t⟩ (r < t), τ_t = ⟨u_t, act(h1_t)⟩,
    υ_t = ms(u_t) with u_t = γ δx1_t, D_t = ms(dA_t); 0 otherwise. -/
def psiN : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ poN T k = 0 then
    act (h1N act dact s η γ T (eg u) (eg m) (stN T k)) * act (h1N act dact s η γ T (eg u) (eg m) (stN T k))
  else if 2 ≤ k ∧ 1 ≤ poN T k ∧ poN T k ≤ T ∧ poN T k - 1 < stN T k then
    x1N act dact s η γ T (eg u) (eg m) (poN T k - 1) * x1N act dact s η γ T (eg u) (eg m) (stN T k)
  else if 2 ≤ k ∧ poN T k = T + 2 then
    vN act dact dl η T (eg u) (eg m) (stN T k) * act (h2N act dact dl η T (eg u) (eg m) (stN T k))
  else if 2 ≤ k ∧ T + 3 ≤ poN T k ∧ poN T k ≤ 2 * T + 2 ∧ poN T k - (T + 3) < stN T k then
    d2N act dact dl η T (eg u) (eg m) (poN T k - (T + 3)) * d2N act dact dl η T (eg u) (eg m) (stN T k)
  else if 2 ≤ k ∧ poN T k = 2 * T + 4 then
    (γ * dxN act dact s η γ T (eg u) (eg m) (stN T k)) * act (h1N act dact s η γ T (eg u) (eg m) (stN T k))
  else if 2 ≤ k ∧ poN T k = 2 * T + 5 then
    (γ * dxN act dact s η γ T (eg u) (eg m) (stN T k)) * (γ * dxN act dact s η γ T (eg u) (eg m) (stN T k))
  else if 2 ≤ k ∧ poN T k = 2 * T + 6 then
    dAN act dact s η γ T (eg u) (eg m) (stN T k) * dAN act dact s η γ T (eg u) (eg m) (stN T k)
  else 0

end Rows

/-! ### The program's arrays and the executed training (statements in `Exec.lean`) -/

section Prog

variable (act dact dl : ℝ → ℝ) (s : ℝ → ℝ) (η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

/-- The G-vars of the program at width n. -/
abbrev GN : Fin n → Fin (kN T) → ℝ :=
  GenX.gvarsT (matN T) (trN T) (GenX.xM (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T)) n (kN T) Ws

/-- The empirical moments of the program, by index. -/
abbrev MoN : ℕ → ℝ := fun b => GenX.momF (psiN act dact dl s η γ T) (GN act dact dl s η γ T Ws) b

/-- The row of the full array, by index. -/
abbrev RwN (j : Fin n) : ℕ → ℝ := eg (GN act dact dl s η γ T Ws j)

end Prog

end TensorEngine.Programs.NormNet
