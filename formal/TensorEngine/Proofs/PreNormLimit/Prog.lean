/- The pre-norm residual network's T-step training program (NETSOR⊤+): definitions.

   Layout (`Layout.lean`): instructions 0 (the embedding vector u = g^0 = (s0/√n) W 1), 1 (the readout vector v =
   g^1 = (σv/√n) W 1), then T + 1 steps; in each, per block l the norm moment M(l,t) = ms(x_l^t), the Gram moments
   P(l, r, t) = ⟨z_l^r, z_l^t⟩_n and the forward use of W_l on z_l^t = act(γ sc(M(l,t)) x_l^t) (G-var
   g_l^t = W_l z_l^t/√n), the output moment f_t, per block (downwards) the Gram moments Q(l, r, t) = ⟨δ_(l+1)^r,
   δ_(l+1)^t⟩_n, the transposed use of W_l on δ_(l+1)^t (G-var b_l^t = W_lᵀ δ_(l+1)^t/√n) and the radial moment
   τ(l,t) = ⟨w_l^t, x_l^t⟩_n. Matrix l is W_l, matrices L and L + 1 produce u and v; every other instruction uses one shared
   dummy matrix (L + 2) on the constant input 1 (its G-var is unused). All inputs are functions (`val`, `Rows.lean`) of
   the G-vars and moments of earlier instructions. The scale function `sc` is abstract here (the executed norm has
   sc(m) = 1/sqrt(m + ε), `ExecInv.lean`). -/
import TensorEngine.Proofs.PreNormLimit.RowsCongr
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.General.X.MlpStep

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX

section Prog

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ)

/-- The block a use of a hidden matrix refers to. -/
def useBlk (k : ℕ) : Option ℕ :=
  match dec L T k with
  | Role.fw _ l => some l
  | Role.bw _ l => some l
  | _ => none

/-- Matrix of instruction k: W_l for the uses of block l, matrix L for the embedding vector (instruction 0), L + 1 for
    the readout vector (instruction 1), the dummy matrix L + 2 for every other instruction. -/
def rMat (k : ℕ) : Fin (L + 3) :=
  match useBlk L T k with
  | some l => ⟨min l L, by omega⟩
  | none => if k = 0 then ⟨L, by omega⟩ else if k = 1 then ⟨L + 1, by omega⟩ else ⟨L + 2, by omega⟩

/-- The transposed uses. -/
def rTr (k : ℕ) : Bool :=
  match dec L T k with
  | Role.bw _ _ => true
  | _ => false

/-- σ of instruction k: s0 (embedding), σv (readout vector), 1. -/
def rSig (k : ℕ) : ℝ := if k = 0 then s0 else if k = 1 then σv else 1

/-- The branch input z_l^t = act(γ sc(M(l,t)) x_l^t) from the rows u (G-vars) and m (moments). -/
def zRow (u m : ℕ → ℝ) (t l : ℕ) : ℝ :=
  act (γ * sc (m (iM L T l t)) * val act dact dl sc c ηu ηW ηv γ L T u m t l)

/-- Inputs: z_l^t at the forward use (t, l), δ_(l+1)^t at the transposed use (t, l), the constant 1 otherwise. -/
def rPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  match dec L T k with
  | Role.fw t l => zRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l
  | Role.bw t l => val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t (2 * L + 2 - (l + 1))
  | _ => 1

/-- Moments: M(l, t) = x_l^t², P(l, r, t) (r < t), f_t = ⟨v_t, x_L^t⟩_n, Q(l, r, t) (r < t), τ(l, t) = w_l^t x_l^t, 0 otherwise. -/
def rPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  match dec L T k with
  | Role.mm t l => val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l
      * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l
  | Role.pm t l r => if r < t then zRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) r l
      * zRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l else 0
  | Role.out t => val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t (L + 1)
      * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t L
  | Role.qm t l r => if r < t then val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) r (2 * L + 2 - (l + 1))
      * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t (2 * L + 2 - (l + 1)) else 0
  | Role.tm t l => wRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l
      * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l
  | _ => 0

end Prog

end TensorEngine.Programs.PreNorm
