/- The trained pre-norm relu-MLP stack (`Rules/PreNormStack.lean`) as random tensors, at its base point (every matrix
   at its init value W0) with the model's channel decomposition of each change (round 4's `linearChange`, relu and the
   RMS norm per channel), over L(N) blocks with their own init matrices, steps and grown parts:

     e = W_e x0;  x_0 = e;  block l < L:  u_l = N(x_l), a_l = A_l u_l, h_l = relu(a_l), b_l = B_l h_l,
     x_(l+1) = x_l + k b_l;  f = N(x_L), y = W_out f.

   The stream's change s_l (the total change of x_l) starts as the sum of the embedding's channel changes and grows by
   k times the sum of block l's channel changes, where block l reads x_l with input change s_l in the prop_grown channel:
   s_(l+1) = s_l + k (db_l,S + db_l,L + db_l,P + db_l,PG). The stream's whole change is read through the grown maps
   (prop_grown); its init-map part is not separated (the stream tensors' prop quantity is zero). The representative block of the
   model's graph stands for the L blocks: its quantities are the averages over the blocks (`avgT`). Every quantity is
   truncated to an event E (`EQT`: E[1_E ms]); the theorems take E to be the operator-norm event of the 2L + 2 init
   matrices. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic
import TensorEngine.Proofs.RuleCheck.LinkNodeBasic
import TensorEngine.Proofs.TrainedDeep.Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-! ### pointwise ops and the model's channel decomposition -/

/-- The model's channel decomposition of a linear op's change (`linearChange`, pointwise): shared
    k dW x + k dW dx_S + k G dx_S, local k W0 dx_L + k G dx_L + k W0 dx_S, prop k W0 dx_P + k W0 dx_PG,
    prop_grown k G dx_P + k G dx_PG. -/
noncomputable def linChg {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ)
    (dx : Fin 4 → Fin nn → ℝ) : Fin 4 → Fin m → ℝ
  | 0 => fun i => Ops.linear k ΔW x i + Ops.linear k ΔW (dx 0) i + Ops.linear k G (dx 0) i
  | 1 => fun i => Ops.linear k W0 (dx 1) i + Ops.linear k G (dx 1) i + Ops.linear k W0 (dx 0) i
  | 2 => fun i => Ops.linear k W0 (dx 2) i + Ops.linear k W0 (dx 3) i + 0
  | 3 => fun i => Ops.linear k G (dx 2) i + Ops.linear k G (dx 3) i + 0

/-- An input change carried only in the prop_grown channel (how the model reads a stream's change). -/
def inGrown {n : ℕ} (v : Fin n → ℝ) : Fin 4 → Fin n → ℝ := fun c => if c = 3 then v else fun _ => 0

/-- The change in the propagated channels, prop plus prop_grown. -/
def propSum {n : ℕ} (d : Fin 4 → Fin n → ℝ) : Fin n → ℝ := fun i => d 2 i + d 3 i

/-- The RMS norm's (no gain) change per channel. -/
noncomputable def normChg {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (dx : Fin 4 → Fin n → ℝ) : Fin 4 → Fin n → ℝ :=
  fun c i => Ops.rmsnorm eps (fun j => x j + dx c j) i - Ops.rmsnorm eps x i

/-- relu's change per channel. -/
noncomputable def reluChg {n : ℕ} (a : Fin n → ℝ) (da : Fin 4 → Fin n → ℝ) : Fin 4 → Fin n → ℝ :=
  fun c i => Ops.relu (a i + da c i) - Ops.relu (a i)

/-- relu applied entrywise. -/
noncomputable def reluV {n : ℕ} (a : Fin n → ℝ) : Fin n → ℝ := fun i => Ops.relu (a i)

/-! ### the network -/

variable {Ω : ℝ → Type}

/-- The stack: input x0 (d0 features), embedding W_e (d0 → n), blocks l ∈ ℕ (only l < L(N) are used) with W_a,l
    (n → m) and W_b,l (m → n), readout W_out (n → d3), the branch multiplier k(N) and the norms' ε. Each layer
    carries its init matrix W0, step ΔW and grown part G (`LinLayer`). -/
structure PNNet (Ω : ℝ → Type) (d0 n m d3 : ℝ → ℕ) where
  X0 : ∀ N, Ω N → Fin (d0 N) → ℝ
  We : LinLayer Ω n d0
  Wa : ℕ → LinLayer Ω m n
  Wb : ℕ → LinLayer Ω n m
  Wo : LinLayer Ω d3 n
  kres : ℝ → ℝ
  eps : ℝ

namespace PNNet

variable {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- A layer at its init matrix. -/
noncomputable def linAt {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (N : ℝ) (ω : Ω N) (x : Fin (nn N) → ℝ) :
    Fin (m' N) → ℝ :=
  Ops.linear (L.kf N) (L.W0' N ω) x

/-- A layer's change per channel. -/
noncomputable def chgAt {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (N : ℝ) (ω : Ω N) (x : Fin (nn N) → ℝ)
    (dx : Fin 4 → Fin (nn N) → ℝ) : Fin 4 → Fin (m' N) → ℝ :=
  linChg (L.kf N) (L.W0' N ω) (L.G N ω) (L.ΔW N ω) x dx

/-- The embedding and its change. -/
noncomputable def emb (N : ℝ) (ω : Ω N) : Fin (n N) → ℝ := linAt M.We N ω (M.X0 N ω)
noncomputable def demb (N : ℝ) (ω : Ω N) : Fin 4 → Fin (n N) → ℝ := chgAt M.We N ω (M.X0 N ω) fun _ _ => 0

/-! block l reading x with input change v (prop) -/

noncomputable def bu (N : ℝ) (x : Fin (n N) → ℝ) : Fin (n N) → ℝ := Ops.rmsnorm M.eps x
noncomputable def bdu (N : ℝ) (x v : Fin (n N) → ℝ) : Fin 4 → Fin (n N) → ℝ := normChg M.eps x (inGrown v)
noncomputable def ba (l : ℕ) (N : ℝ) (ω : Ω N) (x : Fin (n N) → ℝ) : Fin (m N) → ℝ := linAt (M.Wa l) N ω (M.bu N x)
noncomputable def bda (l : ℕ) (N : ℝ) (ω : Ω N) (x v : Fin (n N) → ℝ) : Fin 4 → Fin (m N) → ℝ :=
  chgAt (M.Wa l) N ω (M.bu N x) (M.bdu N x v)
noncomputable def bh (l : ℕ) (N : ℝ) (ω : Ω N) (x : Fin (n N) → ℝ) : Fin (m N) → ℝ := reluV (M.ba l N ω x)
noncomputable def bdh (l : ℕ) (N : ℝ) (ω : Ω N) (x v : Fin (n N) → ℝ) : Fin 4 → Fin (m N) → ℝ :=
  reluChg (M.ba l N ω x) (M.bda l N ω x v)
noncomputable def bb (l : ℕ) (N : ℝ) (ω : Ω N) (x : Fin (n N) → ℝ) : Fin (n N) → ℝ := linAt (M.Wb l) N ω (M.bh l N ω x)
noncomputable def bdb (l : ℕ) (N : ℝ) (ω : Ω N) (x v : Fin (n N) → ℝ) : Fin 4 → Fin (n N) → ℝ :=
  chgAt (M.Wb l) N ω (M.bh l N ω x) (M.bdh l N ω x v)

/-- The stream at the base point and its change, before block l (l = 0: the embedding and its total change). -/
noncomputable def state (N : ℝ) (ω : Ω N) : ℕ → (Fin (n N) → ℝ) × (Fin (n N) → ℝ)
  | 0 => (M.emb N ω, fun i => M.demb N ω 0 i + M.demb N ω 1 i + propSum (M.demb N ω) i)
  | l + 1 =>
    let p := state N ω l
    (fun i => p.1 i + M.kres N * M.bb l N ω p.1 i,
     fun i => p.2 i + M.kres N * (M.bdb l N ω p.1 p.2 0 i + M.bdb l N ω p.1 p.2 1 i
       + propSum (M.bdb l N ω p.1 p.2) i))

/-- The stream x_l at the base point. -/
noncomputable def xs (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ := (M.state N ω l).1
/-- Its change s_l. -/
noncomputable def ss (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ := (M.state N ω l).2

/-! block l's tensors at the stream it reads -/

noncomputable def u (N : ℝ) (ω : Ω N) (l : ℕ) := M.bu N (M.xs N ω l)
noncomputable def du (N : ℝ) (ω : Ω N) (l : ℕ) := M.bdu N (M.xs N ω l) (M.ss N ω l)
noncomputable def a (N : ℝ) (ω : Ω N) (l : ℕ) := M.ba l N ω (M.xs N ω l)
noncomputable def da (N : ℝ) (ω : Ω N) (l : ℕ) := M.bda l N ω (M.xs N ω l) (M.ss N ω l)
noncomputable def h (N : ℝ) (ω : Ω N) (l : ℕ) := M.bh l N ω (M.xs N ω l)
noncomputable def dh (N : ℝ) (ω : Ω N) (l : ℕ) := M.bdh l N ω (M.xs N ω l) (M.ss N ω l)
noncomputable def b (N : ℝ) (ω : Ω N) (l : ℕ) := M.bb l N ω (M.xs N ω l)
noncomputable def db (N : ℝ) (ω : Ω N) (l : ℕ) := M.bdb l N ω (M.xs N ω l) (M.ss N ω l)

/-! the head, reading the final stream x_L -/

noncomputable def f (L : ℕ) (N : ℝ) (ω : Ω N) : Fin (n N) → ℝ := Ops.rmsnorm M.eps (M.xs N ω L)
noncomputable def df (L : ℕ) (N : ℝ) (ω : Ω N) : Fin 4 → Fin (n N) → ℝ := normChg M.eps (M.xs N ω L) (inGrown (M.ss N ω L))
noncomputable def y (L : ℕ) (N : ℝ) (ω : Ω N) : Fin (d3 N) → ℝ := linAt M.Wo N ω (M.f L N ω)
noncomputable def dy (L : ℕ) (N : ℝ) (ω : Ω N) : Fin 4 → Fin (d3 N) → ℝ := chgAt M.Wo N ω (M.f L N ω) (M.df L N ω)

theorem xs_succ (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.xs N ω (l + 1) = fun i => M.xs N ω l i + M.kres N * M.b N ω l i := rfl

theorem ss_succ (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.ss N ω (l + 1) = fun i => M.ss N ω l i + M.kres N * (M.db N ω l 0 i + M.db N ω l 1 i
      + propSum (M.db N ω l) i) := rfl

/-- Closed forms: x_j = x_0 + k Σ_{l<j} b_l, s_j = s_0 + k Σ_{l<j} (db_S + db_L + db_P + db_PG)_l. -/
theorem xs_eq (N : ℝ) (ω : Ω N) (j : ℕ) :
    M.xs N ω j = fun i => M.xs N ω 0 i + M.kres N * ∑ l ∈ range j, M.b N ω l i := by
  induction j with
  | zero => funext i; simp
  | succ j ih => rw [xs_succ, ih]; funext i; rw [Finset.sum_range_succ]; ring

theorem ss_eq (N : ℝ) (ω : Ω N) (j : ℕ) :
    M.ss N ω j = fun i => M.ss N ω 0 i + (M.kres N * ∑ l ∈ range j, M.db N ω l 0 i
      + M.kres N * ∑ l ∈ range j, M.db N ω l 1 i + M.kres N * ∑ l ∈ range j, propSum (M.db N ω l) i) := by
  induction j with
  | zero => funext i; simp
  | succ j ih =>
    rw [ss_succ, ih]; funext i; simp only [Finset.sum_range_succ]; ring

end PNNet

/-! ### quantities -/

variable [∀ N, MeasureSpace (Ω N)]

/-- E[1_E ms X] of a random tensor (truncated to the event E). -/
noncomputable def EQT {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (X : ∀ N, Ω N → Fin (n N) → ℝ) : ℝ → ℝ :=
  fun N => ∫ ω, (E N).indicator (fun ω => ms (n N) (X N ω)) ω

/-- The representative block's quantity: the average over the L(N) blocks of E[1_E ms X_l]. -/
noncomputable def avgT {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ) :
    ℝ → ℝ :=
  fun N => (∑ l ∈ range (Lb N), ∫ ω, (E N).indicator (fun ω => ms (n N) (X N ω l)) ω) / Lb N

namespace PNNet

variable {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- The quantities of the model's tensors (x, W_e, stream, ln, W_a, act, W_b, res, ln_f, W_out): forward and change
    per channel (shared, local, prop, prop_grown). The stream and the residual output carry their change in the
    prop_grown channel (none in prop). -/
noncomputable def q (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) : ℕ → ChangeQ
  | 0 => (EQT E M.X0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0)
  | 1 => (EQT E M.emb, EQT E fun N ω => M.demb N ω 0, EQT E fun N ω => M.demb N ω 1, EQT E fun N ω => M.demb N ω 2,
          EQT E fun N ω => M.demb N ω 3)
  | 2 => (avgT E Lb M.xs, fun _ => 0, fun _ => 0, fun _ => 0, avgT E Lb M.ss)
  | 3 => (avgT E Lb M.u, avgT E Lb fun N ω l => M.du N ω l 0, avgT E Lb fun N ω l => M.du N ω l 1,
          avgT E Lb fun N ω l => M.du N ω l 2, avgT E Lb fun N ω l => M.du N ω l 3)
  | 4 => (avgT E Lb M.a, avgT E Lb fun N ω l => M.da N ω l 0, avgT E Lb fun N ω l => M.da N ω l 1,
          avgT E Lb fun N ω l => M.da N ω l 2, avgT E Lb fun N ω l => M.da N ω l 3)
  | 5 => (avgT E Lb M.h, avgT E Lb fun N ω l => M.dh N ω l 0, avgT E Lb fun N ω l => M.dh N ω l 1,
          avgT E Lb fun N ω l => M.dh N ω l 2, avgT E Lb fun N ω l => M.dh N ω l 3)
  | 6 => (avgT E Lb M.b, avgT E Lb fun N ω l => M.db N ω l 0, avgT E Lb fun N ω l => M.db N ω l 1,
          avgT E Lb fun N ω l => M.db N ω l 2, avgT E Lb fun N ω l => M.db N ω l 3)
  | 7 => (EQT E fun N ω => M.xs N ω (Lb N), fun _ => 0, fun _ => 0, fun _ => 0, EQT E fun N ω => M.ss N ω (Lb N))
  | 8 => (EQT E fun N ω => M.f (Lb N) N ω, EQT E fun N ω => M.df (Lb N) N ω 0,
          EQT E fun N ω => M.df (Lb N) N ω 1, EQT E fun N ω => M.df (Lb N) N ω 2, EQT E fun N ω => M.df (Lb N) N ω 3)
  | 9 => (EQT E fun N ω => M.y (Lb N) N ω, EQT E fun N ω => M.dy (Lb N) N ω 0,
          EQT E fun N ω => M.dy (Lb N) N ω 1, EQT E fun N ω => M.dy (Lb N) N ω 2, EQT E fun N ω => M.dy (Lb N) N ω 3)
  | _ => (fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0)

end PNNet

end TensorEngine.Rules.TrainedDeep
