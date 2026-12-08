/- The engine's derived exponents are upper bounds, for concrete networks: the evaluator's output is computed by the
   kernel (`decide +kernel`: the exponent arithmetic is structurally recursive, `Rules/Exp.lean`), every per-op model
   side condition (update structure, update gains, propagation gain, fan-in, coherence) is discharged by computation,
   and what remains as hypotheses are the claims about the real network's quantities, op by op, packaged per op kind
   (`LinearInitClaims`, `BiasZeroClaims`, `ReluClaims`: there exist real quantities for the op's parameters with the
   parameterization's scales, satisfying the op's claims). -/
import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
import TensorEngine.Rules.ExamplesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-! ### deciding the evaluator's output by kernel computation -/

instance decEqOptExp : DecidableEq (Option Exp) := inferInstance
instance decEqStreamVal : DecidableEq StreamVal := @instDecidableEqProd _ _ decEqOptExp decEqOptExp
instance decEqChangeVal : DecidableEq ChangeVal :=
  @instDecidableEqProd _ _ inferInstance
    (@instDecidableEqProd _ _ decEqOptExp (@instDecidableEqProd _ _ decEqOptExp decEqStreamVal))
instance decEqStreams : DecidableEq Streams := @instDecidableEqList _ (@instDecidableEqProd _ _ inferInstance decEqStreamVal)
instance decEqEvaluation : DecidableEq (Option (List ChangeVal × Streams × Bool × Nat)) :=
  @Option.instDecidableEq _ (@instDecidableEqProd _ _ (@instDecidableEqList _ decEqChangeVal)
    (@instDecidableEqProd _ _ decEqStreams inferInstance))

/-- The computation reads no state and records no effect: a lifted `Except` value. Such a rule's side condition
    `m = pure a` follows from one run (`eq_pure_of_run`), which the kernel evaluates. -/
def PureLike {α : Type} (m : RuleM α) : Prop := ∃ e : Except String α, m = StateT.lift e

theorem pureLike_pure {α : Type} (a : α) : PureLike (pure a : RuleM α) := ⟨.ok a, rfl⟩
theorem pureLike_throw {α : Type} (e : String) : PureLike (throw e : RuleM α) := ⟨.error e, rfl⟩
theorem pureLike_lift {α : Type} (e : Except String α) : PureLike (StateT.lift e : RuleM α) := ⟨e, rfl⟩
theorem pureLike_bind {α β : Type} {m : RuleM α} {f : α → RuleM β} (hm : PureLike m) (hf : ∀ a, PureLike (f a)) :
    PureLike (m >>= f) := by
  obtain ⟨e, rfl⟩ := hm
  choose g hg using hf
  refine ⟨e >>= g, ?_⟩
  funext s
  cases e with
  | error x => rfl
  | ok v => show (f v).run s = _; rw [hg v]; rfl
theorem pureLike_ite {α : Type} (c : Prop) [Decidable c] {m1 m2 : RuleM α} (h1 : PureLike m1) (h2 : PureLike m2) :
    PureLike (if c then m1 else m2) := by
  by_cases hc : c
  · rw [if_pos hc]; exact h1
  · rw [if_neg hc]; exact h2
theorem pureLike_need {α : Type} (o : Option α) (w : String) : PureLike (need o w) := by
  cases o
  · exact pureLike_throw _
  · exact pureLike_pure _

macro "pl_tac" : tactic => `(tactic| repeat' (first
  | exact pureLike_pure _ | exact pureLike_throw _ | exact pureLike_need _ _ | exact pureLike_lift _
  | refine pureLike_bind ?_ (fun _ => ?_) | refine pureLike_ite _ ?_ ?_ | split | dsimp only))

theorem pureLike_value (c : Claim) (n : String) : PureLike (c.value n) := by
  unfold Claim.value
  pl_tac

theorem eq_pure_of_run {α : Type} {m : RuleM α} (hp : PureLike m) {a : α} (h : m.run {} = .ok (a, {})) :
    m = pure a := by
  obtain ⟨e, rfl⟩ := hp
  cases e with
  | error x => cases h
  | ok v =>
    have : v = a := by
      have := congrArg (fun r : Except String (α × Effects) => match r with | .ok p => some p.1 | _ => none) h
      simpa using this
    subst this; rfl

deriving instance DecidableEq for Effects

/-! ### per op kind: the claims on the real quantities -/

/-- A linear op y = k W x with a Gaussian init (variance s2 ~ σ), step μ (sign-like or other: its gains `gs`, the
    real update gain Gq), grown part gr, propagation gain pg (P) of the init part on a change, fan-in fi (n):
    claims.LINEAR_INIT_FORWARD for the forward second moment; the step's and grown part's action (shared channel),
    the init part on a change (local channel; a shared change rotates into local) for the change; on the propagated
    changes the init part's action in prop and the grown part's in prop_grown (`actingRoutes`). -/
def LinearInitClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (σ μ gr k fi pg : Exp)
    (gs : List Exp) : Prop :=
  ∃ (s2 kk n qmu qG P Gq : ℝ → ℝ) (K : ℝ),
    Upper A r s2 σ ∧ Upper A r kk k ∧ (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) ∧ Upper A r qmu μ ∧
    Upper A r qG gr ∧ Upper A r P pg ∧ UpperSum A r Gq gs ∧
    (Nonneg s2 ∧ Nonneg kk ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg P ∧ Nonneg Gq) ∧
    (Nonneg qx.1 ∧ ∀ c, Nonneg (chq qx c)) ∧ (∀ c, Nonneg (chq qy c)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N = kk N * s2 N * (n N * qx.1 N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ K * (Gq N * (kk N * qmu N * qx.1 N) + Gq N * (kk N * qG N * qx.2.1 N))) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.1 N ≤ K * (kk N * s2 N * P N * qx.2.2.1 N + Gq N * (kk N * qG N * qx.2.2.1 N)
      + kk N * s2 N * P N * qx.2.1 N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.2.1 N ≤ K * (kk N * s2 N * P N * (qx.2.2.2.1 N + qx.2.2.2.2 N))) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.2.2 N ≤ K * (Gq N * (kk N * qG N * (qx.2.2.2.1 N + qx.2.2.2.2 N))))

/-- A zero-initialised bias b (grown part gr, step μ): y = x + b, claims.ADD_BOUND for the second moment and the
    change (the step only in the shared channel). -/
def BiasZeroClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (μ gr : Exp) : Prop :=
  ∃ (qb qmu : ℝ → ℝ) (K : ℝ), Upper A r qb gr ∧ Upper A r qmu μ ∧ Nonneg qb ∧ Nonneg qmu ∧
    (Nonneg qx.1 ∧ ∀ c, Nonneg (chq qx c)) ∧ (∀ c, Nonneg (chq qy c)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * (qx.1 N + qb N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ K * (qx.2.1 N + qmu N)) ∧
    ∀ c, c ≠ 0 → ∀ N : ℝ, 1 ≤ N → chq qy c N ≤ K * chq qx c N

/-- ReLU: claims.ACT_RELU_FORWARD (second moment) and claims.ACT_RELU_CHANGE (the change, every channel). -/
def ReluClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) : Prop :=
  ∃ K : ℝ, (Nonneg qx.1 ∧ ∀ c, Nonneg (chq qx c)) ∧ (∀ c, Nonneg (chq qy c)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * qx.1 N) ∧ ∀ c (N : ℝ), 1 ≤ N → chq qy c N ≤ K * chq qx c N

/-! ### the 2-hidden-layer ReLU MLP -/

/-- What the evaluator computes for `Mlp2.ops` (tensors x, W_in, b_in, h0, W_h1, b_h1, h1, W_out, b_out): forward
    exponent and change exponent per channel (shared, local, prop, prop_grown). -/
def Mlp2.vals : List ChangeVal :=
  [(one, none, none, none, none),
   (one, some one, none, none, none), (one, some one, none, none, none), (one, some one, none, none, none),
   (one, some one, some one, none, none), (one, some one, some one, none, none), (one, some one, some one, none, none),
   (Mlp2.width (-1/2), some one, some one, none, none), (one, some one, some one, none, none)]

end TensorEngine.Rules
