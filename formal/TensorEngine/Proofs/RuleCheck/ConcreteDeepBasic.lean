/- The part of `Proofs/RuleCheck/ConcreteDeep.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
import TensorEngine.Rules.ExamplesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-! ### per op kind: the claims on the real quantities -/

/-- The stream's start: the input as is (forward), its change is the stream's accumulated change, carried in the
    propagated channels: the prop part at most a constant times the start's own prop channel, the prop_grown part
    times its prop_grown, shared and local ones (`qv`, each channel at most the input's). -/
def StreamClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) : Prop :=
  ∃ (qv : ChangeQ) (K : ℝ), (∀ N : ℝ, 1 ≤ N → qy.1 N = qx.1 N) ∧ (∀ c (N : ℝ), 1 ≤ N → chq qv c N ≤ chq qx c N) ∧
    ((∀ c, Nonneg (chq qv c)) ∧ Nonneg qy.2.2.2.1 ∧ Nonneg qy.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N = 0 ∧ qy.2.2.1 N = 0) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.2.1 N ≤ K * qv.2.2.2.1 N) ∧
    ∀ N : ℝ, 1 ≤ N → qy.2.2.2.2 N ≤ K * (qv.2.2.2.2 N + qv.2.1 N + qv.2.2.1 N)

/-- A pre-norm residual over L = N^d blocks with branch multiplier k: claims.RESIDUAL_FORWARD (forward: the stream's
    second moment plus the L uncorrelated branches'), the change of the L blocks per channel summed with the
    channel's depth coherence (`D c`, the scale of the depth sums `ods c`, claims.EQUICORRELATED_SUM), and the
    stream's real change in the propagated channels (as `StreamClaims`). -/
def ResidualClaims (A : Finset String) (r : String → ℝ) (qx qb qz : ChangeQ) (k d : Exp) (ods : Fin 4 → List Exp) :
    Prop :=
  ∃ (qv : ChangeQ) (kk L : ℝ → ℝ) (D : Fin 4 → ℝ → ℝ) (Kv K : ℝ), Upper A r kk k ∧
    (∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) ∧ (∀ c, UpperSum A r (D c) (ods c)) ∧
    (Nonneg kk ∧ Nonneg qx.1 ∧ Nonneg qb.1 ∧ ∀ c, Nonneg (D c) ∧ Nonneg (chq qx c) ∧ Nonneg (chq qb c)) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N = qx.1 N + L N * kk N * qb.1 N) ∧
    (∀ c (N : ℝ), 1 ≤ N → chq qv c N ≤ Kv * (chq qx c N + kk N * D c N * chq qb c N)) ∧
    ((∀ c, Nonneg (chq qv c)) ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.2.1 N = 0 ∧ qz.2.2.1 N = 0) ∧
    (∀ N : ℝ, 1 ≤ N → qz.2.2.2.1 N ≤ K * qv.2.2.2.1 N) ∧
    ∀ N : ℝ, 1 ≤ N → qz.2.2.2.2 N ≤ K * (qv.2.2.2.2 N + qv.2.1 N + qv.2.2.1 N)

/-- A norm's output scale σ from below: claims.rms_norm_output_lower with the gain bounded below. -/
def NormLower (A : Finset String) (r : String → ℝ) (qy : ChangeQ) (σ : Exp) : Prop :=
  ∃ (qg : ℝ → ℝ) (c : ℝ), Lower A r qg σ ∧ 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * qg N ≤ qy.1 N

/-! ### the deep transformer -/

/-- What the evaluator computes for `Deep.ops` (tensors tokens, embed, stream, ln_attn, W_q, W_k, W_v, q_norm,
    k_norm, scores, probs, attn, merge, W_o, res_attn, ln_mlp, W_up, act, W_down, res_mlp, ln_f, unembed): every
    activation Θ(1) with Θ(1) changes, the stream's accumulated change Θ(1) through the
    grown maps and depth^-1/2 through the init maps, the logits width^-1/2 at init. -/
def Deep.vals : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none),
   (one, none, none, some (Deep.depth (-1/2)), some one), (one, some one, none, some (Deep.depth (-1/2)), some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, none, none, some (Deep.depth (-1/2)), some one), (one, some one, none, some (Deep.depth (-1/2)), some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, some one, some one, some one, some one),
   (one, none, none, some (Deep.depth (-1/2)), some one), (one, some one, none, some (Deep.depth (-1/2)), some one),
   (Deep.width (-1/2), some one, some one, some one, some one)]

/-- The depth sums per channel: shared and local diluted (one coherent block per position, depth), prop
    independent (depth/2), prop_grown aligned (depth). -/
def Deep.ods : Fin 4 → List Exp
  | 0 => [Deep.depth 1]
  | 1 => [Deep.depth 1]
  | 2 => [Deep.depth (1/2)]
  | 3 => [Deep.depth 1]

/-- The norms' inputs (stream 2, W_q 4, W_k 5, res_attn 14, res_mlp 19) closed under first inputs. -/
def Deep.lowerSet (i : Nat) : Bool := [0, 1, 2, 3, 4, 5, 14, 19].contains i

end TensorEngine.Rules
