/- The part of `Proofs/RuleCheck/ConcreteAttn.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Concrete

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-! ### per op kind: the claims on the real quantities -/

/-- The linear init identity, from below (the exponents attained): claims.LINEAR_INIT_FORWARD with the init variance
    and multiplier bounded below. -/
def LinearInitLower (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (σ k fi : Exp) : Prop :=
  ∃ (s2 kk n : ℝ → ℝ), Lower A r s2 σ ∧ Lower A r kk k ∧ (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) ∧
    ∀ N : ℝ, 1 ≤ N → qy.1 N = kk N * s2 N * (n N * qx.1 N)

/-- A contraction over `o` (size n) with multiplier k and aligned gain ag: claims.CONTRACT_INIT_FORWARD (forward)
    and claims.MUL_DELTA through the aligned sum (change). -/
def ContractClaims (A : Finset String) (r : String → ℝ) (qa qb qz : ChangeQ) (o k ag : Exp) : Prop :=
  ∃ (kk n G : ℝ → ℝ) (K : ℝ), Upper A r kk k ∧ (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) ∧ Upper A r G ag ∧
    (Nonneg G ∧ Nonneg kk ∧ Nonneg qa.1 ∧ Nonneg qb.1 ∧ ∀ c, Nonneg (chq qa c) ∧ Nonneg (chq qb c)) ∧
    (Nonneg qz.2.1 ∧ Nonneg qz.2.2.1 ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N = kk N * n N * qa.1 N * qb.1 N) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * ((G N * kk N) * (chq qa c N * qb.1 N + qa.1 N * chq qb c N +
      chq qa c N * chq qb c N))

/-- Softmax over `keys` positions: claims.SOFTMAX_UNIFORM_INIT and claims.SOFTMAX_DERIVATIVE. -/
def SoftmaxClaims (A : Finset String) (r : String → ℝ) (qx qz : ChangeQ) (keys : Exp) : Prop :=
  ∃ (n : ℝ → ℝ) (K : ℝ), (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r keys) ∧ (∀ c, Nonneg (chq qx c)) ∧
    (Nonneg qz.2.1 ∧ Nonneg qz.2.2.1 ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N * n N ^ 2 ≤ K) ∧ ∀ c (N : ℝ), 1 ≤ N → chq qz c N * n N ^ 2 ≤ K * chq qx c N

/-- Attention (weights w over `keys` positions, values v): claims.ATTEND_MEAN_PLUS_NOISE (forward: the values' mean
    part qm, bounded by the effective count `eff`, and their noise) and claims.MUL_DELTA through the aligned sum. -/
def AttendClaims (A : Finset String) (r : String → ℝ) (qw qv qz : ChangeQ) (keys eff ag : Exp) : Prop :=
  ∃ (n qm G : ℝ → ℝ) (Km K : ℝ), (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r keys) ∧ Upper A r G ag ∧
    (Nonneg qw.1 ∧ Nonneg qm ∧ Nonneg qv.1 ∧ Nonneg G ∧ ∀ c, Nonneg (chq qw c) ∧ Nonneg (chq qv c)) ∧
    (Nonneg qz.2.1 ∧ Nonneg qz.2.2.1 ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ Km * qv.1 N) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N ≤ K * (n N ^ 2 * qw.1 N * qm N + n N * qw.1 N * qv.1 N)) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (G N * (chq qw c N * qv.1 N + qw.1 N * chq qv c N + chq qw c N * chq qv c N))

/-- The forward scale of a contraction's output is nonnegative. -/
theorem ContractClaims.nonneg {qa qb qz : ChangeQ} {o k ag : Exp} (h : ContractClaims A r qa qb qz o k ag) :
    Nonneg qz.1 := by
  obtain ⟨kk, n, G, K, -, hn, -, ⟨-, nkk, na, nb, -⟩, -, hF, -⟩ := h
  exact fun N hN => (hF N hN).symm ▸ mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (count_nonneg hn N hN))
    (na N hN)) (nb N hN)

/-- Attention read coherent through the score-value covariance (`Assumptions.across_overlaps` entry e, P36): as
    `AttendClaims`, the forward bound with claims.ATTENTION_SCORE_SCALE_MOMENT's second mean term, the values' scale
    times the logits' (ql) times P = N^(2e). -/
def AttendOverlapClaims (A : Finset String) (r : String → ℝ) (qw qv ql qz : ChangeQ) (keys eff e ag : Exp) : Prop :=
  ∃ (n qm G : ℝ → ℝ) (Km K : ℝ), (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r keys) ∧ Upper A r G ag ∧
    (Nonneg qw.1 ∧ Nonneg qm ∧ Nonneg qv.1 ∧ Nonneg ql.1 ∧ Nonneg G ∧ ∀ c, Nonneg (chq qw c) ∧ Nonneg (chq qv c)) ∧
    (Nonneg qz.2.1 ∧ Nonneg qz.2.2.1 ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ Km * qv.1 N) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N ≤ K * (n N ^ 2 * qw.1 N * qm N
      + n N ^ 2 * qw.1 N * (qv.1 N * ql.1 N * N ^ (2 * val A r e)) + n N * qw.1 N * qv.1 N)) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (G N * (chq qw c N * qv.1 N + qw.1 N * chq qv c N + chq qw c N * chq qv c N))

/-- Mean plus noise without the covariance term bounds the output with it: the overlap claim at any logits. -/
theorem AttendClaims.overlap {qw qv ql qz : ChangeQ} {keys eff e ag : Exp} (h : AttendClaims A r qw qv qz keys eff ag)
    (hl : Nonneg ql.1) : AttendOverlapClaims A r qw qv ql qz keys eff e ag := by
  obtain ⟨n, qm, G, Km, K, hn, hG, ⟨nw, nm, nv, nG, nch⟩, hz, hcommon, hF, hid⟩ := h
  refine ⟨n, qm, G, Km, max K 0, hn, hG, ⟨nw, nm, nv, hl, nG, nch⟩, hz, hcommon, fun N hN => ?_,
    fun c N hN => (hid c N hN).trans ?_⟩
  · have hn2 : 0 ≤ n N ^ 2 * qw.1 N := mul_nonneg (sq_nonneg _) (nw N hN)
    have ha := mul_nonneg hn2 (nm N hN)
    have hb := mul_nonneg hn2 (mul_nonneg (mul_nonneg (nv N hN) (hl N hN)) (Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) (2 * val A r e)))
    have hc := mul_nonneg (mul_nonneg (count_nonneg hn N hN) (nw N hN)) (nv N hN)
    calc qz.1 N ≤ K * (n N ^ 2 * qw.1 N * qm N + n N * qw.1 N * qv.1 N) := hF N hN
      _ ≤ max K 0 * (n N ^ 2 * qw.1 N * qm N + n N * qw.1 N * qv.1 N) :=
        mul_le_mul_of_nonneg_right (le_max_left K 0) (add_nonneg ha hc)
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (le_max_right K 0)
  · have hw := (nch c).1 N hN
    have hv := (nch c).2 N hN
    exact mul_le_mul_of_nonneg_right (le_max_left K 0) (mul_nonneg (nG N hN) (add_nonneg (add_nonneg
      (mul_nonneg hw (nv N hN)) (mul_nonneg (nw N hN) hv)) (mul_nonneg hw hv)))

/-- A reshape: claims.RESHAPE_FORWARD (the same entries). -/
def ReshapeClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) : Prop :=
  ∃ K : ℝ, Nonneg qx.1 ∧ (∀ c, Nonneg (chq qx c)) ∧ (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2.1 ∧ Nonneg qy.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * qx.1 N) ∧ ∀ c (N : ℝ), 1 ≤ N → chq qy c N ≤ K * chq qx c N

/-- A sum: claims.ADD_FORWARD / ADD_BOUND. -/
def AddClaims (A : Finset String) (r : String → ℝ) (qx qy qz : ChangeQ) : Prop :=
  ∃ K : ℝ, (Nonneg qx.1 ∧ Nonneg qy.1) ∧ (∀ c, Nonneg (chq qx c) ∧ Nonneg (chq qy c)) ∧
    (Nonneg qz.2.1 ∧ Nonneg qz.2.2.1 ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N ≤ K * (qx.1 N + qy.1 N)) ∧ ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq qx c N + chq qy c N)

/-! ### the attention block -/

/-- What the evaluator computes for `Attn.ops` (tensors tokens, embed, ln, W_q, W_k, W_v, scores, probs, attn,
    merge, W_o, res, ln_f, unembed). -/
def Attn.vals : List ChangeVal :=
  [(one, none, none, none, none),
   (one, some one, none, none, none), (one, some one, none, none, none),
   (one, some one, some one, none, none), (one, some one, some one, none, none), (one, some one, some one, none, none),
   (one, some one, some one, none, none),
   (Attn.seq (-1), some (Attn.seq (-1)), some (Attn.seq (-1)), none, none),
   (one, some one, some one, none, none), (one, some one, some one, none, none), (one, some one, some one, none, none),
   (one, some one, some one, none, none), (one, some one, some one, none, none),
   (Attn.width (-1/2), some one, some one, none, none)]

/-- The tensors whose forward scale is needed from below: the norms' inputs (embed's output 1, the residual sum 11),
    closed under first inputs (tokens 0). -/
def Attn.lowerSet (i : Nat) : Bool := i == 0 || i == 1 || i == 11

instance decEqOptVals : DecidableEq (Option (List ChangeVal)) := @Option.instDecidableEq _ (@instDecidableEqList _ decEqChangeVal)

end TensorEngine.Rules
