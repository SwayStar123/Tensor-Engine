"""Spread attention's premises and the softmax derivative's noncancellation condition (P42), on the executed causal
softmax (`Ops.causalSoftmaxRow`, `Ops.causalSoftmaxBackRow`).

Lean: statements generated into `formal/TensorEngine/Generated/SpreadAttention.lean`; proofs in
`formal/TensorEngine/Proofs/SpreadAttention.lean`. `assumptions.SPREAD_ATTENTION` lists the first as a special case and
the second as a consequence; neither discharges it (the repeated-key frequency is a property of the data, the backward
signal's noncancellation one of the loss).
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "SpreadAttention"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Attention", "TensorEngine.OpsReal")

_K = "(((q : ℕ) : ℝ) + 1)"
_NRM = "(∑ k, if k ≤ q then v k ^ 2 else 0)"
_DEV = f"(∑ k, if k ≤ q then (v k - (∑ j, if j ≤ q then v j else 0) / {_K}) ^ 2 else 0)"
_DS = "∑ k, Ops.causalSoftmaxBackRow q s v k ^ 2"
_TWO = "(fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0)"       # two equal-size key types, score gap t
_SIGN = "(fun j : Fin (2 * m) => if (j : ℕ) < m then (1 : ℝ) else -1)"

SOFTMAX_REPEATED_KEY_SPREAD = Claim(
    name="softmax_repeated_key_spread",
    used_by=("assumptions.SPREAD_ATTENTION (special case: K_eff = Theta(keys) and P_max = O(1 / keys) for repeated "
             "keys and for a bounded score range; P42 F6 and F5's deterministic core)"),
    statement=("Executed causal row q, K = q + 1 unmasked keys, P its weights. (1) Repeated keys (P42 F6): if keys of "
               "one class (cls j = cls k) get equal scores and every class present among the unmasked keys has at "
               "least delta K members (delta > 0), then every weight is at most 1 / (delta K) and K_eff = 1 / sum_k "
               "P_k^2 >= delta K, at any scores, so at every width, step and lr when the classes are token types "
               "whose scores the network cannot tell apart (identical tokens without positional encoding). No lower bound on each weight follows. (2) A score "
               "range at most 2M on the unmasked keys gives K_eff >= e^{-2M} K (the weights' bounds are "
               "`softmax_uniform_init`). (3) Witness and sharpness: K = 2m keys in two types of m, scores t and 0, "
               "satisfy (1)'s hypotheses with delta = 1/2 for every t; their weights are e^t / (m (e^t + 1)) and "
               "1 / (m (e^t + 1)), and for every c < 1 some t puts every first-type weight above c / (delta K): the "
               "constant 1 in (1) cannot be lowered."),
    terms=(),
    lean_identity=f"""
(∀ {{α : Type}} [DecidableEq α] (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (cls : Fin T → α) (δ : ℝ), 0 < δ →
    (∀ j k, j ≤ q → k ≤ q → cls j = cls k → s j = s k) →
    (∀ k, k ≤ q → δ * {_K} ≤ ((Finset.univ.filter fun j => j ≤ q ∧ cls j = cls k).card : ℝ)) →
    (∀ k, Ops.causalSoftmaxRow q s k ≤ 1 / (δ * {_K})) ∧
      δ * {_K} ≤ 1 / ∑ k, Ops.causalSoftmaxRow q s k ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (M : ℝ),
    (∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) →
    Real.exp (-(2 * M)) * {_K} ≤ 1 / ∑ k, Ops.causalSoftmaxRow q s k ^ 2) ∧
  ∀ (m : ℕ) (q : Fin (2 * m)), (q : ℕ) + 1 = 2 * m →
    (∀ t : ℝ,
      (∀ j k, j ≤ q → k ≤ q → decide ((j : ℕ) < m) = decide ((k : ℕ) < m) → {_TWO} j = {_TWO} k) ∧
      (∀ k, k ≤ q → 1 / 2 * {_K}
        ≤ ((Finset.univ.filter fun j => j ≤ q ∧ decide ((j : ℕ) < m) = decide ((k : ℕ) < m)).card : ℝ)) ∧
      ∀ k, Ops.causalSoftmaxRow q {_TWO} k
        = (if (k : ℕ) < m then Real.exp t else 1) / ((m : ℝ) * (Real.exp t + 1))) ∧
    ∀ c : ℝ, c < 1 → ∃ t : ℝ, ∀ k : Fin (2 * m), (k : ℕ) < m →
      c * (1 / (1 / 2 * {_K})) < Ops.causalSoftmaxRow q {_TWO} k
""",
)

SOFTMAX_DERIVATIVE_NONCANCELLATION = Claim(
    name="softmax_derivative_noncancellation",
    used_by=("assumptions.SPREAD_ATTENTION (consequence: the softmax derivative's two-sided reading v - keys given "
             "per-weight bounds and the output gradient's noncancellation; P42 open item 3)"),
    statement=("Executed causal row q, K = q + 1 unmasked keys, P its weights, v the backward signal, mean v and "
               "norms over the unmasked keys, J v = `Ops.causalSoftmaxBackRow`. (17) If every unmasked weight is in "
               "[a/K, b/K], 0 <= a, then (a/K)^2 |v - mean v|^2 <= |J v|^2 <= (b/K)^2 |v - mean v|^2 (the upper side "
               "as J 1 = 0). (19) If moreover |v - mean v|^2 >= eps^2 |v|^2 (noncancellation, eps >= 0), then "
               "(a eps / K)^2 |v|^2 <= |J v|^2 <= (b/K)^2 |v|^2. Converse: with weights <= b/K, b > 0, a lower bound "
               "|J v|^2 >= (c0/K)^2 |v|^2 forces |v - mean v|^2 >= (c0/b)^2 |v|^2, so noncancellation is necessary "
               "and sufficient for the two-sided exponent v - keys under spread weights. Spread alone does not give "
               "it: a constant signal has J v = 0 at any scores; and with K = 2m keys in two types of m (scores t, "
               "0; the repeated-key hypotheses of `softmax_repeated_key_spread` with delta = 1/2, every weight <= "
               "2/K) and v = +-1 by type (mean v = 0), |J v|^2 = (4 delta' (1 - delta'))^2 |v|^2 / K^2, delta' = "
               "1 / (e^t + 1) the second type's mass, below (c/K)^2 |v|^2 for every c > 0 at some t."),
    terms=(),
    lean_identity=f"""
(∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (a b : ℝ), 0 ≤ a →
    (∀ k, k ≤ q → a / {_K} ≤ Ops.causalSoftmaxRow q s k ∧ Ops.causalSoftmaxRow q s k ≤ b / {_K}) →
    (a / {_K}) ^ 2 * {_DEV} ≤ {_DS} ∧ {_DS} ≤ (b / {_K}) ^ 2 * {_DEV}) ∧
  (∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (a b ε : ℝ), 0 ≤ a → 0 ≤ ε →
    (∀ k, k ≤ q → a / {_K} ≤ Ops.causalSoftmaxRow q s k ∧ Ops.causalSoftmaxRow q s k ≤ b / {_K}) →
    ε ^ 2 * {_NRM} ≤ {_DEV} →
    (a * ε / {_K}) ^ 2 * {_NRM} ≤ {_DS} ∧ {_DS} ≤ (b / {_K}) ^ 2 * {_NRM}) ∧
  (∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (b c0 : ℝ), 0 < b →
    (∀ k, k ≤ q → Ops.causalSoftmaxRow q s k ≤ b / {_K}) →
    (c0 / {_K}) ^ 2 * {_NRM} ≤ {_DS} → (c0 / b) ^ 2 * {_NRM} ≤ {_DEV}) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (c : ℝ) (k : Fin T), Ops.causalSoftmaxBackRow q s (fun _ => c) k = 0) ∧
  ∀ (m : ℕ) (q : Fin (2 * m)), (q : ℕ) + 1 = 2 * m →
    (∀ t : ℝ,
      (∀ k, Ops.causalSoftmaxRow q {_TWO} k ≤ 2 / {_K}) ∧
      (∑ j, if j ≤ q then {_SIGN} j else 0) = 0 ∧
      ∑ k, Ops.causalSoftmaxBackRow q {_TWO} {_SIGN} k ^ 2
        = (4 * (Real.exp t / (Real.exp t + 1)) * (1 / (Real.exp t + 1))) ^ 2 / {_K} ^ 2
          * ∑ k, (if k ≤ q then {_SIGN} k ^ 2 else 0)) ∧
    ∀ c : ℝ, 0 < c → ∃ t : ℝ,
      ∑ k, Ops.causalSoftmaxBackRow q {_TWO} {_SIGN} k ^ 2 < (c / {_K}) ^ 2 * ∑ k, (if k ≤ q then {_SIGN} k ^ 2 else 0)
""",
)

CLAIMS = (SOFTMAX_REPEATED_KEY_SPREAD, SOFTMAX_DERIVATIVE_NONCANCELLATION)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
