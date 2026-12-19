"""Spread attention's premises, the softmax derivative's noncancellation condition (P42), and the finite core of P49's
transfer (score comparison, concentration), on the executed causal softmax (`Ops.causalSoftmaxRow`, `Ops.causalSoftmaxBackRow`).

Lean: statements generated into `formal/TensorEngine/Generated/SpreadAttention.lean`; proofs in
`formal/TensorEngine/Proofs/SpreadAttention.lean`. Repeated-key spread supports only the aggregate/KEY_COUNT_SCORE_RATE
reading; derivative noncancellation is a consequence of SPREAD_ATTENTION_BEYOND_SAMPLE's hypotheses. Neither discharges
that assumption; score comparison and concentration describe transfer from a limit under additional hypotheses.
"""
from __future__ import annotations

from .core import Claim, claim_exports
from ..assumptions import SPREAD_ATTENTION_BEYOND_SAMPLE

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
    used_by=("assumptions.KEY_COUNT_SCORE_RATE (aggregate spread only: K_eff = Theta(keys) and P_max = O(1 / keys) "
             "for repeated keys and for a bounded score range; P42 F6 and F5's deterministic core)"),
    statement=("Executed causal row q, K = q + 1 unmasked keys, P its weights. (1) Repeated keys (P42 F6): if keys of "
               "one class (cls j = cls k) get equal scores and every class present among the unmasked keys has at "
               "least delta K members (delta > 0), then every weight is at most 1 / (delta K) and K_eff = 1 / sum_k "
               "P_k^2 >= delta K, at any scores. No lower bound on each weight follows. (2) A score range at most "
               "2M on the unmasked keys gives K_eff >= e^{-2M} K (the weights' bounds are "
               "`softmax_uniform_init`). (3) Witness and sharpness: K = 2m keys in two types of m, scores t and 0, "
               "satisfy (1)'s hypotheses with delta = 1/2 for every t; their weights are e^t / (m (e^t + 1)) and "
               "1 / (m (e^t + 1)), and for every c < 1 some t puts every first-type weight above c / (delta K): the "
               "constant 1 in (1) cannot be lowered."),
    terms=(),
    lean_identity=f"""
(∀ {{α : Type}} [DecidableEq α] (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (cls : Fin T → α) (δ : ℝ),
    0 < δ →
    (∀ j k, j ≤ q → k ≤ q → cls j = cls k → s j = s k) →
    (∀ k, k ≤ q → δ * {_K} ≤ ((Finset.univ.filter fun j => j ≤ q ∧ cls j = cls k).card : ℝ)) →
    (∀ k, Ops.causalSoftmaxRow q s k ≤ 1 / (δ * {_K})) ∧
      δ * {_K} ≤ 1 / ∑ k, Ops.causalSoftmaxRow q s k ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (M : ℝ),
    (∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) →
    Real.exp (-(2 * M)) * {_K} ≤ 1 / ∑ k, Ops.causalSoftmaxRow q s k ^ 2) ∧
  ∀ (m : ℕ) (q : Fin (2 * m)), ∀ (hd_final_query : (q : ℕ) + 1 = 2 * m),
    (∀ t : ℝ,
      (∀ j k, ∀ (hd_visible_index : j ≤ q) (hd_visible_index : k ≤ q),
        ∀ (hd_same_key_class : decide ((j : ℕ) < m) = decide ((k : ℕ) < m)), {_TWO} j = {_TWO} k) ∧
      (∀ k, ∀ (hd_visible_index : k ≤ q), 1 / 2 * {_K}
        ≤ ((Finset.univ.filter fun j => j ≤ q ∧ decide ((j : ℕ) < m) = decide ((k : ℕ) < m)).card : ℝ)) ∧
      ∀ k, Ops.causalSoftmaxRow q {_TWO} k
        = (if (k : ℕ) < m then Real.exp t else 1) / ((m : ℝ) * (Real.exp t + 1))) ∧
    ∀ c : ℝ, ∀ (hd_sharpness_threshold : c < 1), ∃ t : ℝ, ∀ k : Fin (2 * m), (k : ℕ) < m →
      c * (1 / (1 / 2 * {_K})) < Ops.causalSoftmaxRow q {_TWO} k
""",
)

SOFTMAX_DERIVATIVE_NONCANCELLATION = Claim(
    name="softmax_derivative_noncancellation",
    used_by=("assumptions.SPREAD_ATTENTION_BEYOND_SAMPLE (consequence: the softmax derivative's two-sided reading v - "
             "keys given per-weight bounds and the output gradient's noncancellation; P42 open item 3)"),
    statement=("Executed causal row q, K = q + 1 unmasked keys, P its weights, v the backward signal, mean v and "
               "norms over the unmasked keys, J v = `Ops.causalSoftmaxBackRow`. (17) If every unmasked weight is in "
               "[a/K, b/K], 0 <= a, then (a/K)^2 |v - mean v|^2 <= |J v|^2 <= (b/K)^2 |v - mean v|^2 (the upper side "
               "as J 1 = 0). (19) If moreover |v - mean v|^2 >= eps^2 |v|^2 (noncancellation, eps >= 0), then "
               "(a eps / K)^2 |v|^2 <= |J v|^2 <= (b/K)^2 |v|^2. Converse: with weights <= b/K, b > 0, a lower bound "
               "|J v|^2 >= (c0/K)^2 |v|^2 forces |v - mean v|^2 >= (c0/b)^2 |v|^2, so noncancellation is necessary "
               "and sufficient for the two-sided exponent v - keys under spread weights. Spread alone does not give "
               "it: a constant signal has J v = 0 at any scores; and with K = 2m keys in two types of m (scores t, "
               "0; every weight <= 2/K) and v = +-1 by type (mean v = 0), |J v|^2 = (4 delta' (1 - delta'))^2 "
               "|v|^2 / K^2, delta' = 1 / (e^t + 1) the second type's mass, below (c/K)^2 |v|^2 for every c > 0 "
               "at some t."),
    terms=(),
    lean_identity=f"""
(∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (a b : ℝ), ∀ (hp_spread_attention_beyond_the_sample : 0 ≤ a),
    ∀ (hp_spread_attention_beyond_the_sample :
      ∀ k, k ≤ q → a / {_K} ≤ Ops.causalSoftmaxRow q s k ∧ Ops.causalSoftmaxRow q s k ≤ b / {_K}),
    (a / {_K}) ^ 2 * {_DEV} ≤ {_DS} ∧ {_DS} ≤ (b / {_K}) ^ 2 * {_DEV}) ∧
  (∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (a b ε : ℝ), ∀ (hp_spread_attention_beyond_the_sample : 0 ≤ a),
    ∀ (hp_spread_attention_beyond_the_sample : 0 ≤ ε),
    ∀ (hp_spread_attention_beyond_the_sample :
      ∀ k, k ≤ q → a / {_K} ≤ Ops.causalSoftmaxRow q s k ∧ Ops.causalSoftmaxRow q s k ≤ b / {_K}),
    ∀ (hp_spread_attention_beyond_the_sample : ε ^ 2 * {_NRM} ≤ {_DEV}),
    (a * ε / {_K}) ^ 2 * {_NRM} ≤ {_DS} ∧ {_DS} ≤ (b / {_K}) ^ 2 * {_NRM}) ∧
  (∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (b c0 : ℝ), ∀ (hp_spread_attention_beyond_the_sample : 0 < b),
    ∀ (hp_spread_attention_beyond_the_sample : ∀ k, k ≤ q → Ops.causalSoftmaxRow q s k ≤ b / {_K}),
    (c0 / {_K}) ^ 2 * {_NRM} ≤ {_DS} → (c0 / b) ^ 2 * {_NRM} ≤ {_DEV}) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (c : ℝ) (k : Fin T),
    Ops.causalSoftmaxBackRow q s (fun _ => c) k = 0) ∧
  ∀ (m : ℕ) (q : Fin (2 * m)), ∀ (hd_final_query : (q : ℕ) + 1 = 2 * m),
    (∀ t : ℝ,
      (∀ k, Ops.causalSoftmaxRow q {_TWO} k ≤ 2 / {_K}) ∧
      (∑ j, if j ≤ q then {_SIGN} j else 0) = 0 ∧
      ∑ k, Ops.causalSoftmaxBackRow q {_TWO} {_SIGN} k ^ 2
        = (4 * (Real.exp t / (Real.exp t + 1)) * (1 / (Real.exp t + 1))) ^ 2 / {_K} ^ 2
          * ∑ k, (if k ≤ q then {_SIGN} k ^ 2 else 0)) ∧
    ∀ c : ℝ, ∀ (hd_positive_tolerance : 0 < c), ∃ t : ℝ,
      ∑ k, Ops.causalSoftmaxBackRow q {_TWO} {_SIGN} k ^ 2
        < (c / {_K}) ^ 2 * ∑ k, (if k ≤ q then {_SIGN} k ^ 2 else 0)
""",
    rests=(SPREAD_ATTENTION_BEYOND_SAMPLE,),
)

_PW = "Ops.causalSoftmaxRow q s"
_PW2 = "Ops.causalSoftmaxRow q s'"

SOFTMAX_SCORE_COMPARISON = Claim(
    name="softmax_score_comparison",
    used_by=("assumptions.SPREAD_ATTENTION_BEYOND_SAMPLE (P49: transfer of the limit's spread / concentration to the "
             "executed row under a raw-score error r; P49 Lemma 3, (79)-(81))"),
    statement=("Executed causal row q, K = q + 1 unmasked keys, P and P' the weights of scores s and s', K_eff = 1 / "
               "sum_k P_k^2, P_max the largest weight. If |s_j - s'_j| <= r (r >= 0) on every unmasked j, then for "
               "every unmasked k e^{-2r} P'_k <= P_k <= e^{2r} P'_k, e^{-4r} K_eff(s') <= K_eff(s) <= e^{4r} "
               "K_eff(s'), and P_max within e^{+-2r} of P'_max. Sharpness: the 2 in e^{2r} cannot be lowered: for "
               "every r > 0 and c < e^{2r} some K and scores in [-r, r] (one key at r, the others at -r) against "
               "s' = 0 have P_k > c P'_k."),
    terms=(),
    lean_identity=f"""
(∀ (T : ℕ) (q : Fin T) (s s' : Fin T → ℝ) (r : ℝ), ∀ (hd_perturbation_radius : 0 ≤ r),
  ∀ (hd_perturbation_radius : (∀ j, j ≤ q → |s j - s' j| ≤ r)),
    (∀ k, ∀ (hd_visible_index : k ≤ q), Real.exp (-(2 * r)) * {_PW2} k ≤ {_PW} k ∧ {_PW} k ≤ Real.exp (2 * r) * {_PW2} k) ∧
    (Real.exp (-(4 * r)) * (1 / ∑ k, {_PW2} k ^ 2) ≤ 1 / ∑ k, {_PW} k ^ 2 ∧
      1 / ∑ k, {_PW} k ^ 2 ≤ Real.exp (4 * r) * (1 / ∑ k, {_PW2} k ^ 2)) ∧
    ∀ pm pm' : ℝ, ∀ (hd_row_maximum : ((∃ k, k ≤ q ∧ {_PW} k = pm) ∧ ∀ k, k ≤ q → {_PW} k ≤ pm)),
      ∀ (hd_row_maximum : ((∃ k, k ≤ q ∧ {_PW2} k = pm') ∧ ∀ k, k ≤ q → {_PW2} k ≤ pm')),
      Real.exp (-(2 * r)) * pm' ≤ pm ∧ pm ≤ Real.exp (2 * r) * pm') ∧
  ∀ r : ℝ, ∀ (hd_perturbation_radius : 0 < r), ∀ c : ℝ, ∀ (hd_sharpness_threshold : c < Real.exp (2 * r)),
    ∃ (n : ℕ) (s : Fin (n + 1) → ℝ), (∀ j, |s j| ≤ r) ∧
    c * Ops.causalSoftmaxRow (Fin.last n) (fun _ => 0) (Fin.last n) < Ops.causalSoftmaxRow (Fin.last n) s (Fin.last n)
""",
)

_A = "(Finset.univ.filter fun j : Fin (2 * m) => (j : ℕ) < m)"
_MA = f"(∑ k ∈ {_A}, Ops.causalSoftmaxRow q {_TWO} k)"
_OUT = "∑ k, if k ≤ q ∧ k ∉ A then Ops.causalSoftmaxRow q s k else 0"

SOFTMAX_CONCENTRATION = Claim(
    name="softmax_concentration",
    used_by=("assumptions.SPREAD_ATTENTION_BEYOND_SAMPLE (P49: a set A of unmasked keys holding mass m_A forces K_eff "
             "<= |A| / m_A^2 and P_max >= 1 / K_eff; the mass outside A is bounded by the scores' gap to a top key; P49 "
             "Lemma 3's finite core)"),
    statement=("Executed causal row q, P its weights, K_eff = 1 / sum_k P_k^2. (1) For a set A of unmasked keys with "
               "mass m_A = sum_{k in A} P_k > 0: K_eff <= |A| / m_A^2 (Cauchy-Schwarz). (2) P_max >= 1 / K_eff. "
               "(3) For any unmasked key top, the mass of the unmasked keys outside A is at most sum over them of "
               "e^{s_j - s_top}; (4) the unmasked keys with s_j <= s_top - h carry mass at most (their number) "
               "e^{-h}. Witness: K = 2m keys in two types of m, scores t and 0, A the first type, top key 0: "
               "m_A = e^t / (e^t + 1), K_eff = m (e^t + 1)^2 / (e^(2t) + 1) < |A| / m_A^2, A is a strict subset, "
               "and the outside mass 1 / (e^t + 1) is below its bound m e^{-t}."),
    terms=(),
    lean_identity=f"""
(∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (A : Finset (Fin T)), ∀ (hd_visible_index : ∀ k ∈ A, k ≤ q),
    ∀ (hd_subset_mass : 0 < ∑ k ∈ A, {_PW} k), 1 / ∑ k, {_PW} k ^ 2 ≤ (A.card : ℝ) / (∑ k ∈ A, {_PW} k) ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (pm : ℝ), ∀ (hd_row_maximum : ((∃ k, k ≤ q ∧ {_PW} k = pm) ∧
    ∀ k, k ≤ q → {_PW} k ≤ pm)),
    ∑ k, {_PW} k ^ 2 ≤ pm) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (A : Finset (Fin T)) (top : Fin T), ∀ (hd_visible_index : top ≤ q),
    ({_OUT}) ≤ ∑ j, if j ≤ q ∧ j ∉ A then Real.exp (s j - s top) else 0) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (top : Fin T) (h : ℝ), ∀ (hd_visible_index : top ≤ q),
    (∑ k, if k ≤ q ∧ s k ≤ s top - h then {_PW} k else 0)
      ≤ ((Finset.univ.filter fun k => k ≤ q ∧ s k ≤ s top - h).card : ℝ) * Real.exp (-h)) ∧
  ∀ (m : ℕ) (q : Fin (2 * m)), ∀ (hd_final_query : (q : ℕ) + 1 = 2 * m), ∀ t : ℝ,
    (∀ k (hd_first_key_class : k ∈ {_A}), k ≤ q) ∧ (∃ k, k ≤ q ∧ k ∉ {_A}) ∧
    {_MA} = Real.exp t / (Real.exp t + 1) ∧
    1 / ∑ k, Ops.causalSoftmaxRow q {_TWO} k ^ 2
      = (m : ℝ) * (Real.exp t + 1) ^ 2 / (Real.exp t ^ 2 + 1) ∧
    1 / ∑ k, Ops.causalSoftmaxRow q {_TWO} k ^ 2 < ({_A}.card : ℝ) / {_MA} ^ 2 ∧
    (∀ top : Fin (2 * m), ∀ (hd_first_key_class : (top : ℕ) = 0),
      (∑ k, if k ≤ q ∧ k ∉ {_A} then Ops.causalSoftmaxRow q {_TWO} k else 0) = 1 / (Real.exp t + 1) ∧
      1 / (Real.exp t + 1) < ∑ j, if j ≤ q ∧ j ∉ {_A} then Real.exp ({_TWO} j - {_TWO} top) else 0)
""",
)

CLAIMS = (SOFTMAX_REPEATED_KEY_SPREAD, SOFTMAX_DERIVATIVE_NONCANCELLATION, SOFTMAX_SCORE_COMPARISON,
          SOFTMAX_CONCENTRATION)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
