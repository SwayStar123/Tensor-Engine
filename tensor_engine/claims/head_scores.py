"""P43's deterministic cores (`Proofs/HeadScores/`): heads growing at a fixed head dimension, where scores and shares
are bounded only up to polylogarithmic factors (`assumptions.HEAD_AVERAGED_SCORES`). The probabilistic maxima stay
stated; these are the exact steps that turn them into the softmax's and the per-head conditions' quantities."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HeadScores"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.HeadScores.Shares",)
EXTRA_THEOREMS: tuple[str, ...] = ("HeadScores.tied_witness", "HeadScores.share_witness",
                                   "HeadScores.power_witness")

HEAD_SOFTMAX_EXTREMES = Claim(
    name="head_softmax_extremes",
    used_by=("assumptions.HEAD_AVERAGED_SCORES (the smallest weight over heads H^-beta: no per-head softmax constant "
             "is uniform) and the causal softmax's spread reading (`softmax_uniform_init`, assumptions.SPREAD_ATTENTION)"),
    statement=("The executed causal softmax row (`Ops.causalSoftmaxRow`, K = q + 1 unmasked keys), any scores: two "
               "unmasked weights satisfy P_k = P_j e^(s_k - s_j); for a row of score range R (s_a - s_b <= R on the "
               "unmasked keys, attained by j, k) the smallest weight P_k is in [e^-R / K, e^-R], so -log P_min = R + "
               "O(log K) and the max over heads of the score range sets the weight exponent (P43: range ~ beta_p ln H "
               "at init, so min P = H^(-beta_p + o(1)); a range O(ln^k H) gives only e^(-O(ln^k H)) / K, not "
               "H^-o(1) / K). Tied keys (identical tokens: equal scores in every head) carry equal weights, so a key "
               "tied with |G| unmasked keys has weight <= 1 / |G|, and if every unmasked key is tied with at least r "
               "then sum_k P_k^2 <= 1 / r (K_eff >= r), while always K_eff <= K (`Positivity.softmax_sum_sq_lower`); "
               "the bound 1 / |G| is attained in the limit (the group at score c -> infinity, the rest at 0). Row 0 "
               "has P_00 = 1 for every scores, so the one-hot question is about rows q >= 1. Identical tokens "
               "everywhere give exactly uniform weights (`softmax_uniform_init`). Not covered: the probabilistic "
               "maxima over heads (ln H / sqrt d at init, the trained powers), which stay stated."),
    terms=(),
    lean_identity="""
(∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (j k : Fin T), j ≤ q → k ≤ q →
    Ops.causalSoftmaxRow q s k = Ops.causalSoftmaxRow q s j * Real.exp (s k - s j)) ∧
  (∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (R : ℝ) (j k : Fin T), (∀ a b, a ≤ q → b ≤ q → s a - s b ≤ R) →
    j ≤ q → k ≤ q → s j - s k = R →
    Real.exp (-R) / (((q : ℕ) : ℝ) + 1) ≤ Ops.causalSoftmaxRow q s k ∧ Ops.causalSoftmaxRow q s k ≤ Real.exp (-R)) ∧
  (∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (G : Finset (Fin T)) (k : Fin T), k ∈ G →
    (∀ j ∈ G, j ≤ q ∧ s j = s k) → Ops.causalSoftmaxRow q s k ≤ 1 / (G.card : ℝ)) ∧
  (∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (r : ℕ), 0 < r →
    (∀ k, k ≤ q → r ≤ (Finset.univ.filter fun j => j ≤ q ∧ s j = s k).card) →
    ∑ k, Ops.causalSoftmaxRow q s k ^ 2 ≤ 1 / (r : ℝ)) ∧
  (∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ), 1 / (((q : ℕ) : ℝ) + 1) ≤ ∑ k, Ops.causalSoftmaxRow q s k ^ 2) ∧
  (∀ {T : ℕ} (q : Fin T) (G : Finset (Fin T)) (k : Fin T), (∀ j ∈ G, j ≤ q) → k ∈ G →
    Filter.Tendsto (fun c => Ops.causalSoftmaxRow q (fun j => if j ∈ G then c else 0) k) Filter.atTop
      (nhds (1 / (G.card : ℝ)))) ∧
  (∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ), (q : ℕ) = 0 → Ops.causalSoftmaxRow q s q = 1)
""",
)

HEAD_SHARE_SUP = Claim(
    name="head_share_sup",
    used_by=("the per-head conditions `HeadSup` of `rule_model_attn_plain_adam_trained` (heads growing), which the "
             "engine states as assumptions.HEAD_AVERAGED_SCORES"),
    statement=("Deterministic. A per-head quantity D_h with max_h D_h <= c and head mean >= mu > 0 has every share "
               "D_h / mean <= c / mu (P43: the share bound O_P(ln^(2 k_t) H) is this with c the polylog maximum and "
               "mu the positive limiting mean change; shares are undefined when every D_h = 0). For a vector of H "
               "heads of D coordinates the head mean of the squared norms is D ms, so headSq <= (c / mu) D ms. "
               "`ShareSup beta`: every head's share of q, k, v and of their changes is at most beta; it holds with "
               "beta = H for every realisation (`headSup_of_heads_le`'s bounded-heads case), and with `Cond` it "
               "gives `HeadSup beta` (`headSup_of_shares`), so the per-head conditions are exactly a bound beta on "
               "the max / mean share. Not covered: a bound on beta for Adam (P43 bounds score-change shares under "
               "canonical-rate SGD only); `HeadSup` stays a hypothesis."),
    terms=(),
    lean_identity="""
(∀ {H : ℕ} (D : Fin H → ℝ) (c μ : ℝ), 0 < μ → (∀ h, D h ≤ c) → μ ≤ (∑ h, D h) / H →
    ∀ h, D h ≤ c / μ * ((∑ h', D h') / H)) ∧
  (∀ {H D : ℕ} (x : Fin (H * D) → ℝ) (c μ : ℝ), 0 < μ → (∀ h, Rules.TrainedAttn.headSq x h ≤ c) →
    μ ≤ D * Ops.meanSquare (H * D) x →
    ∀ h, Rules.TrainedAttn.headSq x h ≤ c / μ * D * Ops.meanSquare (H * D) x) ∧
  (∀ {V H D T : ℕ} (I : Rules.TrainedAttn.Inst V H D T), HeadScores.ShareSup H I) ∧
  ∀ (A : Finset String) (r : String → ℝ) (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ) (N β : ℝ),
    0 < Rules.TrainedAttn.NW A r N → ∀ I : Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N),
    Rules.TrainedAttn.Cond p N I → 0 ≤ β → HeadScores.ShareSup β I →
    Rules.TrainedAttn.HeadSup β (Rules.TrainedAttn.q3 A r p V H D) (Rules.TrainedAttn.q4 A r p V H D)
      (Rules.TrainedAttn.q5 A r p V H D) N I
""",
)

HEAD_SCORE_POWERS = Claim(
    name="head_score_powers",
    used_by="assumptions.HEAD_AVERAGED_SCORES (the trained log power k_t = 3 (5^(t-1) + 1) / 2 for t >= 3)",
    statement=("The degree bookkeeping of P43's unconditional bound (pro_answers_open/P43.md (13)-(14)): the "
               "original-auxiliary difference has degree c_(t+1) = 5 c_t in the Gaussian envelope r (its stability "
               "estimate Delta+ <= K R^4 Delta + K r), values v_(t+1) = c_t, queries / keys k_(t+1) = k_t + c_t + v_t, "
               "from c_0 = v_0 = k_0 = 1; these solve to 2 k_(t+1) = 3 (5^t + 1) (k = 3, 9, 39, 189), the score "
               "bound being r^(2 k_t) = O_P(ln^(k_t) H). Only the recursion is formalised: the envelope estimates "
               "themselves (probabilistic) stay stated, and the reconciled sharper k_2 = 5 is not."),
    terms=(),
    lean_identity="""
∀ (c v k : ℕ → ℕ), c 0 = 1 → v 0 = 1 → k 0 = 1 → (∀ t, c (t + 1) = 5 * c t) → (∀ t, v (t + 1) = c t) →
  (∀ t, k (t + 1) = k t + c t + v t) → ∀ t, 2 * k (t + 1) = 3 * (5 ^ t + 1)
""",
)

CLAIMS = (HEAD_SOFTMAX_EXTREMES, HEAD_SHARE_SUP, HEAD_SCORE_POWERS)

__all__ = claim_exports(globals())
