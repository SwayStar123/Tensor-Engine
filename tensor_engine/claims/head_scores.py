"""P43's deterministic cores (`Proofs/HeadScores/`): heads growing at a fixed head dimension, where scores and shares
are bounded only up to polylogarithmic factors (`assumptions.HEAD_AVERAGED_SCORES`). The probabilistic maxima stay
stated; these are the exact steps that turn them into the softmax's and the per-head conditions' quantities."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HeadScores"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.HeadScores.Shares",)
EXTRA_THEOREMS: tuple[str, ...] = ("HeadScores.tied_witness", "HeadScores.share_witness")

HEAD_SOFTMAX_EXTREMES = Claim(
    name="head_softmax_extremes",
    used_by=("assumptions.HEAD_AVERAGED_SCORES (the smallest weight over heads at init H^(-beta_p + o_P(1)): no "
             "per-head softmax constant is uniform) and the causal softmax's spread reading (`softmax_uniform_init`, "
             "assumptions.SPREAD_ATTENTION_BEYOND_SAMPLE)"),
    statement=("Executed causal row q (`Ops.causalSoftmaxRow`), any scores: unmasked weights satisfy P_k = P_j "
               "e^(s_k - s_j), so P_k <= e^-(s_j - s_k) and a row of score range R has smallest weight <= e^-R (the "
               "lower bound e^-R / K is `causalSoftmaxRow_spread`; tied keys: `softmax_repeated_key_spread`). A tied "
               "group G has weight 1 / |G| attained as its score c -> infinity. Not covered: the "
               "probabilistic maxima over heads (ln H / sqrt d at init, the trained powers)."),
    terms=(),
    lean_identity="""
(∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (j k : Fin T),
    ∀ (hd_visible_index : j ≤ q) (hd_visible_index : k ≤ q),
    Ops.causalSoftmaxRow q s k = Ops.causalSoftmaxRow q s j * Real.exp (s k - s j)) ∧
  (∀ {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (j k : Fin T),
    ∀ (hd_visible_index : j ≤ q) (hd_visible_index : k ≤ q),
    Ops.causalSoftmaxRow q s k ≤ Real.exp (-(s j - s k))) ∧
  ∀ {T : ℕ} (q : Fin T) (G : Finset (Fin T)) (k : Fin T),
    ∀ (hd_visible_index : ∀ j ∈ G, j ≤ q) (hd_tied_key : k ∈ G),
    Filter.Tendsto (fun c => Ops.causalSoftmaxRow q (fun j => if j ∈ G then c else 0) k) Filter.atTop
      (nhds (1 / (G.card : ℝ)))
""",
)

HEAD_SHARE_SUP = Claim(
    name="head_share_sup",
    used_by=("the per-head conditions `HeadSup` of `rule_model_attn_plain_adam_trained` (heads growing), a hypothesis "
             "with an N-independent beta that P43 refutes there (the max share grows polylogarithmically)"),
    statement=("A realisation satisfying `Cond` whose every head's share of q, k, v and their changes (squared norm "
               "over D ms) is at most beta (`ShareSup beta`) satisfies `HeadSup beta`. Not covered: a bound on "
               "beta for Adam (P43 bounds score-change shares under canonical-rate SGD only); `HeadSup` stays a "
               "hypothesis."),
    terms=(),
    lean_identity="""
∀ (A : Finset String) (r : String → ℝ) (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ) (N β : ℝ),
  0 < Rules.TrainedAttn.NW A r N → ∀ I : Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N),
  Rules.TrainedAttn.Cond p N I → 0 ≤ β → HeadScores.ShareSup β I →
  Rules.TrainedAttn.HeadSup β (Rules.TrainedAttn.q3 A r p V H D) (Rules.TrainedAttn.q4 A r p V H D)
    (Rules.TrainedAttn.q5 A r p V H D) N I
""",
)

CLAIMS = (HEAD_SOFTMAX_EXTREMES, HEAD_SHARE_SUP)

__all__ = claim_exports(globals())
