"""Compression: softmax pooling over blocks of positions, key restriction (window / block-causal / top-k) and the
softmax with a learned sink slot (DeepSeek-V4's compressed attention and GPT-OSS's per-head sink; StreamingLLM's
fixed-zero `Zero Sink` is its non-learned special case).


Every claim here is about a softmax over a finite set of slots and what it is applied to:

* a block softmax over n entries (``block_softmax_weights``, ``block_softmax_derivative``): the per-channel weights of
  a learned pooling (`primitives.pool`), and, with one more slot whose weight is discarded, the softmax with a sink
  (`primitives.sink_softmax`);
* a convex combination's second moment (``convex_mean_plus_noise``): what a pooling of r values does at init (a common
  part is kept exactly, independent parts average down by sqrt(sum w^2) in [n^-1/2, 1]);
* the sink normalisation (``sink_softmax_normalisation``): the key weights sum to 1 - p_sink, so attention can shrink
  its output (to 0 as p_sink -> 1);
* masking (``keymask_restriction``): setting invisible scores to -inf keeps the visible ones exactly and makes the
  softmax the softmax over the visible keys (its limit as the invisible scores go to -inf), whatever selected them;
* the hidden diagonal (``keymask_hidden_diagonal``): a self-contraction's off-diagonal scores, P^1/2 of its diagonal;
* the visible counts (``keymask_visible_counts``): a window of w keys sees min(t + 1, w), block causality (entry i
  visible to query t iff floor(t / r) > i) sees floor(t / r) entries, ~ T / r;
* the attending counts (``keymask_attending_counts``): a window shows key s to min(w, T - s) queries, block causality
  entry i to T - r (i + 1), a top-k selection a key to at most Q queries.

Lean: statements generated into `formal/TensorEngine/Generated/Compression.lean`, proofs in
`formal/TensorEngine/Proofs/Compression.lean`; Mathlib statements (the executable pool / mask / sink ops are torch
functions of their primitive modules), except the hidden diagonal's, which are about the executed `Ops.contract` of
`Ops.linear`."""
from __future__ import annotations

from ..assumptions import (ATTAINED_ALIGNMENT, GRAM_ACROSS_POSITIONS, SPREAD_ATTENTION_BEYOND_SAMPLE, SPREAD_MEMBERS,
                          SPREAD_MEMBERS_DERIVATIVE, SPREAD_POOLING, SPREAD_POOLING_DERIVATIVE, TYPICAL_MASK_COUNTS,
                          UNCORRELATED_COPY_GRADIENTS)
from .core import Bounds, F, Claim, PROBABILITY, claim_exports
from .positivity import COMMON_PART, VALUE_CHANGE_READING, Typed, several

AREA = "Compression"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops", "TensorEngine.Serves")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# the softmax weight of slot k over n slots, and its derivative's value (Lean fragments used below)
_P = "Real.exp (z k) / (∑ i, Real.exp (z i))"
_D = "(v k - ∑ j, Real.exp (z j) / (∑ i, Real.exp (z i)) * v j)"

BLOCK_SOFTMAX_WEIGHTS = Claim(
    name="block_softmax_weights",
    bounds=Bounds.EXACT,
    used_by=("the pool primitive (its per-channel weights over a block of r, or 2r with overlap, entries), the "
             "sink_softmax primitive (a softmax over the keys plus one sink slot) and the feature_softmax primitive (a "
             "softmax over a feature dim of size entries): each weight is ~ 1/size"),
    statement=("A softmax over n slots p_k = exp(z_k) / sum_j exp(z_j): every weight is in (0, 1]; for n >= 1 they sum "
               "to 1; at constant logits each is exactly 1/n; and logits whose range is at most 2M (z_j - z_k <= 2M "
               "for all j, k) give every weight in [e^{-2M}/n, e^{2M}/n]. Exponent reading with n = N^size: each "
               "weight is N^-size, two-sided with constants e^{+-2M} when M is bounded independently of the scaling "
               "axes (spread weights, the rules' assumption; a sharp softmax concentrates on O(1) slots)."),
    terms=((("size", F(-1)),),),
    lean_identity=f"""
(∀ (n : ℕ) (z : Fin n → ℝ) (k : Fin n), 0 < {_P} ∧ {_P} ≤ 1) ∧
  (∀ (n : ℕ) (z : Fin n → ℝ), ∀ (hr_at_least_one_term : 0 < n), ∑ k, {_P} = 1) ∧
  (∀ (n : ℕ) (c : ℝ) (_k : Fin n), Real.exp c / ∑ _j : Fin n, Real.exp c = 1 / (n : ℝ)) ∧
  ∀ (n : ℕ) (z : Fin n → ℝ) (M : ℝ), (∀ j k, z j - z k ≤ 2 * M) → ∀ k,
    Real.exp (-(2 * M)) / (n : ℝ) ≤ {_P} ∧ {_P} ≤ Real.exp (2 * M) / (n : ℝ)
""",
    lean_scaling="""
∀ (N t : ℝ), 0 < N →
  (N ^ t)⁻¹ = N ^ ({c0_size} * t)
""",
    rests=(SPREAD_POOLING, SPREAD_MEMBERS),
)

BLOCK_SOFTMAX_DERIVATIVE = Claim(
    name="block_softmax_derivative",
    bounds=Bounds.UPPER,
    used_by=("the pool primitive (the logits' gradient dz_k = p_k (v_k - out) g, the weights' change from a logit or "
             "positional-bias change), the sink_softmax primitive (the scores' gradient and the weights' change from a "
             "score change: the same map over the keys and the sink slot) and the feature_softmax primitive (the same "
             "map over its dim)"),
    statement=("For the softmax weights p over n slots and any values v, the weighted sum f(z) = sum_j p_j(z) v_j has "
               "derivative p_k (v_k - sum_j p_j v_j) in z_k (a softmax-weighted sum's logit gradient; with v = e_m "
               "this is the weights' Jacobian p_k (delta_km - p_m), so the same map sends a logit change to the "
               "weights' change) and derivative p_k in v_k (the values' gradient is the weight times the output "
               "gradient). The logit gradient sums to 0 over k; at constant logits it is (v_k - mean v)/n; and if "
               "every weight is at most pmax, sum_k (p_k (v_k - sum_j p_j v_j))^2 <= pmax^2 sum_k v_k^2 (weighted "
               "variance <= weighted second moment). Exponent reading with n = N^size slots, v = N^v and spread "
               "weights (pmax = e^{2M}/n, `block_softmax_weights`): v - size (an upper bound; attained at constant "
               "logits only under the stated premise that v is not concentrated on its mean)."),
    terms=((("v", F(1)), ("size", F(-1))),),
    lean_identity=f"""
(∀ (n : ℕ) (z v : Fin n → ℝ) (k : Fin n),
    HasDerivAt (fun t => ∑ j, Real.exp (z j + if j = k then t else 0)
        / (∑ i, Real.exp (z i + if i = k then t else 0)) * v j)
      ({_P} * {_D}) 0) ∧
  (∀ (n : ℕ) (z v : Fin n → ℝ) (k : Fin n),
    HasDerivAt (fun t => ∑ j, Real.exp (z j) / (∑ i, Real.exp (z i)) * (v j + if j = k then t else 0))
      ({_P}) 0) ∧
  (∀ (n : ℕ) (z v : Fin n → ℝ), ∑ k, {_P} * {_D} = 0) ∧
  (∀ (n : ℕ) (c : ℝ) (v : Fin n → ℝ) (k : Fin n),
    Real.exp c / (∑ _i : Fin n, Real.exp c) * (v k - ∑ j, Real.exp c / (∑ _i : Fin n, Real.exp c) * v j)
      = (v k - (∑ j, v j) / n) / n) ∧
  ∀ (n : ℕ) (z v : Fin n → ℝ) (pmax : ℝ), ∀ (hd_entry_envelope : ∀ k, {_P} ≤ pmax),
    ∑ k, ({_P} * {_D}) ^ 2 ≤ pmax ^ 2 * ∑ k, v k ^ 2
""",
    lean_scaling="""
∀ (N γ t : ℝ), 0 < N →
  N ^ γ / N ^ t = N ^ ({c0_v} * γ + {c0_size} * t)
""",
    rests=(SPREAD_POOLING_DERIVATIVE, SPREAD_MEMBERS_DERIVATIVE),
)

CONVEX_MEAN_PLUS_NOISE = Claim(
    name="convex_mean_plus_noise",
    bounds=Bounds.EXACT,
    used_by=("the pool primitive's forward (a softmax pooling is a convex combination of the block's values, per "
             "channel) and the sink_softmax primitive's parameter gradient (the sink logit's gradient is -p_sink "
             "times the weighted mean of the weights' gradient over the keys)"),
    statement=("Weights w over n slots applied to values m + xi_j (xi_j pairwise uncorrelated, mean zero, second "
               "moment s^2, in L^2): exactly E[(sum_j w_j (m + xi_j))^2] = (sum_j w_j)^2 m^2 + (sum_j w_j^2) s^2. "
               "For a convex combination (w >= 0, sum w = 1) the common part m is kept exactly, the output lies "
               "between the smallest and the largest value (no growth), and 1/n <= sum w^2 <= 1 (uniform weights "
               "give exactly 1/n); spread weights (each w_j <= b / n) give sum w^2 <= b / n, so it is Theta(1/n). "
               "Exponent reading with n = N^size, m = N^mean, s = N^noise and spread weights (sum w^2 ~ 1/n): "
               "max(mean, noise - size/2): independent values average down by n^-1/2, a common part does not; sharp "
               "weights (sum w^2 ~ 1) would keep the noise (an assumption of the rule)."),
    terms=((("mean", F(1)),), (("noise", F(1)), ("size", F(-1, 2)))),
    counts=("size",),                   # spread weights: sum w^2 ~ 1/n, no constants
    terms_kind="identity",
    lean_identity="(" + PROBABILITY + """
  (n : ℕ) (w : Fin n → ℝ) (m s : ℝ) (ξ : Fin n → Ω → ℝ)
  (hr_memlp_two : ∀ j, MemLp (ξ j) 2 volume)
  (hp_uncorrelated_copy_gradients : (∀ j j', j ≠ j' → ∫ ω, ξ j ω * ξ j' ω = 0) ∧ ∀ j, ∫ ω, ξ j ω = 0),
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (∑ j, w j * (m + ξ j ω)) ^ 2 = (∑ j, w j) ^ 2 * m ^ 2 + (∑ j, w j ^ 2) * s ^ 2) ∧
  (∀ (n : ℕ) (w v : Fin n → ℝ) (lo hi : ℝ) (hd_nonnegative_weights : ∀ j, 0 ≤ w j)
      (hd_weights_sum_to_one : ∑ j, w j = 1),
    ∀ (hd_entry_envelope : ∀ j, lo ≤ v j ∧ v j ≤ hi), lo ≤ ∑ j, w j * v j ∧ ∑ j, w j * v j ≤ hi) ∧
  (∀ (n : ℕ) (w : Fin n → ℝ) (hd_nonnegative_weights : ∀ j, 0 ≤ w j) (hd_weights_sum_to_one : ∑ j, w j = 1),
    ∑ j, w j ^ 2 ≤ 1 ∧ 1 ≤ (n : ℝ) * ∑ j, w j ^ 2 ∧
    ∀ b : ℝ, Serves.upper (∀ (hp_spread_pooling : ∀ j, w j ≤ b / (n : ℝ)), ∑ j, w j ^ 2 ≤ b / (n : ℝ))) ∧
  ∀ (n : ℕ), ∀ (hr_at_least_one_term : 0 < n), ∑ _j : Fin n, (1 / (n : ℝ)) ^ 2 = 1 / (n : ℝ)
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ μ) ^ 2 + (N ^ σ) ^ 2 / N ^ k
    = (N ^ ({c0_mean} * μ)) ^ 2 + (N ^ ({c1_noise} * σ + {c1_size} * k)) ^ 2
""",
    rests=(UNCORRELATED_COPY_GRADIENTS, SPREAD_POOLING),
)

_S = "(∑ j, Real.exp (s j) + Real.exp b)"
SINK_SOFTMAX_NORMALISATION = Claim(
    name="sink_softmax_normalisation",
    bounds=Bounds.EXACT,
    used_by=("the sink_softmax primitive: forward (each key weight ~ 1/keys), the weights' change from the sink "
             "logit (-p_k p_sink db) and the sink's parameter gradient (-p_sink times a weighted mean)"),
    statement=("A softmax over n keys with a learned sink logit b in the denominator, p_k = exp(s_k) / (sum_j "
               "exp(s_j) + exp(b)), p_sink = exp(b) / (sum_j exp(s_j) + exp(b)): the key weights sum to 1 - p_sink "
               "with p_sink in (0, 1] (so an attention output sum_k p_k v_k is at most (1 - p_sink) max |v_k|: it "
               "can shrink to 0); the derivative of p_k in b is -p_k p_sink; the derivative in the scores is "
               "p_k (v_k - sum_j p_j v_j) for the weighted sum of any v (the block softmax derivative over the n "
               "keys and the sink slot, whose weight is discarded); at constant scores and b equal to them every "
               "weight is 1/(n + 1); scores and sink within a range 2M of each other give every key weight in "
               "[e^{-2M}/(n+1), e^{2M}/(n+1)]. Exponent reading with n = N^keys and a bounded sink logit: each "
               "weight (and p_sink) is N^-keys (spread attention; a dominant sink, p_sink -> 1, is the regime the "
               "rule does not cover)."),
    terms=((("keys", F(-1)),),),
    lean_identity=f"""
(∀ (n : ℕ) (s : Fin n → ℝ) (b : ℝ), ∑ k, Real.exp (s k) / {_S} = 1 - Real.exp b / {_S}) ∧
  (∀ (n : ℕ) (s : Fin n → ℝ) (b : ℝ), 0 < Real.exp b / {_S} ∧ Real.exp b / {_S} ≤ 1) ∧
  (∀ (n : ℕ) (s v : Fin n → ℝ) (b B : ℝ), ∀ (hd_entry_envelope : ∀ k, |v k| ≤ B),
    |∑ k, Real.exp (s k) / {_S} * v k| ≤ (1 - Real.exp b / {_S}) * B) ∧
  (∀ (n : ℕ) (s : Fin n → ℝ) (b : ℝ) (k : Fin n),
    HasDerivAt (fun t => Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp (b + t)))
      (-(Real.exp (s k) / {_S}) * (Real.exp b / {_S})) 0) ∧
  (∀ (n : ℕ) (s v : Fin n → ℝ) (b : ℝ) (k : Fin n),
    HasDerivAt (fun t => ∑ j, Real.exp (s j + if j = k then t else 0)
        / (∑ i, Real.exp (s i + if i = k then t else 0) + Real.exp b) * v j)
      (Real.exp (s k) / {_S} * (v k - ∑ j, Real.exp (s j) / {_S} * v j)) 0) ∧
  (∀ (n : ℕ) (c : ℝ) (_k : Fin n), Real.exp c / (∑ _j : Fin n, Real.exp c + Real.exp c) = 1 / ((n : ℝ) + 1)) ∧
  ∀ (n : ℕ) (s : Fin n → ℝ) (b M : ℝ), ∀ (hp_spread_attention_beyond_the_sample : ∀ j k, s j - s k ≤ 2 * M),
    ∀ (hp_spread_attention_beyond_the_sample : ∀ k, s k - b ≤ 2 * M ∧ b - s k ≤ 2 * M),
    ∀ k, Real.exp (-(2 * M)) / ((n : ℝ) + 1) ≤ Real.exp (s k) / {_S} ∧
      Real.exp (s k) / {_S} ≤ Real.exp (2 * M) / ((n : ℝ) + 1)
""",
    lean_scaling="""
∀ (N t : ℝ), 0 < N →
  (N ^ t)⁻¹ = N ^ ({c0_keys} * t)
""",
    rests=(SPREAD_ATTENTION_BEYOND_SAMPLE,),
)

# the restricted softmax over a visible set V, and the full softmax with every invisible score set to -L
_R = "(if k ∈ V then Real.exp (s k) / ∑ j ∈ V, Real.exp (s j) else 0)"
KEYMASK_RESTRICTION = Claim(
    name="keymask_restriction",
    bounds=Bounds.EXACT,
    used_by=("the keymask primitive: forward / change / backward are the identity on the visible scores (x, dx, g), "
             "nothing reaches the invisible ones or the selector, and a following softmax normalises over the "
             "visible keys"),
    conditional_on=("the executed `primitives.keymask.keymask` is the statement's inline mask `if k ∈ V then s k else ⊥`: "
                    "no Lean op, so no differential check ties them, and its backward (the identity on the visible "
                    "scores, nothing to the selector) is not stated in Lean",),
    statement=("Masking with a visible set V (any set: a window, block causality, or the top-k of a separate "
               "selector score) maps scores s to m_k = s_k for k in V and -inf otherwise (an extended real). The "
               "first three conjuncts only unfold that definition (m keeps every visible score, is -inf elsewhere "
               "and depends on s through its visible entries): they are stated on the inline expression, not on an "
               "executed op, and say nothing of a derivative; that the backward is the identity on the visible "
               "scores and gives a selector nothing is the rule's reading, unproved. The content is the fourth and "
               "fifth: the softmax of the masked scores is the softmax over V: for every k the full "
               "softmax with the invisible scores set to -L tends, as L -> infinity, to exp(s_k) / sum_{j in V} "
               "exp(s_j) on V and 0 off V; those weights sum to 1 for a nonempty V. Exponent reading: the visible "
               "scores (and their changes and gradients) keep their scale, x."),
    terms=((("x", F(1)),),),
    lean_identity=f"""
(∀ (n : ℕ) (V : Finset (Fin n)) (s : Fin n → ℝ) (k : Fin n), ∀ (hd_visible_index : k ∈ V),
    (if k ∈ V then ((s k : ℝ) : EReal) else ⊥) = ((s k : ℝ) : EReal)) ∧
  (∀ (n : ℕ) (V : Finset (Fin n)) (s : Fin n → ℝ) (k : Fin n), ∀ (hd_hidden_index : k ∉ V),
    (if k ∈ V then ((s k : ℝ) : EReal) else ⊥) = ⊥) ∧
  (∀ (n : ℕ) (V : Finset (Fin n)) (s s' : Fin n → ℝ), ∀ (hd_visible_agreement : ∀ j ∈ V, s j = s' j), ∀ k,
    (if k ∈ V then ((s k : ℝ) : EReal) else ⊥) = (if k ∈ V then ((s' k : ℝ) : EReal) else ⊥)) ∧
  (∀ (n : ℕ) (V : Finset (Fin n)) (s : Fin n → ℝ) (k : Fin n), V.Nonempty →
    Filter.Tendsto (fun L : ℝ => Real.exp (if k ∈ V then s k else -L)
        / ∑ j, Real.exp (if j ∈ V then s j else -L)) Filter.atTop (nhds {_R})) ∧
  ∀ (n : ℕ) (V : Finset (Fin n)) (s : Fin n → ℝ), V.Nonempty → ∑ k, {_R} = 1
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  N ^ ξ = N ^ ({c0_x} * ξ)
""",
)

# the executed scores of a self-contraction of a map's output, `Ops.contract factor a a` with a_t = `Ops.linear m W h_t`
_MAPPED = "(fun t => Ops.linear m (fun c i => W c i ω) (x t))"
_SCORE = f"Ops.contract factor {_MAPPED} {_MAPPED}"
KEYMASK_HIDDEN_DIAGONAL = Claim(
    name="keymask_hidden_diagonal",
    bounds=Bounds.LOWER,
    used_by=("the keymask forward (and `keymask.keeps_input_scale`) where it alone hides every query's own "
             "position from a self-contraction (`keymask.hidden_diagonal`): the visible scores sit P^1/2 below the "
             "diagonal (claims.CONTRACT_SELF_DIAGONAL)"),
    statement=("S = Ops.contract factor a a, a = Ops.linear m W x (a lookup: x one-hot ids), per pair q != k, given "
               "x (earlier maps make x). (1) E[W_ci W_c'j] = sigma^2 delta_cc' delta_ij: E[S_qk] = factor d m^2 "
               "sigma^2 <x_q, x_k> and, S_qk in L2, E[S_qk^2] |x_q|^2 |x_k|^2 >= E[S_qq] E[S_kk] <x_q, x_k>^2: the "
               "RMS is at least the diagonals' geometric mean times |C_qk|, C the normalised Gram. A lookup with "
               "i.i.d. entries, E W^2 = sigma^2: (2) distinct ids, mean 0: E[S_tt] = factor m^2 d sigma^2, "
               "E[S_qk^2] = E[S_qq] E[S_kk] / d; (3) one id, E W^4 = mu4: E[S_qk^2] = factor^2 m^4 (d mu4 + d (d - 1) "
               "sigma^4) = factor^2 m^4 d^2 sigma^4 (1 + (kappa - 1) / d), kappa = mu4 / sigma^4. Stated, not proved "
               "(provenance.GRAM_ACROSS_POSITIONS): the pair-averaged P the engine reads, Theta(1) for a dense "
               "input's Gram, Theta(pi + 1/d) for ids colliding with chance pi. Upper side: Cauchy-Schwarz "
               "(contract_self_diagonal). Exponent reading x + overlap (`overlap.gram`), a lower bound, exact for a "
               "lookup; the Lean scaling is only N^x N^o = N^(x + o)."),
    terms=((("x", F(1)), ("overlap", F(1))),),
    lean_identity=f"""
({PROBABILITY}
    (T n d : ℕ) (factor m σ : ℝ) (x : Fin T → Fin n → ℝ) (W : Fin d → Fin n → Ω → ℝ),
    ∀ (hr_integrable : ∀ c c' i j, Integrable (fun ω => W c i ω * W c' j ω) volume),
    (∀ c c' i j, ∫ ω, W c i ω * W c' j ω = if c = c' ∧ i = j then σ ^ 2 else 0) →
    ∀ q k : Fin T,
      ∫ ω, {_SCORE} q k = factor * ((d : ℝ) * (m ^ 2 * σ ^ 2 * ∑ i, x q i * x k i)) ∧
      (∀ (hr_memlp_two : MemLp (fun ω => {_SCORE} q k) 2 volume),
        (∫ ω, {_SCORE} q q) * (∫ ω, {_SCORE} k k) * (∑ i, x q i * x k i) ^ 2
          ≤ (∫ ω, ({_SCORE} q k) ^ 2) * ((∑ i, x q i ^ 2) * ∑ i, x k i ^ 2))) ∧
  ({PROBABILITY}
    (T n d : ℕ) (factor m σ : ℝ) (ids : Fin T → Fin n) (W : Fin d → Fin n → Ω → ℝ),
    iIndepFun (fun p : Fin d × Fin n => W p.1 p.2) → ∀ (hr_measurable : ∀ c i, Measurable (W c i)),
    ∀ (hr_memlp_two : ∀ c i, MemLp (W c i) 2 volume),
    (∀ c i, ∫ ω, W c i ω = 0) → (∀ c i, ∫ ω, W c i ω ^ 2 = σ ^ 2) →
    ∀ q k : Fin T, ids q ≠ ids k →
      let x : Fin T → Fin n → ℝ := fun t i => if i = ids t then 1 else 0
      (∀ t, ∫ ω, {_SCORE} t t = factor * m ^ 2 * ((d : ℝ) * σ ^ 2)) ∧
        ∫ ω, ({_SCORE} q k) ^ 2 = factor ^ 2 * m ^ 4 * ((d : ℝ) * σ ^ 4)) ∧
  {PROBABILITY}
    (T n d : ℕ) (factor m σ μ4 : ℝ) (ids : Fin T → Fin n) (W : Fin d → Fin n → Ω → ℝ),
    iIndepFun (fun p : Fin d × Fin n => W p.1 p.2) → ∀ (hr_measurable : ∀ c i, Measurable (W c i)),
    ∀ (hr_memlp_four : ∀ c i, MemLp (W c i) 4 volume),
    (∀ c i, ∫ ω, W c i ω ^ 2 = σ ^ 2) → (∀ c i, ∫ ω, W c i ω ^ 4 = μ4) →
    ∀ q k : Fin T, ids q = ids k →
      let x : Fin T → Fin n → ℝ := fun t i => if i = ids t then 1 else 0
      ∫ ω, ({_SCORE} q k) ^ 2 = factor ^ 2 * m ^ 4 * ((d : ℝ) * μ4 + (d : ℝ) * ((d : ℝ) - 1) * σ ^ 4)
""",
    lean_scaling="""
∀ (N ξ o : ℝ), 0 < N →
  N ^ ξ * N ^ o = N ^ ({c0_x} * ξ + {c0_overlap} * o)
""",
    rests=(GRAM_ACROSS_POSITIONS,),
)

KEYMASK_VISIBLE_COUNTS = Claim(
    name="keymask_visible_counts",
    bounds=Bounds.EXACT,
    used_by=("the keymask primitive's builder: the keys a query sees (block causality: seq - ratio), read at a typical "
             "query (`typical masked counts`)"),
    statement=("A causal window of w keys (key s visible to query t iff s <= t < s + w) shows query t exactly min(t + "
               "1, w) keys. Block causality over T // r compressed entries (entry i visible to query t iff floor(t / "
               "r) > i, the entries of complete earlier blocks) shows query t < T exactly floor(t / r) entries: "
               "at most floor(T / r), and at least (floor(T / r) - 1) / 2 for a query in the later half (T <= 2 t). "
               "Exponent reading (T = N^seq, r = N^ratio): seq - ratio; a window's count is its own size."),
    terms=((("seq", F(1)), ("ratio", F(-1))),),
    lean_identity="""
(∀ (t w : ℕ), ((Finset.range (t + 1)).filter (fun s => t < s + w)).card = min (t + 1) w) ∧
  ∀ (T r : ℕ) (t : Fin T), ((Finset.range (T / r)).filter (fun i => i < t.val / r)).card = t.val / r ∧
    t.val / r ≤ T / r ∧ (∀ (hp_typical_masked_counts : T ≤ 2 * t.val), T / r ≤ 2 * (t.val / r) + 1)
""",
    lean_scaling="""
∀ (N a b : ℝ), 0 < N →
  N ^ a / N ^ b = N ^ ({c0_seq} * a + {c0_ratio} * b)
""",
    rests=(TYPICAL_MASK_COUNTS,),
)

KEYMASK_ATTENDING_COUNTS = Claim(
    name="keymask_attending_counts",
    bounds=Bounds.EXACT,
    used_by=("the keymask primitive's builder: the queries that see a key under a window or block causality "
             "(contract / attend ``queries``), read at a typical key (`typical masked counts`)"),
    statement=("Over T queries, a causal window of w keys (key s visible to query t iff s <= t < s + w) shows key "
               "s < T to exactly min(w, T - s) queries: at most min(w, T), and at least half of it for every key "
               "s <= T / 2. Block causality (entry i visible to query t iff floor(t / r) > i) shows entry i to "
               "exactly T - r (i + 1) queries when r (i + 1) <= T: at most T, and at least T / 2 for r (i + 1) <= "
               "T / 2. So a constant fraction of the keys attains, and none exceeds, min(w, T) (a window) or T (block "
               "causality). Exponent reading with w = N^window, T = N^queries: min(window, queries) (block "
               "causality: window = queries)."),
    terms=((("window", F(1)),), (("queries", F(1)),)),
    counts=("window", "queries"),       # both counts of positions; min(window, queries): alternatives
    terms_kind="alternatives",
    lean_identity="""
(∀ (T s w : ℕ), ∀ (hd_key_index : s < T), ((Finset.range T).filter (fun t => s ≤ t ∧ t < s + w)).card = min w (T - s) ∧
    min w (T - s) ≤ min w T ∧ (∀ (hp_typical_masked_counts : 2 * s ≤ T), min w T ≤ 2 * min w (T - s))) ∧
  ∀ (T r i : ℕ), ∀ (hr_at_least_one_term : 0 < r), ∀ (hd_key_index : r * (i + 1) ≤ T),
    ((Finset.range T).filter (fun t => i < t / r)).card = T - r * (i + 1) ∧
      (∀ (hp_typical_masked_counts : 2 * (r * (i + 1)) ≤ T), T ≤ 2 * (T - r * (i + 1)))
""",
    lean_scaling="""
∀ (N a b : ℝ), 1 ≤ N →
  min (N ^ a) (N ^ b) = N ^ (min ({c0_window} * a) ({c1_queries} * b))
""",
    rests=(TYPICAL_MASK_COUNTS,),
)

POOLED_BASE_LOWER = Claim(
    name="pooled_base_lower",
    bounds=Bounds.LOWER,
    conditional_on=("the steps around the proved inequality, none formalised: for values v_j = <a, u_j> and logits "
                    "z_j = <g, u_j> of one input's rows u_j (a, g, u independent; a's entries zero-mean, uncorrelated, "
                    "of variance s_v), E[out^2 | u] = s_v ||m||^2, m = sum_j w_j u_j; Cauchy-Schwarz S = <m, P g> "
                    "(P onto the block's span, E ||P g||^2 <= s_z n); the "
                    "Gaussian tail mean E (rho N - c)_+ (`primitives.pool.tail_mean`, g's entries i.i.d. N(0, s_z): "
                    "another `init_law` is not covered); Jensen over slots and blocks through the convexity of f(t) "
                    "= (E (t^1/2 N - log n)_+)^2, giving E out^2 >= V f(Z_0) / (Z_0 n) at the logits' mean square Z "
                    ">= Z_0, as E (rho N - c)_+ / rho increases with rho",),
    used_by="the pool primitive's base value (`Pool.base_value`): a lower bound on its output's RMS at init",
    statement=("Gibbs: for softmax weights w = softmax(z) over n slots, S = sum_j w_j z_j >= z_k - log n for every "
               "slot k (Jensen for exp: exp(sum_j w_j (z_k - z_j)) <= sum_j w_j exp(z_k - z_j) <= n); the pool's lower "
               "base value reads it as E S_+ >= E (z_k - log n)_+."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (z : Fin n → ℝ) (k : Fin n),
  z k - Real.log n ≤ ∑ j, Real.exp (z j) / (∑ i, Real.exp (z i)) * z j
""",
)

CLAIMS = (BLOCK_SOFTMAX_WEIGHTS, BLOCK_SOFTMAX_DERIVATIVE, CONVEX_MEAN_PLUS_NOISE, POOLED_BASE_LOWER,
          SINK_SOFTMAX_NORMALISATION,
          KEYMASK_RESTRICTION, KEYMASK_HIDDEN_DIAGONAL, KEYMASK_VISIBLE_COUNTS, KEYMASK_ATTENDING_COUNTS)

# ----- attainment of the terms the primitives' rules return (`positivity.ATTAINS`) -----------------------------------

_TIES = "a sum of terms can cancel at ties (equal exponents with opposite signs); attained generically"
_SPREAD = ("read with spread weights (each ~ 1/size), attained under SPREAD_ATTENTION_BEYOND_SAMPLE, but trained "
           "attention need not stay spread (findings 2026-11-10, P49: it concentrates after three updates)")
# the pooling weights' derivative (logits' and bias gradients, weights' change): two-sided under its stated spread
READINGS = {('pool', direction, 'block_softmax_derivative', 0, role): SPREAD_POOLING_DERIVATIVE
            for direction, role in (('backward', 'in1: g+x0'), ('param_activation', 'x0'), *(
                ('delta', role) for role in ('dx0+dx1+gain', 'dx0+gain+mu', 'dx1+gain+x0', 'gain+mu+x0')))}


def _several_slots(op, init) -> bool:
    """More than one live slot at an output the loss reads (one slot's J is 0): several per block
    (`positivity.several`), or overlap (every output but the first adds the previous block's slots) over output
    positions growing on their axes, the loss certainly reading one past the first (`index_maps.reads`). A cotangent
    zero by structure the index maps do not see (a read output multiplied by a zero-valued tensor) is not detected: the
    premise stays charged (over-inclusive)."""
    from ..counts import absolute, position_counts     # counts -> lipschitz -> claims
    from ..index_maps import reads
    if several(op.attrs["block"]):
        return True
    count = absolute(position_counts(init.graph)[op.output.name]) if op.attrs["overlap"] else None
    powers = () if count is None or count.source is not None else count.scale.powers
    read = reads(init.graph)[0][op.output] if powers else None
    return (bool(powers) and all(power > 0 for _, power in powers)
            and (read.must is None or any(p != 0 for p in read.must)))


STRUCTURAL = {key: {"several slots": _several_slots} for key in READINGS}
_ALIGNED = "assumed alignment (activation_alignment aligned): the weights' and values' changes act coherently"
_POOL_VALUES = ("the values' gradient p_j g, its weight read spread (SPREAD_POOLING); exactly g / n at uniform "
                "weights, larger for a sharp pooling")

ATTAINS_ENTRIES = {
    # ----- pool -----
    ('pool', 'forward', 'equicorrelated_sum', 0, 'x0'): COMMON_PART,     # the common part's size (`common_part`)
    ('pool', 'forward', 'convex_mean_plus_noise', 0, 'x0'):
        'upper_only: the common part rests on value_independence beta (an assumption)',
    ('pool', 'forward', 'convex_mean_plus_noise', 1, 'x0'): 'lower: convex_mean_plus_noise',   # sum w^2 >= 1/n
    ('pool', 'backward', 'block_softmax_weights', 0, 'in0: g'): 'lower: block_softmax_weights',
    **{key: f'conditional: {key[2]} given {reading.name}' for key, reading in READINGS.items()},
    ('pool', 'delta', 'block_softmax_weights', 0, 'dx0+gain'): 'lower: block_softmax_weights',
    ('pool', 'delta', 'equicorrelated_sum', 0, 'dx0+dx1+gain'): Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('pool', 'delta', 'equicorrelated_sum', 0, 'dx0+gain'):
        'upper_only: ' + VALUE_CHANGE_READING,
    ('pool', 'delta', 'equicorrelated_sum', 0, 'dx0+gain+mu'): Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('pool', 'delta', 'equicorrelated_sum', 0, 'dx1+gain+x0'): Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('pool', 'delta', 'equicorrelated_sum', 0, 'gain+mu+x0'): Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('pool', 'delta', 'equicorrelated_sum', 1, 'dx0+dx1+gain'): 'exact',
    ('pool', 'delta', 'equicorrelated_sum', 1, 'dx0+gain'): 'exact',
    ('pool', 'delta', 'equicorrelated_sum', 1, 'dx0+gain+mu'): 'exact',
    ('pool', 'delta', 'equicorrelated_sum', 1, 'dx1+gain+x0'): 'exact',
    ('pool', 'delta', 'equicorrelated_sum', 1, 'gain+mu+x0'): 'exact',
    ('pool', 'delta', 'mul_delta', 0, 'dx1+gain+x0'): 'upper_only: aligned pooling changes; ' + _TIES,
    ('pool', 'delta', 'mul_delta', 0, 'gain+mu+x0'): 'upper_only: aligned pooling changes; ' + _TIES,
    ('pool', 'delta', 'mul_delta', 1, 'dx0+gain'): 'upper_only: aligned pooling changes; ' + _TIES,
    ('pool', 'delta', 'mul_delta', 2, 'dx0+dx1+gain'): 'upper_only: second-order term; ' + _TIES,
    ('pool', 'delta', 'mul_delta', 2, 'dx0+gain+mu'): 'upper_only: second-order term; ' + _TIES,
    # ----- keymask: the identity on the visible scores -----
    ('keymask', 'forward', 'keymask_restriction', 0, 'x0'): 'lower: keymask_restriction',   # where STRUCTURAL holds
    ('keymask', 'forward', 'keymask_hidden_diagonal', 0, 'x0'): 'lower: keymask_hidden_diagonal',
    ('keymask', 'delta', 'keymask_restriction', 0, 'dx0'):
        'upper_only: exact on the visible scores while a top-k selection is held fixed (SELECTION_FIXED)',
    ('keymask', 'backward', 'keymask_restriction', 0, 'in0: g'): 'exact',
    # ----- sink_softmax -----
    ('sink_softmax', 'forward', 'sink_softmax_normalisation', 0, '1'): 'lower: sink_softmax_normalisation',
    ('sink_softmax', 'delta', 'block_softmax_derivative', 0, 'dx0'): "upper_only: the weights' change " + _SPREAD,
    ('sink_softmax', 'delta', 'sink_softmax_normalisation', 0, 'mu'):
        ("upper_only: the sink's own update moves each weight by -p_k p_sink db, read with spread weights; a training "
         "statement (one step's update)"),
    ('sink_softmax', 'backward', 'block_softmax_derivative', 0, 'in0: g'): "upper_only: the scores' gradient " + _SPREAD,
    ('sink_softmax', 'param_activation', 'convex_mean_plus_noise', 0, '1'):
        "upper_only: the weighted mean of the weights' gradient is coherent only once training aligns it",
    ('sink_softmax', 'param_activation', 'convex_mean_plus_noise', 1, '1'): 'lower: convex_mean_plus_noise',
    ('sink_softmax', 'param_activation', 'sink_softmax_normalisation', 0, '1'): 'lower: sink_softmax_normalisation',
    # ----- stop_gradient: the identity forward -----
    ('stop_gradient', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('stop_gradient', 'delta', 'passthrough', 0, 'dx0'): 'exact',
}

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
