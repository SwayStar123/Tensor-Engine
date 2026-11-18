"""Depth mixing: a learned softmax mixture over depth sources (Block Attention Residuals, AttnRes).


A read mixes n sources v_s (a depth stack's entries: an embedding and the completed block sums, plus possibly the
current block's partial sum) with weights alpha_s = softmax_s(w . u_s) over its sources, u_s = RMSNorm(v_s) and w a
learned pseudo-query: h = sum_s alpha_s v_s. With w = 0 (AttnRes initialises every pseudo-query at zero) the weights
are exactly uniform (`depthmix_uniform_weights`), so a read at init is the mean of its sources; the mean of n
pairwise-uncorrelated sources is n^-1/2 of their scale (`depthmix_mean`). Bounded logits keep the weights within
e^{+-2M} / n of uniform, and a logit change of size M moves each weight by at most alpha_s 2 M e^{2M}
(`depthmix_spread_weights`). A convex combination is never larger than its largest part (`depthmix_convex_bound`):
a read whose weights depend on its sources is bounded by them.

Lean: statements generated into `formal/TensorEngine/Generated/DepthMix.lean`, proofs in
`formal/TensorEngine/Proofs/DepthMix.lean`; self-contained Mathlib statements (no `Ops.*`)."""
from __future__ import annotations

from .core import Bounds, F, Claim, PROBABILITY, claim_exports

AREA = "DepthMix"

DEPTHMIX_UNIFORM_WEIGHTS = Claim(
    name="depthmix_uniform_weights",
    used_by=("the depth_read primitive (its weights at a zero pseudo-query: the gradient each read sends to each source, "
             "the weight of the in-block partial sum) and the depth stack's change, that of its uniform mixture over its "
             "entries (depth_stack, depth_push: each entry's change counts 1/n)"),
    statement=("A softmax mixture over n >= 1 sources with logits w . u_s and a zero pseudo-query w = 0 has, exactly, "
               "weights alpha_s = 1 / n for every source s (exp(0) / (n exp(0))), whatever the keys u_s, so the read "
               "sum_s alpha_s v_s is the mean (1 / n) sum_s v_s of its sources. Exponent reading with n = N^sources: "
               "each weight's scale is -sources."),
    terms=((("sources", F(-1)),),),
    lean_identity="""
∀ (n d : ℕ) (w : Fin d → ℝ) (u v : Fin n → Fin d → ℝ), 0 < n →
  (∀ i, w i = 0) →
  (∀ s, Real.exp (∑ i, w i * u s i) / ∑ t, Real.exp (∑ i, w i * u t i) = 1 / (n : ℝ)) ∧
  (∀ j, ∑ s, Real.exp (∑ i, w i * u s i) / (∑ t, Real.exp (∑ i, w i * u t i)) * v s j
    = (∑ s, v s j) / (n : ℝ))
""",
    lean_scaling="""
∀ (N k : ℝ), 0 < N → 1 / N ^ k = N ^ ({c0_sources} * k)
""",
)

DEPTHMIX_MEAN = Claim(
    name="depthmix_mean",
    bounds=Bounds.UPPER,
    used_by=("the depth_read primitive's forward at a zero pseudo-query: the mean of its sources (the stack's entries "
             "and the in-block partial sum), pairwise uncorrelated at init"),
    statement=("The mean of m sources v_s in L^2 that are pairwise uncorrelated (E[v_s v_t] = 0 for s != t; no "
               "independence and no mean zero needed beyond that) has, exactly, E[((1/m) sum_s v_s)^2] = "
               "(1/m^2) sum_s E[v_s^2]. So n sources of second moment at most X^2 contribute at most X^2 / n and one "
               "further source of second moment P^2 contributes P^2 / m^2 (m ~ n). Exponent reading with "
               "n = N^sources, X = N^x (the stack's entries) and P = N^p (one extra source, the in-block partial "
               "sum): max(x - sources/2, p - sources), the square root of n X^2 / n^2 + P^2 / n^2. When the sources "
               "are not uncorrelated (e.g. a shared component, or weights correlated with the sources) the mean can "
               "be as large as the sources (`depthmix_convex_bound`)."),
    terms=((("x", F(1)), ("sources", F(-1, 2))), (("p", F(1)), ("sources", F(-1)))),
    counts=("sources",),                # each part an upper bound: no constants
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (m : ℕ) (v : Fin m → Ω → ℝ),
  (∀ s, MemLp (v s) 2) →
  (∀ s t, s ≠ t → ∫ ω, v s ω * v t ω = 0) →
  ∫ ω, (∑ s, v s ω / (m : ℝ)) ^ 2 = (∑ s, ∫ ω, (v s ω) ^ 2) / (m : ℝ) ^ 2
""",
    lean_scaling="""
∀ (N k ξ ρ : ℝ), 0 < N →
  N ^ k * (N ^ ξ) ^ 2 / (N ^ k) ^ 2 + (N ^ ρ) ^ 2 / (N ^ k) ^ 2
    = (N ^ ({c0_x} * ξ + {c0_sources} * k)) ^ 2 + (N ^ ({c1_p} * ρ + {c1_sources} * k)) ^ 2
""",
)

DEPTHMIX_SPREAD_WEIGHTS = Claim(
    name="depthmix_spread_weights",
    bounds=Bounds.UPPER,
    used_by=("the depth_read primitive: the change of its weights when its logits change (the pseudo-query's update), "
             "and its weights with bounded logits (spread over the sources)"),
    statement=("Softmax weights alpha_s(a) = exp(a_s) / sum_t exp(a_t) over n >= 1 sources: (1) if every logit has "
               "|a_s| <= M then e^{-2M} / n <= alpha_s <= e^{2M} / n (spread over the sources); (2) for any logits a "
               "and a change b with every |b_s| <= M, |alpha_s(a + b) - alpha_s(a)| <= alpha_s(a) 2 M e^{2M} (the "
               "ratio alpha_s(a + b) / alpha_s(a) lies in [e^{-2M}, e^{2M}], and e^{2M} - 1 <= 2 M e^{2M}). Exponent "
               "reading with weights of scale 1/n (n = N^sources, spread) and a logit change M = N^dl, dl <= 0: "
               "each weight changes by dl - sources."),
    terms=((("dl", F(1)), ("sources", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (a b : Fin n → ℝ) (M : ℝ), 0 < n → 0 ≤ M →
  ((∀ s, |a s| ≤ M) → ∀ s,
    Real.exp (-2 * M) / (n : ℝ) ≤ Real.exp (a s) / ∑ t, Real.exp (a t) ∧
    Real.exp (a s) / ∑ t, Real.exp (a t) ≤ Real.exp (2 * M) / (n : ℝ)) ∧
  ((∀ s, |b s| ≤ M) → ∀ s,
    |Real.exp (a s + b s) / ∑ t, Real.exp (a t + b t) - Real.exp (a s) / ∑ t, Real.exp (a t)|
      ≤ Real.exp (a s) / (∑ t, Real.exp (a t)) * (2 * M * Real.exp (2 * M)))
""",
    lean_scaling="""
∀ (N l k : ℝ), 0 < N → N ^ l / N ^ k = N ^ ({c0_dl} * l + {c0_sources} * k)
""",
)

DEPTHMIX_CONVEX_BOUND = Claim(
    name="depthmix_convex_bound",
    bounds=Bounds.UPPER,
    used_by=("the depth_read primitive's forward with a random (non-zero) pseudo-query, whose weights depend on the "
             "sources, or a zero one over sources that meet (`Assumptions.coherent_averages`): the read is no larger "
             "than its largest source"),
    statement=("For weights alpha_s >= 0 with sum_s alpha_s <= 1 and vectors x_s in R^d (pathwise, any weights and "
               "vectors): ||sum_s alpha_s x_s||^2 <= sum_s alpha_s ||x_s||^2 (Cauchy-Schwarz with the weights), so "
               "if every ||x_s||^2 <= D then ||sum_s alpha_s x_s||^2 <= D: a convex combination is no larger than "
               "its largest part. Tight when the parts agree (coherent), loose by up to n^-1/2 for n uncorrelated "
               "parts with deterministic weights (`depthmix_mean`). Exponent reading with every part of scale N^x "
               "(per position; for random weights, a bound on every part at each position): the combination's scale "
               "is at most x."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (n d : ℕ) (α : Fin n → ℝ) (x : Fin n → Fin d → ℝ) (D : ℝ),
  (∀ s, 0 ≤ α s) → ∑ s, α s ≤ 1 → (∀ s, ∑ j, (x s j) ^ 2 ≤ D) → 0 ≤ D →
  ∑ j, (∑ s, α s * x s j) ^ 2 ≤ ∑ s, α s * ∑ j, (x s j) ^ 2 ∧
  ∑ j, (∑ s, α s * x s j) ^ 2 ≤ D
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N → N ^ ξ = N ^ ({c0_x} * ξ)
""",
)

CLAIMS = (DEPTHMIX_UNIFORM_WEIGHTS, DEPTHMIX_MEAN, DEPTHMIX_SPREAD_WEIGHTS, DEPTHMIX_CONVEX_BOUND)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Basic",)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# The attainment bookkeeping of the depth-mixing primitives' terms (`positivity.ATTAINS`, merged by the registry).
_QUERY = ("upper_only: the pseudo-query's update moves the weights coherently with the sources (its action on the unit "
          "keys as a readout's, the weights' change summed over the n sources with the activation alignment; "
          "depth_read.QUERY_UPDATE): an assumption, and a training statement (one step's update)")
_RANDOM_QUERY = ("upper_only: a random query on a changed key, the key's change read at its unit bound; exact only when "
                 "the change is independent of the query; " + _QUERY)
_UPDATE_CLAIMS = ("aligned_update_action", "sign_update_coherence", "flat_update_action", "independent_update_action")
ATTAINS_ENTRIES = {
    ('depth_stack', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('depth_stack', 'delta', 'depthmix_uniform_weights', 0, 'dx0'): 'exact',
    ('depth_stack', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    ('depth_push', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('depth_push', 'delta', 'passthrough', 0, 'dx0'):
        "upper_only: the stack's own change plus the new entries' changes: ties with them can cancel",
    ('depth_push', 'delta', 'depthmix_uniform_weights', 0, 'dx1+gain'): 'exact',
    ('depth_push', 'delta', 'equicorrelated_sum', 0, 'dx1+gain'):
        "upper_only: coherent depth sum of the blocks' changes into the stack's mixture (the stated depth-coherence "
        "policy)",
    ('depth_push', 'delta', 'equicorrelated_sum', 1, 'dx1+gain'):
        ("upper_only: the CLT part of the depth sum is attained for orthogonal block changes (the 'prop' / 'local' "
         "channels at the first step), not proved for later steps"),
    ('depth_push', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    ('depth_push', 'backward', 'passthrough', 0, 'in1: g'): 'exact',
    ('depth_read', 'forward', 'depthmix_convex_bound', 0, 'x0'):
        ("upper_only: a read with a random query is at most its largest source; attained when the sources agree, "
         "n^-1/2 smaller for uncorrelated sources at weights independent of them"),
    ('depth_read', 'forward', 'depthmix_convex_bound', 0, 'x1'):
        ("upper_only: a read with a random query is at most its largest source; attained when the sources agree, "
         "n^-1/2 smaller for uncorrelated sources at weights independent of them"),
    ('depth_read', 'forward', 'depthmix_uniform_weights', 0, 'x1'): 'exact',
    # the stack's scale is its largest entry's: n of them at it only for comparable sources
    # (zero-init blocks: embed / n)
    ('depth_read', 'forward', 'depthmix_mean', 0, 'x0'):
        "upper_only: n sources each at most the stack's scale; attained only where they are comparable to it",
    ('depth_read', 'forward', 'depthmix_mean', 1, 'x1'): 'exact',      # one summand of the identity
    ('depth_read', 'delta', 'passthrough', 0, 'dx0'): 'exact',
    ('depth_read', 'delta', 'depthmix_uniform_weights', 0, 'dx1'): 'exact',
    **{('depth_read', 'delta', claim, 0, role): _QUERY for claim in _UPDATE_CLAIMS + ("equicorrelated_sum",)
       for role in ('gain+gain+mu+x0', 'gain+mu+x1', 'gain+gain+grown+x0', 'gain+grown+x1',
                    'emit prop_grown: gain+gain+grown+x0', 'emit prop_grown: gain+grown+x1')},
    **{('depth_read', 'delta', 'equicorrelated_sum', 1, role): _QUERY
       for role in ('gain+gain+mu+x0', 'gain+gain+grown+x0', 'emit prop_grown: gain+gain+grown+x0')},
    **{('depth_read', 'delta', claim, term, role): _RANDOM_QUERY
       for claim, term in (('equicorrelated_sum', 0), ('equicorrelated_sum', 1),
                           ('linear_independent_input', 0), ('propagation_split', 0))
       for role in ('gain+gain+sigma+x0', 'emit prop: gain+gain+sigma+x0')},
    **{('depth_read', 'delta', claim, 0, role): _RANDOM_QUERY
       for claim in ('linear_independent_input', 'propagation_split')
       for role in ('gain+sigma+x1', 'emit prop: gain+sigma+x1')},
    # the weights' change, a factor of the query's update terms: read at its bound
    **{('depth_read', 'delta', 'depthmix_spread_weights', 0, role):
       ("upper_only: the weights' change is read at its bound (depthmix_spread_weights (2): |d alpha_s| <= "
        "alpha_s 2 M e^(2M)), not below")
       for role in ('gain+gain+mu+x0', 'gain+mu+x1', 'gain+gain+grown+x0', 'gain+grown+x1', 'gain+gain+sigma+x0',
                    'gain+sigma+x1', 'emit prop: gain+gain+sigma+x0', 'emit prop: gain+sigma+x1',
                    'emit prop_grown: gain+gain+grown+x0', 'emit prop_grown: gain+grown+x1')},
    ('depth_read', 'backward', 'depthmix_uniform_weights', 0, 'in0: g'): 'exact',
    ('depth_read', 'backward', 'depthmix_uniform_weights', 0, 'in1: g'): 'exact',
    ('depth_read', 'param_activation', 'equicorrelated_sum', 0, 'gain+gain+x0'):
        "upper_only: coherent sums over the features and the sources need the query's gradient terms not to cancel",
    ('depth_read', 'param_activation', 'equicorrelated_sum', 0, 'gain+gain+x1'):
        "upper_only: coherent sums over the features and the sources need the query's gradient terms not to cancel",
    ('depth_read', 'param_activation', 'equicorrelated_sum', 1, 'gain+gain+x0'): 'exact',
    **{('depth_read', 'param_activation', 'depthmix_uniform_weights', 0, role): 'exact'
       for role in ('gain+gain+x0', 'gain+gain+x1')},
    ('depth_read', 'param_activation', 'equicorrelated_sum', 1, 'gain+gain+x1'): 'exact',
}

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
