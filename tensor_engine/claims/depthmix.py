"""Depth mixing: a learned softmax mixture over depth sources (Block Attention Residuals, AttnRes).


A read mixes n sources v_s (a depth stack's entries: an embedding and the completed block sums, plus possibly the
current block's partial sum) with weights alpha_s = softmax_s(w . u_s) over its sources, u_s = RMSNorm(v_s) and w a
learned pseudo-query: h = sum_s alpha_s v_s. With w = 0 (AttnRes initialises every pseudo-query at zero) the weights
are exactly uniform (`depthmix_uniform_weights`), so a read at init is the mean of its sources: a depth stack's state
(the sum of its entries) over n. Bounded logits keep the weights within e^{+-2M} / n of uniform, and a logit change of
size M moves each weight by at most alpha_s 2 M e^{2M} (`depthmix_spread_weights`).

Lean: statements generated into `formal/TensorEngine/Generated/DepthMix.lean`, proofs in
`formal/TensorEngine/Proofs/DepthMix.lean`; self-contained Mathlib statements (no `Ops.*`)."""
from __future__ import annotations

from .core import Bounds, F, Claim, claim_exports
from .positivity import ATTAINS, GROWN_STEPS, LINEAR_GROWN, OWN_STEP, Typed

AREA = "DepthMix"

DEPTHMIX_UNIFORM_WEIGHTS = Claim(
    name="depthmix_uniform_weights",
    bounds=Bounds.EXACT,
    used_by=("the depth_read primitive at a zero pseudo-query: its forward and change (the stack's state, the sum of its "
             "entries, and the in-block partial sum, each over n) and the gradient each read sends to each source"),
    statement=("A softmax mixture over n >= 1 sources with logits w . u_s and a zero pseudo-query w = 0 has, exactly, "
               "weights alpha_s = 1 / n for every source s (exp(0) / (n exp(0))), whatever the keys u_s, so the read "
               "sum_s alpha_s v_s is the mean (1 / n) sum_s v_s of its sources. Exponent reading with n = N^sources: "
               "each weight's scale is -sources."),
    terms=((("sources", F(-1)),),),
    lean_identity="""
∀ (n d : ℕ) (w : Fin d → ℝ) (u v : Fin n → Fin d → ℝ) (hr_at_least_one_term : 0 < n),
  (∀ i, w i = 0) →
  (∀ s, Real.exp (∑ i, w i * u s i) / ∑ t, Real.exp (∑ i, w i * u t i) = 1 / (n : ℝ)) ∧
  (∀ j, ∑ s, Real.exp (∑ i, w i * u s i) / (∑ t, Real.exp (∑ i, w i * u t i)) * v s j
    = (∑ s, v s j) / (n : ℝ))
""",
    lean_scaling="""
∀ (N k : ℝ), 0 < N → 1 / N ^ k = N ^ ({c0_sources} * k)
""",
)

DEPTHMIX_SPREAD_WEIGHTS = Claim(
    name="depthmix_spread_weights",
    bounds=Bounds.UPPER,
    used_by=("the depth_read primitive: the change of its weights when its logits change (the pseudo-query's update), "
             "and its weights with bounded logits, within a constant of 1/n (random or trained query)"),
    statement=("Softmax weights alpha_s(a) = exp(a_s) / sum_t exp(a_t) over n >= 1 sources: (1) if every logit has "
               "|a_s| <= M then e^{-2M} / n <= alpha_s <= e^{2M} / n (spread over the sources); (2) for any logits a "
               "and a change b with every |b_s| <= M, |alpha_s(a + b) - alpha_s(a)| <= alpha_s(a) 2 M e^{2M} (the "
               "ratio alpha_s(a + b) / alpha_s(a) lies in [e^{-2M}, e^{2M}], and e^{2M} - 1 <= 2 M e^{2M}). Exponent "
               "reading with weights of scale 1/n (n = N^sources, spread) and a logit change M = N^dl, dl <= 0: "
               "each weight changes by dl - sources."),
    terms=((("dl", F(1)), ("sources", F(-1))),),
    lean_identity="""
∀ (n : ℕ) (a b : Fin n → ℝ) (M : ℝ) (hr_at_least_one_term : 0 < n), 0 ≤ M →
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

CLAIMS = (DEPTHMIX_UNIFORM_WEIGHTS, DEPTHMIX_SPREAD_WEIGHTS)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real",)

# The attainment bookkeeping of the depth-mixing primitives' terms (`positivity.ATTAINS`, merged by the registry).
_QUERY = ("the pseudo-query's update moves the weights coherently with the sources (its action on the unit keys as a "
          "readout's, the weights' change re-weighting the stack's state at its trained scale; "
          "depth_read.QUERY_UPDATE): an assumption")
_RANDOM_QUERY = ("upper_only: a random query on a changed key, the key's change read at its unit bound; exact only when "
                 "the change is independent of the query; " + _QUERY + ", and a training statement (one step's update)")
_UPDATE_CLAIMS = ("aligned_update_action", "sign_update_coherence", "equicorrelated_sum", "flat_update_action",
                  "independent_update_action")


def _logit_roles(part: str, emitted: str) -> tuple[str, ...]:
    """The roles of a logit change from the query's ``part`` re-weighting the state's init (x0) and change (dx0) and
    the partial's (x1, dx1), kept or emitted on the ``emitted`` channel (`depth_read.logit_read`)."""
    kept = (f"gain+{part}+x0", f"dx0+gain+{part}", f"gain+{part}+x1", f"dx1+gain+{part}")
    return kept + tuple(f"emit {emitted}: {role}" for role in kept)


_QUERY_ROLES = _logit_roles("mu", "prop_grown")[:4] + _logit_roles("grown", "prop_grown")


def _query_row(claim: str, role: str) -> str:
    """A query update role's row, read as its linear analogue's (`positivity.ATTAINS`): one step on the state as the
    own update, the grown query on the state as the grown part, either on a change (dx0, dx1) as the grown part on
    the input's change. Its status and premise, or its clause, are the analogue's (a conditional analogue's stays
    upper_only); its training statement the role's."""
    direction, analogue = (("delta", "dx0+factor+gain+grown") if "dx" in role
                           else ("delta", "factor+gain+mu+x0") if "mu" in role
                           else ("forward", "factor+gain+grown+x0"))
    row = ATTAINS[("linear", direction, claim, 0, analogue)]
    training = OWN_STEP if "mu" in role else GROWN_STEPS
    if isinstance(row, Typed):
        return Typed(row.premise, f"{_QUERY}; {training}")
    if row.startswith("conditional: "):     # the analogue's premises are not derived for a pseudo-query
        return f"upper_only: {_QUERY}; its linear analogue is {row}, not derived here; {training}"
    body = row.removeprefix("upper_only: ").removesuffix(OWN_STEP).removesuffix(GROWN_STEPS).removesuffix("; ")
    clause = body.removeprefix(LINEAR_GROWN).rpartition(": ")[2]
    return f"upper_only: {_QUERY}; {clause}; {training}"


_SIGMA_ROLES = _logit_roles("sigma", "prop")
_KEYED = 'gain-gain+gain+x0'      # the entries' sum over the sources' CLT gain times the keys' and the features' gains
ATTAINS_ENTRIES = {
    ('depth_stack', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('depth_stack', 'delta', 'passthrough', 0, 'dx0'): 'exact',
    ('depth_stack', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    ('depth_push', 'forward', 'residual_forward', 0, 'x0'): 'exact',
    ('depth_push', 'delta', 'passthrough', 0, 'dx0'):
        "upper_only: the stack's own change plus the new entries' changes: ties with them can cancel",
    ('depth_push', 'delta', 'equicorrelated_sum', 0, 'dx1+gain'):
        "upper_only: coherent depth sum of the blocks' changes into the stack's state (the stated depth-coherence "
        "policy)",
    ('depth_push', 'delta', 'equicorrelated_sum', 1, 'dx1+gain'):
        ("upper_only: the CLT part of the depth sum is attained for orthogonal block changes (the 'prop' / 'local' "
         "channels at the first step), not proved for later steps"),
    ('depth_push', 'delta', 'forced_response_near_identity', 0, 'dx0'):
        "upper_only: the forced response through near-identity steps is bounded above (sqrt(2) exp(K)), not below",
    ('depth_push', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    ('depth_push', 'backward', 'passthrough', 0, 'in1: g'): 'exact',
    ('depth_read', 'forward', 'depthmix_uniform_weights', 0, 'x1'): 'exact',
    ('depth_read', 'forward', 'depthmix_uniform_weights', 0, 'x0'): 'exact',
    ('depth_read', 'delta', 'depthmix_uniform_weights', 0, 'dx0'): 'exact',
    ('depth_read', 'delta', 'depthmix_uniform_weights', 0, 'dx1'): 'exact',
    **{('depth_read', 'delta', claim, 0, role): _query_row(claim, role)
       for claim in _UPDATE_CLAIMS for role in _QUERY_ROLES},
    **{('depth_read', 'delta', claim, 0, role): _RANDOM_QUERY
       for claim in ('linear_init_forward', 'propagation_split') for role in _SIGMA_ROLES},
    # the weights' change, a factor of the query's update terms: read at its bound
    **{('depth_read', 'delta', 'depthmix_spread_weights', 0, role):
       ("upper_only: the weights' change is read at its bound (depthmix_spread_weights (2): |d alpha_s| <= "
        "alpha_s 2 M e^(2M)), not below")
       for role in _QUERY_ROLES + _SIGMA_ROLES},
    ('depth_read', 'backward', 'depthmix_uniform_weights', 0, 'in0: g'): 'exact',
    ('depth_read', 'backward', 'depthmix_uniform_weights', 0, 'in1: g'): 'exact',
    # Each source gets alpha_s g directly: spread (1) gives alpha_s >= exp(-2M)/n, unlike a sum that can cancel.
    **{('depth_read', 'backward', 'depthmix_spread_weights', 0, role): 'lower: depthmix_spread_weights'
       for role in ('in0: g', 'in1: g')},
    **{('depth_read', 'param_activation', 'equicorrelated_sum', 0, role):
       "upper_only: the aligned (training) sum over the features needs the query's gradient terms not to cancel"
       for role in ('gain+x0', 'gain+x1')},
    # at init, at the scale the solver reads the stack at (`depth_read.STATE_DIRECTION`): exact on condition of
    # uncorrelated sources and g independent of them; the entries (`_KEYED`) through the keys' own terms
    # (`depth_read.KEYS`, `depth_read.ORTHOGONAL_KEYS`), the partial sum as one source
    ('depth_read', 'param_activation', 'equicorrelated_sum', 1, 'gain+x1'): 'exact',
    **{('depth_read', 'param_activation', 'equicorrelated_sum', term, _KEYED): 'exact' for term in (0, 1)},
    ('depth_read', 'param_activation', 'propagation_split', 1, _KEYED): 'exact',
    ('depth_read', 'param_activation', 'propagation_split', 0, _KEYED):
        ("upper_only: the keys' mean term is read at the sources' CLT sum times n^1/2, their l1 sum only for "
         "comparable sources (a bound where one dominates: a read at the state, its start)"),
    **{('depth_read', direction, 'depthmix_spread_weights', 0, role):
       "upper_only: bounded logits give weights within a constant of 1/n, not a uniform read (spread (1))"
       for direction, roles in (('forward', ('x0', 'x1')), ('delta', ('dx0', 'dx1')),
                                ('param_activation', ('gain+x0', 'gain+x1', _KEYED)))
       for role in roles},
}

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
