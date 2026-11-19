"""delta_rule: the gated delta-rule scan, a causal recurrence over positions with a matrix state per head.


Per head, keys / queries in R^dk, values in R^dv, a decay alpha (per key channel, or one per head), a write strength
beta (one per head) and an erasure switch e:

    S_t = (I - e beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T,    o_t = S_t^T q_t.

One op covers DeltaNet (e = 1, no decay), Gated DeltaNet (a scalar decay), Kimi Delta Attention (a per-channel
decay), and with ``erase=False`` unnormalised (gated) linear attention: RetNet's fixed decay, GLA's per-channel gate,
Mamba-2's scalar gate (q = C, k = B, v = x, beta = dt), plain causal linear attention (no decay, no beta). Inputs:
q, k (*lead, dk), v (*lead, dv), decay (*lead, dk) / (*lead,) / None (no decay), beta (*lead,) / None (beta = 1);
output (*lead, dv). Positions are implicit (the executor scans them).

Theory (claims in `tensor_engine.claims.recurrence`). Unrolled exactly (claims.DELTA_RULE_UNROLL) the read is
o_t = sum_s beta_s (q_t . Phi(t, s) k_s) v_s: a contraction over dk (q . k, like `contract`) followed by an
unnormalised sum over the effective memory of positions (like `attend` without the softmax normalisation). At init
both sums are CLT sums (random-sign scores, claims.DELTA_RULE_READOUT_MOMENT; the memory's coherent where P52 says,
`UNCORRELATED_SCORES`), read aligned once trained (over a growing memory an upper bound, `TRAINED_MEMORY`). The
memory is the op's ``memory``, by default min(sequence, decay horizon Theta(1), erasure horizon Theta(dk))
(`effective_memory`); an erasing scan whose memory grows, default or declared, is refused
(`UNVALIDATED_ERASING_MEMORY`).
With erasure the transition is a contraction exactly when beta ||k||^2 <= 2 (claims.DELTA_RULE_CONTRACTION): the rule
requires beta ||k||^2 = O(1) at init and once trained, and reads beta and the key's length Theta(1) (a desideratum:
an erasure that vanishes is degenerate). The state is at most memory x write (claims.DELTA_RULE_STATE_BOUND); the
gradients are the exact vector-Jacobian products of the read and of one step (claims.DELTA_RULE_BACKWARD_*).
"""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from itertools import combinations

import numpy as np

from .. import coordinates, provenance, rulelang, rules
from ..assumptions import (ACTIVATION_ALIGNMENT, JOINT_CAPTURE_INDEPENDENCE, TRAINED_GAIN_READING, Coherence, JointLaw,
                           Stated)
from .. import claims as claim_registry
from ..capture import Law, averaged
from ..exponents import ONE, Mono, Scale, is_envelope, mono_max, mono_min
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import OpBound, const, extent, least
from ..rulelang import (COHERENT_AVERAGE, G, NOTHING, ONE_, Attr, Case, Cat, Claim, Do, Each, Else, Expr, Flag, If,
                        Item, Let, Need, Or, Ref, Regime, Require, Str, Sub, Sum, SumGains, Term, Under,
                        activation_gain, claim, present, present_, str_eq)
from ..rulelang import semantics
from .base import (Accumulation, Dependence, Primitive, Row, Sums, backward_coherence, backward_cuts, backward_sum,
                   gradient_formed, rescaled)
from ..errors import DerivationError, FirstStepRefused, KernelRefused

UNCORRELATED_SCORES = Stated(
    "uncorrelated scores",
    "at init the scores q_t . Phi(t, s) k_s are pairwise uncorrelated across the positions s they weight and the "
    "sums over key and value channels are sums of independent mean-zero terms: CLT sums (claims.DELTA_RULE_READOUT_MOMENT). "
    "Keys and values of one input meet across positions (P52, tests/test_recurrence.py): for Gaussian projections "
    "independent of each other and of the inputs, a fixed unit probe and nonnegative weights, the memory sum's mean "
    "square is n mu, mu = H2 + f (H1^2 - H2) (H1, H2 the weights' sum and sum of squares, f = tr(E[u u^T]^2) over the "
    "input directions u), so the CLT reading is exact in exponent iff (N - 1) f = O(1), N = H1^2 / H2: at a fixed "
    "memory, or for diffuse inputs (f ~ 1/d) over a memory of at most d (d >= 9). A fixed-rank signal under spherical "
    "noise tau has f = 1/d + (||Sigma_z||_F^2 + o(1)) / tau^4: diffuse only while m_tau = O(1/d), i.e. tau^4 >~ d. "
    "Over a growing memory of a fixed-rank input (f >= 1/r) or of a fixed vocabulary's embedded ids (i.i.d. "
    "spherical rows, i.i.d. ids, the table independent of the ids: f = pi + (1 - pi) / d, pi the ids' collision "
    "chance) it is coherent, read so "
    "from the graph (`Dependence.across`). A typical input's reading also needs zeta = min(f^1/2, N^-1/2) -> 0. "
    "Once trained they are read aligned (`TRAINED_MEMORY`). With "
    "q and k one tensor the key sum is read aligned at every position: exact at its own (claims.DELTA_RULE_SELF_READ), "
    "at the others while the keys' Gram across positions is Theta(1), an upper bound for keys reading only inputs "
    "whose features grow")

EFFECTIVE_MEMORY = Stated(
    "effective memory",
    "the state holds min(sequence, decay horizon, erasure horizon) past positions (the op's ``memory`` unless "
    "declared). The decay's horizon is read Theta(1), certified only for a gate whose rule establishes a contraction "
    "gap (`DeltaRule.issues`); a decay -> 0 shortens it (an over-estimate). The erasure's is read Theta(dk), certified "
    "(P54, tests/test_delta_rule_memory_laws.py) for keys i.i.d. across positions, centred and isotropic of rank "
    "r = dk, theta = beta ||k||^2 in (0, 2) bounded away from 0 and 2: with h = theta (2 - theta) the response R_T to "
    "a common value change has E||R_T||^2 -> r / h, with a scalar decay rho (1 - gamma^T) / (1 - gamma), "
    "gamma = rho^2 (1 - h / r). Centred keys of second-moment rank r < dk (a span-preserving map of a fixed-size "
    "input) hold r / h whatever dk (P54 Thm 10, test_i_*): reading dk then over-estimates the horizon, which can only "
    "refuse an erasing memory that is in fact fixed (the key's rank is not derived from the graph). Reading these "
    "energies as positions of memory is a modelling convention. Not covered: "
    "biased keys, a per-channel decay, and trained keys (no dimension-only ceiling: perpendicular keys reach T), "
    "read at the init horizon. An erasing scan's decay horizon also needs theta in [0, 2] "
    "(claims.DELTA_RULE_DECAY_WEIGHTS (2))",
    consequence=("delta_rule_state_bound",))

FIRST_ORDER_CHANGE = Stated(
    "first-order change",
    "the delta rule's change per step is taken to first order in its inputs' changes (one input's change times the "
    "others' values); products of two or more input changes are dropped, which is exact up to constants while each "
    "input changes by at most its own scale (dx <= x), as for its bounded or normalised inputs (sigmoid beta, a bounded "
    "decay, L2-normalised q and k) under maximal updates")

UNVALIDATED_ERASING_MEMORY = (
    "an erasing scan's change rules fail conformance at a growing memory: measured over a fixed-memory control at the "
    "same sequence, one step's value and read changes fall below the rules' readings, where a non-erasing scan's "
    "conform (tests/test_recurrence.py::test_a_growing_memory_along_width); the dk / h horizon such a memory reads is "
    "certified only for i.i.d. centred keys (`EFFECTIVE_MEMORY`). Keep the memory fixed: give the scan a decay "
    "without declaring a growing memory, or keep its sequence or key dim fixed")

GRADIENT_INDEPENDENCE = Stated(
    "scan gradient independence",
    "the delta rule's backward sums over the key and value channels and the memory are read with the output gradient "
    "independent of its state and scores at init (CLT sums) and completely aligned with them in training (over a "
    "growing memory an upper bound, `TRAINED_MEMORY`); a real backward pass computes the gradient from a forward pass "
    "that used them")

TRAINED_MEMORY = Stated(
    "trained memory alignment",
    "the sum over a growing memory is read aligned in training (`activation_alignment`): the count H1 of its weights, "
    "the Cauchy-Schwarz upper bound, not derived. P53 certifies a trained memory sum only for deterministic weights "
    "and an L2 projection of its terms onto one common component whose size and the residual sum's second moment are "
    "bounded uniformly along the scaling: sqrt(H2) with no common component, H1 with one of order 1, "
    "sqrt(H2 + H1^2 / d) with one of order d^-1/2. Input geometry alone does not fix it, and the diffuse "
    "averaged-loss classification is open")

POOLED_GATE_ENERGY = Stated(
    "pooled gate energy",
    "the init state energy (`DeltaRule.predict`, the init RMS constant) reads a gate whose per-channel law is not "
    "derived (`gate_laws`: the decay, and with erasure the write strength) at its pooled moments, exact for channels of "
    "one law drawn afresh at each position. A gate made by a weight fixed across positions has persistent, unequal "
    "channel laws wherever its producer's input covariance has a fixed effective rank (a fixed-size input, a "
    "fixed-rank bottleneck: P54's rank law): the energy is a mean over channels of geometric sums sum_t g_c^t, above "
    "the pooled one by convexity (Jensen), and the pooled Gaussian reading of the channels' scale mixture moves g "
    "itself, so the constant can be off either way")

INDEPENDENT_INPUTS = Stated(
    "independent scan inputs",
    "`DeltaRule.predict` reads q, k, v, the write strength and the decay independent at each position and the keys' "
    "channels exchangeable (E[k k^T] isotropic); stated unless every slot reads its own dense source or one shared "
    "only through maps of growing fan-in (`independent_inputs`). A fixed-size source or bottleneck leaves the keys "
    "anisotropic of rank <= its size and the slots correlated at each position (`mixer(True)` keys from in = 2: "
    "+2.9% energy, tests/test_channel_law_breakit.py)")

CHANNEL_COUPLING = Stated(
    "erasure channel coupling",
    "with erasure a per-channel decay's channels couple through E[beta^2 (k^T M k) k k^T] (M = Diag(E[alpha_c^2] "
    "sigma_c)), which `DeltaRule.predict` reads at the channel law's mean: exact for one law or a scalar decay, else "
    "the head's dk channels' fluctuation about the law is dropped")

INTEGRABLE_READ = Stated(
    "integrable normalised read",
    "a normalisation after the read (Kimi's head-wise RMSNorm of the delta rule's output) divides the gradient by the "
    "output's norm and the exponents are those of the bulk of the heads (the median), which takes E[1 / |o|^2] finite. The "
    "read at the first position is o_0 = beta (k_0 . q_0) v_0, a scalar k . q (a density at zero) times a vector: "
    "E[1 / |o_0|^2] is infinite, the smallest |o| among n heads falls like 1 / n and carries the gradient's mean square, "
    "which then grows like n^(1/2) (finite widths: the top 1% of heads hold 50-63% of the squared gradient, the first "
    "position's gradient is 7-9 times the others'; tests/test_tp_primitives.py::"
    "test_a_normalised_first_position_read_has_an_infinite_second_moment_gradient). A rule that is linear in the gradient "
    "(SGD) sized from the bulk then over-steps those heads")


def effective_memory(seq: Mono, key: Mono, decay: bool, erase: bool) -> Scale:
    """min(sequence, decay horizon Theta(1), erasure horizon Theta(dk)) (`EFFECTIVE_MEMORY`); the decay horizon is ONE
    whatever its claim's coefficient."""
    horizons = [seq]
    if decay:                                     # 1 / (1 - rho) = O(1)
        horizons.append(mono_max(claim_registry.DELTA_RULE_DECAY_WEIGHTS.exponent(horizon=ONE)))
    if erase:                                     # dk / h, h = Theta(1)
        horizons.append(mono_max(claim_registry.DELTA_RULE_STATE_CAP.exponent(key=key)))
    return mono_min(horizons)


def _slot(name: str) -> Need:
    return Need(Item("input", name), f"slot {name}")


QUERY, KEY, VALUE = _slot("q"), _slot("k"), _slot("v")
WRITE = Else(Item("input", "beta"), ONE_)           # beta, or 1 for an op without one
KEY_SIZE, VALUE_SIZE = Item("feature_size", "q"), Item("feature_size", "v")
MEMORY = Need(Attr("memory"), "attrs[memory]")
# the memory's sum (claims.DELTA_RULE_READOUT_MOMENT at weight and value 1): its count aligned, its root independent
MOMENT = claim("DELTA_RULE_READOUT_MOMENT", size=MEMORY, weight=ONE_, value=ONE_)


def _gain(size, how) -> Term:
    return Term(SumGains(size, how), 0, 1)


def _memory_gain(how) -> If:
    """The memory's sum at coherence ``how``; aligned, over a growing memory, under `TRAINED_MEMORY`."""
    return If(str_eq(how, "aligned"), Under((TRAINED_MEMORY,), Term(MOMENT, 0, 2), over=MEMORY), Term(MOMENT, 1, 2))


def _contraction(beta: Expr, k: Expr) -> Require:
    return Require(present("DELTA_RULE_CONTRACTION", beta=beta, k=k, size=KEY_SIZE),
                   "{name}: beta ||k||^2 = O(1) keeps the delta rule's transition a contraction "
                   "(claims.DELTA_RULE_CONTRACTION)")


# the erasure beta ||k||^2 reads the write strength and the key's length against O(1), not saturating (`_contraction`
# bounds their product): either vanishing makes the erasure vanish, so each is a nondegeneracy desideratum
# (`EFFECTIVE_MEMORY`). ||k|| = entry scale x dk^(1/2), the root of an aligned sum of dk squares, written with the
# independent sum's gain, whose literal is dk^(1/2).
# The key is a divisor: `KEY_STEP` reads its forward scale negatively.
ERASURE = Do(Regime("k", "key length", False, _gain(KEY_SIZE, "independent"), divisor=True, desideratum=True),
             If(present_(Item("input", "beta")), Regime("beta", "write strength", False, desideratum=True), NOTHING))


COHERENT = Or(Flag("same_inputs"), Flag("init_coherent"))      # q and k are one tensor, or coherent at init
FORWARD = Do(
    If(present_(Item("input", "decay")), Regime("decay", "decay"), NOTHING),
    Do(If(Flag("erase"), Do(ERASURE, _contraction(WRITE, KEY)), NOTHING),
       claim("DELTA_RULE_UNROLL", beta=WRITE, q=QUERY, k=KEY, v=VALUE,
             key_sum=If(COHERENT, _gain(KEY_SIZE, "aligned"), _gain(KEY_SIZE, "independent")),
             # the memory sum: CLT at init, the Cauchy-Schwarz bound where scores and values meet
             # (`rules.average_coherence`)
             memory_sum=If(COHERENT_AVERAGE, Term(MOMENT, 0, 2), Term(MOMENT, 1, 2)))))


def _change(name: str) -> Item:
    return Item("change", name)


def _unroll(**changed) -> Claim:
    """The read's product with one input's change in place of its value (no such change: no term)."""
    args = dict(beta=WRITE, q=QUERY, k=KEY, v=VALUE, key_sum=Ref("key"), memory_sum=Ref("memory"))
    return present("DELTA_RULE_UNROLL", **{**args, **changed})


# first order in the inputs' changes, learned ones aligned with what the sums read; the state's scale is memory x write
STATE = Term(claim("DELTA_RULE_STATE_BOUND", memory=Ref("memory"), write=Sum(WRITE, KEY, VALUE)), 0, 1)
# the trained transition stays a contraction: (beta + dbeta) ||k + dk||^2 = O(1) term by term (the forward's at init)
TRAINED_CONTRACTION = Do(_contraction(WRITE, _change("k")),
                         Do(_contraction(_change("beta"), KEY), _contraction(_change("beta"), _change("k"))))
# the erasing key moves by at most its own scale: `FIRST_ORDER_CHANGE`'s premise (the key a divisor: `ERASURE`). Only
# the erasure is nonlinear in k (beta k k^T in every transition), so only there does dk > k leave the first-order
# reading
KEY_STEP = Require(Sub(_change("k"), KEY), "{name}: the delta rule's erasing key changes by at most its own scale")
CHANGE = Let("key", activation_gain(KEY_SIZE),
            Let("memory", Under((ACTIVATION_ALIGNMENT,), _memory_gain(Str("activation_alignment")), over=MEMORY),
                Let("state", STATE, Cat(
                    *(_unroll(**{name: _change(name)}) for name in ("q", "k", "v", "beta")),
                    # a decay change rescales the state at each step, summed over the memory and read by q
                    Sum(QUERY, Ref("key"), Ref("memory"), _change("decay"), Ref("state")),
                    # the erasure beta k (k . S) changes with k (either factor) and with beta
                    If(Flag("erase"), Cat(
                        Sum(QUERY, Ref("key"), Ref("memory"), _change("k"), WRITE, KEY, Ref("key"), Ref("state")),
                        Sum(QUERY, Ref("key"), Ref("memory"), _change("beta"), KEY, KEY, Ref("key"), Ref("state"))),
                        NOTHING)))))
DELTA = Do(If(Flag("erase"), Do(KEY_STEP, TRAINED_CONTRACTION), NOTHING), CHANGE)


# the decay carries the key channel axis (its dims are q's, recorded by the builder as attrs[per]); else one per head
CHANNEL_DECAY = str_eq(Str("per"), "channel")
# the count of each sum a gradient claim's argument reads
SUMMED = dict(key_sum=KEY_SIZE, value_sum=VALUE_SIZE, memory_sum=MEMORY, channel_sum=If(CHANNEL_DECAY, ONE_, KEY_SIZE))


def _summed(name: str, paths: int) -> Expr:
    """The count the first ``paths`` terms of gradient claim ``name`` sum over: a product of counts grows iff one of
    them does."""
    terms = getattr(claim_registry, name).terms[:paths]
    read = [SUMMED[s] for s in SUMMED if any(arg == s and coef for term in terms for arg, coef in term)]
    return Sum(*read) if read else ONE_


def _gradient(name: str, **args) -> Under:
    """A gradient's claim, read under the scan's gradient independence (CLT at init, aligned in training)."""
    return Under((GRADIENT_INDEPENDENCE,), claim(name, **args), _summed(name, 1))


def _paths(name: str, **args) -> Under:
    """A gradient's write path, and its erasure path when the op erases."""
    return Under((GRADIENT_INDEPENDENCE,), Let("paths", claim(name, **args),
                                               Cat(Term(Ref("paths"), 0, 2),
                                                   If(Flag("erase"), Term(Ref("paths"), 1, 2), NOTHING))),
                 If(Flag("erase"), _summed(name, 2), _summed(name, 1)))


_GRADIENT = dict(beta=WRITE, q=QUERY, k=KEY, v=VALUE, g=G, key_sum=Ref("key"), value_sum=Ref("value"),
                 memory_sum=Ref("memory"))
# q and k one tensor (or coherent at init): the key sum is aligned at every gradient scale, as in the forward (the
# score of a position's own key is |k|^2, claims.DELTA_RULE_SELF_READ)
GRADIENT = Let("key", If(COHERENT, _gain(KEY_SIZE, "aligned"), _gain(KEY_SIZE, Str("gradient_coherence"))),
               Let("value", _gain(VALUE_SIZE, Str("gradient_coherence")),
                   Let("memory", _memory_gain(Str("gradient_coherence")),
                       Case(Str("slot"), (
                           (("q",), _gradient("DELTA_RULE_BACKWARD_QUERY", **_GRADIENT)),
                           (("k",), _paths("DELTA_RULE_BACKWARD_KEY", **_GRADIENT)),
                           (("v",), _gradient("DELTA_RULE_BACKWARD_VALUE", **_GRADIENT)),
                           (("beta",), _paths("DELTA_RULE_BACKWARD_BETA", **_GRADIENT)),
                           (("decay",), _paths("DELTA_RULE_BACKWARD_DECAY", **_GRADIENT,
                                               channel_sum=If(CHANNEL_DECAY, ONE_, Ref("key")))))))))


WRITE_ERASURE_NONCANCELLATION = Stated(
    "write/erasure path noncancellation",
    "to leading order the write and erasure paths of an erasing delta rule's key, write-strength and decay gradients "
    "do not cancel; the two paths tie in exponent for L2 keys and sigmoid beta, and the beta gradient is the "
    "prediction error (G^T k) . (v - X^T k), which the rule's inner regression reduces. It fails in particular when q "
    "is k and beta ||k||^2 = 1 identically (no write strength, a unit key): then o_t = v_t and the key's gradient is "
    "zero (claims.DELTA_RULE_SELF_READ; reported, `DeltaRule.issues`)")


def _shared(op, slot: str, law) -> frozenset:
    """The parameters of ``slot``'s chain upstream of another slot."""
    from ..solve import upstream_params
    return law.params & upstream_params([t for name, t in zip(op.attrs["slots"], op.inputs) if name != slot])


def gate_laws(op) -> dict:
    """The gates whose per-channel law the init energy reads (the decay; with erasure the write strength, whose energy
    is then nonlinear in it), each its `channel_law`; None where not derived or not independent of the other inputs'
    laws: its chain shares a parameter with another slot other than a widening map before its last (whose O(1 / n)
    correlation `NORM_LIMIT` drops)."""
    from ..channel_law import channel_law
    slots = dict(zip(op.attrs["slots"], op.inputs))
    out = {}
    for slot in ("decay", "beta") if op.attrs["erase"] else ("decay",):
        if slot in slots:
            law = channel_law(slots[slot])
            shared = law and _shared(op, slot, law)
            out[slot] = None if law is None or law.directional or shared - law.grown or law.last in shared else law
    return out


def independent_inputs(op) -> bool:
    """Whether the graph decides `INDEPENDENT_INPUTS`: every slot's `channel_law` chain derives (a direction per group
    allowed), the keys' through maps of growing fan-in only, and slots sharing a dense source each through such maps."""
    from ..channel_law import channel_law, growing
    laws = dict(zip(op.attrs["slots"], (channel_law(t) for t in op.inputs)))
    if None in laws.values():
        return False

    def wide(law):
        return all(growing(dims) for dims in law.fan_ins)
    origins = [law.origin for law in laws.values()]
    shared = [law for law in laws.values() if origins.count(law.origin) > 1]
    return wide(laws["k"]) and all(law.fan_ins and wide(law) for law in shared)


def _atoms(law, moments, ctx):
    """A gate's channel atoms (probability, mean, mean square): its law's (`channel_law.ChannelLaw.scales`), the
    act's moments at each scale (Gaussian, or the sphere projection after a norm) around its input's pooled RMS (the
    pass's `ctx.moments`), times the executed output's ratio to the pooled act (an op scale); one pooled atom without a
    law."""
    import numpy as np
    from ..activations import ACTIVATIONS
    from ..channel_law import sphere_moment
    from ..constants import act_moment, act_rms
    from ..init_law import InitLaw
    from .act import executed
    rms, rho = moments
    if law is None or not (law.fan_ins or law.sphere):
        return np.ones(1), np.array([math.sqrt(rho) * rms]), np.array([rms ** 2])
    if ctx.init_law != InitLaw.GAUSSIAN:
        raise DerivationError(f"a delta-rule gate's per-channel law is derived for Gaussian maps, not the "
                              f"{ctx.init_law.value} init law (`ISOTROPIC_SOURCE`)")
    ratio, weight = law.scales(ctx.numel)
    if law.act is None:
        return weight, np.zeros_like(ratio), rms ** 2 * ratio
    pre = law.act.inputs[0]
    if ctx.moments is None or pre not in ctx.moments:
        raise DerivationError(f"{law.act.output.name}: a gate's per-channel law reads its act's input moments, "
                              "which only a prediction pass holds (`GraphModel.predicted_rms`)")
    fn, pooled = executed(law.act), ctx.moments[pre][0]
    if rms == 0:
        return weight, np.zeros_like(ratio), np.zeros_like(ratio)
    factor = rms / act_rms(fn, pooled)
    scales = pooled * np.sqrt(ratio)
    if law.sphere is not None:
        f, n = ACTIVATIONS[fn].numpy, ctx.numel(law.sphere)
        return weight, factor * sphere_moment(f, scales, n, 1), factor ** 2 * sphere_moment(f, scales, n, 2)
    return (weight, factor * np.array([act_moment(fn, 1, x) for x in scales]),
            factor ** 2 * np.array([act_rms(fn, x) ** 2 for x in scales]))


def _grows(lam, coupling, sa, wa, mean_field: bool) -> bool:
    """Whether the energy recursion's step has spectral radius > 1 at some write-strength atom: per decay atom
    sa (lam + coupling) (a scalar decay's channels move together); under the mean-field coupling
    Diag(lam sa) + coupling 1 (wa sa)^T, whose radius exceeds 1 iff max lam sa > 1, or = 1 with a coupling, or (below
    1) the secular sum coupling sum_a wa sa / (1 - lam sa) > 1."""
    import numpy as np
    if not mean_field:
        return bool(sa.max() * (lam + coupling).max() > 1)
    d = np.outer(lam, sa)
    top = d.max(axis=1)
    secular = coupling * ((wa * sa) / np.where(top[:, None] < 1, 1 - d, 1.0)).sum(axis=1)  # rows below 1 only
    return bool(((top > 1) | ((top == 1) & (coupling > 0)) | ((top < 1) & (secular > 1))).any())


def _upstream(tensor: Tensor, fact):
    """Follow value-preserving primitive rules to the first producer whose ``fact(primitive, op)`` is not None."""
    from . import of
    producer = tensor.producer
    if producer is None:
        return None
    primitive = of(producer)
    found = fact(primitive, producer)
    if found is not None:
        return found
    return next((found for index in primitive.value_preserving_inputs(producer)
                 if (found := _upstream(producer.inputs[index], fact)) is not None), None)


def _held(tensor: Tensor) -> tuple[Tensor, tuple, bool] | None:
    """The tensor whose values ``tensor`` holds, followed up value-preserving primitive rules, the root coordinate each
    of its feature coordinates holds (`coordinates`, composed from the rules' exact index maps), and whether the loss
    gradient passes back along the path (each op's `backward_zero`: an exact map's transpose, or cut); None where a rule
    on the path has no exact map (not guessed)."""
    from . import of
    path = []
    while tensor.producer is not None and (kept := of(tensor.producer).value_preserving_inputs(tensor.producer)):
        path.append((tensor.producer, kept[0]))
        tensor = tensor.producer.inputs[kept[0]]
    held, passes = coordinates.source(tensor.name, tensor.dims), True
    for op, index in reversed(path):
        if (held := of(op).held_coordinates(op, held)) is None:
            return None
        zero, _ = backward_cuts(op)
        passes = passes and not zero[index]
    return tensor, held, passes


def _contraction_certificate(tensor: Tensor):
    """A rule upstream that establishes a uniform executed gap."""
    return _upstream(tensor, lambda primitive, op: primitive.contraction_certificate(op))


def _state(op, step):
    """The inputs' nonzero masks by slot, which state columns hold a write by t (batch, positions, *lead, dv), and
    which held one before t."""
    import torch
    nonzero = {slot: step.nonzero(i) for i, slot in enumerate(op.attrs["slots"])}
    written = nonzero["v"] & nonzero["k"].any(-1, keepdim=True)
    if "beta" in nonzero:
        written = written & nonzero["beta"][..., None]
    held = written.to(torch.uint8).cummax(1).values.bool()
    return nonzero, held, torch.cat([torch.zeros_like(held[:, :1]), held[:, :-1]], 1)


class DeltaRule(Primitive):
    kind = "delta_rule"
    first_step_excluded = (
        "a causal matrix-state recurrence: its read is a contraction through products of data-dependent "
        "transition matrices (claims.DELTA_RULE_UNROLL), for which the engine has exponents but no Gaussian "
        "second moments of the gradient")
    assumes = (UNCORRELATED_SCORES, EFFECTIVE_MEMORY, FIRST_ORDER_CHANGE, INTEGRABLE_READ)

    def vanishing_order(self, op, orders, n):
        return 1    # o_0 = beta_0 (q_0 . k_0) v_0 from the zero state: zero on the hyperplane q_0 . k_0 = 0

    def first_row_inputs(self, op):
        # o_0 = beta_0 (q_0 . k_0) v_0 from the empty state: the decay does not enter
        return tuple(i for i, slot in enumerate(op.attrs["slots"]) if slot != "decay")

    def degenerate_rows(self, op, orders, threshold, positions):
        """o_t = sum_(s <= t) beta_s (q_t . Phi(t, s) k_s) v_s vanishes with order min(t + 1, d_k, d_v)
        (`DELTA_RULE_ROWS`): its positions up to the last t of order at most ``threshold`` may be degenerate. Position 0
        alone: o_0 = s v_0, s = beta_0 q_0 . k_0 from the empty state, so q and k move s across its zero set
        (transverse), a beta that never vanishes (order inf) scales s by a bounded factor (a gate), the decay does not
        enter, and v_0 moves o_0 by |o_0| |dv| / |v_0| (radial, |v_0|^-1's tail of v's order over d_v). Beyond:
        o_t = V_t w over V_t's t + 1 <= d_v columns, so v and a never-vanishing per-head decay move o_t by
        O(|o_t| / sigma_min(V_t)) (radial, order v's minus t), a never-vanishing beta too without erasure; otherwise
        (an erasing beta, a per-channel or vanishing decay, q, k) no row theory (open)."""
        slots = op.attrs["slots"]
        value = op.inputs[slots.index("v")]
        dk, dv = (orders.numel(op.inputs[slots.index(s)].dims[-1:]) for s in ("q", "v"))
        last = positions - 1 if min(dk, dv) <= threshold else min(positions, math.floor(threshold)) - 1
        order = orders.of(value, dv)
        radial = Row("open") if order is None or last + 1 > dv else Row("radial", order - last)
        lead = len(value.dims) - 1

        def positive(slot):       # a per-head input that never vanishes: its relative change is bounded
            x = op.inputs[slots.index(slot)] if slot in slots else None
            return x is not None and len(x.dims) == lead and orders.of(x, 1) == math.inf
        shared = op.inputs[slots.index("q")] is op.inputs[slots.index("k")]     # s = beta |k|^2: no sign to flip
        if last == 0 and not shared:
            roles = {"q": Row("transverse", value=dv), "k": Row("transverse", value=dv), "v": radial,
                     "beta": Row("gate", value=dv) if positive("beta") else Row("open"), "decay": Row("absent")}
        else:
            roles = {"q": Row("open"), "k": Row("open"), "v": radial,
                     "beta": radial if positive("beta") and not op.attrs["erase"] else Row("open"),
                     "decay": radial if positive("decay") else Row("open")}
        return tuple(roles[slot] for slot in slots)

    def axis_links(self, op):
        # q, k: (*lead, dk); v and the output: (*lead, dv); beta: lead; decay: (*lead, dk) or lead
        slots = dict(zip(op.attrs["slots"], range(len(op.inputs))))
        lead = len(op.inputs[slots["q"]].dims) - 1
        links = [[("out", k), *(("in", i, k) for i in slots.values())] for k in range(lead)]
        dk = [("in", slots["q"], lead), ("in", slots["k"], lead)]
        if "decay" in slots and len(op.inputs[slots["decay"]].dims) > lead:
            dk.append(("in", slots["decay"], lead))
        return links + [dk, [("out", lead), ("in", slots["v"], lead)]]

    builders = ("delta_rule",)

    sums = Sums.DECLARED

    def own_stated(self, op, assumptions=None):
        from ..channel_law import ISOTROPIC_SOURCE, NORM_LIMIT
        decay = "decay" in op.attrs["slots"]
        laws = gate_laws(op)
        pooled = None in laws.values()
        chained = not pooled and any(law.fan_ins or law.sphere for law in laws.values())
        limit = chained and any(law.sphere or _shared(op, slot, law) for slot, law in laws.items())
        coupled = (chained and op.attrs["erase"] and decay and semantics.condition(CHANNEL_DECAY, op)
                   and bool(laws["decay"].fan_ins))
        return (tuple(a for a in self.assumes if op.attrs["erase"] or decay or a is not EFFECTIVE_MEMORY)
                + ((WRITE_ERASURE_NONCANCELLATION,) if op.attrs["erase"] else ())
                + ((POOLED_GATE_ENERGY,) if pooled else ()) + ((ISOTROPIC_SOURCE,) if chained else ())
                + ((NORM_LIMIT,) if limit else ()) + (() if independent_inputs(op) else (INDEPENDENT_INPUTS,))
                + ((CHANNEL_COUPLING,) if coupled else ()))

    def sum_rule(self, op, d):
        """The state's sum over the memory and the read q . S and erasure k . S over dk, at the rule's own readings
        (`_read_sum`); backward (`backward_sum`, claims.DELTA_RULE_BACKWARD_*), the state gradient's sum over the
        memory, the query's S do, the key's G v, the write strength's and a per-channel decay's over dv, the value's
        G^T k, the write strength's and the erasure's k^T G over dk, a per-head decay's (not `CHANNEL_DECAY`) over dk x dv.
        The shipped executor (`torch_ops.delta_rule`) runs the scan in at least float32: these describe a kernel
        accumulating in the run's format."""
        key_size, value_size, memory = (semantics.quantity(e, op) for e in (KEY_SIZE, VALUE_SIZE, MEMORY))
        slots = {slot: gradient_formed(op, d, i) for i, slot in enumerate(op.attrs["slots"])}
        erase = op.attrs["erase"]
        coherent = op.inputs[0] is op.inputs[1] or rules.init_coherent(op, d.assumptions)
        keys = Coherence.ALIGNED if coherent else Coherence.INDEPENDENT
        positions = rules.average_coherence(op, d.assumptions, Coherence.INDEPENDENT)
        sums = (_read_sum("memory", memory, positions, op, d, (TRAINED_MEMORY,)),
                _read_sum("read", key_size, keys, op, d))
        if erase:
            sums += (_read_sum("erasure", key_size, keys, op, d),)
        if not any(slots.values()):
            return sums
        scalar = "decay" in slots and not semantics.condition(CHANNEL_DECAY, op)
        value_channels = slots["q"] or slots["k"] or slots.get("beta") or (slots.get("decay") and not scalar)
        key_channels = erase or slots["v"] or slots.get("beta")     # with erasure the state gradient sums k^T G
        gradients = (("value-channel gradient", value_size, value_channels),
                     ("key-channel gradient", key_size, key_channels),
                     ("decay gradient", key_size + value_size, scalar and slots.get("decay")))
        state = backward_sum("state gradient", memory, d)
        if backward_coherence(d)[0] == Coherence.ALIGNED and claim_registry.core.growing(memory):
            state = replace(state, assumes=state.assumes + (TRAINED_MEMORY,))     # as `_read_sum`
        return sums + (state,) + tuple(backward_sum(what, length, d) for what, length, formed in gradients if formed)

    def capture_law(self, op, laws, scales):
        if scales.assumptions.capture_joint_law is JointLaw.UNKNOWN:
            return Law.UNKNOWN
        return averaged(laws[2])

    def capture_inputs(self, op, laws, scales):
        return (2,)

    def capture_stated(self, op, laws, scales):
        return (JOINT_CAPTURE_INDEPENDENCE,) if self.capture_law(op, laws, scales) is not Law.UNKNOWN else ()

    @staticmethod
    def delta_rule(graph: Graph, q: Tensor, k: Tensor, v: Tensor, decay: Tensor | None, beta: Tensor | None,
                   name: str, memory: Mono | None = None, erase: bool = True) -> Tensor:
        """The gated delta-rule scan over positions (see the module docstring). q, k: (*lead, dk); v: (*lead, dv);
        decay: (*lead, dk) per channel, (*lead,) per head, or None (no decay); beta: (*lead,) or None (beta = 1).
        ``memory``: how the number of past positions the state holds grows, by default `effective_memory`; without a
        decay it is structural, so only that one may be declared. Raises on an envelope memory, one above ``seq``, and a
        growing one on an erasing scan (`UNVALIDATED_ERASING_MEMORY`). ``erase``: False is gated linear attention."""
        if q.dims != k.dims or not q.dims:
            raise ValueError(f"delta_rule {name}: q {q.dims} and k {k.dims} must have the same, nonempty dims")
        lead = q.dims[:-1]
        if not v.dims or v.dims[:-1] != lead:
            raise ValueError(f"delta_rule {name}: v {v.dims} must be (*{lead}, dv)")
        inputs, slots, per = [q, k, v], ["q", "k", "v"], {}
        if beta is not None:
            if beta.dims != lead:
                raise ValueError(f"delta_rule {name}: beta {beta.dims} must be the lead dims {lead}")
            inputs.append(beta)
            slots.append("beta")
        if decay is not None:
            if decay.dims not in (q.dims, lead):
                raise ValueError(f"delta_rule {name}: decay {decay.dims} must be {q.dims} (per channel) or {lead} "
                                 "(per head)")
            inputs.append(decay)
            slots.append("decay")
            per = {"per": "channel" if decay.dims == q.dims else "head"}
        derived = effective_memory(graph.seq, q.dims[-1].size, decay is not None, erase)
        if memory is None:
            memory = derived
        elif decay is None and memory != derived:
            raise ValueError(f"delta_rule {name}: with no decay the memory is structural (the sequence, capped by "
                             f"the erasure horizon ~ dk when erasing), {derived}, not the declared {memory}")
        if erase and not memory.le(ONE):
            raise DerivationError(f"delta_rule {name}: the memory {memory} grows: {UNVALIDATED_ERASING_MEMORY}")
        if is_envelope(memory):
            raise DerivationError(f"delta_rule {name}: the memory {memory} is an envelope, but the rules read one "
                                  "monomial memory (with the envelope as the memory derive_for fails certification)")
        if not memory.le(graph.seq):
            raise ValueError(f"delta_rule {name}: memory {memory} exceeds the sequence {graph.seq} on some ray: a "
                             "state cannot hold more positions than exist")
        return graph._op(DeltaRule.kind, tuple(inputs), v.dims, name, memory=memory,
                         erase=bool(erase), slots=tuple(slots), **per)

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet("delta_rule", forward=FORWARD, delta=DELTA, backward=Each(GRADIENT))
    claims = rule_set.claims()

    def issues(self, op, assumptions):
        return self._self_read_issues(op) + self._decay_issues(op)

    def _self_read_issues(self, op):
        # q and k hold one root's coordinates by equal exact maps, erasing, no write strength, and k's last axis holds
        # exactly a unit-L2 root's normalised axes (its trailing extents): theta = ||k||^2 = 1, so o_t = v_t
        # (claims.DELTA_RULE_SELF_READ). The unit root's gradient is the maps' transpose of do/dq + do/dk, which is radial
        # (nonzero), so the normalisation's pullback annihilates it and the gradient into the norm's input is zero; only
        # if the gradient passes back along both paths: a cut one (a detached q or k) leaves the other's nonzero term
        from . import of
        k = op.inputs[1]
        q_held, k_held = _held(op.inputs[0]), _held(k)
        if not (op.attrs["erase"] and "beta" not in op.attrs["slots"] and None not in (q_held, k_held)
                and q_held[0] is k_held[0] and q_held[1] == k_held[1] and q_held[2] and k_held[2]):
            return ()
        root, held, _ = k_held
        unit = None if root.producer is None else of(root.producer).unit_l2_over(root.producer)
        axes = range(len(root.dims) - len(unit or ()), len(root.dims))
        if not unit or not coordinates.covers(held[-1], tuple(coordinates.Root(root.name, a) for a in axes)):
            return ()
        return (f"{op.output.name}: delta_rule reads its unit key {k.name} as its query with no write strength: "
                "theta = ||k||^2 = 1 (up to the norm's eps), so o_t = v_t and the read does not depend on the keys "
                "(claims.DELTA_RULE_SELF_READ): their gradient is zero, and what only they read is degenerate",)

    def _decay_issues(self, op):
        memory = op.attrs["memory"]
        if "decay" not in op.attrs["slots"]:
            return ()
        gate = op.inputs[op.attrs["slots"].index("decay")]
        certificate = _contraction_certificate(gate)
        if memory.le(ONE):
            return () if certificate is not None else (
                f"{op.output.name}: delta_rule reads a fixed memory {memory} next to a decay gate whose primitive rule "
                "establishes no contraction gap: the Theta(1) decay horizon (`EFFECTIVE_MEMORY`) is not certified",)
        if certificate is not None and certificate.execution_dtype == "float32":
            return (f"{op.output.name}: delta_rule declares growing memory {memory} next to a decay gate "
                    f"whose primitive rule establishes the float32 contraction gap {certificate.gap:g}",)
        return (f"{op.output.name}: delta_rule growing memory {memory} is unresolved: the decay gate's "
                "primitive rule does not establish a contraction gap",)

    def rescaling(self, op):
        # o = sum_s beta_s (q . Phi k_s) v_s: degree one in q, v, k and beta; the erasure's I - beta k k^T ties k and
        # beta (beta k^2 fixed), and pins k without a beta slot; the decay enters Phi's products: pinned
        index = {slot: i for i, slot in enumerate(op.attrs["slots"])}
        tied = op.attrs["erase"] and "beta" in index
        free = ("q", "v") if op.attrs["erase"] and not tied else ("q", "v", "k", "beta")
        ties = ({index["k"]: 2, index["beta"]: 1},) if tied else ()
        return rescaled(op, {index[slot]: 1 for slot in free if slot in index}, ties)

    def carried(self, op):
        return (op.inputs[2],)             # mixes the values' coordinates over positions

    def dependence(self, op):
        # claims.DELTA_RULE_READOUT_MOMENT: values and gates independent of the scores (and, over a fixed memory, the
        # input they share, as attend's), read over its memory; q . k is a contraction whose coherence provenance
        # derives (UNCORRELATED_SCORES). Its second moment pairs the keys' covariance across positions with the
        # values' (claims.DELTA_RULE_SHARED_PROJECTION); a self-query's scores are its keys' Gram
        memory = op.attrs["memory"]
        return Dependence(tuple(pair for pair in combinations(range(len(op.inputs)), 2) if pair != (0, 1)),
                          averaged=memory, given_input=not provenance.count_grows(memory),
                          across=((1, 2),) + (((0, 1),) if op.inputs[0] is op.inputs[1] else ()))

    # ----- structural zeros: o = sum_s beta_s (q . Phi k_s) v_s (a product in q, k, v, beta; the decay never zeroes it)
    def forward_zero(self, op, z, pz):
        s = dict(zip(op.attrs["slots"], z))
        return s["q"] or s["k"] or s["v"] or s.get("beta", False)

    def backward_zero(self, op, z, pz):
        s = dict(zip(op.attrs["slots"], z))
        zq, zk, zv, zb = s["q"], s["k"], s["v"], s.get("beta", False)
        out = {"q": zk or zv or zb, "k": zq or zv or zb, "v": zq or zk or zb, "beta": zq or zk or zv,
               "decay": zq or zk or zv or zb}
        return [out[slot] for slot in op.attrs["slots"]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        product = [i for i, slot in enumerate(op.attrs["slots"]) if slot != "decay"]
        return any(d) and not (any(z0[i] for i in product) and any(z1[i] for i in product))

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        s = dict(zip(op.attrs["slots"], xs))
        # odd in q and v (linear) and in k (the state is odd in k: writes are linear in k, the erasure even)
        gates = provenance.par_generic(*(s[slot] for slot in ("beta", "decay") if slot in s))
        q, k = op.inputs[0], op.inputs[1]
        if not provenance.grows(q.dims[-1:]):
            return provenance.par_mul(provenance.par_mul(provenance.par_mul(s["q"], s["k"]), s["v"]), gates)
        pq, pk = (provenance.summed_parity(s[slot], sweep.out) for slot in ("q", "k"))
        coherent = q is k or not provenance.odd_product(pq, pk)
        if q is k:
            reason = "an operand with itself"
        elif coherent:
            reason = provenance.coherent_reason("q and k", s["q"], s["k"], sweep.out.pretrained)
        else:
            reason = "odd under " + ", ".join(provenance.odd_sources(pq, pk))
        over = q.dims[-1:]
        sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, over, over * coherent,
                                                             over * coherent, reason, q is k, of_output=False))
        return provenance.par_mul(s["v"], gates)           # the scores' LLN limit is deterministic

    def change_coherence(self, op, trained, assumptions, zero):
        q, k = op.inputs[0], op.inputs[1]
        if not provenance.grows(q.dims[-1:]):
            return None
        derived = Coherence.ALIGNED if (trained[q.name] or trained[k.name]) else Coherence.INDEPENDENT
        reason = "dq ~ S do, dk ~ G v: built from the state the scores read" if derived == Coherence.ALIGNED \
            else "q and k not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          assumptions.activation_alignment, reason)

    def lipschitz(self, op, xs, weight, ctx):
        # Per head, in l2 / spectral norms, with |q|, |k|, |v| <= Q, K, V, |beta| <= b, |decay| <= a, e the erasure:
        # A_t = (I - e beta k k^T) Diag(decay) has ||A_t|| <= rho = a (1 + e b K^2), so ||S_t|| <= sigma = b K V G with
        # G = sum_{i<T} rho^i. dS_t = A_t dS_{t-1} + dA_t S'_{t-1} + d(beta k v^T)_t, with ||dA|| <= (1 + e b K^2)
        # |d decay| + e a (K^2 |dbeta| + 2 b K |dk|) and ||d(beta k v^T)|| <= K V |dbeta| + b V |dk| + b K |dv|, gives
        # ||dS_t|| <= G x (those terms), and do_t = S_t^T dq + dS_t^T q'. A head's l2 norm is at most the slot's
        # (sqrt(numel) RMS); the output's RMS over H dv features is at most a head's l2 norm / sqrt(dv).
        slots = op.attrs["slots"]
        s, dims = dict(zip(slots, xs)), dict(zip(slots, (t.dims for t in op.inputs)))
        root = {name: extent(ctx, dims[name]) ** 0.5 for name in ("q", "k", "v")}
        q, k, v = (least(root[n] * s[n].size_in("rms"), extent(ctx, dims[n][-1:]) ** 0.5 * s[n].size_in("max"))
                   for n in ("q", "k", "v"))
        b = s["beta"].size_in("max") if "beta" in s else const(1.0)
        a = s["decay"].size_in("max") if "decay" in s else const(1.0)
        e = 1.0 if op.attrs["erase"] else 0.0
        rho = a * (1 + e * b * k * k)
        g = const(1.0)
        for _ in range(ctx.seq_len - 1):
            g = 1 + rho * g
        sigma = b * k * v * g
        out = extent(ctx, dims["v"][-1:]) ** -0.5
        reads = q * g * out
        lips = {"q": sigma * root["q"] * out, "k": reads * (2 * e * a * b * k * sigma + b * v) * root["k"],
                "v": reads * b * k * root["v"], "beta": reads * (e * a * k * k * sigma + k * v),
                "decay": reads * sigma * (1 + e * b * k * k)}
        return OpBound(tuple("max" if name in ("beta", "decay") else "rms" for name in slots),
                       tuple(lips[name] for name in slots), q * sigma * out)

    def constants(self, op, step):
        # o_t[v] is an exact zero when q_t is, or when no write s <= t has reached the state's column v
        from .dependence import zero_unless
        nonzero, held, _ = _state(op, step)
        return zero_unless(held & nonzero["q"].any(-1, keepdim=True), step.out_shape)

    def demand(self, op, step, out):
        # o_t[v] = q_t . S_t[:, v] per head: the state's column v holds the writes beta_s k_s v_s[v] (s <= t), decayed
        # and (with erasure) moved along every key channel by beta_s k_s (k_s . S_{s-1}); each factor is read where
        # what it multiplies is not an exact zero
        import torch
        nonzero, held, before = _state(op, step)
        q, k, v = (nonzero[c].any(-1, keepdim=True) if c != "v" else nonzero[c] for c in "qkv")
        beta = nonzero["beta"][..., None] if "beta" in nonzero else torch.ones_like(k)
        later = (out & q).flip(1).cummax(1).values.flip(1)       # read by a demanded output at t >= s
        writes = (later & v).any(-1, keepdim=True)
        erases = (later & before).any(-1, keepdim=True) & op.attrs["erase"]
        reads = {"q": (out & held).any(-1, keepdim=True), "v": later & k & beta, "k": beta & (writes | erases),
                 "beta": k & (writes | erases), "decay": (later & before).any(-1, keepdim=True)}
        return [reads[slot].expand(shape).clone() if len(shape) == len(step.out_shape) else reads[slot][..., 0].clone()
                for slot, shape in zip(op.attrs["slots"], step.shapes)], None

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from ..torch_ops import delta_rule
        s = dict(zip(op.attrs["slots"], xs))
        return delta_rule(s["q"], s["k"], s["v"], s.get("decay"), s.get("beta"), erase=op.attrs["erase"])

    def limit(self, op, model, xs, layer, name):
        """The scan unrolled exactly (claims.DELTA_RULE_UNROLL) into series operations, so the matrix state (dk x dv, two
        growing sides) is never formed. o_t = sum_s beta_s c_ts v_s with c_ts = q_t . Phi(t, s) k_s, and the vectors
        u_s^(t) = Phi(t, s) k_s for the sources s <= t at once (an axis of the array, grown by one slot per position)
        follow u <- (I - e beta_t k_t k_t^T) Diag(alpha_t) u, then slot t := k_t (one outer product with k_t: the
        erase's coefficients, minus the empty slot's 1): a product with the decay (elementwise), a moment over dk
        (k_t . u), the outer product, and a moment over dk again for the scores. Each is a tape operation, so a sum over
        a growing key dim is a moment (an odd integrand vanishes in the LLN limit and, as the scores have a fixed size,
        is kept as its CLT fluctuation) and the backward pass is the tape's, step by step (the scan is a checkpoint:
        its steps are recomputed there, not kept). Exact in the limit; every approximation is the
        tape's (moments are LLN limits)."""
        from ..tp.series import Scalar, Series
        from ..tp.tape import Node
        tape, slots = model.tape, op.attrs["slots"]

        def scan(*nodes):
            s = dict(zip(slots, nodes))
            q, k, v = s["q"], s["k"], s["v"]
            decay, beta, erase = s.get("decay"), s.get("beta"), op.attrs["erase"]
            T = q.shape[1]
            lead_axes, dk, dv = tuple(q.axes[2:-1]), q.axes[-1], v.axes[-1]
            key_moment = (dk,) if model.layout.grows(dk) else ()
            state_axes = ("B", "S") + lead_axes + (dk,)

            def at(x, t):
                return model.fixed_map(x, lambda a: a[:, t], ("B",) + tuple(x.axes[2:]))

            reads = []
            for t in range(T):
                qt, kt = at(q, t), at(k, t)
                if t == 0:          # the memory holds the first key alone
                    state = model.fixed_map(kt, lambda a: place_source(a, 0, 1), state_axes)
                else:               # sources 0 .. t - 1, then the empty slot t
                    if decay is None:
                        state = model.fixed_map(state, grow_sources, state_axes)
                    else:
                        state = tape.bilinear(decay_state, at(decay, t), state, state_axes)
                    if erase:
                        proj = tape.bilinear(key_read, kt, state, ("B", "S") + lead_axes, moment=key_moment)
                        if beta is not None:
                            proj = tape.bilinear(head_gate, at(beta, t), proj, proj.axes)
                        # the erase and the write of slot t (empty, so its read is 0) as one outer product with k_t
                        unit = proj.zeros(tape.dtype)
                        unit[:, t] = 1.0
                        slot = Node.leaf(Series.of(unit), proj.axes, proj.shape)
                        write = tape.add(tape.scale(proj, Scalar(-1.0)), slot)
                        state = tape.add(state, tape.bilinear(key_write, write, kt, state_axes))
                    else:
                        state = tape.add(state, model.fixed_map(kt, lambda a, t=t: place_source(a, t, t + 1), state_axes))
                scores = tape.bilinear(key_read, qt, state, ("B", "S") + lead_axes, moment=key_moment)
                if beta is not None:
                    scores = tape.bilinear(source_gate, beta, scores, scores.axes)
                read = tape.bilinear(read_sources, scores, v, ("B",) + lead_axes + (dv,))
                reads.append(model.fixed_map(read, lambda a: a.unsqueeze(1), model.act_axes(op.output)))
            return tape.concat(reads, 1, model.act_axes(op.output), name)

        return tape.checkpoint(scan, xs)

    def kernel(self, op, model, xs, layer, name):
        """o = C v over positions (`_KernelRead`); a placeholder at its order where C is the Grams' fluctuation."""
        read = _KernelRead(op, model, xs, name)
        axes = model.axes(op.output)
        if read.e_c is None or read.v.exp is None:
            return model.zero(axes)
        if read.c is None:
            return model.underived(axes, read.e_f + read.v.exp, read.why)
        return _mix(read.v, read.c, read.e_c)

    def kernel_backward(self, op, model, xs, g, layer):
        """g_v = C^T g; q, k, beta and the decay read X_ts = g_t . v_s over d_v, whose law-of-large-numbers part is zero
        at init (the output gradient independent of the forward): their gradients are placeholders at the order of
        X's CLT fluctuation (`_KernelRead`)."""
        name = f"{op.output.name}@{layer}"
        read, slots = _KernelRead(op, model, xs, name), op.attrs["slots"]
        axes = {slot: model.axes(x) for slot, x in zip(slots, op.inputs)}
        if g.exp is None or read.v.exp is None:
            return [model.zero(axes[slot]) for slot in slots]
        if read.e_c is None:
            g_v = model.zero(axes["v"])
        elif read.c is None:
            g_v = model.underived(axes["v"], g.exp + read.e_f, read.why)
        else:
            g_v = _mix(g, read.c.map(lambda m: np.swapaxes(m, -1, -2)), read.e_c)
        dv = op.inputs[slots.index("v")].dims[-1]
        grows = model.grows(dv)
        why = g.underived or read.v.underived
        if why is not None:
            e_x = g.exp + read.v.exp + int(grows)
        else:
            try:
                x, e_x = model.gram(g, read.v, (dv,))
            except KernelRefused as e:      # g_v does not read the Grams
                return [g_v if slot == "v" else e for slot in slots]
            if x.v.any() or x.e.any():
                return [g_v if slot == "v" else KernelRefused(
                    f"delta_rule {name}: E[g_o v] over d_v is nonzero at init: its gradient into {slot} through the "
                    "Grams is not derived") for slot in slots]
            if not grows:
                return [g_v if slot == "v" else model.zero(axes[slot]) for slot in slots]
            e_x = model.fluctuation(g, read.v)
            why = ("E[g_o v] = 0 at init (the output gradient is independent of the forward), so X's leading part is "
                   "its CLT fluctuation (or the LLN term of parts of g_o and v their laws do not carry), a random P x P "
                   "matrix per head and sequence: the gradient is a Gaussian scale mixture, not a term")
        orders = {"v": None, "q": _plus(e_x, read.e_b, read.k.exp), "k": _plus(e_x, read.e_b, read.q.exp),
                  "beta": _plus(e_x, read.e_q), "decay": _plus(e_x, read.e_b, read.e_q)}
        return [g_v if slot == "v" else model.zero(axes[slot]) if orders[slot] is None else model.underived(
            axes[slot], orders[slot], f"delta_rule {name}: its gradient into {slot} (of order at most "
            f"r^{orders[slot]}) reads X_ts = g_o_t . v_s summed over d_v: {why}") for slot in slots]

    def predict(self, op, xs, ctx):
        """Init moments, exact for independent q, k, v, beta and decay, keys and gates i.i.d. across positions, key
        channels exchangeable and sign-symmetric (independence and exchangeability: `INDEPENDENT_INPUTS`), ||k|| = K
        fixed; source correlations across positions are read as 0 (a lower rho). Per channel c of a gate law atom
        (`gate_laws`, `channel_law`; else one pooled atom, `POOLED_GATE_ENERGY`), E[S_t S_t^T] is diagonal:
        sigma_c,t = lam g_c sigma_c,(t-1) + kap sum_j g_j sigma_j,(t-1) + E[beta^2] K^2 v^2 / dk, g_c = E[alpha_c^2];
        erasure: lam = 1 - 2 E[beta] K^2 / dk + 2 kap,
        kap = E[beta^2] K^4 / (dk (dk + 2)) (else lam = 1, kap = 0), so one law gives g psi, psi = lam + dk kap, P54's
        gamma = rho^2 (1 - h / r) at r = dk for fixed gates. The sum over a head's channels is read at the law's mean
        (`CHANNEL_COUPLING`: exact for one law or a per-head decay). E[S_u | S_t] = (E[alpha_c] phi)^(u - t) S_t per
        channel, phi = 1 - E[beta] K^2 / dk (else 1); a pooled gate's mean is rho^1/2 rms. The energies average over
        the atoms. The one-law sigma recursion is verified in Lean for random gates and a fixed key norm
        (`DeltaMemory.erasure_predict_sigma`, under its hypotheses: isotropic unit-key directions, inputs independent
        across positions, centred values, one E[A^2] per channel); the iterated mean, the channel laws and the
        aggregation are not. g psi > 1 (a state growing with T) is refused."""
        import numpy as np
        s = dict(zip(op.attrs["slots"], xs))
        dk = ctx.numel(op.inputs[0].dims[-1:])
        (q, rho_q), (k, rho_k), (v, rho_v) = s["q"], s["k"], s["v"]
        beta, rho_beta = s.get("beta", (1.0, 1.0))
        alpha, rho_alpha = s.get("decay", (1.0, 1.0))
        T = ctx.seq_len
        if T == 1:          # o = beta (q . k) v, independent factors (as `mul`): no gate law read
            return q * k * v * beta * math.sqrt(dk), rho_beta * rho_q * rho_k * rho_v
        for name, (rms, rho) in (("beta", (beta, rho_beta)), ("decay", (alpha, rho_alpha))):
            if rho < 0 or (rho == 0 and rms > 0):
                raise FirstStepRefused(f"{op.output.name}: the {name} gate's rho {rho:g} at RMS {rms:g} is not a "
                                       "nonnegative gate i.i.d. across positions, which the init moments read")
        laws = gate_laws(op)
        wb, mb, sb = _atoms(laws.get("beta"), (beta, rho_beta), ctx)
        wa, ma, sa = _atoms(laws.get("decay"), (alpha, rho_alpha), ctx)
        key = dk * k ** 2                                           # K^2
        kap = sb * key ** 2 / (dk * (dk + 2)) if op.attrs["erase"] else np.zeros_like(sb)
        lam = 1 - 2 * mb * key / dk + 2 * kap if op.attrs["erase"] else np.ones_like(sb)
        phi = 1 - mb * key / dk if op.attrs["erase"] else np.ones_like(sb)
        mean_field = "decay" in s and semantics.condition(CHANNEL_DECAY, op)
        if _grows(lam, dk * kap, sa, wa, mean_field):
            raise FirstStepRefused(f"{op.output.name}: the state's energy step has radius > 1 (E[alpha^2] psi > 1 "
                                   "for one law), a state growing geometrically with the sequence (no "
                                   "contraction), which the scan's rules do not read")
        inject = (sb / beta ** 2 if beta > 0 else np.ones_like(sb))[:, None]
        carry = phi[:, None] * ma[None, :]
        weight = wb[:, None] * wa[None, :]
        sigma, total = [], np.zeros_like(weight)
        for _ in range(T):
            coupled = (total * sa) @ wa if mean_field else None
            total = (lam[:, None] * sa * total + dk * kap[:, None] * (coupled[:, None] if mean_field else sa * total)
                     + inject)
            sigma.append(total)
        across, tail = np.zeros_like(weight), np.zeros_like(weight)      # tail: sum_{u > t} carry^(u - t)
        for t in reversed(range(T)):
            across += 2 * sigma[t] * tail
            tail = carry * (1 + tail)
        power = float((weight * sum(sigma)).sum()) / T
        return (q * k * v * beta * math.sqrt(dk * power),
                rho_q * float((weight * across).sum()) / (T * (T - 1) * power))

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        from ..torch_ops import delta_rule
        return (delta_rule,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        q, k, v = args[:3]
        decay, beta = builder.argument(node, "decay", 3), builder.argument(node, "beta", 4)
        (erase,) = set(builder.literal(node, 5, "erase", True))
        for value in (q, k, v, decay, beta):
            if value is not None and (not isinstance(value, Value) or value.tensor is None
                                      or [a.role for a in value.axes[:2]] != ["batch", "pos"]
                                      or any(a.role != "feat" for a in value.axes[2:])):
                raise FrontendError(f"{node.name}: delta_rule's inputs are (batch, positions, *features) tensors")
        y = builder.g.delta_rule(q.tensor, k.tensor, v.tensor, None if decay is None else decay.tensor,
                                 None if beta is None else beta.tensor, node.name, erase=bool(erase))
        return Value(y, list(v.axes))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation, powered_seeds
        return ConformanceCase(
            conformance_graph, allowance=SMALL_SIZES, axes=("width",), optimizers=("adam",),
            kwargs=(("base", {"in": 16, "d": 64, "heads": 2, "dk": 16, "dv": 16, "hv": 32, "out": 16}),
                    ("ratios", (1, 4, 16)), ("seq", 16), ("batch", 1), ("seeds", powered_seeds(9)),
                    ("gradient_scale", "init")),
            deviations=lambda: (Deviation("delta", "W_out", "upper",
                       "the readout's change after one step is ~ n^-1/2 (measured -0.6 to -0.7), not the engine's "
                       "Theta(1) from spectral propagation (W_out acting on the read's Theta(1) change, attained by "
                       "changes built by backprop through W_out^T): the read's change from its scores, sum_s dc_ts v_s, "
                       "lies in the span of the memory's few values, a random subspace of R^dv, so it overlaps W_out's "
                       "rows only by ~ (memory / dv)^1/2. The derived built part (`provenance.built_parts`) cannot see it: the "
                       "readout is the loss's only consumer, so its share is 0, and a built part keeps its size through "
                       "the read's pooling over the memory (a scalar score times a value: its dependence on W_out^T y "
                       "vanishes coordinatewise in the Tensor Programs limit, which the engine does not model). The K3 "
                       "regime (heads grow, head dim fixed) has no such deviation (tests/test_recurrence.py::"
                       "test_heads_regime_conforms)"),))


def conformance_graph() -> Graph:
    """A Kimi-Delta-Attention-like read along width: q, k L2-normalised over a growing head dim, a sigmoid write
    strength, a per-channel bounded decay. Without KDA's head-wise RMSNorm after the scan: at init the read of a short
    memory is a few Gaussian scores times values, so its per-head RMS does not concentrate over dv and the norm's
    1/RMS is heavy-tailed (its gradient's RMS is outlier-dominated, though its median follows the rule), which an RMS
    measurement cannot resolve."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads")
    dk, dv, hv, out = g.dim("dk", width=1), g.dim("dv", width=1), g.dim("hv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, decay, beta, "o")
    y = g.reshape(o, (hv,), "merge")
    g.loss(g.linear(y, out, "W_out"))
    return g


def _read_sum(what: str, length: Mono, init: Coherence, op, d, trained: tuple = ()) -> Accumulation:
    """One of the read's sums at the forward rule's init coherence (`UNCORRELATED_SCORES`) and, once the output
    changes, the delta rule's (`activation_alignment`, `TRAINED_GAIN_READING`, ``trained`` where ``length`` grows):
    the output's scale difference gives only their product (key x memory), not each sum's gain."""
    gain = rules.aligned_gain(length, init)
    if d.delta.get(op.output.name) is None:
        return Accumulation(what, length, gain, (UNCORRELATED_SCORES,))
    change = rules.aligned_gain(length, d.assumptions.activation_alignment)
    aligned = (ACTIVATION_ALIGNMENT, *trained) if claim_registry.core.growing(length) else ()
    return Accumulation(what, length, mono_max([gain, change]), (UNCORRELATED_SCORES, TRAINED_GAIN_READING, *aligned))


# ----- the scan unrolled over source positions (`DeltaRule.limit`): arrays (B, S sources so far, *lead, dk), per-position
# tensors (B, *lead[, dk]) -----------------------------------------------------------------------------------------

def grow_sources(state):
    """state (B, S, ...) with the empty slot S appended: (B, S + 1, ...)."""
    out = state.new_zeros(state.shape[0], state.shape[1] + 1, *state.shape[2:])
    out[:, :-1] = state
    return out


def decay_state(alpha, state):
    """Diag(alpha) u for every source and the empty slot: alpha (B, *lead, dk) per channel or (B, *lead) per head."""
    alpha, state = alpha.unsqueeze(1), grow_sources(state)
    return (alpha if alpha.dim() == state.dim() else alpha.unsqueeze(-1)) * state


def key_read(x, state):
    """x . u over the key dim for every source: x (B, *lead, dk), state (B, S, *lead, dk) -> (B, S, *lead)."""
    return (x.unsqueeze(1) * state).sum(-1)


def key_write(coef, k):
    """coef (B, S, *lead) times k (B, *lead, dk), broadcast over the sources: (B, S, *lead, dk)."""
    return coef.unsqueeze(-1) * k.unsqueeze(1)


def head_gate(beta, x):
    """beta (B, *lead) times x (B, S, *lead)."""
    return beta.unsqueeze(1) * x


def source_gate(beta, scores):
    """beta_s (B, T, *lead), the sources' own write strengths, times the scores of the first S (B, S, *lead)."""
    return beta[:, :scores.shape[1]] * scores


def read_sources(weights, v):
    """sum_s weights_s v_s over the first S sources: weights (B, S, *lead), values (B, T, *lead, dv) -> (B, *lead, dv)."""
    return (weights.unsqueeze(-1) * v[:, :weights.shape[1]]).sum(1)


def place_source(x, t: int, T: int):
    """x (B, *lead, dk) in slot t of the source axis: (B, T, *lead, dk), zeros elsewhere."""
    out = x.new_zeros(x.shape[0], T, *x.shape[1:])
    out[:, t] = x
    return out


class _KernelRead:
    """The scan at init over a growing d_k (`docs/research/cross_arch_conversion.md` §2, *Delta rule*): with
    deterministic beta and decay, the compact scan (`_scan`) reads only the Grams Q_tr = q_t . k_r and K_rs = k_r . k_s,
    law-of-large-numbers moments, so o = C v, C (batch, lead, P, P) deterministic at r^``e_c`` (None: exactly zero), the Grams' CLT fluctuations r^-1/2 below. ``c`` None with ``e_c`` set: C's
    law-of-large-numbers part is zero (``why``), its leading part at r^``e_f`` (`Recursion.fluctuation`: that
    fluctuation, or the LLN term of parts q and k do not carry). Refused: a fixed d_k, random gates, a decay not at r^0,
    a growing erasure."""

    def __init__(self, op, model, xs, name: str):
        s = dict(zip(op.attrs["slots"], xs))
        self.q, self.k, self.v = s["q"], s["k"], s["v"]
        dk = op.inputs[0].dims[-1]
        if not model.grows(dk):
            size, positions = model.size(dk), model.positions
            raise KernelRefused(
                f"delta_rule {name}: d_k = {size} fixed (heads as particles): o_t is a degree-(2P+1) polynomial in a "
                f"head's q, k (and beta, decay) at the P = {positions} positions, so its law is an integral of "
                f"dimension >= 2 d_k P = {2 * size * positions} per head, with no bounded cubature")
        for slot, x in s.items():
            if slot != "v" and x.underived is not None:
                raise KernelRefused(x.underived)
        if self.q.exp is None or self.k.exp is None:
            raise KernelRefused(f"delta_rule {name}: q or k is exactly zero at init: the gradients through its Grams "
                                "are not derived")
        if self.q.row_axes[:2] != ("B", "P"):
            raise KernelRefused(f"delta_rule {name}: rows {self.q.row_axes}, not (batch, position, lead)")
        self.shape = (model.batch, model.positions, self.q.rows // (model.batch * model.positions))
        beta, self.e_b = self._gate(s.get("beta"), name, "beta")
        alpha, _ = self._gate(s.get("decay"), name, "decay")
        (q_gram, self.e_q), (k_gram, e_k) = (model.gram(a, b, (dk,)) for a, b in ((self.q, self.k), (self.k, self.k)))
        self.e_c = None if self.e_b is None else self.e_b + self.e_q
        if self.e_c is None:
            return
        erasure = self.e_b + e_k
        if op.attrs["erase"] and erasure > 0:
            raise KernelRefused(f"delta_rule {name}: its erasure beta ||k||^2 grows like r^{erasure}: the transition "
                                "is not a contraction")
        c = _scan(self._blocks(q_gram), self._blocks(k_gram), beta, alpha, op.attrs["erase"] and erasure == 0)
        self.c = c if c.v.any() or c.e.any() else None
        self.e_f = self.e_b + model.fluctuation(self.q, self.k)
        self.why = (f"delta_rule {name}: C_ts = beta_s q_t . Phi(t, s) k_s is zero in the law of large numbers over "
                    f"d_k (E[q k] = 0 at init), so its leading part (r^{self.e_f}) is the Grams' CLT fluctuation (or "
                    "the LLN term of parts of q and k their laws do not carry), a random P x P matrix per head and "
                    "sequence times v: a Gaussian scale mixture, not a term")

    def _blocks(self, gram):
        """A Gram over all row pairs as its per-(batch, lead) P x P blocks."""
        b, p, lead = self.shape
        return gram.map(lambda m: np.einsum("bplbql->blpq", m.reshape(b, p, lead, b, p, lead)))

    def _gate(self, law, name: str, slot: str):
        """A gate's values (batch, lead, P) and exponent (absent: 1 at r^0; None: exactly zero), refused unless
        deterministic; the decay at r^0 or exactly zero."""
        from ..tp.law import Num
        b, p, lead = self.shape
        if law is None:
            return Num.of(np.ones((b, lead, p))), Fraction(0)
        if law.exp is None:
            return Num.of(np.zeros((b, lead, p))), None
        if not law.constant_terms:
            raise KernelRefused(f"delta_rule {name}: its {slot} is random along d_k at init: q_t . Phi(t, s) k_s then "
                                "reads E[q k prod_r alpha_r], an expectation over up to P + 1 jointly Gaussian "
                                "arguments with nonlinear factors, with no bounded quadrature")
        if slot == "decay" and law.exp != 0:
            raise KernelRefused(f"delta_rule {name}: its decay is of order r^{law.exp}, not r^0")
        return law.values().map(lambda m: m.reshape(b, p, lead).transpose(0, 2, 1)), law.exp


def _plus(*exps):
    return None if any(e is None for e in exps) else sum(exps)


def _scan(q_gram, k_gram, beta, alpha, erase: bool):
    """C (batch, lead, P, P) of the compact (WY / UT) scan S_t = V_t B_t K_t^T, so o_t = V_t B_t K_t^T q_t and
    C_t. = (B_t K_t^T q_t)^T: B_t = T^T Diag(Gamma_t.) over the first t + 1 positions, Gamma_tr = alpha_(r+1) ... alpha_t
    (r <= t), T = (I + Diag(beta) L)^-1 Diag(beta) lower triangular, L = Gamma o K strictly below the diagonal under
    erasure (else 0); so C = (Gamma o Q) T. The executed decay then erasure, which commute for a scalar decay."""
    from ..tp.law import Num
    p = q_gram.v.shape[-1]
    eye = np.eye(p)
    zero = Num.of(np.zeros(beta.v.shape))

    def at(x, t):
        return x.map(lambda m: m[..., t, None])
    gamma = [zero]
    for t in range(p):
        gamma.append(at(alpha, t) * gamma[-1] + eye[t])
    gamma = _stack(gamma[1:])
    lower = gamma * k_gram * np.tril(np.ones((p, p)), -1)
    rows = []       # (I + Diag(beta) L)^-1 by forward substitution
    for t in range(p):
        row = zero + eye[t]
        for r in range(t if erase else 0):
            row = row + -(at(beta, t) * lower.map(lambda m: m[..., t, r, None]) * rows[r])
        rows.append(row)
    return (gamma * q_gram) @ (_stack(rows) * beta.map(lambda m: m[..., None, :]))


def _stack(rows):
    """Rows (..., P) as a matrix (..., P, P)."""
    from ..tp.law import Num
    return Num(*(np.stack([getattr(r, f) for r in rows], -2) for f in ("v", "e")))


def _mix(law, w, exp):
    """out(b, t, l) = sum_s w[b, l, t, s] law(b, s, l), r^``exp`` above ``law`` (its rows (batch, position, rest); a
    fixed d_v in the rest reads its lead's w)."""
    b, p = w.v.shape[0], w.v.shape[2]
    rest = law.rows // (b * p)
    w = w.map(lambda m: np.repeat(m, rest // m.shape[1], axis=1))
    grid = np.arange(law.rows).reshape(b, p, rest)
    out = law.zero()
    for s in range(p):
        index = np.broadcast_to(grid[:, s:s + 1], grid.shape).reshape(-1)
        coef = w.map(lambda m: m[..., s].transpose(0, 2, 1).reshape(-1))
        out = out + law.gather(index, law.axes, law.sizes, law.grow).times(coef, exp)
    return out
