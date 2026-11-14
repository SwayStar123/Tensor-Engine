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

First step (`DeltaRule.first_step`): no closed form covers position-correlated inputs, random gates and the erasure's
products of transitions, so the output's and the input gradients' statistics are read on one fixed-seed draw of the
inputs' stated laws through the executed scan and its vector-Jacobian products (`scan_law`, `DELTA_RULE_DRAW`).
"""
from __future__ import annotations

import math
from dataclasses import replace
from itertools import combinations

import numpy as np

from .. import coordinates, provenance, rulelang, rules
from ..errors import FirstStepRefused
from ..assumptions import (ACTIVATION_ALIGNMENT, JOINT_CAPTURE_INDEPENDENCE, TRAINED_GAIN_READING, Coherence, JointLaw,
                           Stated)
from .. import claims as claim_registry
from ..capture import Law, averaged
from ..exponents import ONE, Envelope, Mono, Scale, mono_max, mono_min
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import OpBound, const, extent, least
from ..rulelang import (COHERENT_AVERAGE, G, NOTHING, ONE_, Attr, Case, Cat, Claim, Do, Each, Else, Expr, Flag, If,
                        Item, Let, Need, Or, Ref, Regime, Require, Str, Sub, Sum, SumGains, Term, Under,
                        activation_gain, claim, present, present_, str_eq)
from ..rulelang import semantics
from ..use_kernels import Uses
from .base import (MAPS, Accumulation, Dependence, Primitive, Sums, backward_coherence, backward_sum,
                   gradient_formed, rescaled)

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
    "gamma = rho^2 (1 - h / r). Reading these energies as positions of memory is a modelling convention. Not covered: "
    "biased keys, a per-channel decay, and trained keys (no dimension-only ceiling: perpendicular keys reach T), "
    "read at the init horizon",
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

CHANNEL_DECAY_ENERGY = Stated(
    "per-channel decay energy",
    "a per-channel decay's init state energy (`DeltaRule.predict`, the init RMS constant) is read at the channels' "
    "pooled E[alpha^2], exact for channels of one law drawn afresh at each position; with unequal or persistent "
    "channel laws (Kimi Delta Attention's) the energy is not computed (P54: no rank law) and the constant can be low: "
    "without erasure the pooled geometric law sum_t E[alpha^2]^t underestimates the channels' mean energy by "
    "convexity (Jensen); with erasure no direction is proved (one point measured above it, "
    "tests/test_delta_rule_memory_laws.py::test_f_channel_decay_breaks_the_isotropic_rank_law)")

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
    """min(sequence, decay horizon Theta(1), erasure horizon Theta(dk)) (`EFFECTIVE_MEMORY`)."""
    return mono_min([seq] + ([ONE] if decay else []) + ([key] if erase else []))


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
        zero, _ = of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)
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
    first_step_profile = MAPS  # `Stat.profile`: the values' gradient keeps it, the others sum over it
    assumes = (UNCORRELATED_SCORES, EFFECTIVE_MEMORY, FIRST_ORDER_CHANGE, INTEGRABLE_READ)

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

    def stated(self, op, assumptions=None):
        decay = "decay" in op.attrs["slots"]
        channels = decay and semantics.condition(CHANNEL_DECAY, op)
        return (tuple(a for a in self.assumes if op.attrs["erase"] or decay or a is not EFFECTIVE_MEMORY)
                + ((WRITE_ERASURE_NONCANCELLATION,) if op.attrs["erase"] else ())
                + ((CHANNEL_DECAY_ENERGY,) if channels else ()))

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
            raise ValueError(f"delta_rule {name}: the memory {memory} grows: {UNVALIDATED_ERASING_MEMORY}")
        if isinstance(memory, Envelope):
            raise ValueError(f"delta_rule {name}: the memory {memory} is an envelope, but the rules read one monomial "
                             "memory (with the envelope as the memory derive_for fails certification)")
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
        sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, coherent, coherent, reason,
                                                             q is k, of_output=False))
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
        u_s^(t) = Phi(t, s) k_s for all sources s at once (an axis of the array) follow u <- (I - e beta_t k_t k_t^T)
        Diag(alpha_t) u, then slot t := k_t: a product with the decay (elementwise), a moment over dk (k_t . u), an outer
        product, and a moment over dk again for the scores. Each is a tape operation, so a sum over a growing key dim
        is a moment (an odd integrand vanishes in the LLN limit and, as the scores have a fixed size, is kept as its CLT
        fluctuation) and the backward pass is the tape's, step by step. Exact in the limit; every approximation is the
        tape's (moments are LLN limits)."""
        from ..tp.series import Scalar, Series
        from ..tp.tape import Node
        tape = model.tape
        s = dict(zip(op.attrs["slots"], xs))
        q, k, v = s["q"], s["k"], s["v"]
        decay, beta, erase = s.get("decay"), s.get("beta"), op.attrs["erase"]
        T = q.shape[1]
        lead_axes, dk, dv = tuple(q.axes[2:-1]), q.axes[-1], v.axes[-1]
        key_moment = (dk,) if model.layout.grows(dk) else ()
        zero = lambda shape, axes: Node(Series(), axes, shape)       # noqa: E731
        slot_shape = (q.shape[0], T) + tuple(q.shape[2:])
        state = zero(slot_shape, ("B", "S") + lead_axes + (dk,))

        def at(x, t):
            return model.fixed_map(x, lambda a: a[:, t], ("B",) + tuple(x.axes[2:]))

        out = None
        for t in range(T):
            qt, kt = at(q, t), at(k, t)
            if decay is not None:
                state = tape.bilinear(decay_state, at(decay, t), state, state.axes)
            if erase:
                proj = tape.bilinear(key_read, kt, state, ("B", "S") + lead_axes, moment=key_moment)
                if beta is not None:
                    proj = tape.bilinear(head_gate, at(beta, t), proj, proj.axes)
                state = tape.add(state, tape.scale(tape.bilinear(key_write, proj, kt, state.axes), Scalar(-1.0)))
            state = tape.add(state, model.fixed_map(kt, lambda a, t=t: place_source(a, t, T), state.axes))
            scores = tape.bilinear(key_read, qt, state, ("B", "S") + lead_axes, moment=key_moment)
            if beta is not None:
                scores = tape.bilinear(source_gate, beta, scores, scores.axes)
            read = tape.bilinear(read_sources, scores, v, ("B",) + lead_axes + (dv,))
            part = model.fixed_map(read, lambda a, t=t: place_position(a, t, T), model.act_axes(op.output))
            out = part if out is None else tape.add(out, part)
        out.name = name
        return out

    def predict(self, op, xs, ctx):
        """Init moments, exact for independent q, k, v, beta and decay, keys and gates i.i.d. across positions, key
        channels exchangeable and sign-symmetric, ||k|| fixed; source correlations across positions are read as 0 (a
        lower rho). E[S_t S_t^T] = sigma_t I, sigma_t = g sigma_(t-1) + E[beta^2] k^2 v^2, g = E[alpha^2] psi;
        E[S_u | S_t] = (E[alpha] phi)^(u - t) S_t; erasure: psi = 1 - 2 E[beta] k^2 + E[beta^2] dk k^4,
        phi = 1 - E[beta] k^2 (else 1); a gate's mean is rho^1/2 rms. For fixed gates g is P54's gamma =
        rho^2 (1 - h / r) at r = dk. One E[alpha^2] is read for every channel: exact for a scalar decay (P54's
        D = rho I); a per-channel decay's energy is the pooled law's (`CHANNEL_DECAY_ENERGY`).
        The sigma recursion is verified in Lean for random gates and a fixed key
        norm (`DeltaMemory.erasure_predict_sigma`, under its hypotheses: isotropic unit-key directions, inputs
        independent across positions, centred values, one E[A^2] per channel); the iterated mean and the aggregation
        are not. g > 1 (a state growing with T) is refused."""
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
        mean_beta = math.sqrt(rho_beta) * beta
        psi, phi = ((1 - 2 * mean_beta * k ** 2 + beta ** 2 * dk * k ** 4, 1 - mean_beta * k ** 2)
                    if op.attrs["erase"] else (1.0, 1.0))
        growth = alpha ** 2 * psi
        if growth > 1:
            raise FirstStepRefused(f"{op.output.name}: E[alpha^2] psi = {growth:g} > 1, a state growing "
                                   "geometrically with the sequence (no contraction), which the scan's rules do "
                                   "not read")
        sigma, total = [], 0.0
        for _ in range(T):
            total = growth * total + 1
            sigma.append(total)
        carry = math.sqrt(rho_alpha) * alpha * phi
        across, tail = 0.0, 0.0         # tail: sum_{u > t} carry^(u - t)
        for t in reversed(range(T)):
            across += 2 * sigma[t] * tail
            tail = carry * (1 + tail)
        power = sum(sigma) / T
        return q * k * v * beta * math.sqrt(dk * power), rho_q * across / (T * (T - 1) * power)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        """Read on `scan_law`'s draw (`DELTA_RULE_DRAW`): the output's RMS, mean absolute value, kurtosis and position
        correlation within and across sequences; backward, each input's gradient's position covariance, its loss
        kernel's transport and its response to a gradient shared by every use, all from the executed op's
        vector-Jacobian products (claims.DELTA_RULE_BACKWARD_*)."""
        from ..step_constants import StepRule
        law = scan_law(op, sc)
        sc.state(DELTA_RULE_DRAW)
        return StepRule(lambda g: law.backward(g, sc), abs_mean=law.abs_mean, kurt=law.kurt, uses=law.uses,
                        positions=law.positions, rms=law.rms, structured=True, along=law.along)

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


DRAW_SEED = 0
DRAW_POSITIONS = 1 << 16        # lanes x positions a draw reads at least
DRAW_LANES = 32                 # and at least this many lanes (one head of one sequence)
DRAW_SEQUENCES = 4              # sequences per group, which share a between-sequence draw
DRAW_BYTES = 1 << 30            # the cap on one executed chunk's autograd graph and on the position matrices
STATE_COPIES = 6                # state-sized tensors a chunk's forward and backward hold per position (measured 5.2)

DELTA_RULE_DRAW = Stated(
    "delta-rule first-step draw",
    "the delta rule's first step at init is read on one fixed-seed draw (`scan_law`) of its inputs' stated laws "
    "through the executed scan (`torch_ops.delta_rule`) and its autograd vector-Jacobian products: each input the "
    "image, through the position-wise maps of known parameters between them (`drawn_inputs.known_chain`), of a "
    "source with Gaussian coordinates at its Stat's mean, RMS and position correlation within and across sequences, "
    "its row statistic imposed; a gate's source must be stated Gaussian (kurtosis 3, mean 0), a non-Gaussian source of "
    "q, k or v is read Gaussian at its moments (as an activation's rule reads its input). A tensor in two slots is "
    "drawn once; distinct sources (projections of one input: uncorrelated, not independent at finite width, P52) "
    "and the heads are drawn independent. The output gradient is Gaussian at its position covariance (the loss "
    "kernel's and a use-shared one's for their transports) and independent of the inputs (gradient independence); "
    "its own kurtosis is not carried. The scan runs in float32 on max(32, 2^16 / T) lanes (one head of one sequence) "
    "in groups of 4 sequences; each quantity's relative standard error is reported (`ScanLaw.se`). The T x T "
    "position matrices carry per-entry noise ~ 1 / sqrt(lanes x features), which linear reads (tr(Gamma S): the "
    "gains) average out and quadratic ones (`use_kernels.Coherence.shared`) read as an excess of about "
    "T / (lanes x features)")


def scan_law(op, sc, seed: int = DRAW_SEED) -> ScanLaw:
    """`DELTA_RULE_DRAW` at the op's inputs' laws (`StepContext.forward`), drawn once per law (a depth stack's layers
    at one law share it)."""
    from ..drawn_inputs import known_chain
    sources = [known_chain(t)[0] for t in dict.fromkeys(op.inputs)]
    key = (id(op), seed, *(_law_key(sc.forward[s.name]) for s in sources))
    if key not in sc.draws:
        sc.draws[key] = ScanLaw(op, sc, seed)
    return sc.draws[key]


def _law_key(stat) -> tuple:
    along = stat.along
    return (stat.rms, stat.kurt, stat.abs_mean, stat.positions, str(stat.row),
            None if along is None else (along.mean, None if along.cov is None else along.cov.tobytes()),
            *(_uses_key(stat.uses)))


def _uses_key(u) -> tuple:
    return (None,) if u is None else (u.within.tobytes(), u.across_matrix.tobytes())


class ScanLaw:
    """`DELTA_RULE_DRAW` for one op at its inputs' laws: the output's statistics on construction, each output
    gradient law's input gradients on request (`backward`), and the draw's relative standard errors ``se``."""

    def __init__(self, op, sc, seed: int):
        import torch

        from ..along import INDEPENDENT
        from ..drawn_inputs import PositionMoments, known_chain
        ctx = sc.ctx
        self.op, self.seed, self.ctx = op, seed, ctx
        self.distinct = tuple(dict.fromkeys(op.inputs))
        extents = {sc.extent(sc.forward[t.name]) for t in self.distinct}
        if len(extents) != 1:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its inputs have position extents "
                                   f"{sorted(extents)}")
        (self.positions,) = extents
        q, v = op.inputs[0], op.inputs[2]
        self.heads, dk, self.dv = ctx.numel(q.dims[:-1]), ctx.size(q.dims[-1]), ctx.size(v.dims[-1])
        t = self.positions
        lanes = max(DRAW_LANES, math.ceil(DRAW_POSITIONS / t))
        self.groups = math.ceil(lanes / (DRAW_SEQUENCES * self.heads))
        self.chunk = DRAW_BYTES // (STATE_COPIES * dk * self.dv * t * 4)
        matrices = 2 * (1 + 2 * len(self.distinct)) * t * t * 8
        if self.chunk == 0 or matrices > DRAW_BYTES:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a draw of the scan at {t} positions "
                                   f"and a {dk} x {self.dv} state exceeds the cap of {DRAW_BYTES} bytes")
        self.chains = {}
        for i, tensor in enumerate(op.inputs):
            source, maps = known_chain(tensor)
            stat = sc.forward[source.name]
            if maps and ctx.unit:
                raise FirstStepRefused(f"first-step coefficients of {op.output.name}: unit scaling's output scales of "
                                       f"the maps between {source.name} and {tensor.name} are not applied to the draw")
            gaussian = stat.kurt == 3.0 and stat.abs_mean is None and stat.along is not None and stat.along.mean == 0.0
            if op.attrs["slots"][i] in ("beta", "decay") and not gaussian:
                raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its {op.attrs['slots'][i]} "
                                       f"gate's source {source.name} is not stated Gaussian (kurtosis {stat.kurt:g}, "
                                       "a mean or a mean absolute value of its own): the gate's law is not derived")
            self.chains[tensor] = (source, maps)
        self.units = np.array([(n // DRAW_SEQUENCES) * self.heads + h
                               for n in range(self.groups * DRAW_SEQUENCES) for h in range(self.heads)])
        values = self._inputs(sc)
        out = PositionMoments(t, self.groups * self.heads, DRAW_SEQUENCES)
        with torch.no_grad():
            for a, b in self._chunks():
                out.add(self._run({x: values[x][a:b] for x in self.distinct}).reshape(b - a, t, self.dv).numpy(),
                        self.units[a:b])
        power = np.diag(out.within_cov())
        if not np.all(power > 0):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its output at position "
                                   f"{int(np.argmin(power))} is exactly zero, so its correlations are undefined")
        root = np.sqrt(np.outer(power, power))
        self.uses = Uses(np.clip(out.within_cov() / root, -1.0, 1.0), out.across_cov() / root)
        self.rms, self.abs_mean = math.sqrt(out.ms), out.abs / out.count
        self.kurt = out.fourth / out.count / out.ms ** 2
        self.along = INDEPENDENT if _zero_mean(sc.forward[v.name]) else None
        self.se = {"output": out.relative_se()}
        self.zero_mean_keys = all(_zero_mean(sc.forward[x.name]) for x in op.inputs[:2])
        # a unit key read as its own query with no write strength: o_t = v_t, the keys' gradient exactly zero
        # (claims.DELTA_RULE_SELF_READ), which the float32 draw would leave at its rounding
        self.self_read = bool(DeltaRule()._self_read_issues(op))
        self.backwards: dict = {}

    def _chunks(self):
        lanes = len(self.units)
        return [(a, min(a + self.chunk, lanes)) for a in range(0, lanes, self.chunk)]

    def _run(self, values):
        from ..torch_ops import delta_rule
        s = dict(zip(self.op.attrs["slots"], (values[x] for x in self.op.inputs)))
        return delta_rule(s["q"], s["k"], s["v"], s.get("decay"), s.get("beta"), erase=self.op.attrs["erase"])

    def _inputs(self, sc) -> dict:
        """Each distinct input drawn (`DELTA_RULE_DRAW`) and laid out as lanes: (lanes, positions, 1[, features])."""
        import torch

        from ..drawn_inputs import chain_image, gaussian_source
        rng = np.random.default_rng([self.seed, 0])
        drawn: dict = {}

        def value(tensor):
            if tensor not in drawn:
                source, maps = self.chains.get(tensor) or (tensor, ())
                drawn[tensor] = (chain_image(value(source), maps, self.ctx) if maps else
                                 gaussian_source(sc.forward[tensor.name], tensor, sc, self.groups, DRAW_SEQUENCES,
                                                 rng))
            return drawn[tensor]
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)            # a map that draws (dropout) draws reproducibly
            return {x: self._lanes(value(x), x).float() for x in self.distinct}

    def _lanes(self, x, tensor):
        """(sequences, positions, *lead[, features]) -> (sequences x heads, positions, 1[, features])."""
        n, t = x.shape[:2]
        per_head = tensor.dims == self.op.inputs[0].dims[:-1]
        x = x.reshape(n, t, self.heads, -1).transpose(1, 2).reshape(n * self.heads, t, 1, -1)
        return x[..., 0] if per_head else x

    def backward(self, g, sc) -> list:
        """The input gradients' Stats for the output gradient ``g``, slot by slot; a tensor in two slots gets its whole
        gradient on the first, none on the second."""
        from ..along import INDEPENDENT, structured
        from ..primitives.base import UnsupportedFirstStepError
        from ..step_constants import mixed_gaussian, wishart_inv_width
        if g.loss_kernel is None:
            raise UnsupportedFirstStepError(self.op.kind, self.op, "its gradient carries no loss kernel to transport")
        key = (*_uses_key(sc.uses_of(g)), *_uses_key(g.loss_kernel),
               None if g.profile is None else g.profile.tobytes())
        if key not in self.backwards:
            self.backwards[key] = self._gradients(g, sc)
        moments = self.backwards[key]
        base = None if structured(g.along) else INDEPENDENT
        out, seen = [], set()
        for slot, tensor in zip(self.op.attrs["slots"], self.op.inputs):
            signal, kernel, shared, radial = moments[tensor]
            scale = signal.ms
            if tensor in seen or scale <= 0 or (self.self_read and slot in ("q", "k")):
                out.append(replace(g, rms=0.0, abs_mean=0.0, uses=None, loss_kernel=None, positions=self.positions,
                                   score_rows=None, key_uses=None, profile=None))
                continue
            seen.add(tensor)
            uses = Uses(signal.within_cov() / scale, signal.across_cov() / scale)
            within, across = shared.pair_means()
            share = sc.pair_correlation(replace(g, rho=within, rho_across=across, uses=None, positions=self.positions))
            # entries independent along the key channels by their sign flip (q and k zero-mean), not a per-channel
            # decay's (each sums one state row's products); the heads are independent
            channel = slot == "decay" and tensor.dims == self.op.inputs[0].dims
            along = None if channel or (slot in ("q", "k") and not self.zero_mean_keys) else base
            # v's gradient mixes g over positions; the others read its dv coordinates through a random map
            width = g.inv_width if slot == "v" else wishart_inv_width(g.inv_width, self.dv)
            out.append(replace(
                mixed_gaussian(g, g.rms ** 2 * scale), abs_mean=g.rms * signal.abs / signal.count,
                kurt=signal.fourth / signal.count / scale ** 2, rho=uses.mean, rho_across=uses.across_mean, uses=uses,
                positions=self.positions, loss_kernel=Uses(kernel.within_cov() / scale, kernel.across_cov() / scale),
                share=g.share * share, inv_width=width, profile=g.profile if slot == "v" else None,
                radial=radial / scale, along=along))
        return out

    def _gradients(self, g, sc) -> dict:
        """Per distinct input: the moments of its gradient for the drawn signals, loss kernel and a use-shared
        gradient (`DELTA_RULE_DRAW`), and E[(dx . x)^2] / E|x|^2 for the signals."""
        import torch

        from ..drawn_inputs import PositionMoments, colour
        t, rows = self.positions, self.heads * self.dv
        rng = np.random.default_rng([self.seed, 1])
        signals = sc.uses_of(g)
        laws = {"signal": signals, "shared": Uses(np.ones((t, t)), 1.0)}
        same = (np.array_equal(signals.within, g.loss_kernel.within)
                and np.array_equal(signals.across_matrix, g.loss_kernel.across_matrix))
        if not same:
            laws["kernel"] = g.loss_kernel
        profile = 1.0 if g.profile is None else torch.from_numpy(np.sqrt(g.profile))
        drawn = {kind: self._lanes(torch.from_numpy(colour(u, rows, self.groups, DRAW_SEQUENCES, rng)) * profile,
                                   self.op.output).float() for kind, u in laws.items()}
        units = self.groups * self.heads
        moments = {(x, kind): PositionMoments(t, units, DRAW_SEQUENCES, kind != "shared")
                   for x in self.distinct for kind in laws}
        radial = dict.fromkeys(self.distinct, 0.0)
        energy = dict.fromkeys(self.distinct, 0.0)
        values = self._inputs(sc)
        for a, b in self._chunks():
            leaves = {x: values[x][a:b].clone().requires_grad_() for x in self.distinct}
            with torch.enable_grad():
                out = self._run(leaves)
                for kind, gk in drawn.items():
                    grads = torch.autograd.grad(out, list(leaves.values()), gk[a:b], retain_graph=True)
                    for x, dx in zip(self.distinct, grads):
                        flat = dx.detach().reshape(b - a, t, -1)
                        moments[(x, kind)].add(flat.numpy(), self.units[a:b])
                        if kind == "signal":
                            forward = leaves[x].detach().reshape(b - a, t, -1)
                            radial[x] += float(torch.square((flat * forward).sum(-1)).sum())
                            energy[x] += float(torch.square(forward).sum())
        out = {}
        for x in self.distinct:
            signal = moments[(x, "signal")]
            self.se[x.name] = signal.relative_se()
            out[x] = (signal, moments[(x, "kernel" if not same else "signal")], moments[(x, "shared")],
                      radial[x] / energy[x] if energy[x] > 0 else 1.0)
        return out


def _zero_mean(stat) -> bool:
    """Its entries are independent along fixed axes with mean zero (`Stat.along`)."""
    return stat.along is not None and stat.along.mean == 0.0 and stat.along.cov is None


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


# ----- the scan unrolled over source positions (`DeltaRule.limit`): arrays (B, S sources, *lead, dk), per-position
# tensors (B, *lead[, dk]) -----------------------------------------------------------------------------------------

def decay_state(alpha, state):
    """Diag(alpha) u for every source: alpha (B, *lead, dk) per channel or (B, *lead) per head."""
    alpha = alpha.unsqueeze(1)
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
    """beta_s (B, S, *lead), the sources' own write strengths, times the scores (B, S, *lead)."""
    return beta * scores


def read_sources(weights, v):
    """sum_s weights_s v_s: weights (B, S, *lead), values (B, S, *lead, dv) -> (B, *lead, dv)."""
    return (weights.unsqueeze(-1) * v).sum(1)


def place_source(x, t: int, T: int):
    """x (B, *lead, dk) in slot t of the source axis: (B, T, *lead, dk), zeros elsewhere."""
    out = x.new_zeros(x.shape[0], T, *x.shape[1:])
    out[:, t] = x
    return out


def place_position(x, t: int, T: int):
    """x (B, *lead, dv) at position t: (B, T, *lead, dv), zeros elsewhere."""
    return place_source(x, t, T)
