"""Area Positivity: nondegeneracy (lower-bound) claims and the ATTAINS table (tensor_engine/claims/positivity.py).

* Every lower-bound claim's exponent reading IS the term of the upper-bound claim it attains (shared `terms`), so it
  is the term the rule emits (the upper-bound claims are tied to the rules by test_claims_<area>.py).
* ATTAINS is complete and has no stale entries: its keys are exactly the (op kind, direction, source, term, role) the
  rules return when run on symbolic inputs over a broad set of graphs and assumptions (see the section below), and
  every op kind each rule handles has at least one entry per direction.
* Its values are well formed: "exact", "lower: <claim>" naming a claim that bounds that term, or "upper_only: <reason>".
* Numeric spot checks of the lower bounds (exact second moments by enumeration / small Monte Carlo on CPU).
The lower-bound claims are not read by any rule (they certify attainment, they do not set exponents), so there is no
rule routing for this area.
"""
from __future__ import annotations

import inspect
import types
import typing
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from typing import Callable, NamedTuple
from unittest import mock

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Mono, Propagation, derive_for, primitives, rules, torch_ops
from tensor_engine.claims import (ADD_FORWARD, ATTEND_MEAN_PLUS_NOISE, CLAIMS, CONTRACT_SELF_DIAGONAL, L2_NORM_BACKWARD,
                                  L2_NORM_OUTPUT, LERP_FORWARD, MUL_FORWARD, NORMALIZED_RESIDUAL_FORWARD,
                                  RMS_NORM_BACKWARD, RMS_NORM_OUTPUT, SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT,
                                  positivity)
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims import attainment
from tensor_engine.onset import DegenerateInit, zero_at_init
from tensor_engine.provenance import memoized
from tensor_engine.claims.core import Claim
from tensor_engine.exponents import Envelope
from tensor_engine.claims.positivity import (ATTAIN_KINDS, ATTAINS, ATTEND_NOISE_LOWER, CONTRACT_SELF_LOWER,
                                             L2_NORM_BACKWARD_LOWER_INIT, L2_NORM_OUTPUT_LOWER, LERP_LOWER,
                                             MUL_LOWER_GLU, NONCANCEL_CORRELATED, NORMALIZED_RESIDUAL_FORWARD_LOWER,
                                             OFFSET_LOWER,
                                             RMS_NORM_BACKWARD_LOWER_INIT, RMS_NORM_OUTPUT_LOWER,
                                             SOFTMAX_BACKWARD_LOWER_INIT, SOFTMAX_SPREAD_LOWER, attains)
from tensor_engine.graph import Tensor, total_size
from tensor_engine.solve import resolve_assumptions
from tensor_engine.primitives.hyper_residual import conformance_graph as hyper_residual_graph
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.route import moe_block
from tests.models_pretrained import pretrained, pretrained_deep, pretrained_mlp, pretrained_ngpt
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph
from tests.patching import patch_everywhere

F = Fraction
DIRECTIONS = ("forward", "delta", "backward", "param_activation")

# ----- each lower-bound claim reads the exponent of the term it attains ------------------------------------------

ATTAINED = [
    (NONCANCEL_CORRELATED, ADD_FORWARD, [0, 1]),
    (OFFSET_LOWER, ADD_FORWARD, [0, 1]),
    (RMS_NORM_OUTPUT_LOWER, RMS_NORM_OUTPUT, [0]),
    (L2_NORM_OUTPUT_LOWER, L2_NORM_OUTPUT, [0]),
    (RMS_NORM_BACKWARD_LOWER_INIT, RMS_NORM_BACKWARD, [0]),
    (L2_NORM_BACKWARD_LOWER_INIT, L2_NORM_BACKWARD, [0]),
    (SOFTMAX_SPREAD_LOWER, SOFTMAX_UNIFORM_INIT, [0]),
    (ATTEND_NOISE_LOWER, ATTEND_MEAN_PLUS_NOISE, [1]),
    (SOFTMAX_BACKWARD_LOWER_INIT, SOFTMAX_DERIVATIVE, [0]),
    (CONTRACT_SELF_LOWER, CONTRACT_SELF_DIAGONAL, [0]),
    (LERP_LOWER, LERP_FORWARD, [0, 1]),
    (MUL_LOWER_GLU, MUL_FORWARD, [0]),
    (NORMALIZED_RESIDUAL_FORWARD_LOWER, NORMALIZED_RESIDUAL_FORWARD, [0]),
]


@pytest.mark.parametrize("lower, upper, idx", ATTAINED, ids=[c.name for c, _, _ in ATTAINED])
def test_lower_claim_reads_the_attained_terms(lower, upper, idx):
    assert lower.terms == tuple(upper.terms[i] for i in idx)
    for i in idx:   # and ATTAINS points from the upper claim's term to this lower claim (or names it as exact)
        entries = [v for key, v in ATTAINS.items() if key[2] == upper.name and key[3] == i]
        assert entries


X, G, SIGMA = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(width=F(-1, 4))


class _Ctx:
    assumptions = Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _norm_ops(kind):
    g = Graph()
    h = g.input("x", g.dim("d", width=1))
    g.norm(g.norm(h, "a", kind=kind), "b", gain=False, kind=kind)
    return [op for op in g.ops if op.kind == "norm"]


@pytest.mark.parametrize("kind, lower", [("rms", RMS_NORM_OUTPUT_LOWER), ("l2", L2_NORM_OUTPUT_LOWER)])
def test_norm_output_lower_matches_the_rule(kind, lower):
    for op in _norm_ops(kind):
        p = rules.ParamScales(SIGMA, None) if op.param is not None else None
        inputs = {"gain": SIGMA if p else Mono()}
        if kind == "l2":
            inputs["size"] = op.attrs["over"].size
        assert lower.exponent(**inputs) == rules.forward(op, [X], p, _Ctx())


@pytest.mark.parametrize("kind, lower", [("rms", RMS_NORM_BACKWARD_LOWER_INIT), ("l2", L2_NORM_BACKWARD_LOWER_INIT)])
def test_norm_backward_lower_matches_the_rule(kind, lower):
    for op in _norm_ops(kind):
        p = rules.ParamScales(SIGMA, None) if op.param is not None else None
        inputs = {"g": G, "gain": SIGMA if p else Mono(), "x": X}
        if kind == "l2":
            inputs["size"] = op.attrs["over"].size
        assert lower.exponent(**inputs) == rules.backward(op, [X], G, p, None, Assumptions())


def _attention_graph(self_contract=False):
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, q if self_contract else k, over=head_dim, name="scores", scale=None)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(o, vocab, "unembed"))
    return g


def test_attention_lower_claims_match_the_rules():
    g = _attention_graph(self_contract=True)
    ops = {op.kind: op for op in g.ops}
    keys = ops["softmax"].attrs["keys"]
    assert SOFTMAX_SPREAD_LOWER.exponent(keys=keys) == rules.forward(ops["softmax"], [Mono()], None, _Ctx())
    assert SOFTMAX_BACKWARD_LOWER_INIT.exponent(v=G, keys=keys) == rules.backward(
        ops["softmax"], [Mono()], G, None, None, Assumptions())
    # attend: the noise term (the second of the rule's pruned max, at value_independence 1 both terms coincide)
    noise = ATTEND_NOISE_LOWER.exponent(size=keys, weight=-keys, noise=X)
    assert noise[0] in rules.forward(ops["attend"], [-keys, X], None, _Ctx())
    over = total_size(ops["contract"].attrs["over"])
    assert CONTRACT_SELF_LOWER.exponent(a=X, b=X, size=over, factor=SIGMA) == CONTRACT_SELF_DIAGONAL.exponent(
        a=X, b=X, size=over, factor=SIGMA)


def test_lerp_and_mul_lower_claims_match_the_rules():
    g = Graph()
    d = g.dim("d", width=1)
    a, b = g.input("a", d), g.input("b", d)
    g.lerp(a, b, "mix", "w")
    g.mul(a, b, "prod")
    ops = {op.output.name: op for op in g.ops}
    A, B = Mono.of(width=F(1, 5)), Mono.of(width=F(-1, 3))
    rule = rules.forward(ops["mix"], [A, B], rules.ParamScales(SIGMA, None), _Ctx())
    assert LERP_LOWER.exponent(a=A, b=B, sigma=SIGMA) == rule[:2]
    assert MUL_LOWER_GLU.exponent(a=A, b=B) == rules.forward(ops["prod"], [A, B], None, _Ctx())


def test_attention_common_value_term_stays_upper_only():
    key = ("attend", "forward", "attend_mean_plus_noise", 0, "x0+x1")
    assert attains(*key) == (
        "upper_only", "value_independence specifies a scale but does not establish a nonzero common component")


# ----- ATTAINS: complete and well formed --------------------------------------------------------------------------
#
# The keys are derived, not listed: every rule is run on symbolic inputs (one fresh axis per input: x0, x1, dx0, dx1,
# g, sigma, mu, grown, factor) for every op of a broad set of graphs, under many assumption sets, parameter variants
# (random / zero init, with / without a grown part, live / frozen) and change channels. Each returned term is
# attributed to the claim term it comes from:
#   * the claim exponents the rule calls are recorded with their values (`Claim.exponent`), and a term equal to one is
#     that claim's term;
#   * the helper gains (`update_gains`, `sum_gains`, `propagation_gain`) are tagged with a fresh axis of their own and
#     map to the claim term they were built from (an exponent output, or the coefficient read by `Claim.coef`); a term
#     carrying a gain is listed under the gain's claim term (and under the outer claim if the gain went into one);
#   * a componentwise max (`Mono.max`, also `mono_max`) the rule returns is split into its operands;
#   * a term built from the inputs alone is a "passthrough" (no claim), e.g. [x], [dx], [g], mu, x + factor.
# The role is the term's dependence on the inputs, so a claim term the rule uses twice (linear's update action on its
# input, mu + x0, and on the input's change, grown + dx0) gets two keys. ATTAINS must have exactly these keys.

_SYM = "zz_"           # prefix of the symbolic axes (inputs and helper gains)
_HELPERS = ("update_gains", "sum_gains", "propagation_gain")


def _sym(name, sign=1):
    return Mono.of(**{_SYM + name: sign})


class _Recorder:
    def __init__(self):
        self.outputs = []          # (claim, idx, value) of the claim exponents the rule itself calls
        self.helper_outputs = []   # the same inside the current helper
        self.helper_coefs = []     # claim terms whose coefficients the current helper read
        self.gains = {}            # tag axis -> (gain value, its claim terms)
        self.maxes = []            # (a, b, result) of the rule's own componentwise maxes over symbolic terms
        self.consumed = set()      # maxes the rule passed into a claim (inputs, not returned terms)
        self.depth = 0
        self.counter = 0


@contextmanager
def _instrument():
    rec = _Recorder()
    orig_exp, orig_coef, orig_max = Claim.exponent, Claim.coef, Mono.max
    orig_helpers = {h: getattr(rules, h) for h in _HELPERS}

    def full_index(claim, term):
        return CLAIMS[claim.name].terms.index(term)     # `rules._present` passes a claim with a subset of the terms

    def exponent(self, **inputs):
        out = orig_exp(self, **inputs)
        if rec.depth:
            rec.helper_outputs += [(self.name, full_index(self, t), v) for t, v in zip(self.terms, out)]
        else:
            for n, (_, _, r) in enumerate(rec.maxes):
                if any(v is r for v in inputs.values()):
                    rec.consumed.add(n)
            rec.outputs += [(self.name, full_index(self, t), v) for t, v in zip(self.terms, out)]
        return out

    def coef(self, term, name):
        if rec.depth:
            rec.helper_coefs.append((self.name, full_index(self, self.terms[term])))
        return orig_coef(self, term, name)

    def mono_max(self, other):
        out = orig_max(self, other)
        if not rec.depth and any(a.startswith(_SYM) for a in self.axes | other.axes):
            # a fresh object (`max` caches: an equal result of another call, or an operand, would be this one's identity)
            out = Mono(out.powers) if isinstance(out, Mono) else Envelope(out.groups)
            rec.maxes.append((self, other, out))
        return out

    def helper(name):
        fn = orig_helpers[name]

        def wrapped(*args, **kwargs):
            if rec.depth:
                return fn(*args, **kwargs)
            rec.depth += 1
            rec.helper_outputs, rec.helper_coefs = [], []
            try:
                out = fn(*args, **kwargs)
            finally:
                rec.depth -= 1

            def tag(v):
                # a componentwise max of claim terms (`mono_max` of terms growing along different axes, e.g. a
                # matrix whose fans grow along different axes) comes from every term it dominates
                claims = (sorted({(c, i) for c, i, w in rec.helper_outputs
                                  if w == v or isinstance(v, Envelope) and any(w == m for g in v.groups for m in g)})
                          or sorted({(c, i) for c, i, w in rec.helper_outputs
                                     if isinstance(w, Mono) and isinstance(v, Mono) and w.le(v)})
                          or sorted(set(rec.helper_coefs)))
                axis = f"{_SYM}gain{rec.counter}"
                rec.counter += 1
                rec.gains[axis] = (v, tuple(claims))
                return v + Mono.of(**{axis: 1})
            return [tag(v) for v in out] if isinstance(out, list) else tag(out)
        return wrapped

    mp = pytest.MonkeyPatch()
    mp.setattr(Claim, "exponent", exponent)
    mp.setattr(Claim, "coef", coef)
    mp.setattr(Mono, "max", mono_max)
    for h in _HELPERS:
        patch_everywhere(mp, h, orig_helpers[h], helper(h))
    try:
        yield rec
    finally:
        mp.undo()


def _graph_part(t: Mono) -> Mono:
    return Mono(tuple((a, p) for a, p in t.powers if not a.startswith(_SYM)))


def _role(t: Mono, signs: dict, rec: _Recorder) -> str:
    parts = []
    for axis, p in t.powers:
        if not axis.startswith(_SYM):
            continue
        if axis in rec.gains:
            name = "gain"
        else:
            name = axis[len(_SYM):]
            p = F(p) / signs.get(name, 1)
        signed = f"+{p}" if p >= 0 else str(p)
        parts.append(f"+{name}" if p == 1 else f"-{name}" if p == -1 else f"{signed}*{name}")
    return "".join(parts).lstrip("+") or "1"


def _attribute(t: Mono, inputs: list, rec: _Recorder, used: frozenset = frozenset()) -> list[tuple[str, int, Mono]]:
    for n, (a, b, r) in enumerate(rec.maxes):
        if n not in used and n not in rec.consumed and r is t and a != b:
            return _attribute(a, inputs, rec, used | {n}) + _attribute(b, inputs, rec, used | {n})
    if isinstance(t, Envelope):         # a max (of mins) of terms over different symbols: each term is returned
        return [x for g in t.groups for m in g for x in _attribute(m, inputs, rec, used)]
    tags = [a for a, _ in t.powers if a in rec.gains]
    found = [(c, i) for c, i, v in rec.outputs
             if v == t or isinstance(v, Envelope) and any(m == t for g in v.groups for m in g)]
    if tags and not found:
        stripped = t
        for axis, p in t.powers:
            if axis in rec.gains:
                stripped = stripped - (Mono.of(**{axis: 1}) + rec.gains[axis][0]) * p
        found = [(c, i) for c, i, v in rec.outputs if v == stripped]
    found += [(c, i) for a in tags for c, i in rec.gains[a][1]]
    if found:
        return [(c, i, t) for c, i in dict.fromkeys(found)]
    if any(t == x for x in inputs):
        return [("passthrough", 0, t)]
    near = [(c, i) for c, i, v in rec.outputs                                       # a claim term plus inputs
            if isinstance(t - v, Mono) and _graph_part(t - v) == Mono()]
    if near:
        return [(c, i, t) for c, i in near]
    if _graph_part(t) == Mono():
        return [("passthrough", 0, t)]
    return [("UNATTRIBUTED", 0, t)]


class _SymCtx:
    deviation_axis = None

    def __init__(self, a, channel):
        self.assumptions, self.channel, self.emitted = a, channel, []

    def deviation(self, t, axis):
        return None

    def factor(self, op):
        return _sym("factor")

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, channel, term):
        self.emitted.append((channel, term))


SYM_ASSUMPTIONS = ([Assumptions(), Assumptions(gradient_scale="init", propagation=Propagation(default=None)),
                    Assumptions(activation_alignment="independent", value_independence="1/2")]
                   + [Assumptions(update_alignment=s, gradient_scale=gs) for s in ("flat", "sign", "independent", "1/2")
                      for gs in ("training", "init")])


def _zero_initialisable(op) -> bool:
    """The op's builder can zero-initialise its parameter (it takes ``zero_init``)."""
    return any("zero_init" in inspect.signature(getattr(Graph, b)).parameters for b in primitives.of(op).builders)


def _param_variants(op):
    if op.param is None:
        return [None]
    s, m, gr = _sym("sigma"), _sym("mu"), _sym("grown")
    variants = [rules.ParamScales(s, m, gr), rules.ParamScales(s, m, None)]
    if _zero_initialisable(op):
        variants.append(rules.ParamScales(None, m, gr))       # zero init
    if op.param.pretrained:
        variants.append(rules.ParamScales(s, None, gr))       # frozen after training: its grown part acts as an update
    return variants


def _presence(n):
    """Which of an op's n input changes are present: all of them, each one alone, and each one alone absent (n = 1:
    present, absent; n = 2: both, either)."""
    if n == 1:
        return [(True,), (False,)]
    patterns = [(True,) * n] + [tuple(i == j for i in range(n)) for j in range(n)] +         [tuple(i != j for i in range(n)) for j in range(n)]
    return list(dict.fromkeys(patterns))


def _calls(op):
    """(direction, channel, dx sign, which changes are present) to run for an op."""
    n = len(op.inputs)
    out = [("forward", None, 1, (True,) * n), ("backward", None, 1, (True,) * n)]
    if op.param is not None:
        out.append(("param_activation", None, 1, (True,) * n))
    # a negative change exercises the branches that compare the change with the input (the norm's relative change)
    out += [("delta", c, s, pr) for c in ("shared", "local", "prop") for s in (1, -1) for pr in _presence(n)]
    # the noise channels (a fresh-per-step mask's noise, `rules.NOISE_CHANNELS`): the change rules under the channel's
    # own assumptions (`rules.noise_assumptions`), with the parameters frozen
    out += [("delta", c, s, pr) for c in (str(c) for c in rules.NOISE_CHANNELS) for s in (1, -1)
            for pr in _presence(n)]
    return out


def rule_keys(ops) -> dict:
    """Every (op kind, direction, source, term index, role) the rules return on these (op, graph) pairs, with an example op;
    the assumptions resolve on the op's graph (once per graph)."""
    keys, resolved = {}, {}
    for op, graph in ops:
        n, names = len(op.inputs), attainment.input_names(op)
        xs, g = [_sym(f"x{name}") for name in names], _sym("g")
        if id(graph) not in resolved:
            with memoized({}):      # one provenance sweep per graph
                resolved[id(graph)] = [resolve_assumptions(graph, a) for a in SYM_ASSUMPTIONS]
        assumptions = list(resolved[id(graph)])
        if op.kind in ("linear", "mix"):
            assumptions.append(resolve_assumptions(graph, Assumptions(init_coherent=(op.output,))))
        for a in assumptions:
            for params in _param_variants(op):
                for direction, channel, sign, present in _calls(op):
                    dxs = [_sym(f"dx{name}", sign) if present[i] else None for i, name in enumerate(names)]
                    p = params
                    if p is not None and direction == "delta" and channel != "shared":
                        p = rules.ParamScales(p.sigma, None, p.grown)      # parameters are live in "shared" only
                    ctx = _SymCtx(rules.noise_assumptions(a, rules.Channel(channel))
                                  if channel in rules.NOISE_CHANNELS else a, channel)
                    inputs = xs + [d for d in dxs if d is not None] + [g, _sym("factor")]
                    inputs += [v for v in (p.sigma, p.mu, p.grown) if v is not None] if p is not None else []
                    with _instrument() as rec:
                        try:
                            if direction == "forward":
                                out = [("", t) for t in rules.forward(op, xs, p, ctx)]
                            elif direction == "delta":
                                out = [("", t) for t in rules.delta(op, xs, dxs, p, ctx)]
                                out += [(f"emit {c}: ", t) for c, t in ctx.emitted]
                            elif direction == "backward":
                                out = [(f"in{name}: ", t) for name, t in
                                       zip(names, rules.backward(op, xs, g, p, _sym("factor"), a), strict=True)]
                            else:
                                out = [("", rules.param_activation(op, xs, a, _sym("factor")))]
                        except (NotImplementedError, ValueError):    # a configuration the rule refuses
                            continue
                        for slot, t in out:
                            for source, idx, term in _attribute(t, inputs, rec):
                                role = slot + _role(term, {f"dx{name}": sign for name in names}, rec)
                                if op.kind == "act":
                                    role = f"{op.attrs['fn']}: {role}"
                                keys.setdefault((op.kind, direction, source, idx, role), op.output.name)
    return keys


def _structural() -> Graph:
    """Ops the reference models do not use: conv, sigmoid, tanh, identity, concat, expand, a zero-initialised matrix, a
    fixed multiplier, offset, a broadcast gain, sin."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    kv, grp, kernel = g.dim("kv", width=1), g.dim("grp"), g.dim("kernel")
    x = g.input("x", d_in)
    h1 = g.act(g.conv(x, n, kernel, "C1"), "tanh", "t1")
    h2 = g.act(g.linear(x, n, "W2"), "sigmoid", "s2")
    cat = g.concat([h1, h2], (g.dim("cat", width=1),), "cat")
    rep = g.expand(g.linear(cat, kv, "Wk"), (kv, grp), "rep")
    flat = g.reshape(rep, (g.dim("flat", width=1),), "flat")
    z = g.scale(g.linear(flat, n, "Wz", zero_init=True), Mono.of(width="-1/2"), "z")
    gate = g.offset(g.act(g.linear(cat, n, "Wg"), "silu", "sg"), "gate")
    y = g.act(g.gain(g.mul(z, gate, "zg"), "gain", (n,)), "sin", "sn")
    g.loss(g.linear(g.act(g.add(y, h1, "sum"), "identity", "id"), d_out, "Wout"))
    return g


def _l2_gained() -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in")), d, "W"), "l2", kind="l2")
    g.loss(g.linear(h, g.dim("out"), "Wout"))
    return g


GRAPHS = [lambda: M.mlp(2), lambda: M.mlp(3, "tanh", biases=False), lambda: M.mlp(2, zero_bias=False),
          lambda: M.mlp(2, "gelu_tanh"),
          lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True),
          lambda: M.deep_transformer(), lambda: M.deep_transformer(stream="normalized", logit_scale=True),
          lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
          lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1)),
          lambda: M.attention_block(), lambda: M.attention_block("scaled"), lambda: M.attention_block("norm", unit=True),
          lambda: _attention_graph(self_contract=True), M.hdit_graph, _structural, _l2_gained,
          # dropout: the noise source (per coordinate / per example) and its neighbours in a stack
          lambda: M.dropout_mlp(), lambda: M.dropout_mlp(per="example"), lambda: M.dropout_stack(1),
          lambda: M.dropout_attention(),
          # positive-epsilon Sinkhorn mixing (the conformance cases use eps = 0)
          lambda: hyper_residual_graph(eps=1e-6)]
# every primitive's conformance graph (`Primitive.conformance_case`): a new primitive's terms are instrumented
GRAPHS.append(lambda: moe_block("sigmoid", normalize=False))     # unnormalised route weights
GRAPHS += [pretrained_mlp, pretrained_deep, pretrained_ngpt]                # frozen trained weights
GRAPHS.append(lambda: pretrained(score_bias_graph(), {"embed"}))          # a pretrained score bias
GRAPHS += [case.graph for case in primitives.conformance_cases().values()]
# ----- the builders' configuration space -------------------------------------------------------------------------
#
# Every builder of every primitive (`Primitive.builders`), at its first call in the first graph that calls it (its
# conformance graph, then GRAPHS), as built and with each optional argument its signature declares varied: a bool
# flipped, a present `Tensor | None` slot left out, a tensor slot given an earlier slot's distinct same-shaped tensor
# (k is q). Its output is also read through a norm and a readout (a second loss): the norm divides by the op's forward
# scale, so derivation reads the attainment of every forward term (`solve.forward_upper_only`) and refuses an
# unclassified one. Beside them, what no signature spells: every registered activation (`fn`) and the delta rule's
# decay shapes (per head or per channel, a bounded gate or a plain linear map) with every slot and aliasing choice.

class _Alias(NamedTuple):
    slot: str          # the argument whose tensor this one takes


class _Derived(NamedTuple):
    make: Callable     # the argument's value from the call's bound arguments (the graph first)


# what a Literal value's companion arguments must be for the builder to accept it
COMPANIONS = {
    # reduce one dim of a two-dim map (the other is retained), so the output is not a scalar
    ("feature_reduce", "keepdim", False): {
        "x": _Derived(lambda a: a["graph"].linear(a["x"], (a["graph"].dim("kept"), a["over"]), "W_kept")),
        "out": _Derived(lambda a: (a["graph"].dims["kept"],)), "axes": (3,)},
    ("norm", "clamp", True): {"kind": "l2"},
    ("pool", "overlap", True): {"out": _Derived(lambda a: a["values"].dims)},
    ("concat", "along", "positions"): {"dims": _Derived(lambda a: a["xs"][0].dims)},
    ("keymask", "mode", "window"): {"selector": None, "block": None, "count": 4},
    ("keymask", "mode", "blocks"): {"selector": None, "count": None, "block": _Derived(lambda a: a["graph"].dim("variant_block"))},
    ("keymask", "mode", "topk"): {"selector": _Derived(lambda a: a["scores"]), "block": None, "count": 4},
}


def _annotation(builder: str, name: str) -> tuple:
    """The parts of a builder argument's annotation (the members of a union)."""
    hint = typing.get_type_hints(getattr(Graph, builder)).get(name, object)
    return typing.get_args(hint) if typing.get_origin(hint) in (typing.Union, types.UnionType) else (hint,)


@contextmanager
def _patched(builder: str, call):
    """``Graph.<builder>`` replaced by ``call(original, bound arguments)``."""
    original = getattr(Graph, builder)
    signature = inspect.signature(original)

    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return call(original, bound)
    with mock.patch.object(Graph, builder, wrapper):
        yield


def _first_call(make, builder: str) -> dict | None:
    """The bound arguments of ``make``'s first call of ``builder`` (None: it makes none)."""
    calls = []

    def call(original, bound):
        calls.append(dict(bound.arguments))
        return original(*bound.args, **bound.kwargs)
    with _patched(builder, call):
        make()
    return calls[0] if calls else None


def _variants(builder: str, args: dict) -> dict[str, dict]:
    """label -> argument overrides: as built, each bool flipped, each `Literal` argument over its declared values, each
    present optional tensor left out, each tensor slot given an earlier slot's distinct same-shaped tensor."""
    out, tensors = {"as built": {}}, []
    for name, value in args.items():
        parts = _annotation(builder, name)
        if bool in parts:
            out |= {f"{name}={flag}": {name: flag} | COMPANIONS.get((builder, name, flag), {})
                    for flag in (True, False) if flag is not value}
        for part in parts:
            if typing.get_origin(part) is typing.Literal:
                out |= {f"{name}={v}": {name: v} | COMPANIONS.get((builder, name, v), {})
                        for v in typing.get_args(part) if v != value}
        if Tensor in parts and isinstance(value, Tensor):
            if type(None) in parts:
                out[f"{name}=None"] = {name: None}
            tensors.append((name, value))
    for i, (a, x) in enumerate(tensors):
        out |= {f"{b} is {a}": {b: _Alias(a)} for b, y in tensors[i + 1:] if y is not x and y.dims == x.dims}
    return out


def _with_divisor(make, builder: str, overrides: dict) -> Graph:
    """``make()`` with ``builder``'s first call given ``overrides`` and its output also read through a norm and a
    readout; a tensor the overrides leave unread feeds a loss of its own (no dead branch)."""
    replaced = []

    def call(original, bound):
        if replaced:
            return original(*bound.args, **bound.kwargs)
        replaced.append([bound.arguments[name] for name in overrides if isinstance(bound.arguments[name], Tensor)])
        arguments = dict(bound.arguments)
        bound.arguments.update({name: arguments[v.slot] if isinstance(v, _Alias) else v.make(arguments)
                                if isinstance(v, _Derived) else v for name, v in overrides.items()})
        out = original(*bound.args, **bound.kwargs)
        g = next(iter(bound.arguments.values()))
        g.loss(g.linear(g.norm(out, "divisor"), g.dim("divisor_out"), "W_divisor"))
        return out

    with _patched(builder, call):
        graph = make()
    read = {id(t) for op in graph.ops for t in op.inputs} | {id(t) for t in graph.loss_inputs}
    for t in replaced[0]:
        if id(t) not in read:
            graph.loss(t)
    return graph


def _divided(build) -> Graph:
    """``build(g, h)``'s output, h a width-sized linear map of the input, read through a norm and a readout."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    y = build(g, h)
    g.loss(g.linear(g.norm(g.reshape(y, (g.dim("flat", width=1),), "flat"), "divisor"), g.dim("out"), "W_out"))
    return g


def _act(fn: str) -> Graph:
    return _divided(lambda g, h: g.act(h, fn, "act"))


def _delta_rule(beta: bool, decay: str, shared: bool, erase: bool) -> Graph:
    """beta present or not; the decay absent, per channel or per head, from a bounded gate or a plain linear map; q the
    same tensor as k or not; with or without erasure."""
    def build(g, h):
        heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
        k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
        q = k if shared else g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
        b = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None
        gate = None if decay == "none" else g.linear(h, (heads, dk) if "channel" in decay else (heads,), "W_decay")
        if decay.startswith("bounded"):
            gate = g.act(gate, "bounded_decay", "decay")
        return g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), gate, b, "scan", erase=erase)
    return _divided(build)


def _signature_configurations() -> tuple[dict, frozenset]:
    """(name -> graph maker, the builders no graph calls)."""
    cases = primitives.conformance_cases()
    found, uncalled = {}, set()
    for kind in sorted(primitives.PRIMITIVES):
        makers = ([cases[kind].graph] if kind in cases else []) + GRAPHS
        for builder in primitives.PRIMITIVES[kind].builders:
            make, args = next(((m, a) for m in makers if (a := _first_call(m, builder)) is not None), (None, None))
            if make is None:
                uncalled.add(f"{kind}.{builder}")
                continue
            found |= {f"{kind}.{builder}[{label}]": partial(_with_divisor, make, builder, overrides)
                      for label, overrides in _variants(builder, args).items()}
    return found, frozenset(uncalled)


SIGNATURE_CONFIGURATIONS, UNCALLED_BUILDERS = _signature_configurations()
CONFIGURATIONS = (
    SIGNATURE_CONFIGURATIONS
    | {f"act-{fn}": partial(_act, fn) for fn in ACTIVATIONS}
    | {f"delta_rule-beta{beta}-{decay}-shared{shared}-erase{erase}": partial(_delta_rule, beta, decay, shared, erase)
       for beta in (True, False) for decay in ("none", "bounded_channel", "bounded_head", "linear_channel")
       for shared in (False, True) for erase in (True, False)})
# configurations refused for a reason their builder or the derivation gives (not an attainment-table gap)
REFUSED = {
    "zero.zero[as built]": "identically zero at every step",          # a norm of an exact zero: an exact saddle
}


def test_every_builder_is_called_by_some_graph():
    """A builder no graph calls has no configuration: grouped_conv (its grouped weights are covered by grouped)."""
    assert UNCALLED_BUILDERS == {"grouped.grouped_conv"}


def _literal_members() -> list[tuple[str, str]]:
    """(configuration prefix, variant label, whether it is the as-built value) for every `Literal` member each builder argument can take."""
    cases = primitives.conformance_cases()
    found = []
    for kind in sorted(primitives.PRIMITIVES):
        makers = ([cases[kind].graph] if kind in cases else []) + GRAPHS
        for builder in primitives.PRIMITIVES[kind].builders:
            args = next((a for m in makers if (a := _first_call(m, builder)) is not None), None)
            for name, value in (args or {}).items():
                for part in _annotation(builder, name):
                    if typing.get_origin(part) is typing.Literal:
                        found += [(f"{kind}.{builder}", f"{name}={v}", v == value) for v in typing.get_args(part)]
    return found


@pytest.mark.parametrize("prefix,label,as_built", _literal_members())
def test_every_literal_member_of_a_builder_argument_builds(prefix, label, as_built):
    """A new `Literal` value needing a companion argument (`COMPANIONS`) fails here instead of going untested."""
    if as_built:
        assert f"{prefix}[as built]" in CONFIGURATIONS
        return
    CONFIGURATIONS[f"{prefix}[{label}]"]()


@pytest.mark.parametrize("name", sorted(CONFIGURATIONS))
def test_every_configuration_with_a_downstream_divisor_derives(name):
    """No builder configuration is refused for an unclassified forward term (fuzz A4: hardswish / relu6 /
    hardsigmoid, a delta rule without beta or with q = k, a zero-init shortconv); the refused ones give their derived
    reason. A divisor whose terms the table attains is not stated as read attained (`attained divisors`)."""
    if name in REFUSED:
        with pytest.raises(DegenerateInit, match=REFUSED[name]):
            derive_for(CONFIGURATIONS[name](), ADAM)
        return
    d = derive_for(CONFIGURATIONS[name](), ADAM)
    stated = {s.name for s in d.stated}
    if name.startswith("act-"):
        # stated exactly where the activation's forward rows are upper bounds only (gelu_tanh: no claim)
        fn = name[len("act-"):]
        rows = {how for key, (how, _) in attainment.attains_table().items()
                if key[:2] == ("act", "forward") and key[4].split(":")[0] == fn}
        assert ("attained divisors" in stated) == (rows == {"upper_only"}), (fn, rows)
    if name.startswith("delta_rule-"):
        assert "attained divisors" in stated           # the unrolled read is an upper bound (CONTRACTED, SCORES)
        uncertified = "linear_channel" in name
        assert any("(`EFFECTIVE_MEMORY`) is not certified" in i for i in d.issues) == uncertified, d.issues
        if uncertified:      # reported, not refused: the decay's own coefficients are still derived
            assert d.params["W_decay"].sigma is not None and d.params["W_decay"].mu is not None


def test_an_aliased_input_reads_as_the_first_inputs_symbol():
    """q is k: the forward term's variables name q (`attainment.symbols`), and the table's role, written for distinct q
    and k, matches only through `attainment.aliases`, and then gives its row's reading."""
    from tensor_engine.exponents import Affine, Var
    op = next(op for op in _delta_rule(True, "none", True, True).ops if op.kind == "delta_rule")
    assert attainment.aliases(op) == (("x_k", "x_q"), ("dx_k", "dx_q"))
    term = sum((Affine.var(Var("F", t.name)) for t in op.inputs), Affine(Mono()))      # q + k + v + beta: 2 q
    symbols = attainment.symbols(term, op)
    assert dict(symbols) == {"x_q": 2, "x_v": 1, "x_beta": 1}
    key = ("delta_rule", "forward", "equicorrelated_sum", 1, "gain+x_beta+x_k+x_q+x_v")
    row = attainment._ForwardRow("delta_rule", symbols, None, attainment.aliases(op))
    assert attainment.role_matches(row, key[4], folded_inputs=False)
    assert not attainment.role_matches(attainment._ForwardRow("delta_rule", symbols, None), key[4], folded_inputs=False)
    assert attainment.attains_table()[key] == ("exact", "")


@pytest.mark.parametrize("fn", sorted(ACTIVATIONS))
def test_symmetric_input_lower_bounds_state_their_reading(fn):
    """The activations whose attained forward row pairs phi(z) with phi(-z) (`positivity.READINGS`) state the symmetric
    input reading; the others do not."""
    from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT
    paired = {key[4].split(":")[0] for key, reading in positivity.READINGS.items() if reading is SYMMETRIC_ACT_INPUT}
    assert paired == {"gelu", "silu", "relu6", "hardswish", "hardsigmoid"}
    assert (SYMMETRIC_ACT_INPUT in derive_for(_act(fn), ADAM).stated) == (fn in paired)


GRAPHS += [make for name, make in CONFIGURATIONS.items() if name not in REFUSED]


@pytest.mark.slow
def test_forward_attainment_classifies_supported_graphs_during_derivation():
    """Every supported primitive and representative shared parameter route is classified fail-closed."""
    from tensor_engine import ADAM, derive_for

    graphs = [case.graph() for case in primitives.conformance_cases().values()]
    graphs += [M.deep_transformer(tied=True), M.deep_transformer(modern=True, tied=True)]
    for graph in graphs:
        derive_for(graph, ADAM)


@pytest.mark.parametrize("optimizer", ["SGD", "ADAM", "MUON"])
@pytest.mark.parametrize("graph", [pretrained_deep, pretrained_ngpt])     # their norms divide by grown terms
def test_forward_attainment_classifies_pretrained_grown_terms(graph, optimizer, monkeypatch):
    """A frozen trained weight's grown part acts through its update rule, whose claims (also read by `Claim.coef`)
    classify the term as an upper bound (a training statement); derivation used to fail with an unclassified
    passthrough term."""
    import tensor_engine
    from tensor_engine import solve
    from tensor_engine.claims.attainment import symbols
    seen = []
    classify = solve.forward_upper_only

    def recorded(op, term, role_term, records, table, structure):
        upper = classify(op, term, role_term, records, table, structure)
        if any(name == "grown" for name, _ in symbols(role_term, op)):
            seen.append((op.output.name, upper))
        return upper
    monkeypatch.setattr(solve, "forward_upper_only", recorded)
    tensor_engine.derive_for(graph(), getattr(tensor_engine, optimizer))
    assert seen and all(upper for _, upper in seen), seen


def op_signature(op) -> tuple:
    """Everything the rules can see of an op but its names: kind, wiring (which inputs are the same tensor), parameter
    flags, sizes and attributes. Ops with equal signatures return the same keys (checked on the whole GRAPHS set:
    `rule_keys` of every op and of one op per signature give equal dicts), so the fixture runs one of each."""
    p = op.param
    return (op.kind, len(op.inputs), tuple(min(i for i, y in enumerate(op.inputs) if y is x) for x in op.inputs),
            None if p is None else (p.zero_init, p.trainable, repr(p.pretrained), p.is_matrix, bool(p.group_dims)),
            str(op.output.size), tuple(str(x.size) for x in op.inputs), repr(sorted(op.attrs.items())))


def distinct_ops(ops) -> list:
    """The first (op, graph) pair of each op signature, in order."""
    first = {}
    for op, graph in ops:
        first.setdefault(op_signature(op), (op, graph))
    return list(first.values())


@pytest.fixture(scope="module")
def returned():
    return rule_keys(distinct_ops((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops))


def test_every_returned_term_is_attributed(returned):
    bad = sorted(k for k in returned if k[2] == "UNATTRIBUTED")
    assert not bad, f"terms the instrumentation cannot attribute (extend it): {bad}"


def test_attains_covers_every_returned_term(returned):
    missing = sorted(k for k in returned if k not in ATTAINS)
    assert not missing, f"terms the rules return without an ATTAINS entry: {missing}"


def test_attains_has_no_stale_entries(returned):
    stale = sorted(k for k in ATTAINS if k not in returned)
    assert not stale, f"ATTAINS entries no rule returns: {stale}"


def test_concat_slice_terms_are_attributed_to_their_own_input(returned):
    """Input i's gradient is g or g + x_i - x_j: the recorded maxes of two inputs never lend each other their terms
    (`Mono.max` results are cached, shared objects: attribution must not go by their identity)."""
    own = {"in0: g", "in0: g+x0-x1", "in1: g", "in1: g-x0+x1"}      # roles list the symbols in name order
    bad = sorted(k for k in returned if k[:2] == ("concat", "backward") and k[4] not in own)
    assert not bad, bad


def test_roles_separate_the_uses_of_one_claim_term(returned):
    """The instrumentation records passthrough terms and tells apart the roles one claim term plays."""
    linear = {k[4] for k in returned if k[:4] == ("linear", "delta", "aligned_update_action", 0)}
    assert {"factor+gain+mu+x0", "dx0+factor+gain+grown"} <= linear
    residual = {k[4] for k in returned if k[:4] == ("residual", "delta", "equicorrelated_sum", 0)}
    assert "dx1+factor+gain" in residual and any("mu" in r for r in residual)
    for key in [("stream", "forward", "passthrough", 0, "x0"), ("norm", "delta", "passthrough", 0, "mu"),
                ("residual", "delta", "passthrough", 0, "dx0"), ("lerp", "backward", "passthrough", 0, "in0: g"),
                ("linear", "param_activation", "passthrough", 0, "factor+x0")]:
        assert key in returned, key
    # the residual depth requirement and its dropped term are not output terms
    assert not any(k[2] == "residual_depth_bound" or k[:4] == ("residual", "forward", "residual_forward", 1)
                   for k in returned)


def _rule_kinds(direction: str) -> set[str]:
    """Op kinds a rule function dispatches on: the registered primitives (`primitives.KINDS`). Only parameterised
    kinds have a param_activation rule (`primitives.PARAM_KINDS`)."""
    return set(primitives.PARAM_KINDS if direction == "param_activation" else primitives.KINDS)


@pytest.mark.parametrize("direction", ["forward", "delta", "backward", "param_activation"])
def test_attains_has_every_op_kind(direction, returned):
    kinds = _rule_kinds(direction)
    assert kinds, direction
    # a kind on the instrumented graphs whose rule returns no term in this direction (a stop-gradient's backward) has
    # nothing to classify
    kinds -= {k[0] for k in returned} - {k[0] for k in returned if k[1] == direction}
    classified = {k[0] for k in ATTAINS if k[1] == direction}
    assert kinds <= classified, f"{direction}: op kinds without an ATTAINS entry: {sorted(kinds - classified)}"


@pytest.fixture(scope="module")
def stated_by_kind():
    """Per op kind, the names of what its primitive states for its ops on the instrumented graphs."""
    found: dict[str, set[str]] = {}
    for graph in (make() for make in GRAPHS):
        for op in graph.ops:
            found.setdefault(op.kind, set()).update(s.name for s in primitives.of(op).stated(op))
    return found


@pytest.mark.parametrize("key", sorted(ATTAINS), ids=lambda k: "/".join(map(str, k)))
def test_attains_entry_is_well_formed(key, stated_by_kind):
    kind, direction, source, term, role = key
    assert direction in DIRECTIONS and role
    if source == "passthrough":
        assert term == 0
    else:
        assert source in CLAIMS, f"unknown source claim {source}"
        assert 0 <= term < len(CLAIMS[source].terms), f"{source} has no term {term}"
    how, detail = attains(*key)
    assert how in ATTAIN_KINDS
    if how == "exact":       # exact, or exact given an assumption the entry's primitive states
        given = detail[len("given "):] if detail.startswith("given ") else None
        assert detail == "" or given in stated_by_kind.get(kind, set()), detail
    elif how == "lower":
        assert detail in CLAIMS, f"lower bound by unknown claim {detail}"
        lower = CLAIMS[detail]
        # the lower-bound claim reads exactly this term: either it is a positivity claim sharing the term, or the
        # upper claim itself also states the lower bound (gain_forward, concat_forward, act_bounded_forward, ...)
        if source in CLAIMS and detail != source:
            assert CLAIMS[source].terms[term] in lower.terms or not lower.terms, (key, detail)
    else:
        assert len(detail) > 10, f"upper_only needs a reason: {key}"
        assert "part ii" not in detail


def test_attains_counts_add_up():
    counts = positivity.attains_counts()
    assert sum(counts.values()) == len(ATTAINS)
    assert counts["exact"] > 0 and counts["lower"] > 0 and counts["upper_only"] > 0


def test_known_cancellation_cases_are_upper_only():
    """The cancellation / degenerate cases of the plan are recorded honestly."""
    for key in [("add", "delta", "add_bound", 0, "dx0"), ("lerp", "forward", "lerp_forward", 2, "sigma+x0"),
                ("lerp", "delta", "lerp_delta", 0, "dx0"), ("lerp", "delta", "lerp_delta", 1, "dx1+sigma"),
                ("lerp", "backward", "lerp_backward", 0, "in0: g+sigma"),
                ("lerp", "backward", "lerp_backward", 0, "in1: g+sigma"), ("lerp", "backward", "passthrough", 0, "in0: g"),
                ("softmax", "backward", "softmax_derivative", 0, "in0: g"),
                ("residual", "delta", "equicorrelated_sum", 0, "dx1+factor+gain")]:
        assert attains(*key)[0] == "upper_only", key
    assert attains("act", "forward", "act_bounded_forward", 0, "tanh: x0") == ("lower", "act_tanh_lower")
    assert attains("act", "forward", "act_bounded_forward", 0, "silu: x0") == ("lower", "act_silu_lower")
    for fn in ("relu", "tanh", "sigmoid", "silu"):
        assert attains("act", "backward", "act_backward", 0, f"{fn}: in0: g") == ("lower", "act_backward_lower")
    # exact GELU (Lean computes erf; Proofs/Gelu): attained at every input scale, forward and backward
    assert attains("act", "forward", "act_bounded_forward", 0, "gelu: x0") == ("lower", "act_gelu_lower")
    assert attains("act", "backward", "act_backward", 0, "gelu: in0: g") == ("lower", "act_gelu_backward_lower")
    # norm backward: attained at init only; the at-init claim states it (training: radial cancellation)
    assert attains("norm", "backward", "rms_norm_backward", 0, "in0: g-x0") == ("lower", "rms_norm_backward_lower_init")


# ----- numeric spot checks of the lower bounds --------------------------------------------------------------------

def test_softmax_sum_sq_is_at_least_one_over_k():
    torch.manual_seed(0)
    for T in (1, 2, 5, 17):
        for scale in (0.0, 1.0, 30.0):
            s = torch.randn(T, T, dtype=torch.float64) * scale
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
            p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
            K = torch.arange(1, T + 1, dtype=torch.float64)
            assert torch.all((p ** 2).sum(-1) >= 1 / K - 1e-12)


def test_norm_backward_at_init_loses_only_the_radial_share():
    """E ms(rmsnorm vjp) for a fixed x and Gaussian u: exactly (1 - r (2 - r) / n) s^2 / (ms + eps)."""
    torch.manual_seed(1)
    n, eps, s = 8, 0.3, 1.5
    x = torch.randn(n, dtype=torch.float64)
    ms = (x ** 2).mean()
    u = torch.randn(200_000, n, dtype=torch.float64) * s
    xs = x.clone().requires_grad_(True)
    r_ = torch.sqrt(ms + eps)
    t = (u @ x)
    dx = u / r_ - x * t[:, None] / (n * r_ ** 3)
    got = (dx ** 2).mean()
    r = ms / (ms + eps)
    want = (1 - r * (2 - r) / n) * s ** 2 / (ms + eps)
    assert abs(got - want) / want < 0.01
    assert want >= (1 - 1 / n) * s ** 2 / (ms + eps)
    # the closed form is the autograd vjp of rmsnorm
    y = xs * torch.rsqrt((xs ** 2).mean() + eps)
    (g,) = torch.autograd.grad(y, xs, u[0])
    assert torch.allclose(g, dx[0])


def test_softmax_backward_at_init():
    """Constant scores, v with iid entries: E sum_k dS_k^2 = q s^2 / (q + 1)^2."""
    torch.manual_seed(2)
    K, s = 6, 2.0
    v = torch.randn(400_000, K, dtype=torch.float64) * s
    dS = (v - v.mean(-1, keepdim=True)) / K
    got = (dS ** 2).sum(-1).mean()
    want = (K - 1) * s ** 2 / K ** 2
    assert abs(got - want) / want < 0.01


def test_glu_fourth_moment_exceeds_product():
    """x = W1 u, y = W2 u with |u| random: E[(xy)^2] = E[|u|^4] >= E[x^2] E[y^2] (Jensen), strictly here."""
    torch.manual_seed(3)
    d, samples = 4, 400_000
    u = torch.randn(samples, d, dtype=torch.float64) * torch.rand(samples, 1, dtype=torch.float64) * 2
    w1, w2 = torch.randn(samples, d, dtype=torch.float64), torch.randn(samples, d, dtype=torch.float64)
    x, y = (w1 * u).sum(-1), (w2 * u).sum(-1)
    lhs, rhs = ((x * y) ** 2).mean(), (x ** 2).mean() * (y ** 2).mean()
    norm4 = ((u ** 2).sum(-1) ** 2).mean()
    assert abs(lhs - norm4) / norm4 < 0.03
    assert lhs > rhs


def test_gaussian_layer_kurtosis_is_three():
    torch.manual_seed(4)
    a = torch.randn(10, dtype=torch.float64)
    y = torch.randn(1_000_000, 10, dtype=torch.float64) @ a
    kappa = (y ** 4).mean() / (y ** 2).mean() ** 2
    assert abs(float(kappa) - float(positivity.GAUSSIAN_LAYER_KURTOSIS.value("kurtosis"))) < 0.05


def test_strict_dominance_constant():
    """4 ms(y) <= ms(x) gives ms(x + y) >= ms(x) / 4, attained at y = -x / 2 (the bound is tight)."""
    x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    y = -x / 2
    assert 4 * (y ** 2).mean() <= (x ** 2).mean()
    assert ((x + y) ** 2).mean() == pytest.approx((x ** 2).mean() / 4)


# ----- the normalised residual's structural side conditions ---------------------------------------------------------

NORMALIZED_KEY = ("residual", "forward", "normalized_residual_forward", 0, "1")
ALL_MET = frozenset({"orthogonal inputs", "constant step", "renormalised inputs"})


def _normalized_stream(*branches, start_norm=True, zero_embed=False):
    """nGPT blocks on a stream started by embed (normalised or not): one residual per ``branch(g, h, d, name)``."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed", zero_init=zero_embed)
    h = g.stream(g.norm(x, "n0", gain=False) if start_norm else x, "stream", depth=Mono.of(depth=1))
    for k, branch in enumerate(branches, 1):
        h = g.residual(h, branch(g, h, d, f"W{k}"), f"res{k}", normalized=f"step{k}")
    g.loss(g.linear(h, vocab, "unembed"))
    return g


def _normed(fn):
    """A branch norm(fn(W h)): odd in W exactly when fn is odd."""
    return lambda g, h, d, w: g.norm(g.act(g.linear(h, d, w), fn, name=w + "_act"), w + "_norm", gain=False)


def _residual_conditions(g, zero=()):
    init = attainment.InitStructure(g, *zero_at_init(g, zero))
    return {op.output.name: init.met(op) for op in g.ops if op.kind == "residual"}


def test_normalized_residual_lower_matches_the_rule():
    op = next(op for op in M.deep_transformer(stream="normalized").ops if op.kind == "residual")
    assert NORMALIZED_RESIDUAL_FORWARD_LOWER.exponent() == rules.forward(op, [X, X], rules.ParamScales(SIGMA, None),
                                                                         _Ctx())
    assert set(positivity.STRUCTURAL[NORMALIZED_KEY]) == ALL_MET


def test_normalized_residual_side_conditions_follow_the_graph():
    assert _residual_conditions(_normalized_stream(_normed("tanh"))) == {"res1": ALL_MET}
    # an unnormalised Gaussian branch or stream start has no per-draw lower bound by construction
    linear = lambda g, h, d, w: g.linear(h, d, w)       # noqa: E731
    assert _residual_conditions(_normalized_stream(linear)) == {"res1": ALL_MET - {"renormalised inputs"}}
    assert _residual_conditions(_normalized_stream(_normed("tanh"), start_norm=False)) == {
        "res1": ALL_MET - {"renormalised inputs"}}
    # relu is not odd, so W's flip does not negate the branch; the stream then holds an underived update
    assert _residual_conditions(_normalized_stream(_normed("relu"))) == {"res1": frozenset({"constant step"})}
    # a pretrained weight is no sign-symmetric source; a pretrained step is no constant (either fails the stream too)
    for frozen, kept in (("W1", "constant step"), ("step1", "orthogonal inputs")):
        g = _normalized_stream(_normed("tanh"))
        g.freeze(frozen, pretrained=True)
        assert _residual_conditions(g) == {"res1": frozenset({kept})}, frozen
    # an identically zero stream start (zero-init embedding, in the graph or by `derive(init=...)`): norm(0) = 0 has no
    # lower bound, and a zero tensor has every parity, so the flip witnesses nothing
    assert _residual_conditions(_normalized_stream(_normed("tanh"), zero_embed=True)) == {
        "res1": frozenset({"constant step"})}
    assert _residual_conditions(_normalized_stream(_normed("tanh")), zero={"embed"}) == {
        "res1": frozenset({"constant step"})}
    g = M.deep_transformer(stream="normalized", logit_scale=True)
    g.params["embed"].zero_init = True
    assert _residual_conditions(g) == {"res_attn": frozenset({"constant step"}), "res_mlp": frozenset({"constant step"})}
    # an identically zero branch tanh(W1 (Z h)), Z zero-init: W1 still flips its parity, but the branch is 0
    zero_fed = lambda g, h, d, w: _normed("tanh")(g, g.linear(h, d, w + "_z", zero_init=True), d, w)   # noqa: E731
    assert _residual_conditions(_normalized_stream(zero_fed)) == {"res1": frozenset({"constant step"})}


def test_an_underived_update_blocks_the_updates_after_it():
    """res1 (relu branch) is not derived, so res2's stream input (res1's output) has no derived lower bound."""
    g = _normalized_stream(_normed("relu"), _normed("tanh"))
    assert _residual_conditions(g) == {"res1": frozenset({"constant step"}),
                                       "res2": ALL_MET - {"renormalised inputs"}}
    value = attains(*NORMALIZED_KEY)
    init = attainment.InitStructure(g, *zero_at_init(g))
    res2 = next(op for op in g.ops if op.output.name == "res2")
    assert attainment.gated(NORMALIZED_KEY, value, lambda: init.met(res2))[0] == "upper_only"


def test_two_updates_in_one_block_use_their_own_flip_sources():
    """res_mlp's stream already holds this layer's W_o (mixed parity): only W_down witnesses its orthogonality, so
    sharing W_down across depth fails res_mlp, and with it the stream res_attn reads at the next layer."""
    assert _residual_conditions(M.deep_transformer(stream="normalized")) == {"res_attn": ALL_MET, "res_mlp": ALL_MET}
    g = M.deep_transformer(stream="normalized")
    g.tie_depth("W_down")
    assert _residual_conditions(g) == {"res_attn": ALL_MET - {"renormalised inputs"},
                                       "res_mlp": frozenset({"constant step"})}


def test_structural_lower_entry_needs_every_condition():
    value = attains(*NORMALIZED_KEY)
    assert value == ("lower", "normalized_residual_forward_lower")
    assert attainment.gated(NORMALIZED_KEY, value, lambda: ALL_MET) == value
    how, reason = attainment.gated(NORMALIZED_KEY, value, lambda: ALL_MET - {"renormalised inputs"})
    assert how == "upper_only" and "needs renormalised inputs" in reason
    # an entry without structural side conditions never asks for them
    plain = ("residual", "forward", "residual_forward", 0, "x0")
    assert attainment.gated(plain, attains(*plain), lambda: pytest.fail("not needed")) == ("exact", "")


def test_normalized_residual_stack_keeps_its_lower_bound_over_depth():
    """The executed op over 32 layers from Gaussian init (per-layer branch norm(W h), W fresh): every cross-moment
    hypothesis holds at width 1024 and ms stays >= a = 1/2, the claim's depth-uniform bound."""
    torch.manual_seed(0)
    n, eps, a, c = 1024, torch_ops.NORMALIZED_EPS, 0.5, 0.5
    x = torch_ops.normalized_residual(torch.randn(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
                                      torch.zeros(n, dtype=torch.float64))
    for _ in range(32):
        z = torch.randn(n, n, dtype=torch.float64) @ x / n ** 0.5
        b = z / z.pow(2).mean().add(eps).sqrt()
        assert (b ** 2).mean() >= a and 2 * abs(c * (1 - c)) * abs(float((x * b).mean())) <= a / 4
        x = torch_ops.normalized_residual(x, b, torch.full_like(x, c), eps=eps)
        assert float((x ** 2).mean()) >= a


def test_solver_reads_the_normalized_residual_as_attained_only_where_derived():
    """W_down's forward scale is a divisor resting on the stream's unit RMS: attained, with the width-limit reading
    stated, where the residual ops derive their side conditions; "attained divisors" is stated where depth-tied
    weights leave no per-layer source."""
    def stated(**kw):
        graph = M.deep_transformer(stream="normalized", logit_scale=True, **kw)
        return {s.name: s.statement for s in derive_for(graph, ADAM, init_independent_of=("depth",)).stated}
    derived, tied = stated(), stated(tied_depth=True)
    assert "attained divisors" not in derived and "init stream/branch orthogonality" in derived
    assert "forward scales of W_down," in tied["attained divisors"]
    assert "init stream/branch orthogonality" not in tied
