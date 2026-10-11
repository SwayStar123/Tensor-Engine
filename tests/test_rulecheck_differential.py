"""Differential test: the Lean model of the engine's exponent rules (formal/TensorEngine/Rules/Model.lean, evaluated by
the `rulecheck` executable) against `tensor_engine/rules.py`, on every rule call of real derivations.

For each graph x optimizer x assumption set (the behaviour-dump set, plus a structural graph covering expand, concat,
sigmoid, conv and a zero-initialised matrix), the parameterization is solved (the fixed point of `solve.derive`, without
the multi-axis coupling pass), and its exact `Mono` evaluation (`solve.evaluate`) is re-run with `rules.forward`,
`rules.delta` (every channel), `rules.backward` and `rules.param_activation` wrapped: each call's op, inputs, parameter
scales, context (channel, resolved multiplier, exact input scale, assumptions) becomes a query, and its result, the
`ctx.require_le` checks and the `ctx.emit` terms it made are the expected answer. The helpers `sum_gains`,
`init_gain`, `update_gains`, `propagation_gain`, `_effective_count` and `_prune` are also queried directly on a grid.

Equality is exact: the same list of monomials in the same order (rational exponents), the same checks, the same
emitted terms. All queries go through one executable call. Protocol: formal/TensorEngine/Rules/Protocol.lean.

The whole propagation is compared too (`sweep`, formal/TensorEngine/Rules/Sweep.lean): for every derivation, the
Lean model of `solve._propagate` iterated to the residual streams' fixed point (`evaluate`'s loop) must give every
tensor's forward scale and change per channel, the streams' accumulated changes, the convergence and the number of
sweeps that solve's own run gave (its last `_propagate` call).
The perturbed copies shift every input scale along every axis the call involves (positions, seq, depth_outer, ...).
Every recorded call is also made with its parameter absent (``p=None``): the rules must still agree, by the same result
or by both raising.

Pretrained frozen weights (a random part, a grown part, no update: `Param.pretrained`) are in the graph set
(`tests/models_pretrained.py`): `rules.forward` adds their grown part's change terms, which the Lean model must too.
The rules' own branches are counted while the expected answers are computed (`tests/branch_coverage.py`, `collected`),
so `tests/test_rulecheck.py` can require that every branch of every modelled rule is reached by some query.

What this test cannot see: the model reads the claims' coefficients from a file generated from tensor_engine/claims
(tests/gen_rulecheck_claims.py), so a wrong coefficient inside a claim's own terms is copied into the model and both
sides agree; only the claim's `<claim>_scaling_holds` proof (tests/test_claims.py) catches that. The test checks the
wiring of claims to op inputs, branches, effects and helpers.
"""
from __future__ import annotations

import functools
import importlib
import random
from pathlib import Path
from urllib.parse import quote
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import Assumptions, Graph, Mono, Propagation, claims, provenance, rules, solve
from tensor_engine.assumptions import POSITIONS_RANK
from tensor_engine.calculus import ADAM, MUON, SGD, Chain, Orthogonal, Sphere
from tensor_engine.update_norms import Balanced
from tensor_engine.graph import total_size
from tensor_engine.param_geometry import is_lookup_input
from tests import models as M
from tests.branch_coverage import HAVE_MONITORING, BranchRecorder, window
from tests.models_coverage import dropout_both_kinds, rope_on_fixed_input, shared_qk_attention
from tests.models_pretrained import pretrained_deep, pretrained_mlp, pretrained_ngpt
from tensor_engine.primitives.keymask import conformance_graph as keymask_graph
from tensor_engine.primitives.pool import conformance_graph as pool_graph
from tensor_engine.primitives.stop_gradient import conformance_graph as stop_gradient_graph
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.depth_stack import stack_start, stack_depth
from tensor_engine.primitives.mix import _conformance_graph as mix_graph, _summed as mix_summed
from tensor_engine.primitives.grouped import grouped_block
from tensor_engine.primitives.shortconv import conformance_graph as shortconv_graph
from tensor_engine.primitives.sink_softmax import conformance_graph as sink_softmax_graph
from tests.lean_runner import build_exe, requires_lean, run_exe
from tests.patching import patch_everywhere

pytestmark = requires_lean


def depth_stack_graph() -> Graph:
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.linear(g.input("x", d), d, "W")
    g.loss(g.depth_stack(x, "stack", depth=Mono.of(depth=1)))
    return g


def random_bias_pool_graph() -> Graph:
    """Pool whose positional bias has a random initial part, complementing the zero-init conformance graph."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("hidden", width=1)
    block = g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    pooled = g.pool(h, g.linear(h, d, "W_logits", zero_init=True), block, "pooled", zero_init=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"))
    return g


def random_query_depth_read_graph() -> Graph:
    """A depth read with a random query, complementing AttnRes's zero-initialised queries."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("x", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", zero_init=False))
    return g


def keyed_mix_graph() -> Graph:
    """A mix whose coefficient gradient also sums over broadcast key positions."""
    g = Graph()
    n, keys, d = g.dim("n"), g.dim("keys", positions=1), g.dim("hidden", width=1)
    weights = g.input("weights", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix", keys=keys.size))
    return g


def growing_mix_graph() -> Graph:
    """A mix whose summation dimension has a nonzero exponent."""
    g = Graph()
    n, d = g.dim("terms", heads=1), g.dim("hidden", width=1)
    weights = g.input("weights", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix"))
    return g


def diluted_depth_graph() -> Graph:
    """A depth push with independently growing depth and dilution."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("stack_input", d), "stack", depth=Mono.of(depth=1),
                          dilution=Mono.of(positions=1))
    g.loss(g.depth_push(stack, g.input("entry", d), "push"))
    return g


def partial_depth_read_graph() -> Graph:
    """A two-input depth read, used to isolate its stack and partial contributions."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("stack_input", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", partial=g.input("partial", d), zero_init=False,
                        positions=Mono.of(positions=Fraction(2, 3))))
    return g


def structural() -> Graph:
    """Ops the reference models do not use: conv, sigmoid, concat, expand (grouped-query style), a zero-initialised
    matrix, a fixed multiplier, offset and a broadcast gain, all feeding the loss."""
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
    y = g.gain(g.mul(z, gate, "zg"), "gain", (n,))
    g.loss(g.linear(g.add(y, h1, "sum"), d_out, "Wout"))
    return g


def grouped_routed_graph(*, zero_init: bool = False) -> Graph:
    """A routed broadcast group with independently growing member and support sizes."""
    g = Graph()
    inp, members = g.dim("in", width=1), g.dim("members", groups=1)
    active, out = g.dim("active", experts=1), g.dim("out", width=1)
    y = g.grouped(g.input("x", inp, encoding="dense"), members, out, "W_group", zero_init=zero_init)
    y.producer.attrs.update(support_over=members, support=active.size)
    g.loss(g.linear(g.reshape(y, (g.dim("flat", width=1, groups=1),), "flat"), g.dim("classes"), "W_out"))
    return g


def growing_shortconv_graph(*, zero_init: bool = False) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    y = g.shortconv(g.input("x", d), g.dim("kernel", kernel=1), "conv", zero_init=zero_init)
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def growing_sink_softmax_graph(*, zero_init: bool = False) -> Graph:
    g = Graph()
    heads = g.dim("heads", width=1)
    probs = g.sink_softmax(g.input("scores", heads), "probs", keys=Mono.of(keys=1), zero_init=zero_init)
    g.loss(g.linear(probs, g.dim("out"), "W_out"))
    return g


GRAPHS = {
    "frontier_depth_stack": depth_stack_graph,
    "frontier_stop_gradient": stop_gradient_graph,
    "frontier_keymask": keymask_graph,
    "frontier_pool": pool_graph,
    "frontier_pool_random_bias": random_bias_pool_graph,
    "frontier_attnres": attnres_graph,
    "frontier_depth_read_random": random_query_depth_read_graph,
    "frontier_mix": mix_graph,
    "frontier_mix_keyed": keyed_mix_graph,
    "frontier_grouped": grouped_block,
    "frontier_grouped_routed": grouped_routed_graph,
    "frontier_grouped_routed_zero": lambda: grouped_routed_graph(zero_init=True),
    "frontier_shortconv": shortconv_graph,
    "frontier_shortconv_growing": growing_shortconv_graph,
    "frontier_shortconv_growing_zero": lambda: growing_shortconv_graph(zero_init=True),
    "frontier_sink_softmax": sink_softmax_graph,
    "frontier_sink_softmax_growing_random": growing_sink_softmax_graph,
    "mlp2_relu": lambda: M.mlp(2),
    "mlp3_tanh_nobias": lambda: M.mlp(3, "tanh", biases=False),
    "mlp2_unitbias": lambda: M.mlp(2, zero_bias=False),
    "transformer": lambda: M.transformer(),
    "transformer_heads_qk_glu": lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True),
    "deep": lambda: M.deep_transformer(),
    "deep_alpha_half": lambda: M.deep_transformer(branch_scale=Mono.of(depth="-1/2")),
    "deep_modern_tied_pos": lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1),
                                                       depth_dilution=Mono.of(positions=1)),
    "deep_normalized_logit": lambda: M.deep_transformer(stream="normalized", logit_scale=True),
    "deep_biases_posembed": lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
    # depth-tied blocks (the `dt` assumption: coherent forward bound, delta and tied gradient) and the sum over expand copies
    # (the `cc` assumption: common part present / absent)
    "deep_tied": lambda: M.deep_transformer(tied_depth=True),
    "deep_tied_modern": lambda: M.deep_transformer(modern=True, tied_depth=True),
    "copy_sum_trainable": lambda: M.copy_sum(),
    "copy_sum_frozen": lambda: M.copy_sum(trainable=False),
    "attn_plain": lambda: M.attention_block(),
    "attn_scaled": lambda: M.attention_block("scaled"),
    "attn_norm_unit": lambda: M.attention_block("norm", unit=True),
    "hdit": lambda: M.hdit_graph(),
    "structural": structural,
    # two readouts of one hidden state (the share of each is what the derivation sets; `init_grads` and `weak_shares` below
    # set the rule-level shares directly). The stop-gradient variant is not in the rule model.
    "two_heads": lambda: M.two_heads(),
    # one-hot / position-index inputs over dims that grow with width (column lookups: fan-in 1 whatever the dim's size),
    # a zero-initialised position table, and a lookup matrix that a tied readout also uses densely
    "lookup_growing": lambda: M.lookup_mlp(positions=True),
    "lookup_tied": lambda: M.lookup_mlp(tied=True),
    # dropout (a noise source: the noise channels' calls are recorded too)
    "dropout_mlp": lambda: M.dropout_mlp(),
    "dropout_mlp_example": lambda: M.dropout_mlp(per="example"),
    "dropout_mlp_derived": lambda: M.dropout_mlp(ratio=None),
    "dropout_stack": lambda: M.dropout_stack(1),
    "dropout_stack_example_half": lambda: M.dropout_stack(Fraction(1, 2), per="example"),
    "dropout_stack_derived": lambda: M.dropout_stack(1, ratio=None),
    # pretrained frozen weights (a random part and a grown part, no update): rules.forward adds the grown part's action
    "pretrained_mlp": pretrained_mlp,
    "pretrained_deep": pretrained_deep,
    "pretrained_ngpt": pretrained_ngpt,
    # branches the architectures above never reach (the coverage gate in tests/test_rulecheck.py asks for each): the
    # identity and sin activations (output ~ input), weight sharing making the scores coherent at init, both kinds of
    # dropout mask in one graph, an op whose input never changes
    "mlp2_identity": lambda: M.mlp(2, "identity"),
    "mlp2_sin": lambda: M.mlp(2, "sin"),
    "shared_qk_attention": shared_qk_attention,
    "dropout_both_kinds": dropout_both_kinds,
    "rope_fixed_input": rope_on_fixed_input,
}
OPTS = {"sgd": SGD, "adam": ADAM, "muon": MUON, "hyperp": Sphere(MUON, edge=ADAM, exclude_input=True),
        "ngpt": Sphere(ADAM, per="row", step="raw"),
        # Muon with its update rank capped by the positions per step (update_ranks; FLAT_UPDATE_ACTION's cap term)
        "muon_rank": Chain(Orthogonal(rank=Mono.of(positions=1)), "muon"),
        # a rank cap that follows each use's positions (`POSITIONS_RANK`, a sentinel resolved by the linear rule)
        "balanced": Chain(Balanced())}
ASSUME = {
    "default": Assumptions(),
    "init_grads": Assumptions(gradient_scale="init", propagation=Propagation(default=None)),
    # a vanishing built share on every contraction the graphs have (a readout / head): the coherent term lowered by it
    "weak_shares": Assumptions(propagation=Propagation(tuple((name, Mono.of(width="-1/2", depth="-1/4"))
                                                            for name in ("W_out", "unembed", "Wout", "W_side")))),
    "indep_act_beta_half": Assumptions(activation_alignment="independent", value_independence="1/2"),
    "aligned_depth_indep_update": Assumptions(depth_alignment="aligned", local_depth_alignment="independent"),
}
# also run with every assumption set
FULL = {"deep", "transformer", "attn_plain", "mlp2_relu", "structural", "dropout_mlp", "dropout_stack", "two_heads",
        "lookup_growing", "frontier_pool", "frontier_pool_random_bias", "frontier_attnres", "frontier_mix",
        "frontier_grouped", "frontier_grouped_routed", "frontier_grouped_routed_zero",
        "frontier_shortconv_growing", "frontier_shortconv_growing_zero", "frontier_sink_softmax_growing_random"}
SLOW = {"hdit": ("adam", "hyperp")}       # only these optimizers (the hourglass alone takes ~3 s per derivation)
RANKED = {"deep_modern_tied_pos", "deep", "transformer", "mlp2_relu", "lookup_growing"}     # the graphs run with these:
RANK_OPTS = ("muon_rank", "balanced")


# ----- serialisation (protocol: formal/TensorEngine/Rules/Protocol.lean) -------------------------------------------

def _m(m: Mono) -> str:
    return "1" if not m.powers else ",".join(f"{a}:{p}" for a, p in m.powers)


def _o(m) -> str:
    return "_" if m is None else _m(m)


def _l(ms) -> str:
    return "-" if not ms else ";".join(_o(m) for m in ms)


def _parse_mono(s: str) -> Mono:
    if s == "1":
        return Mono()
    return Mono.from_dict({a: Fraction(p) for a, p in (item.split(":") for item in s.split(","))})


def _parse_opt(s: str):
    return None if s == "_" else _parse_mono(s)


def _name(name: str) -> str:
    """A tensor or parameter name as one protocol token (names are compared, never interpreted)."""
    return quote(name, safe="")


def _assumption_fields(a: Assumptions) -> dict:
    ic = "_" if a.init_coherent is None else "|".join(_name(t.name) for t in a.init_coherent) or "-"
    return {"ua": a.update_alignment, "st": "|".join(f"{_name(n)}>{h}" for n, h in a.structures) or "-",
            "pr": "|".join(f"{_name(u)}>{_o(share)}" for u, share in (a.propagation or Propagation()).shares) or "-",
            "prd": _o((a.propagation or Propagation()).default),
            "aa": a.activation_alignment, "gs": a.gradient_scale,
            "da": a.depth_alignment, "lda": a.local_depth_alignment, "pda": rules.prop_depth_alignment(a),
            "vi": a.value_independence,
            # a name's cap is the last entry of the dict; the sentinel `POSITIONS_RANK` goes in its own list
            "ur": "|".join(f"{_name(n)}>{_m(m)}" for n, m in dict(a.update_ranks).items() if m != POSITIONS_RANK) or "-",
            "urp": "|".join(_name(n) for n, m in dict(a.update_ranks).items() if m == POSITIONS_RANK) or "-", "ic": ic,
            "dt": "|".join(_name(n) for n in a.depth_tied or ()) or "-",
            "cc": "_" if a.copy_common is None else "|".join(_name(n) for n in a.copy_common) or "-"}


def _dims(d) -> tuple:
    return d if isinstance(d, tuple) else (d,)       # rope's `over` is one Dim


def _op_fields(op) -> dict:
    p, at = op.param, op.attrs
    f = {"kind": op.kind, "fn": at.get("fn", "-"), "pname": _name(p.name) if p else "_",
         "pin": _m(p.fan_in) if p else "1", "pout": _m(p.fan_out) if p else "1",
         "transpose": "1" if at.get("transpose") else "0", "norm_kind": at.get("norm_kind") or "-",
         "over": _m(total_size(_dims(at["over"]))) if "over" in at else "_",
         "normalized": "1" if at.get("normalized") else "0",
         "same": "1" if len(op.inputs) == 2 and op.inputs[0] is op.inputs[1] else "0",
         "insizes": _l([t.size for t in op.inputs]), "outsize": _m(op.output.size),
         "oname": _name(op.output.name), "per": at.get("per", "-"),
         # a matrix map of a one-hot graph input is a column lookup (claims.LINEAR_LOOKUP): read at fan-in 1
         "selects": "1" if op.kind in {"linear", "grouped"} and is_lookup_input(op.inputs[0]) else "0"}
    for key in ("positions", "action_positions", "backward_action_positions", "keys", "depth", "dilution"):
        f[key] = _o(at[key]) if key in at else "_"
    f["block"] = _m(at["block"].size) if at.get("block") is not None else "_"
    if op.kind == "depth_push":
        start = stack_start(op.inputs[0])
        f["depth"] = _m(start.attrs["depth"])
        f["dilution"] = _o(start.attrs.get("dilution"))
    elif op.kind == "depth_read":
        f["depth"] = _m(stack_depth(op.inputs[0]))
    f["summed"] = _m(mix_summed(op)) if op.kind == "mix" else "_"
    f["kernel"] = _m(at["kernel"].size) if op.kind == "shortconv" else "_"
    f["group"] = _m(p.group) if op.kind == "grouped" else "_"
    f["support"] = _o(at.get("support")) if op.kind == "grouped" else "_"
    f["batched"] = "1" if at.get("batched") else "0"
    if op.kind != "grouped" or at.get("support_over") is None:
        f["routed_group"] = "0"
        f["routed_output"] = "_"
    else:
        over = at["support_over"]
        is_output_route = over in p.out_dims
        f["routed_group"] = "1" if over in p.group_dims else ("0" if at.get("batched") and is_output_route else "2")
        f["routed_output"] = _m(over.size) if at.get("batched") and is_output_route else "_"
    return f


def _param_fields(p) -> dict:
    if p is None:
        return {"p": "0"}
    return {"p": "1", "sigma": _o(p.sigma), "mu": _o(p.mu), "grown": _o(p.grown)}


def _query(fn: str, fields: dict) -> str:
    for k, v in fields.items():
        assert v and " " not in v, (k, v)
    return fn + " " + " ".join(f"{k}={v}" for k, v in fields.items())


class _Context:
    """A standalone rule context: the channel, the resolved multiplier, the exact input scale and the assumptions
    of one call; it records the rule's `require_le` and `emit` calls."""

    def __init__(self, assumptions, channel="shared", factor=None, exact=None):
        self.assumptions, self.channel, self._factor, self._exact = assumptions, channel, factor, exact
        self.requires, self.emits = [], []

    def require_le(self, expr, bound, why):
        self.requires.append((expr, bound))

    def issue(self, message):
        pass

    def emit(self, channel, term):
        self.emits.append((channel, term))

    def exact(self, op, x):
        return self._exact

    def factor(self, op):
        if self._factor is None:
            raise KeyError("factor")
        return self._factor


def _expected(terms, requires=(), emits=()):
    return (tuple(terms), tuple(requires), tuple(emits))


ERROR = "error"
VARIANTS = 2       # perturbed copies of every recorded call


def _shift(m, rng, axes):
    """m times a random monomial over ``axes`` (None stays None): breaks coincidences such as equal operand scales."""
    if m is None:
        return None
    return m + Mono.from_dict({ax: Fraction(rng.randint(-4, 4), rng.choice((1, 2, 4))) for ax in axes})


def _axes(op, *monos) -> list[str]:
    """Every axis the call involves (its inputs' scales, the op's sizes and attrs), plus width and depth."""
    found = {"width", "depth"}
    sizes = [t.size for t in op.inputs] + [op.output.size]
    if op.param is not None:
        sizes += [op.param.fan_in, op.param.fan_out]
    attrs = [v for v in op.attrs.values() if isinstance(v, Mono)]
    for m in [*monos, *sizes, *attrs]:
        if isinstance(m, Mono):
            found |= m.axes
    return sorted(found)


def _call(impl: dict, fn: str, op, xs, dxs, g, p, factor, exact, a, channel):
    """One query line and its expected answer: the rule `fn` of rules.py (``impl[fn]``) called on these inputs."""
    has_factor = "factor" in op.attrs
    fields = {**_op_fields(op), **_assumption_fields(a), "xs": _l(xs)}
    try:
        # the rule runs inside `window()`: the branches taken here are the ones the comparison exercises
        if fn in ("forward", "delta"):
            ctx = _Context(a, channel, factor if has_factor else None, exact)
            fields.update(_param_fields(p), channel=channel, factor=_o(factor if has_factor else None),
                          exact=_o(exact))
            if fn == "forward":
                with window():
                    out = impl["forward"](op, xs, p, ctx)
            else:
                fields.update(dxs=_l(dxs))
                with window():
                    out = impl["delta"](op, xs, dxs, p, ctx)
            expected = _expected(out, ctx.requires, ctx.emits)
        elif fn == "backward":
            fields.update(_param_fields(p), factor=_o(factor), g=_m(g))
            with window():
                expected = _expected(impl["backward"](op, xs, g, p, factor, a))
        else:
            fields.update(factor=_m(factor))
            with window():
                expected = _expected([impl["param_activation"](op, xs, a, factor)])
    except Exception:            # noqa: BLE001  (the Lean model must fail too)
        expected = ERROR
    return _query(fn, fields), expected


def _record(args, queries: dict, variants: int = VARIANTS) -> None:
    """Re-run the evaluation `args` with the four rules wrapped; add each call (and `variants` copies with every input
    scale shifted at random) to ``queries`` (query -> expected answer)."""
    real = {name: getattr(rules, name) for name in ("forward", "delta", "backward", "param_activation")}

    def add(fn, op, xs, dxs=(), g=None, p=None, factor=None, exact=None, a=Assumptions(), channel="shared"):
        q, expected = _call(real, fn, op, xs, dxs, g, p, factor, exact, a, channel)
        assert expected != ERROR, q
        assert queries.setdefault(q, expected) == expected, q
        rng = random.Random(q)
        axes = _axes(op, *xs, *dxs, g, factor, exact, *((p.sigma, p.mu, p.grown) if p is not None else ()))
        for _ in range(variants):
            sh = lambda m: _shift(m, rng, axes)       # noqa: E731
            ps = None if p is None else rules.ParamScales(sh(p.sigma), sh(p.mu), sh(p.grown))
            sxs = [sh(x) for x in xs]
            q, expected = _call(real, fn, op, sxs, [sh(d) for d in dxs], sh(g), ps, sh(factor),
                                sxs[0] if exact is not None else None, a, channel)
            queries.setdefault(q, expected)
        if p is not None:
            # the op's weight absent: the rules must still agree, by the same result or by both raising
            q, expected = _call(real, fn, op, xs, dxs, g, None, factor, exact, a, channel)
            queries.setdefault(q, expected)

    def factor_of(op, ctx):
        return ctx.factor(op) if "factor" in op.attrs else None

    def forward(op, xs, p, ctx):
        # a pretrained weight's grown part is read through the op's delta rule, which a norm gives its input's exact
        # scale (solve's context: the input scale itself)
        add("forward", op, xs, p=p, factor=factor_of(op, ctx), exact=ctx.exact(op, xs[0]), a=ctx.assumptions,
            channel=ctx.channel)
        return real["forward"](op, xs, p, ctx)

    def delta(op, xs, dxs, p, ctx):
        add("delta", op, xs, dxs, p=p, factor=factor_of(op, ctx), exact=ctx.exact(op, xs[0]), a=ctx.assumptions,
            channel=ctx.channel)
        return real["delta"](op, xs, dxs, p, ctx)

    def backward(op, xs, g, p, factor, a):
        add("backward", op, xs, g=g, p=p, factor=factor, a=a)
        return real["backward"](op, xs, g, p, factor, a)

    def param_activation(op, xs, a, factor=Mono()):
        add("param_activation", op, xs, factor=factor, a=a)
        return real["param_activation"](op, xs, a, factor)

    real_terms = solve._delta_terms

    def delta_terms(op, xs, change, live, frozen, ctx):
        out = real_terms(op, xs, change, live, frozen, ctx)
        # replay on a fresh evaluation context (the same multipliers and assumptions)
        replay = solve._EvalContext(ctx.assumptions, ctx.factors)
        expected = real_terms(op, xs, change, live, frozen, replay)
        fields = {**_op_fields(op), **_param_fields(live), **_assumption_fields(ctx.assumptions),
                  "factor": _o(ctx.factor(op)) if "factor" in op.attrs else "_", "exact": _o(ctx.exact(op, xs[0])),
                  "xs": _l(xs)}
        for c, key in (("shared", "dxs_s"), ("local", "dxs_l"), ("prop", "dxs_p")):
            fields[key] = _l([change[t][c] for t in op.inputs])
        terms = (*expected["shared"], None, *expected["local"], None, *expected["prop"])
        q = _query("delta_terms", fields)
        assert queries.setdefault(q, (terms, (), ())) == (terms, (), ()), q
        return out

    wrapped = {"forward": forward, "delta": delta, "backward": backward, "param_activation": param_activation}
    try:
        for name, fn in wrapped.items():
            setattr(rules, name, fn)
        solve._delta_terms = delta_terms
        solve.evaluate(*args)
    finally:
        for name, fn in real.items():
            setattr(rules, name, fn)
        solve._delta_terms = real_terms


def _sweep_query(args) -> tuple[str, tuple]:
    """The `sweep` query of the evaluation `args` and its expected answer: solve's own run of `_propagate` (every
    call recorded; the last one is the result), its convergence and the streams it ends with."""
    graph = args[0]
    if args[2].propagation is None:      # the evaluation derives the shares; pin the ones it ends with, so that one
        derived = solve.evaluate(*args)  # evaluation (not the fixed-point iteration around it) is what the query is of
        args = (graph, args[1], replace(solve.resolve_assumptions(graph, args[2]),
                                        propagation=provenance.derive_propagation(derived)), *args[3:])
    calls = []
    real = solve._propagate

    def spy(g, scales, ctx, streams):
        out = real(g, scales, ctx, streams)
        calls.append((scales, ctx, dict(streams), out))
        return out

    solve._propagate = spy
    try:
        solve.evaluate(*args)
    finally:
        solve._propagate = real
    scales, ctx, streams_in, (fwd, change, updated) = calls[-1]
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    order = inputs + [op.output for op in graph.ops]
    assert len(order) == len(graph.tensors) == len(fwd), "every tensor is a graph input or one op's output"
    index = {t: i for i, t in enumerate(order)}
    encoded = []
    for op in graph.ops:
        name = op.param.name if op.param else None
        fields = {**_op_fields(op), **_param_fields(scales.get(name)), **_assumption_fields(ctx.assumptions),
                  "factor": _o(ctx.factor(op)) if "factor" in op.attrs else "_",
                  "exact": _o(fwd[op.inputs[0]]) if op.inputs else "_",
                  "in": ".".join(str(index[t]) for t in op.inputs) or "-",
                  "stream": _name(graph.stream_of(op.output).name) if op.kind in solve.STREAM_OPS else "_"}
        encoded.append(quote(" ".join(f"{k}={v}" for k, v in fields.items()), safe=""))
    query = _query("sweep", {"n_in": str(len(inputs)), "strict": "0", "cap": str(solve.MAX_STREAM_ITERATIONS),
                             "ops": ",".join(encoded) or "-"})
    converged = updated == streams_in
    final = streams_in if converged else updated
    vals = ";".join("~".join([_m(fwd[t])] + [_o(change[t][c]) for c in solve.CHANNELS]) for t in order) or "-"
    streams = "|".join(f"{_name(k)}>{_o(v)}" for k, v in final.items()) or "-"
    return query, ("sweep", f"ok iters={len(calls)} conv={int(converged)} vals={vals} streams={streams}")


def _final_evaluation(graph: Graph, optimizer, assumptions: Assumptions, init_independent_of: tuple = ()):
    """Arguments of the exact evaluation `derive_for` ends with: `derive_for` itself runs (so the assumptions it
    fills in, structures, update ranks, init coherence, are the real ones), with the multi-axis coupling pass
    skipped (it re-solves the same program after evaluating the same solution); the last evaluation of the graph
    itself is the final one. ``init_independent_of`` is passed to `derive_for`."""
    captured = []
    real, couplings = solve.evaluate, solve._couplings

    def spy(g, scales, assumptions=Assumptions(), factors=None):
        if g is graph:
            captured.append((g, scales, assumptions, factors))
        return real(g, scales, assumptions, factors)

    solve.evaluate, solve._couplings = spy, (lambda *args, **kwargs: ({}, []))
    try:
        solve.derive_for(graph, optimizer, assumptions, init_independent_of)
    finally:
        solve.evaluate, solve._couplings = real, couplings
    return captured[-1]


def _expect(fn, *args) -> tuple | str:
    """The expected answer of a helper call (a list of monomials), or ERROR if rules.py raises."""
    try:
        with window():
            out = fn(*args)
    except Exception:            # noqa: BLE001  (the Lean model must fail too)
        return ERROR
    return _expected(out if isinstance(out, list) else [out])


def _helper_queries(queries: dict) -> None:
    n, L, P = Mono.of(width=1), Mono.of(depth=1), Mono.of(positions=1)
    sizes = [Mono(), n, n * 2, n + L, n * Fraction(1, 2) + P, L - n]
    hows = ["aligned", "independent", "diluted", "1/2", "1/3", "0", "2"]
    for size in sizes:
        for how in hows:
            for dil in (Mono(), P, n + P):
                queries[_query("sum_gains", {"size": _m(size), "how": how, "diluted": _m(dil)})] = \
                    _expect(rules.sum_gains, size, how, dil)
                queries[_query("init_gain", {"size": _m(size)})] = _expect(rules.init_gain, size)
                queries[_query("effective_count", {"size": _m(size), "how": how, "diluted": _m(dil)})] = \
                    _expect(rules._effective_count, size, how, dil)
    for fi in sizes:
        for fo in sizes:
            for how in ["aligned", "independent", "sign", "flat", "1/2", "diluted"]:
                for pos in (Mono(), P):
                    for rank in (None, Mono(), P):
                        fields = {"fi": _m(fi), "fo": _m(fo), "how": how, "positions": _m(pos), "rank": _o(rank)}
                        queries[_query("update_gains", fields)] = _expect(rules.update_gains, fi, fo, how, pos, rank)
            for share in (None, Mono(), n * Fraction(-1, 2), L * -1, n * -2 + L * Fraction(-1, 2), P * -1):
                queries[_query("propagation_gain", {"fi": _m(fi), "fo": _m(fo), "share": _o(share)})] = \
                    _expect(rules.propagation_gain, fi, fo, share)
    term_lists = [[n, n], [n, L], [n + L, n, L], [Mono(), n * -1, n], [n * Fraction(1, 2) + P, n * Fraction(1, 2), n],
                  [L, n, L, n + L, Mono()]]
    for terms in term_lists:
        queries[_query("prune", {"terms": _l(terms)})] = _expect(rules._prune, list(terms))


def _run_lean(queries: list[str]) -> list[str]:
    return run_exe(build_exe("rulecheck"), queries)


def _parse_answer(line: str):
    assert line.startswith("ok "), line
    fields = dict(tok.split("=", 1) for tok in line[3:].split(" "))
    terms = () if fields["terms"] == "-" else tuple(_parse_opt(t) for t in fields["terms"].split(";"))
    requires = () if fields["req"] == "-" else tuple(
        tuple(_parse_mono(x) for x in item.split("<=")) for item in fields["req"].split(";"))
    emits = () if fields["emit"] == "-" else tuple(
        (ch, _parse_mono(m)) for ch, m in (item.split(">") for item in fields["emit"].split(";")))
    return terms, requires, emits


def collect(graphs=None, builtin: bool = True) -> tuple[dict, list[str]]:
    """All queries (query line -> expected answer) and the derivations that failed (skipped). ``graphs``: only these
    names of `GRAPHS` (default all); ``builtin`` False: leave out the graphs defined in Lean and the helper grid."""
    queries: dict = {}
    failed = []
    for gname, make in GRAPHS.items():
        if graphs is not None and gname not in graphs:
            continue
        for aname, a in ASSUME.items():
            if aname != "default" and gname not in FULL:
                continue
            for oname, opt in OPTS.items():
                if oname not in SLOW.get(gname, OPTS) or (oname in RANK_OPTS and gname not in RANKED):
                    continue
                try:
                    args = _final_evaluation(make(), opt, a)
                except (solve.DerivationError, NotImplementedError) as e:
                    failed.append(f"{gname}/{oname}/{aname}: {type(e).__name__}")
                    continue
                _record(args, queries)
                q, expected = _sweep_query(args)
                assert queries.setdefault(q, expected) == expected, q
    if graphs is None or "frontier_mix" in graphs:
        graph = mix_graph()
        mixed = next(op.output for op in graph.ops if op.kind == "mix")
        args = _final_evaluation(graph, ADAM, Assumptions(init_coherent=(mixed,)))
        _record(args, queries)
    if graphs is None or "frontier_depth_read" in graphs:
        graph = partial_depth_read_graph()
        assumptions = Assumptions(activation_alignment="independent", update_alignment="flat",
                                  update_ranks=(("read", POSITIONS_RANK),))
        xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
        for dxs, p in (([None, None], rules.ParamScales(None, Mono.of(batch=Fraction(-3, 10)), None)),
                       ([Mono.of(width=Fraction(2, 9)), None],
                        rules.ParamScales(None, None, Mono.of(positions=Fraction(-4, 9))))):
            queries.update(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p,
                                         assumptions=assumptions))
    if graphs is None or "frontier_grouped_routed" in graphs:
        graph = grouped_routed_graph()
        op = next(op for op in graph.ops if op.kind == "grouped")
        op.attrs["support_over"] = graph.dim("wrong", experts=1)
        q, expected = _call({"backward": rules.backward}, "backward", op,
                            [Mono.of(width=Fraction(-2, 7))], (), Mono.of(batch=Fraction(-1, 7)),
                            rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None,
                                              Mono.of(batch=Fraction(-1, 5))),
                            Mono.of(depth=Fraction(-1, 11)), None, Assumptions(), "shared")
        assert expected == ERROR
        queries[q] = expected
    if graphs is None or "frontier_shortconv_growing" in graphs:
        graph = growing_shortconv_graph()
        queries.update(_direct_query(
            graph, "shortconv", "delta", [Mono.of(width=Fraction(-1, 5))],
            dxs=[Mono.of(batch=Fraction(2, 9))],
            p=rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, None),
            assumptions=Assumptions(propagation=Propagation(default=None))))
    if not builtin:
        return queries, failed
    # the graphs the end-to-end corollaries are about (formal/TensorEngine/Rules/Examples.lean): their evaluation in
    # Lean must be solve's on the derived mlp2_relu, attn_plain and deep / Adam networks
    _, expected = _sweep_query(_final_evaluation(GRAPHS["mlp2_relu"](), ADAM, Assumptions()))
    cap = str(solve.MAX_STREAM_ITERATIONS)    # the loop's cap, passed to the Lean model
    queries[_query("sweep_builtin", {"name": "mlp2_relu_adam", "strict": "0", "cap": cap})] = expected
    _, expected = _sweep_query(_final_evaluation(GRAPHS["attn_plain"](), ADAM, Assumptions()))
    queries[_query("sweep_builtin", {"name": "attn_plain_adam", "strict": "0", "cap": cap})] = expected
    _, expected = _sweep_query(_final_evaluation(GRAPHS["deep"](), ADAM, Assumptions()))
    queries[_query("sweep_builtin", {"name": "deep_adam", "strict": "0", "cap": cap})] = expected
    # (Rules/AttnHeadDim.lean) the attention block with a fixed number of heads, head_dim growing
    _, expected = _sweep_query(_final_evaluation(M.attention_block(grow="head_dim"), ADAM, Assumptions()))
    queries[_query("sweep_builtin", {"name": "attn_head_dim_adam", "strict": "0", "cap": cap})] = expected
    # (Rules/ExamplesMore.lean) mlp2_relu with Muon, plain and rank-capped, nGPT's normalized stream, a normalised
    # concatenation, and a hand-written stream needing 40 sweeps (solve stops at 20, not converged)
    for name, gname, opt in (("mlp2_relu_muon", "mlp2_relu", MUON), ("mlp2_relu_muon_rank", "mlp2_relu",
                                                                      OPTS["muon_rank"]),
                             ("ngpt_sphere", "deep_normalized_logit", OPTS["ngpt"])):
        _, expected = _sweep_query(_final_evaluation(GRAPHS[gname](), opt, Assumptions()))
        queries[_query("sweep_builtin", {"name": name, "strict": "0", "cap": cap})] = expected
    _, expected = _sweep_query(_final_evaluation(M.cat_norm(), ADAM, Assumptions()))
    queries[_query("sweep_builtin", {"name": "cat_norm_adam", "strict": "0", "cap": cap})] = expected
    _, expected = _sweep_query((*M.slow_stream(-5), Assumptions(), None))
    # 40 sweeps to converge: unconverged at a cap below 40
    assert (f" iters={cap} conv=0 " if solve.MAX_STREAM_ITERATIONS < 40 else " iters=40 conv=1 ") in expected[1]
    queries[_query("sweep_builtin", {"name": "slow_stream", "strict": "0", "cap": cap})] = expected
    # (Rules/PreNormStack.lean, the TrainedDeep theorems) the pre-norm relu-MLP stack with Adam: alpha = 1 derived,
    # alpha = 1/2 imposed with init independent of depth (Depth-muP)
    for name, scale, iio in (("prenorm_stack_adam", None, ()),
                             ("prenorm_stack_half_adam", Mono.of(depth="-1/2"), ("depth",))):
        _, expected = _sweep_query(_final_evaluation(M.prenorm_mlp_stack(scale), ADAM, Assumptions(), iio))
        queries[_query("sweep_builtin", {"name": name, "strict": "0", "cap": cap})] = expected
    _helper_queries(queries)
    return queries, failed


def recorder_scope() -> tuple[list, set]:
    """What the branch recorder watches: the rules module, and the module of every primitive the Lean model covers
    (`tests.test_rulecheck.MODELLED_KINDS`); the rule functions that always count (run or not): the four dispatchers in
    rules.py and each modelled primitive's own ``forward`` / ``delta`` / ``backward`` / ``param_activation``."""
    from tensor_engine import primitives
    from tests.test_rulecheck import MODELLED_KINDS
    root = Path(rules.__file__).resolve().parent.parent
    modules = {rules.__name__: rules}
    functions = {(Path(rules.__file__).resolve().relative_to(root).as_posix(), name)
                 for name in ("forward", "delta", "backward", "param_activation")}
    for kind in sorted(MODELLED_KINDS):
        cls = type(primitives.PRIMITIVES[kind])
        module = importlib.import_module(cls.__module__)
        modules[module.__name__] = module
        rel = Path(module.__file__).resolve().relative_to(root).as_posix()
        functions |= {(rel, f"{cls.__qualname__}.{name}") for name in
                      ("forward", "delta", "backward", "param_activation") if name in vars(cls)}
    return list(modules.values()), functions


@functools.cache
def collected():
    """`collect()` once per process, with the branch recorder attached (None without `sys.monitoring`): the queries,
    the derivations skipped and the branches (`tests.branch_coverage.Arm`, taken or not) of the rules while the
    queries' expected answers were computed."""
    if not HAVE_MONITORING:
        return (*collect(), None)
    modules, functions = recorder_scope()
    with BranchRecorder(modules, functions) as recorder:
        queries, failed = collect()
    return queries, failed, recorder.arms()


def _mismatches(queries: dict) -> list[str]:
    lines = list(queries)
    return [f"{q[:300]}\n  python: {str(queries[q])[:2000]}\n  lean:   {ans[:2000]}"
            for q, ans in zip(lines, _run_lean(lines))
            if (not ans.startswith("error") if queries[q] == ERROR
                else ans != queries[q][1] if queries[q][0] == "sweep"
                else not ans.startswith("ok ") or _parse_answer(ans) != queries[q])]


def test_lean_rule_model_equals_rules_py():
    queries, failed, _ = collected()
    lines = list(queries)
    mismatches = _mismatches(queries)
    counts: dict = {}
    for q in lines:
        fn = q.split(" ", 1)[0]
        counts[fn] = counts.get(fn, 0) + 1
    print(f"{len(lines)} distinct queries {counts}; derivations skipped: {failed}")
    assert not mismatches, f"{len(mismatches)} disagreements, first ones:\n" + "\n".join(mismatches[:10])
    # every op kind and every channel of every rule was exercised
    kinds = {q.split(" kind=", 1)[1].split(" ", 1)[0] for q in lines if " kind=" in q}
    from tests.test_rulecheck import MODELLED_KINDS
    assert kinds >= MODELLED_KINDS, kinds
    assert all(any(q.startswith("delta ") and f" channel={c} " in q for q in lines)
               for c in ("shared", "local", "prop", "noise", "example_noise"))
    # dropout in every rule direction, per coordinate and per example, and the noise channels' rules of other ops
    for fn in ("forward", "delta", "backward"):
        for per in ("coordinate", "example"):
            assert any(q.startswith(fn + " ") and " kind=dropout " in q and f" per={per} " in q
                       for q in lines), (fn, per)
    assert any(q.startswith("delta ") and " channel=noise " in q and " kind=linear " in q for q in lines)
    assert any(q.startswith("delta ") and " channel=example_noise " in q and " kind=residual " in q for q in lines)
    # weight reuse (init-coherent ops) and capped Muon ranks occur among the queries
    assert any(" ic=" in q and " ic=_ " not in q and " ic=- " not in q for q in lines)
    assert any(" ur=" in q and " ur=- " not in q for q in lines)
    # the whole propagation: every derivation's sweep, residual streams iterated to their fixed point
    sweeps = [queries[q][1] for q in lines if q.startswith("sweep ")]
    assert len(sweeps) == len({q.split(" ops=", 1)[1] for q in lines if q.startswith("sweep ")})
    assert any(" iters=1 " not in a and " conv=1 " in a for a in sweeps), "a stream needed more than one sweep"


def _rewired(kind: str, fn: str, wrong):
    """rules.<fn> with op kind ``kind`` rewired to ``wrong(real, *args)``: a wiring bug."""
    real = getattr(rules, fn)

    def patched(op, *args):
        return wrong(real, op, *args) if op.kind == kind else real(op, *args)
    return patched


# Re-introduce the two rule bugs found earlier (and one more wiring slip) into rules.py, in memory: the comparison must
# see each one. 1: attention backward to the values without the sum over the keys; 2: sigmoid read as a bounded
# activation (output scale = the input's); 3: contract backward with the operands swapped.
WIRING_BUGS = {
    "attend_values_no_key_sum": ("ATTEND_BACKWARD_VALUES", None),
    "sigmoid_as_bounded": ("forward", _rewired("act", "forward", lambda real, op, xs, p, ctx:
                                               [xs[0]] if op.attrs["fn"] == "sigmoid" else real(op, xs, p, ctx))),
    "contract_backward_swapped": ("backward", _rewired("contract", "backward", lambda real, op, xs, g, p, f, a:
                                                       real(op, xs[::-1], g, p, f, a))),
}


@pytest.mark.parametrize("bug", sorted(WIRING_BUGS))
def test_comparison_sees_a_wiring_bug(bug, monkeypatch):
    name, value = WIRING_BUGS[bug]
    if value is None:      # the claim without the sum: count's coefficient dropped from the coherent term
        original = getattr(claims, name)
        value = replace(original, terms=(tuple((k, c) for k, c in original.terms[0] if k != "count"),)
                        + original.terms[1:])
    else:
        original = getattr(rules, name)
    # Patch every module that holds the object (rules may move into per-primitive modules), not only `rules`.
    patch_everywhere(monkeypatch, name, original, value)
    queries: dict = {}
    for gname in ("attn_norm_unit", "structural"):
        _record(_final_evaluation(GRAPHS[gname](), ADAM, Assumptions()), queries)
    assert _mismatches(queries), bug


def test_comparison_sees_the_tied_and_copy_sum_readings(monkeypatch):
    """The `dt` / `cc` assumptions reach the Lean model: the tied graphs and the copy-sum graphs agree with the real rules,
    and a rule that ignores which streams are tied, or which copy sums have a common part, is seen."""
    def queries() -> dict:
        found: dict = {}
        for gname in ("deep_tied", "copy_sum_trainable", "copy_sum_frozen"):
            _record(_final_evaluation(GRAPHS[gname](), ADAM, Assumptions()), found)
        return found
    assert not _mismatches(queries())
    assert any(" dt=" in q and " dt=- " not in q for q in queries()), "no tied stream among the queries"
    assert any(" cc=" in q and " cc=_ " not in q and " cc=- " not in q for q in queries())
    assert any(" cc=- " in q and " kind=expand " in q for q in queries()), "no copy sum without a common part"
    with monkeypatch.context() as m:
        m.setattr(rules, "pick_copy_sum", lambda terms, a, name: terms[0])       # every sum read as having a common part
        assert _mismatches(queries())
    from tensor_engine.primitives import residual
    with monkeypatch.context() as m:
        m.setattr(residual, "_tied", lambda op, a: False)                        # every stream read as untied
        assert _mismatches(queries())


def _dropout_queries() -> dict:
    queries: dict = {}
    for gname in ("dropout_mlp_example", "dropout_stack"):
        _record(_final_evaluation(GRAPHS[gname](), ADAM, Assumptions()), queries)
    return queries


def test_comparison_sees_a_dropout_wiring_bug(monkeypatch):
    """The dropout cases are compared: with the real rules the dropout graphs agree, and a per-example mask injecting
    into the per-coordinate channel (the channel its noise term goes to is a wiring choice), or the noise claim read
    without the ratio (as a Python-side claim edit the model copies), is seen by the comparison where the model's
    own reading differs."""
    from tensor_engine.primitives.dropout import Dropout
    assert not _mismatches(_dropout_queries())
    with monkeypatch.context() as m:
        m.setattr(Dropout, "noise_channel", lambda self, op: rules.Channel.NOISE)
        assert _mismatches(_dropout_queries())
    original = claims.DROPOUT_FORWARD       # the forward identity read as if the mask had no noise ratio
    patch_everywhere(monkeypatch, "DROPOUT_FORWARD", original,
                     replace(original, terms=original.terms[:1]))
    assert _mismatches(_dropout_queries())


@pytest.mark.parametrize("direction", ("forward", "delta", "backward"))
def test_comparison_sees_each_depth_stack_direction_mutated(direction, monkeypatch):
    """Every newly modelled direction is present and a one-axis exponent mutation is rejected."""
    queries: dict = {}
    args = _final_evaluation(depth_stack_graph(), ADAM, Assumptions())
    _record(args, queries)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith(direction + " ") and " kind=depth_stack " in q}
    assert selected, direction
    if direction == "delta":
        # Check weighted and absent input changes.
        op = next(op for op in depth_stack_graph().ops if op.kind == "depth_stack")
        ctx = solve._EvalContext(Assumptions(), {})
        assert rules.delta(op, [Mono.of(width=2)], [Mono.of(width=1, depth=3)], None,
                           ctx) == [Mono.of(width=1, depth=2)]
        assert rules.delta(op, [Mono.of(width=2)], [None], None, ctx) == []
        assert any(" dxs=_" in q for q in selected), "the absent-change case was not recorded"
        assert any(" dxs=_" not in q for q in selected), "no nonempty depth-stack change was recorded"
    real = getattr(rules, direction)

    def wrong(op, *args):
        terms = real(op, *args)
        if op.kind != "depth_stack":
            return terms
        if direction == "backward":
            return [None if term is None else term + Mono.of(width=1) for term in terms]
        return [term + Mono.of(width=1) for term in terms]

    monkeypatch.setattr(rules, direction, wrong)
    changed: dict = {}
    _record(args, changed)
    changed = {q: answer for q, answer in changed.items() if q.startswith(direction + " ") and
               " kind=depth_stack " in q}
    assert _mismatches(changed)


@pytest.mark.parametrize("coefficient", (Fraction(0), Fraction(1)))
def test_comparison_sees_depth_stack_weight_dropped_or_reversed(coefficient, monkeypatch):
    """The nonempty delta queries reject both omission and reversal of the uniform depth coefficient."""
    original = claims.DEPTHMIX_UNIFORM_WEIGHTS
    changed_claim = replace(original, terms=((('sources', coefficient),),))
    patch_everywhere(monkeypatch, "DEPTHMIX_UNIFORM_WEIGHTS", original, changed_claim)
    queries: dict = {}
    _record(_final_evaluation(depth_stack_graph(), ADAM, Assumptions()), queries)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith("delta ") and " kind=depth_stack " in q and " dxs=_" not in q}
    assert selected
    assert _mismatches(selected)


NEW_KIND_GRAPHS = {
    "stop_gradient": stop_gradient_graph,
    "keymask": keymask_graph,
    "pool": pool_graph,
    "depth_push": attnres_graph,
    "depth_read": attnres_graph,
    "mix": mix_graph,
    "grouped": grouped_block,
    "shortconv": shortconv_graph,
    "sink_softmax": sink_softmax_graph,
}


@pytest.mark.parametrize(("kind", "direction"), [
    (kind, direction)
    for kind in NEW_KIND_GRAPHS
    for direction in (("forward", "delta", "backward", "param_activation") if kind in
                      {"pool", "depth_read", "grouped", "shortconv", "sink_softmax"}
                      else ("forward", "delta", "backward"))
])
def test_comparison_sees_each_new_kind_direction_mutated(kind, direction, monkeypatch):
    """Every new rule direction is queried, and changing its result is detected by the Lean comparison."""
    args = _final_evaluation(NEW_KIND_GRAPHS[kind](), ADAM, Assumptions())
    queries: dict = {}
    _record(args, queries)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith(direction + " ") and f" kind={kind} " in q}
    assert selected, (kind, direction)
    if direction == "delta":
        changes = [q.split(" dxs=", 1)[1].split(" ", 1)[0].split(";") for q in selected]
        assert any(parts[0] == "_" for parts in changes), (kind, "absent")
        assert any(parts[0] != "_" for parts in changes), (kind, "nonempty")

    real = getattr(rules, direction)

    def wrong(op, *args):
        result = real(op, *args)
        if op.kind != kind:
            return result
        if direction == "param_activation":
            return result + Mono.of(width=1)
        if direction == "backward":
            if not result:
                return [Mono.of(width=1)]
            return [None if term is None else term + Mono.of(width=1) for term in result]
        return [term + Mono.of(width=1) for term in result]

    monkeypatch.setattr(rules, direction, wrong)
    changed: dict = {}
    _record(args, changed)
    changed = {q: answer for q, answer in changed.items()
               if q.startswith(direction + " ") and f" kind={kind} " in q}
    assert _mismatches(changed)


def _direct_pool_queries(dxs, p, assumptions) -> dict:
    """One deliberately nondegenerate pool delta call, independent of a solver-selected update pattern."""
    op = next(op for op in pool_graph().ops if op.kind == "pool")
    xs = [Mono.of(width=Fraction(-1, 3)), Mono.of(depth=Fraction(-1, 4))]
    q, expected = _call({"delta": rules.delta}, "delta", op, xs, dxs, None, p, None, None,
                        assumptions, "shared")
    assert expected != ERROR
    return {q: expected}


def test_pool_forward_sees_mean_term_and_value_independence(monkeypatch):
    """A partially correlated value field rejects a pool model that retains only its independent noise mean."""
    graph = pool_graph()
    args = _final_evaluation(graph, ADAM, ASSUME["indep_act_beta_half"])
    queries: dict = {}
    _record(args, queries, variants=0)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith("forward ") and " kind=pool " in q}
    assert selected
    assert all(" vi=1/2 " in q and " aa=independent " in q for q in selected)

    real = rules.forward

    def without_common_mean(op, xs, p, ctx):
        if op.kind != "pool":
            return real(op, xs, p, ctx)
        size = op.attrs["block"].size * (2 if op.attrs["overlap"] else 1)
        return [xs[0] - size / 2]

    monkeypatch.setattr(rules, "forward", without_common_mean)
    changed: dict = {}
    _record(args, changed, variants=0)
    changed = {q: answer for q, answer in changed.items()
               if q.startswith("forward ") and " kind=pool " in q}
    assert _mismatches(changed)


def test_pool_delta_sees_independent_activation_gain(monkeypatch):
    """Independent activation alignment rejects a pool model that always uses coherent weight changes."""
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/2")
    queries = _direct_pool_queries([Mono.of(width=Fraction(-1, 2)), Mono.of(depth=Fraction(-1, 3))], None,
                                   assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def aligned(op, xs, dxs, p, ctx):
        if op.kind != "pool":
            return real(op, xs, dxs, p, ctx)
        ctx.assumptions = replace(ctx.assumptions, activation_alignment="aligned")
        return real(op, xs, dxs, p, ctx)

    monkeypatch.setattr(rules, "delta", aligned)
    changed = _direct_pool_queries([Mono.of(width=Fraction(-1, 2)), Mono.of(depth=Fraction(-1, 3))], None,
                                   assumptions)
    assert _mismatches(changed)


@pytest.mark.parametrize(("dxs", "p"), [
    ([None, Mono.of(depth=Fraction(-1, 3))], None),
    ([None, None], rules.ParamScales(None, Mono.of(width=Fraction(-1, 4)), Mono())),
])
def test_pool_delta_sees_logits_or_bias_change_without_values_change(dxs, p, monkeypatch):
    """Logits-only and bias-only changes contribute even when the pooled values themselves do not change."""
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/2")
    queries = _direct_pool_queries(dxs, p, assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def requires_values_change(op, xs, changes, scales, ctx):
        if op.kind == "pool" and changes[0] is None:
            return []
        return real(op, xs, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", requires_values_change)
    assert _mismatches(_direct_pool_queries(dxs, p, assumptions))


def _direct_query(graph, kind, fn, xs, *, dxs=None, p=None, assumptions=None, channel="shared") -> dict:
    """One nondegenerate primitive query, without relying on the solver's selected scales."""
    op = next(op for op in graph.ops if op.kind == kind)
    a = assumptions or Assumptions()
    q, expected = _call({fn: getattr(rules, fn)}, fn, op, xs, dxs, Mono.of(batch=Fraction(-1, 7)), p,
                        Mono.of(depth=Fraction(-1, 11)), None, a, channel)
    assert expected != ERROR
    return {q: expected}


@pytest.mark.parametrize(("coherent", "alignment"), [(False, "independent"), (True, "aligned")])
def test_mix_growing_sum_gains_are_distinct(coherent, alignment, monkeypatch):
    """A growing sum distinguishes coherent/orthogonal forward and aligned/independent changes."""
    graph = growing_mix_graph()
    op = next(op for op in graph.ops if op.kind == "mix")
    assumptions = Assumptions(init_coherent=(op.output,) if coherent else (), activation_alignment=alignment)
    xs = [Mono.of(width=Fraction(-1, 5)), Mono.of(depth=Fraction(2, 7))]
    forward = _direct_query(graph, "mix", "forward", xs, p=None, assumptions=assumptions)
    delta = _direct_query(graph, "mix", "delta", xs,
                          dxs=[Mono.of(width=Fraction(3, 8)), None], assumptions=assumptions)
    assert not _mismatches({**forward, **delta})

    real_forward = rules.forward
    real_delta = rules.delta

    def swapped_forward(current, values, scales, ctx):
        if current.kind == "mix":
            marked = () if coherent else (current.output,)
            ctx.assumptions = replace(ctx.assumptions, init_coherent=marked)
        return real_forward(current, values, scales, ctx)

    def swapped_delta(current, values, changes, scales, ctx):
        if current.kind == "mix":
            other = "aligned" if alignment == "independent" else "independent"
            ctx.assumptions = replace(ctx.assumptions, activation_alignment=other)
        return real_delta(current, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "forward", swapped_forward)
    assert _mismatches(_direct_query(graph, "mix", "forward", xs, p=None, assumptions=assumptions))
    monkeypatch.setattr(rules, "forward", real_forward)
    monkeypatch.setattr(rules, "delta", swapped_delta)
    assert _mismatches(_direct_query(graph, "mix", "delta", xs,
                                     dxs=[Mono.of(width=Fraction(3, 8)), None], assumptions=assumptions))


@pytest.mark.parametrize("changed", (0, 1))
def test_mix_delta_isolates_each_input(changed, monkeypatch):
    """Each mix operand changes alone with a distinct exponent, and dropping either contribution is detected."""
    graph = growing_mix_graph()
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/3")
    xs = [Mono.of(width=Fraction(-2, 5)), Mono.of(depth=Fraction(3, 7))]
    dxs = [None, None]
    dxs[changed] = Mono.of(batch=Fraction(changed + 1, 5), width=Fraction(changed + 2, 9))
    queries = _direct_query(graph, "mix", "delta", xs, dxs=dxs, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "mix":
            changes = list(changes)
            changes[changed] = None
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "mix", "delta", xs, dxs=dxs, assumptions=assumptions))


@pytest.mark.parametrize("changed", (0, 1))
def test_depth_read_delta_isolates_each_input(changed, monkeypatch):
    """The stack and partial changes each contribute alone, under nondefault alignment assumptions."""
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat")
    xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
    dxs = [None, None]
    dxs[changed] = Mono.of(batch=Fraction(changed + 1, 6), width=Fraction(changed + 2, 11))
    queries = _direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=None, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "depth_read":
            changes = list(changes)
            changes[changed] = None
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=None,
                                     assumptions=assumptions))


@pytest.mark.parametrize("contribution", ("query_update", "grown_query"))
def test_depth_read_delta_separates_query_contributions(contribution, monkeypatch):
    """Both query-change paths resolve the per-use positions rank cap like the Lean model."""
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat",
                              update_ranks=(("read", POSITIONS_RANK),))
    xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
    if contribution == "query_update":
        dxs = [None, None]
        p = rules.ParamScales(None, Mono.of(batch=Fraction(-3, 10)), None)
    else:
        dxs = [Mono.of(width=Fraction(2, 9)), None]
        p = rules.ParamScales(None, None, Mono.of(positions=Fraction(-4, 9)))
    queries = _direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "depth_read":
            scales = replace(scales, mu=None) if contribution == "query_update" else replace(scales, grown=None)
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p,
                                     assumptions=assumptions))


def test_depth_push_delta_uses_growing_dilution(monkeypatch):
    """Diluted depth alignment reads the stack's independently growing dilution exponent."""
    graph = diluted_depth_graph()
    assumptions = Assumptions(depth_alignment="diluted", local_depth_alignment="aligned")
    xs = [Mono.of(width=Fraction(-1, 4)), Mono.of(depth=Fraction(2, 9))]
    dxs = [None, Mono.of(batch=Fraction(1, 7), width=Fraction(3, 10))]
    queries = _direct_query(graph, "depth_push", "delta", xs, dxs=dxs, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.sum_gains

    def undiluted(size, how, diluted_by=Mono()):
        return real(size, how, Mono())

    monkeypatch.setattr(rules, "sum_gains", undiluted)
    assert _mismatches(_direct_query(graph, "depth_push", "delta", xs, dxs=dxs,
                                     assumptions=assumptions))


@pytest.mark.parametrize("changed", (0, 1))
def test_depth_push_delta_isolates_each_input(changed, monkeypatch):
    """The inherited stack and pushed entry changes are each observable alone."""
    graph = diluted_depth_graph()
    assumptions = Assumptions(depth_alignment="diluted", local_depth_alignment="independent")
    xs = [Mono.of(width=Fraction(-1, 4)), Mono.of(depth=Fraction(2, 9))]
    dxs = [None, None]
    dxs[changed] = Mono.of(batch=Fraction(changed + 1, 7), width=Fraction(changed + 3, 10))
    queries = _direct_query(graph, "depth_push", "delta", xs, dxs=dxs, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "depth_push":
            changes = list(changes)
            changes[changed] = None
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "depth_push", "delta", xs, dxs=dxs,
                                     assumptions=assumptions))


@pytest.mark.parametrize("contribution", ("input", "update", "grown"))
def test_shortconv_growing_kernel_isolates_each_delta_contribution(contribution, monkeypatch):
    """The random-input, tap-update and grown-tap actions each retain the growing kernel exponent."""
    graph = growing_shortconv_graph()
    xs = [Mono.of(width=Fraction(-2, 7))]
    dxs = [Mono.of(batch=Fraction(1, 5)) if contribution in {"input", "grown"} else None]
    scales = {
        "input": rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, None),
        "update": rules.ParamScales(None, Mono.of(width=Fraction(-1, 4)), None),
        "grown": rules.ParamScales(None, None, Mono.of(positions=Fraction(-2, 9))),
    }[contribution]
    assumptions = Assumptions(activation_alignment="independent", propagation=Propagation(default=None))
    queries = _direct_query(graph, "shortconv", "delta", xs, dxs=dxs, p=scales, assumptions=assumptions)
    assert not _mismatches(queries)

    original = claims.SHORTCONV_WINDOW
    without_kernel = replace(original, terms=tuple(
        tuple((name, coefficient) for name, coefficient in term if name != "taps") for term in original.terms))
    patch_everywhere(monkeypatch, "SHORTCONV_WINDOW", original, without_kernel)
    assert _mismatches(_direct_query(graph, "shortconv", "delta", xs, dxs=dxs, p=scales,
                                     assumptions=assumptions))


@pytest.mark.parametrize("contribution", ("scores", "sink_update"))
def test_sink_softmax_growing_keys_isolates_each_delta_contribution(contribution, monkeypatch):
    """Score and sink-logit changes separately depend on the growing number of keys."""
    graph = growing_sink_softmax_graph()
    xs = [Mono.of(width=Fraction(-1, 7))]
    dxs = [Mono.of(batch=Fraction(2, 9)) if contribution == "scores" else None]
    scales = rules.ParamScales(Mono(), Mono.of(depth=Fraction(-1, 5)), None)
    if contribution == "scores":
        scales = replace(scales, mu=None)
    queries = _direct_query(graph, "sink_softmax", "delta", xs, dxs=dxs, p=scales)
    assert not _mismatches(queries)

    original = claims.SINK_SOFTMAX_NORMALISATION
    without_keys = replace(original, terms=((('keys', Fraction(0)),),))
    patch_everywhere(monkeypatch, "SINK_SOFTMAX_NORMALISATION", original, without_keys)
    mutated = _direct_query(graph, "sink_softmax", "delta", xs, dxs=dxs, p=scales)
    if contribution == "sink_update":
        assert _mismatches(mutated)
    else:
        # The scores path reads BLOCK_SOFTMAX_DERIVATIVE rather than the normalisation claim.
        derivative = claims.BLOCK_SOFTMAX_DERIVATIVE
        no_size = replace(derivative, terms=tuple(
            tuple((name, coefficient) for name, coefficient in term if name != "size")
            for term in derivative.terms))
        patch_everywhere(monkeypatch, "BLOCK_SOFTMAX_DERIVATIVE", derivative, no_size)
        assert _mismatches(_direct_query(graph, "sink_softmax", "delta", xs, dxs=dxs, p=scales))


def test_grouped_routing_encodes_absent_valid_and_invalid_distinctly():
    """A route over a non-group dimension is an error, not the absent-route default."""
    graph = grouped_routed_graph()
    op = next(op for op in graph.ops if op.kind == "grouped")
    xs = [Mono.of(width=Fraction(-2, 7))]
    scales = rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, Mono.of(batch=Fraction(-1, 5)))
    queries = {}
    valid, expected = _call({"backward": rules.backward}, "backward", op, xs, (), Mono(), scales, Mono(), None,
                            Assumptions(), "shared")
    assert " routed_group=1 " in valid and expected != ERROR
    queries[valid] = expected
    del op.attrs["support_over"]
    absent, expected = _call({"backward": rules.backward}, "backward", op, xs, (), Mono(), scales, Mono(), None,
                             Assumptions(), "shared")
    assert " routed_group=0 " in absent and expected != ERROR
    queries[absent] = expected
    op.attrs["support_over"] = gdim = graph.dim("wrong", experts=1)
    invalid, expected = _call({"backward": rules.backward}, "backward", op, xs, (), Mono(), scales, Mono(), None,
                              Assumptions(), "shared")
    assert gdim not in op.param.group_dims
    assert " routed_group=2 " in invalid and expected == ERROR
    queries[invalid] = expected
    assert not _mismatches(queries)


def test_grouped_rule_attributes_are_serialized():
    """Every attribute read by Grouped and its inherited Linear rules has a protocol field."""
    serialized = {
        "transpose": {"transpose"},
        "positions": {"positions"},
        "action_positions": {"action_positions"},
        "backward_action_positions": {"backward_action_positions"},
        "batched": {"batched"},
        "support": {"support"},
        "support_over": {"routed_group", "routed_output"},
        "factor": {"factor"},
    }
    assert set(serialized) == {
        "transpose", "positions", "action_positions", "backward_action_positions",
        "batched", "support", "support_over", "factor",
    }

    graph = grouped_routed_graph()
    op = next(op for op in graph.ops if op.kind == "grouped")
    op.attrs["action_positions"] = Mono.of(width=1)
    op.attrs["backward_action_positions"] = Mono.of(depth=1)
    query, _ = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(),
        rules.ParamScales(None, None, Mono()), Mono(), None, Assumptions(), "shared")
    fields = {item.split("=", 1)[0] for item in query.split()[1:]}
    for protocol_fields in serialized.values():
        assert protocol_fields <= fields
    assert "selects" in fields  # Derived from input encoding rather than stored in attrs.


@pytest.mark.parametrize("batched", (False, True))
def test_grouped_backward_position_override_changes_query_and_answer(batched):
    graph = Graph()
    members = graph.dim("members")
    inp = graph.dim("in", width=1)
    out = graph.dim("out", width=1)
    x = graph.input("x", (members, inp) if batched else inp, encoding="dense")
    op = graph.grouped(x, members, out, "W_group", positions=Mono()).producer
    scales = rules.ParamScales(None, None, Mono())
    assumptions = Assumptions(update_alignment="sign")

    base, base_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        assumptions, "shared")
    op.attrs["backward_action_positions"] = Mono.of(width=1)
    overridden, overridden_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        assumptions, "shared")

    assert " backward_action_positions=_ " in base
    assert " backward_action_positions=width:1 " in overridden
    assert base != overridden
    assert base_answer == ((Mono.of(width=1),), (), ())
    assert overridden_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())
    assert not _mismatches({base: base_answer, overridden: overridden_answer})


def test_grouped_action_position_override_changes_forward_query_and_answer():
    graph = Graph()
    inp = graph.dim("in", width=1)
    op = graph.grouped(graph.input("x", inp, encoding="dense"), graph.dim("members"),
                       graph.dim("out", width=1), "W_group", zero_init=True, positions=Mono()).producer
    scales = rules.ParamScales(None, None, Mono())
    assumptions = Assumptions(update_alignment="sign")

    base, base_answer = _call(
        {"forward": rules.forward}, "forward", op, [Mono()], (), None, scales, Mono(), None,
        assumptions, "shared")
    op.attrs["action_positions"] = Mono.of(width=1)
    overridden, overridden_answer = _call(
        {"forward": rules.forward}, "forward", op, [Mono()], (), None, scales, Mono(), None,
        assumptions, "shared")

    assert " action_positions=_ " in base
    assert " action_positions=width:1 " in overridden
    assert base != overridden
    assert base_answer == ((Mono.of(width=1),), (), ())
    assert overridden_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())
    assert not _mismatches({base: base_answer, overridden: overridden_answer})


def test_batched_grouped_output_routing_is_distinct_and_sparse():
    """Routing over a contracted output block uses sparse backward, unlike an unrelated routed dimension."""
    graph = Graph()
    members = graph.dim("members", groups=1)
    inp = graph.dim("in")
    out = graph.dim("out", width=1)
    op = graph.grouped(graph.input("x", (members, inp), encoding="dense"), members, out, "W_group").producer
    op.attrs["support"] = Mono()
    scales = rules.ParamScales(None, None, Mono())

    op.attrs["support_over"] = out
    routed, routed_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        Assumptions(), "shared")
    assert " routed_group=0 " in routed and " routed_output=width:1 " in routed
    assert routed_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())

    op.attrs["support_over"] = graph.dim("unrelated", experts=1)
    unrelated, unrelated_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        Assumptions(), "shared")
    assert " routed_group=2 " in unrelated and " routed_output=_ " in unrelated
    assert unrelated_answer == ((Mono.of(width=1),), (), ())
    assert routed != unrelated
    assert not _mismatches({routed: routed_answer, unrelated: unrelated_answer})


def test_broadcast_grouped_output_routing_is_an_error():
    graph = Graph()
    members = graph.dim("members", groups=1)
    inp = graph.dim("in", width=1)
    out = graph.dim("out", width=1)
    op = graph.grouped(graph.input("x", inp, encoding="dense"), members, out, "W_group").producer
    op.attrs.update(support_over=out, support=Mono())
    query, answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(),
        rules.ParamScales(None, None, Mono.of(width=1)), Mono(), None,
        Assumptions(update_alignment="sign"), "shared")
    assert " routed_group=2 " in query and " routed_output=_ " in query
    assert answer == ERROR
    assert not _mismatches({query: answer})


def test_grouped_lookup_uses_one_selected_column_and_dense_uses_member_fan_in():
    """A grouped lookup has effective fan-in one; a dense grouped map contracts over each member's full fan-in."""
    queries = {}
    for encoding, expected_selects, expected in (("one_hot", "1", Mono()),
                                                  ("dense", "0", Mono.of(width=Fraction(1, 2)))):
        graph = Graph()
        inp = graph.dim("in", width=1)
        op = graph.grouped(graph.input("x", inp, encoding=encoding), graph.dim("members", groups=1),
                           graph.dim("out", width=1), "W_group").producer
        query, answer = _call({"forward": rules.forward}, "forward", op, [Mono()], (), None,
                              rules.ParamScales(Mono(), None, None), Mono(), None, Assumptions(), "shared")
        assert f" selects={expected_selects} " in query
        assert answer == ((expected,), (), ())
        queries[query] = answer
    assert not _mismatches(queries)


def test_sweep_comparison_sees_a_loop_change(monkeypatch):
    """The sweep comparison sees a change of evaluate's loop: one sweep only (the stream not yet at its fixed point),
    while the query keeps the real cap."""
    args = _final_evaluation(GRAPHS["deep"](), ADAM, Assumptions())
    q, _ = _sweep_query(args)
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    _, expected = _sweep_query(args)
    assert _mismatches({q: expected})


def _lookup_queries() -> dict:
    queries: dict = {}
    for gname in ("lookup_growing", "lookup_tied"):
        for opt in (ADAM, MUON):
            _record(_final_evaluation(GRAPHS[gname](), opt, Assumptions()), queries)
    return queries


def test_comparison_sees_a_lookup_wiring_bug(monkeypatch):
    """A one-hot input over a growing dim is compared: the real rules agree with the model, and a lookup read as a dense
    sum over its fan-in (the old rule), or the claim's one-term constant changed, is seen."""
    from tensor_engine.primitives import linear
    assert not _mismatches(_lookup_queries())
    with monkeypatch.context() as m:
        m.setattr(linear, "_selects", lambda op: False)
        assert _mismatches(_lookup_queries())
    original = claims.LINEAR_LOOKUP
    patch_everywhere(monkeypatch, "LINEAR_LOOKUP", original, replace(original, constants=(("fan_in", Fraction(1)),)))
    assert _mismatches(_lookup_queries())
