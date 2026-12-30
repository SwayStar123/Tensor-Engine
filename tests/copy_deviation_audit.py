"""Copy-deviation audits (`tensor_engine.copies`): a derived deviation against its exact value or the executed one, the
LP's deviation variables against the evaluation's deviations, and a fixed-sum mixing's surviving product. Their planted
faults are the engine with one reading reverted (`tests/plants/copies.py`)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from typing import Callable
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import (ADAM, MSE, SGD, Assumptions, EngineOptimizer, Graph, copies, derive_for, parameterize, solve,
                           trace)
from tensor_engine.checks import Fired
from tensor_engine.exponents import ONE, Mono, mono_max
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.rules import Channel, ParamScales
from tensor_engine.errors import DerivationError
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from tests.slope_null import SETS, Mean, log_slope

COPIES, FEATURES = 4, 8
WIDTHS = (256, 512, 1024)        # one step's change: the smaller widths' finite-size drift stays inside the band
INIT, TRAINED = "init", "trained"


def _copied(e: torch.Tensor) -> torch.Tensor:
    """``e`` (B, T, d) as COPIES exact copies (B, T, COPIES, d)."""
    b, t, d = e.shape
    return e.unsqueeze(2).expand(b, t, COPIES, d)


class PerCopyKeyGate(nn.Module):
    """A gated residual over exact copies R of a stream whose gate (k . RMSNorm(R)) / sqrt(d) reads a key k from a
    per-copy random linear."""

    def __init__(self, width):
        super().__init__()
        self.stream = nn.Linear(FEATURES, width, bias=False)
        self.embed = nn.Linear(FEATURES, width, bias=False)
        self.keys = nn.Parameter(torch.randn(COPIES, width, width) / width ** 0.5)
        self.value = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        stream, e, g = self.gate(x)
        return self.head((stream + torch.sigmoid(g) * self.value(e).unsqueeze(2)).mean(2))

    def gate(self, x):
        """The copies, the embedding and the gate."""
        h, e = self.stream(x), self.embed(x)
        batch, seq, width = h.shape
        stream = h.unsqueeze(2).expand(batch, seq, COPIES, width)
        k = F.rms_norm(grouped_linear(e, self.keys), (width,))
        return stream, e, (k * F.rms_norm(stream, (width,))).sum(-1, keepdim=True) / width ** 0.5


class FrozenReadouts(nn.Module):
    """Frozen per-copy random readouts y_b = w_b . h of a shared trainable h: training builds h's change through the w_b,
    coherent with each."""

    def __init__(self, width):
        super().__init__()
        self.h = nn.Linear(FEATURES, width, bias=False)
        self.w = nn.Parameter(torch.randn(COPIES, 1, width) / width, requires_grad=False)

    def forward(self, x):
        return grouped_linear(_copied(self.h(x)), self.w, batched=True).flatten(-2)


class _NormalisedRows(nn.Module):
    """Independent normalised rows: a frozen per-copy random linear of frozen copies, RMS-normalised; read through a
    shared trainable gain whose update is coherent with each row."""

    def __init__(self, width):
        super().__init__()
        self.e = nn.Linear(FEATURES, width, bias=False).requires_grad_(False)
        self.k = nn.Parameter(torch.randn(COPIES, width, width) / width ** 0.5, requires_grad=False)
        self.g = nn.Parameter(torch.ones(width))

    def rows(self, x):
        return grouped_linear(_copied(self.e(x)), self.k, batched=True)


class NormGain(_NormalisedRows):
    """The gain inside the norm (its update acts through an op not linear in the rows)."""

    def forward(self, x):
        return F.rms_norm(self.rows(x), (self.g.shape[0],), self.g).mean(-1)


class OuterGain(_NormalisedRows):
    """The gain after the norm (its update meets the rows' init part through an op linear in both)."""

    def forward(self, x):
        return (F.rms_norm(self.rows(x), (self.g.shape[0],)) * self.g).mean(-1)


class CenteredReadout(nn.Module):
    """A frozen readout r (FEATURES outputs) shared by copies of a trainable trunk plus zero-init per-copy biases: the
    biases' updates are built through r^T, the trunk's shared change cancels in the copies' spread."""

    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Linear(FEATURES, width, bias=False)
        self.b = nn.Parameter(torch.zeros(COPIES, width))
        self.r = nn.Parameter(torch.randn(FEATURES, width) / width ** 0.5, requires_grad=False)

    def forward(self, x):
        return self.readout(x).flatten(-2)

    def readout(self, x):
        return F.linear(_copied(self.trunk(x)) + self.b, self.r)

    def probe(self, x):
        """The readout with its copies last (..., FEATURES, copies)."""
        return self.readout(x).transpose(-1, -2)


def fixed_sum_mix() -> Graph:
    """Exact copies X mixed by a zero-eps Sinkhorn of per-copy random logits: M X = x in every copy at init."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=COPIES)
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    weights = g.sinkhorn(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), n, n, "M", eps=0)
    mixed = g.mix(weights, x, n, "mixed")
    _read_out(g, mixed, n, vocab)
    return g


def zero_init_map() -> Graph:
    """Init-deviating copies (a per-copy random bias) through a shared zero-init linear map: exactly zero at init."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=COPIES)
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    _read_out(g, g.linear(g.bias(x, "b", zero_init=False), d, "W_zero", over=(d,), zero_init=True), n, vocab)
    return g


def gained_mix() -> Graph:
    """An all-ones copy-indexed gain on exact copies (exact at init, deviating once its per-copy updates differ) read by
    a zero-eps Sinkhorn mixing exact at init."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=COPIES)
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    weights = g.sinkhorn(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res", zero_init=True), n, n, "M", eps=0)
    _read_out(g, g.mix(weights, g.gain(x, "gain", dims=(n,)), n, "mixed"), n, vocab)
    return g


def branch_biased_stream() -> Graph:
    """A residual stream from exact copies whose one per-copy parameter is a zero-init bias in its branch: no stream op
    updates a per-copy parameter, yet the write makes the stream deviate once the bias's updates differ."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=COPIES)
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    X = g.stream(x, "stream", depth=Mono.of(depth=1))
    branch = g.linear(g.bias(g.norm(X, "xh", gain=False), "b", dims=(n, d)), d, "W", over=(d,))
    _read_out(g, g.residual(X, branch, "res"), n, vocab)
    return g


def cross_fed_streams() -> Graph:
    """Streams A and B from exact copies; A's branch reads B's start, and a zero-init per-copy bias in B's branch is the
    one source of disagreement. A zero-eps Sinkhorn mix of A's start, read out with A, is visited before B's update."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=COPIES)
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    A, B = (g.stream(x, name, depth=Mono.of(depth=1)) for name in ("A", "B"))
    weights = g.sinkhorn(g.linear(g.norm(A, "ah", gain=False), (n, n), "W_res", zero_init=True), n, n, "M", eps=0)
    mixed = g.mix(weights, A, n, "mixed")
    A = g.residual(A, g.linear(g.norm(B, "bh", gain=False), d, "W_a", over=(d,)), "res_a")
    g.residual(B, g.linear(g.bias(g.norm(B, "bb", gain=False), "b", dims=(n, d)), d, "W_b", over=(d,)), "res_b")
    _read_out(g, g.add(mixed, A, "out"), n, vocab)
    return g


def _read_out(g: Graph, t, n, vocab) -> None:
    pre = g.act(g.linear(g.norm(t, "xf", gain=False), (n,), "W_pre"), "sigmoid", name="pre")
    g.loss(g.linear(g.norm(g.mix(pre, t, n, "collapse"), "ln_f"), vocab, "head"), CROSS_ENTROPY)


@dataclass(frozen=True)
class Case:
    """A tensor's deviation along its graph's one copy axis: ``build`` a module class (traced) or a graph builder,
    ``probe`` the tensor (its name in the graph), ``scale`` the gradient scale read (`INIT`, `TRAINED`), ``expected``
    its width exponent: exact (None: exact copies) or, ``executed``, the executed one (at init, or of one step's
    change at the trained scale; `executed_slopes`)."""
    build: Callable
    probe: str
    scale: str
    expected: Fraction | None = None
    executed: bool = False

    def graph(self) -> Graph:
        if isinstance(self.build, type):
            return _traced(self.build).graph
        return self.build()


# each copy's normalised key against the shared normalised stream: gate variance 1, 3/4 centred over 4 copies
GATE = Case(PerCopyKeyGate, "sum_1", INIT, Fraction(0))
CENTERED = Case(CenteredReadout, "r", TRAINED, executed=True)


@cache
def _traced(build: type):
    return trace(build, lambda m: (torch.randn(2, 3, FEATURES),), widths=(16, 32), layouts={"x": "BTF"},
                 objective=MSE)


def derived(case: Case):
    """The derived deviation of ``case``'s probe along its copy axis (None: exact copies), at its gradient scale."""
    graph = case.graph()
    (flow,) = copies.flows(graph)
    d = derive_for(graph, ADAM)
    if case.scale == INIT:
        d = solve.evaluate(graph, d.scales, replace(d.assumptions, gradient_scale=INIT), d.evaluated_factors)
    return d.deviation[(case.probe, flow.axis)]


def _spread(y: torch.Tensor) -> float:
    """RMS over entries of y (..., copies)'s deviation from its copies' mean."""
    return (y - y.mean(-1, keepdim=True)).square().mean().sqrt().item()


def _probed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The probe's per-copy values (..., copies): the gate's for `PerCopyKeyGate`, a model's own `probe`, else its
    output."""
    if isinstance(model, PerCopyKeyGate):
        return model.gate(x)[2].squeeze(-1)
    return model.probe(x) if hasattr(model, "probe") else model(x)


@cache
def executed_slopes(build: type, scale: str) -> Mean:
    """The executed width slope over `SETS` seed sets at `WIDTHS`: at init the probe's copies' spread, at the trained
    scale the spread of one Adam step's change under the derived rules (an MSE step towards a random target)."""
    t = _traced(build)
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    slopes = []
    for k in range(SETS):
        spreads = []
        for width in WIDTHS:
            torch.manual_seed(1000 * k + width)
            model, size = build(width), {"width": width}
            t.apply_multipliers(model, rules, size, factors=d.factors)
            t.init_(model, rules, size)
            x, read = torch.randn(16, 8, FEATURES), torch.randn(16, 8, FEATURES)
            with torch.no_grad():
                before = _probed(model, read)
            if scale == TRAINED:
                groups = t.param_groups(model, rules, size, base_lr=0.05, base_eps=1e-8, base_betas=(0.9, 0.99),
                                        optimizer=ADAM, reference={"width": 16})
                optimizer = EngineOptimizer(groups)
                target = torch.randn_like(model(x))
                optimizer.zero_grad()
                (model(x) - target).square().mean().backward()
                optimizer.step()
                with torch.no_grad():
                    before = _probed(model, read) - before
            spreads.append(_spread(before))
        slopes.append(log_slope(WIDTHS, spreads))
    return Mean.of(slopes)


def deviation_misses(case: Case) -> Fired:
    """Whether ``case``'s derived deviation misses its expectation: another exponent than the exact one, or outside the
    executed slope's band (`Mean.within`); a refused derivation misses."""
    try:
        found = derived(case)
    except DerivationError:
        return True
    if case.executed:
        return found is None or not executed_slopes(case.build, case.scale).within(float(found.get("width")))
    if case.expected is None or found is None:
        return found is not case.expected
    return found != Mono.of(width=case.expected)


def _lp_deviations(graph: Graph) -> tuple[dict, list]:
    """The LP's deviation as `solve._deviation_var` returned it when the build visited each op (by output name and
    axis) and the build's rows."""
    returned, real = {}, solve._deviation_var

    def recorded(g, op, *args):
        returned[(op.output.name, args[-1].axis)] = real(g, op, *args)
        return returned[(op.output.name, args[-1].axis)]
    with mock.patch.object(solve, "_deviation_var", recorded):
        built = solve.build(graph, solve.resolve_assumptions(graph, Assumptions()), {}, set(), {})
    return returned, [row for row, _ in built.rows]


def lp_misses_deviation(graph: Graph) -> Fired:
    """Whether the LP, when it visits an op some op derived on a copy flow, reads its output as exact copies (None)
    while the evaluation finds it deviating: its consumers then read it exact."""
    returned, _ = _lp_deviations(graph)
    d = derive_for(graph, ADAM)
    return any(value is not None and name in flow.derived and returned[(name, axis)] is None
               for flow in copies.flows(graph) for (name, axis), value in d.deviation.items() if axis == flow.axis)


def mixing_drops_stream_deviation(graph: Graph, stream: str, mixing: str) -> Fired:
    """Whether no LP row reads the mixing's change on the stream's deviation (claims.FIXED_SUM_ANNIHILATION's dM^T E_X,
    the mixing's whole action on copies whose fixed sums cancel the rest)."""
    _, rows = _lp_deviations(graph)
    return not any(any(v.kind == "V" and v.owner.startswith(f"{stream}@") for v, _ in row.coeffs)
                   and any(v.kind.startswith("D") and v.owner == mixing for v, _ in row.coeffs) for row in rows)


def _parts(g: Graph, scales: dict, updates: dict, fwd: dict | None = None, change: dict | None = None,
           assumptions: Assumptions = Assumptions()):
    """The deviation parts of ``g``'s one copy flow (`copies.deviation_pass`) at unit init scales but ``fwd``'s,
    no change but ``change``'s (by tensor, in the shared channel) and unit multipliers, and its evaluation context."""
    (flow,) = copies.flows(g)
    ctx = solve._EvalContext(g, solve.resolve_assumptions(g, assumptions), {op.output.name: ONE for op in g.ops})
    ctx.emitted = {c: [] for c in Channel}
    changes = {t: dict(solve.NO_CHANGE) for t in g.tensors.values()}
    for t, moved in (change or {}).items():
        changes[t][Channel.SHARED] = moved
    init = {t: ONE for t in g.tensors.values()} | (fwd or {})
    return copies.deviation_pass(g, flow, init, changes, scales, updates, ctx, {}), ctx


def surviving_product_missed(drawn: bool, change: Fraction) -> Fired:
    """Whether the trained part of a fixed-sum mixing's deviation is not its change met by the values' init deviation:
    two copies, M a Sinkhorn of logits (``drawn``: per-copy random, so M also deviates at init; else zero-init, exact at
    init) whose per-copy updates of scale a = width^``change`` make it deviate by dM, the values exact copies plus a
    per-copy random bias of entry scale e = width^-1. dM = a [[1, -1], [-1, 1]] on dX = (e, -e) gives (2ae, -2ae)
    exactly (claims.FIXED_SUM_ANNIHILATION): the trained part is dM e, not the init-time M e (equal to it in value at
    a = width^-1, where the logits' aligned update over d makes dM ~ M)."""
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", base_size=2)
    x = g.expand(g.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,))
    weights = g.sinkhorn(g.linear(x, (n, n), "W_res", zero_init=not drawn), n, n, "M", eps=0)
    mixed = g.mix(weights, g.bias(x, "b", zero_init=False), n, "mixed")
    g.loss(g.linear(mixed, g.dim("classes"), "head"), CROSS_ENTROPY)
    e, a = Mono.of(width=-1), Mono.of(width=change)
    parts, _ = _parts(g, {"b": ParamScales(e, None, None), "W_res": ParamScales(ONE if drawn else None, a, a)},
                      {"W_res": a})
    return parts[weights][1] is None or parts[mixed][1] != parts[weights][1] + e


def branch_change_missed() -> Fired:
    """Whether a hyper-connection's write c, deviating at init (entry scale e = width^-1), met by the branch's shared
    change db (off the copy flow, a = width^-2) is missing from the trained part: c_b db - c_bar db = (c_b - c_bar) db,
    an ordinary product (claims.MUL_DELTA) no fixed sum cancels, exponent e a."""
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", base_size=2)
    stream = g.stream(g.expand(g.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,)), "stream",
                      depth=Mono.of(depth=1))
    write, branch = g.input("write", (n,), encoding="dense"), g.input("branch", (d,), encoding="dense")
    mixing = g.sinkhorn(g.linear(g.norm(stream, "xh", gain=False), (n, n), "W_res", zero_init=True), n, n, "M", eps=0)
    out = g.hyper_residual(stream, mixing, write, branch, "res")
    g.loss(out, CROSS_ENTROPY)
    e, a = Mono.of(width=-1), Mono.of(width=-2)
    parts, _ = _parts(g, {"W_res": ParamScales(None, None, None)}, {}, {write: e}, {branch: a})
    return parts[out][1] != e + a


def lookup_update_missed() -> Fired:
    """Whether the trained part of a lookup of ids that deviate at init is not its shared trainable table's update acting
    on the whole output (the change rule's own term for that update: the lookup is linear in its table, not its ids)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    looked = g.linear(g.input("tokens", (n, vocab)), d, "embed", over=(vocab,))
    looked.producer.attrs["embedding"] = {}         # a lookup, as the frontend records one
    summed = g.add(looked, g.expand(g.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,)), "summed")
    g.loss(g.linear(summed, g.dim("classes"), "head"), CROSS_ENTROPY)
    a = Mono.of(width=-1)
    table = ParamScales(ONE, a, a)
    parts, ctx = _parts(g, {"embed": table}, {})
    ctx.channel = Channel.SHARED
    update = solve.rule_delta(looked.producer, [ONE], [None], table, ctx)
    return parts[looked][1] != mono_max(update)


def centered_readout_reading() -> Mono:
    """The trained part the copy pass reads for `CENTERED`'s readout r at its derivation's scales, assumptions and the
    copied trunk's change, but r's built share of the whole change stated as width^-1/2: below the derived one (0, the
    trunk's update is built through r^T too), so a reading at the whole change's share differs, while the centered
    change (the per-copy biases' updates, built through r^T whole) must not depend on it. The biases' and r's own
    changes are not passed: r is shared and the copies exact at init, so no init part meets them."""
    g = CENTERED.graph()
    d = derive_for(g, ADAM)
    (flow,) = copies.flows(g)
    held = d.assumptions.propagation
    share = replace(d.assumptions, propagation=replace(held, shares=(*held.shares,
                                                                      ("r", Mono.of(width=Fraction(-1, 2))))))
    copied = g.tensors["r"].producer.inputs[0].producer.inputs[0]           # the trunk's copies, before the biases
    parts, _ = _parts(g, d.scales, {name: d.scales[name].mu for name in flow.per_copy},
                      fwd={g.tensors[name]: scale for name, scale in d.forward.items()},
                      change={copied: d.delta[copied.name]}, assumptions=share)
    return parts[g.tensors["r"]][1]


def centered_readout_understated() -> Fired:
    """Whether `centered_readout_reading` lies outside the band of `CENTERED`'s executed step (derived rules)."""
    return not executed_slopes(CenteredReadout, TRAINED).within(float(centered_readout_reading().get("width")))


TIE_BASE = {"vocab": 16, "d": 32, "classes": 5, "n": COPIES}
TIE_BREAKS = ("drawn", "input", "loss", "rope", "table")     # `tied_copies` variants each breaking the tie one way


# a fixed table scaling the copies alike, varying only along d (`Scale.equivariant_at` per axis)
OFF_AXIS_TABLE = [[1.0 + j % 2 for j in range(TIE_BASE["d"])]]


def tied_copies(breaks: str | None = None, table: list | None = None) -> Graph:
    """Exact copies through a zero-init copy-indexed (grouped) map of growing fan-in, added back, then their mean read
    out by a shared random readout: an exact tie along n. ``breaks`` (`TIE_BREAKS`) breaks it: a per-copy random
    readout of the copies, a graph input on n added to them, a loss boundary on n (read out per copy), a rotation the
    primitives do not read as treating the copies alike or a fixed table scaling each copy by its own entry. ``table``:
    a fixed table scaling the copies (broadcast against them from the trailing axes)."""
    g = Graph()
    vocab, d, n, classes = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=COPIES), g.dim("classes")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    if breaks == "input":
        x = g.add(x, g.input("z", (n, d), encoding="dense"), "fed")
    if breaks == "rope":
        x = g.rope(x, "rotated", over=d)
    table = [[1.0 + k] for k in range(TIE_BASE["n"])] if breaks == "table" else table
    if table is not None:
        x = g.scale(x, ONE, "tabled")
        g.ops[-1].attrs["table_value"] = table
    mixed = g.add(x, g.grouped(x, n, d, "W_tied", zero_init=True), "sum")
    if breaks == "drawn":
        g.loss(g.linear(mixed, classes, "W_out"), CROSS_ENTROPY)
    elif breaks == "loss":
        g.loss(g.linear(mixed, classes, "W_out", over=(d,)), CROSS_ENTROPY)
    else:
        g.loss(g.linear(g.feature_reduce(mixed, n, d, "mean", "mean", (-2,), False), classes, "W_out"), CROSS_ENTROPY)
    return g


def stepped_copies(graph: Graph, base_depth: dict[str, int] | None = None) -> dict[str, torch.Tensor]:
    """Every trainable parameter of ``graph`` after one executed SGD step on its derived rules (float64, `GraphModel`
    at `TIE_BASE` and ``base_depth`` blocks per stream, one batch of random tokens and targets), by name."""
    d = derive_for(graph, SGD)
    torch.manual_seed(0)
    shape = Shape(TIE_BASE, {"width": 1.0, "depth": 1.0}, base_depth or {})
    model = GraphModel(graph, d, parameterize(d, SGD), shape).double()
    logits, _ = model(torch.randint(0, TIE_BASE["vocab"], (4, 3)))
    loss_fn(logits, torch.randint(0, TIE_BASE["classes"], logits[0].shape[:-1])).backward()
    torch.optim.SGD(model.parameters(), lr=0.5).step()
    return {name: model.params[GraphModel.key(name, 0)].detach() for name, p in graph.params.items() if p.trainable}


def copy_spread(graph: Graph, values: dict[str, torch.Tensor], name: str, axis: str) -> float:
    """The largest entry difference between parameter ``name``'s copies along ``axis`` (each of its dims of that name)
    and its first copy."""
    w = values[name]
    dims = [dim.name for dim in graph.params[name].shape]
    return max((w - w.narrow(k, 0, 1)).abs().max().item() for k, dim in enumerate(dims) if dim == axis)


def tie_refuted(graph: Graph) -> Fired:
    """Whether a copy axis the engine decides is an exact tie (`copies.ties`) has a tied trainable parameter (not drawn
    per copy, one dim on the axis: `copies.trained_terms`) whose copies one executed SGD step (`stepped_copies`) leaves
    differing: a tie the execution refutes."""
    tied = [(name, flow.axis) for flow in copies.flows(graph) if flow.tie
            for name, drawn in flow.per_copy.items() if not drawn and graph.params[name].trainable
            and sum(d.name == flow.axis for d in graph.params[name].shape) == 1]
    if not tied:
        return False
    values = stepped_copies(graph)
    return any(copy_spread(graph, values, name, axis) != 0 for name, axis in tied)
