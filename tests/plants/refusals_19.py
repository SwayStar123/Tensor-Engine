"""Planted faults of the wave-7 frontend rewrites', the refused rules' and the residual's layout checks."""
from __future__ import annotations

import dataclasses
import functools
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, Graph, derive_for, parameterize, parts, solve, trace
from tensor_engine.assumptions import NotDerived
from tensor_engine.calculus import Rotated
from tensor_engine.crossover import DIAGNOSTIC_CROSSOVER_CONSTANT
from tensor_engine.errors import DerivationError, EngineBug, FirstStepRefused, FrontendError, UnsupportedMeasurementError
from tensor_engine.fx_ops import call_key
from tensor_engine.liveness import Unexecuted, executed
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.route import Run, SelectionTail, executed_bias
from tensor_engine.rules_data import _load_claims, _load_contract, _load_refused, _load_refuted
from tensor_engine.step_constants import Stat
from tensor_engine.use_kernels import Uses
from tests.frontend_cases_maps import AXES, FEATURES, tokens_example
from tests.frontend_cases_params import HeadSkip
from tests.frontend_cases_split import Unpatchify, image_example
from tests.frontend_cases_params import HEADDIM, Pair
from tests.frontend_cases_params import tokens_example as params_example
from tests.plants import Plant, calls, guards
from tests.test_executor import _residual_layout, _residual_run
from tests.test_frontend_reach import _joined, _latent_rules, _scalar_written, _written, _Block, _halves
from tests.test_fused_slices import Attention, derived


def _act_first_step(variance):
    """A relu's first step over two positions whose variances are ``variance`` (refused where they differ)."""
    graph = Graph()
    x = graph.input("a", graph.dim("w", width=1), encoding="dense")
    within = np.diag(np.asarray(variance, dtype=float))
    uses = Uses(within, np.zeros((2, 2)))
    sc = SimpleNamespace(uses_of=lambda stat: uses, state=lambda stated: None)
    return PRIMITIVES["act"].first_step(graph.act(x, "relu").producer, [Stat(1.0, uses=uses, positions=2)], None, sc)


TOKENS = {"x": "BTF"}
HALF = Fraction(1, 2)
NO_RULE = "absent"


class _Mapped(nn.Module):
    """A projection of the tokens, mapped by ``form(h)``, read out by a linear map."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.inp = nn.Linear(FEATURES, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.out(self.form(self.inp(x)))


def _mapped(form):
    return trace(lambda width: _Mapped(width, form), tokens_example, None, TOKENS, axes=AXES)


# the maps `_addcmul` and `_clamp` read: each fault is refused at its own line, the clean one traces
ADDCMUL = {
    "clean": lambda h: torch.addcmul(h, h, torch.relu(h), value=0.5),
    "out": lambda h: torch.addcmul(h, h, h, out=torch.empty_like(h)),
    "computed value": lambda h: torch.addcmul(h, h, h, value=h.shape[-1]),
}
CLAMPS = {
    "clean": lambda h: h.clamp_min(0.0),
    "out": lambda h: torch.clamp(h, min=0.0, out=torch.empty_like(h)),
    "read in place": lambda h: h.clamp_(-1.0, 1.0) + h,
    "tensor bound": lambda h: torch.clamp(h, min=torch.zeros_like(h)),
    "nan bound": lambda h: h.clamp_min(float("nan")),
    "no finite bound": lambda h: torch.clamp(h, -float("inf"), float("inf")),
    "other bound": lambda h: torch.clamp(h, -2.0, 3.0),
}


class _Repeated(nn.Module):
    """``HeadSkip``'s per-head skip D copied to each channel by ``form(D, h)``."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.inp = nn.Linear(3, width, bias=False)
        self.D = nn.Parameter(torch.ones(width // HEADDIM))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        return self.out(self.form(self.D, self.inp(u)))


REPEATS = {
    "clean": lambda D, h: D.repeat_interleave(HEADDIM) * h,
    "another keyword": lambda D, h: D.repeat_interleave(HEADDIM, output_size=D.numel() * HEADDIM) * h,
    "another shape": lambda D, h: h.sum(-1, keepdim=True) * D.repeat_interleave(HEADDIM),
}


def _repeated(form):
    return trace(lambda width: _Repeated(width, form), params_example, None, {"u": "BTF"}, axes=AXES)


def _split(spelling):
    return trace(lambda width: Pair(width, spelling=spelling), params_example, None, {"u": "BTF"}, axes=AXES)


def _skip(spelling):
    return trace(lambda width: HeadSkip(width, spelling=spelling), params_example, None, {"u": "BTF"}, axes=AXES)


def _unpatchified(form):
    return trace(lambda width: Unpatchify(width, form), image_example, None, {"x": "BCHW"}, axes={"width": (32, 64)})


def _pooled():
    """Two pooled features written into every position of a fresh tensor: tiles at one position only."""
    body = _halves(lambda y: (y.mean(1, keepdim=True), y.amax(1, keepdim=True)))
    return trace(lambda width: _Block(width, body), lambda m: (torch.randn(2, 1, m.width),), (8, 16), {"x": "BTF"})


def _layout_graph() -> Graph:
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    x.layout = ("batch", 3, x.dims[0])
    g.loss(g.linear(g.linear(x, g.dim("d", width=1), "W"), g.dim("out"), "W_o"))
    return g


def _bias(flagged: bool):
    g = Graph()
    members = g.dim("members", base_size=4)
    scores = g.input("scores", members, encoding="dense")
    values = g.input("values", (members, g.dim("n", width=1)), encoding="dense")
    op = g.route(scores, values, members, g.dim("top", base_size=2), "routed", selection_bias=flagged).producer
    return executed_bias(op, None)


@functools.cache
def _mlp_derived():
    return derive_for(mlp(2), ADAM)


def _named(name: str | None):
    """`parameterize` of the MLP's derivation with a refusal naming ``name`` (None: a parameter it has a rule for)."""
    d = _mlp_derived()
    name = next(iter(d.params)) if name is None else name
    return parameterize(dataclasses.replace(d, issues=[*d.issues, NotDerived("a test refusal", (name,))]), ADAM)


def _misfiled(convention: bool):
    """`parameterize` of the MLP's derivation, a convention filed among its premises if ``convention``."""
    d = _mlp_derived()
    return parameterize(dataclasses.replace(d, stated=(*d.stated, DIAGNOSTIC_CROSSOVER_CONSTANT)) if convention else d,
                        ADAM)


def _logged(pruned: bool):
    """`SolveLog.of` the derivation `derive` made under a live log, its pruning trace dropped unless ``pruned``."""
    with solve.solve_log() as log:
        d = derive_for(mlp(2), ADAM)
    return log.of(d if pruned else dataclasses.replace(d, pruning=None))


@functools.cache
def _maxima_call() -> tuple[tuple, dict]:
    """`parts.check`'s call of `solve.maxima_alone` on a fused projection without its output."""
    d = derived(lambda width: Attention(width, out_proj=False))[1]
    return calls(solve, "maxima_alone", lambda: parts.check(d))[0]


def _maxima(running: bool):
    args, kwargs = _maxima_call()
    with solve.solve_log() as log:
        if running:
            log.running = solve.LoggedSolve()
        return solve.maxima_alone(*args, **kwargs)


def _tail_refusal(steps=(1, 1), why=None, blind=()):
    """A tail of c = 1024 at the base build, its eps moved to twice the batch: inside for a short declared run."""
    tail = SelectionTail("w", (Fraction(1024), (("batch", Fraction(1)),)), (Fraction(4096), (("batch", Fraction(1)),)),
                         (Fraction(4), ()), why, blind)
    return tail.refusal({}, {"batch": 2, **{axis: 2 for axis in blind}}, steps)


PLANTS = {
    "tensor_engine.fx_ops:call_key": (
        Plant(lambda: call_key("output", None), lambda: call_key("call_method", "relu"), fired=lambda key: key is None,
              silent=lambda key: key == "relu"),),
    "tensor_engine.fx_rewrites:_addcmul": tuple(
        Plant(lambda f=f: _mapped(ADDCMUL[f]), lambda: _mapped(ADDCMUL["clean"]), raises=FrontendError)
        for f in ("out", "computed value")),
    "tensor_engine.fx_rewrites:_clamp": tuple(
        Plant(lambda f=f: _mapped(CLAMPS[f]), lambda: _mapped(CLAMPS["clean"]), raises=FrontendError)
        for f in CLAMPS if f != "clean"),
    "tensor_engine.fx_rewrites:canonical_depth_to_space": Plant(
        lambda: _unpatchified("pixel_shuffle_computed"), lambda: _unpatchified("pixel_shuffle"), raises=FrontendError),
    "tensor_engine.fx_rewrites:parameter_repeats_as_broadcast": (
        Plant(lambda: _repeated(REPEATS["another keyword"]), lambda: _repeated(REPEATS["clean"]), raises=FrontendError),
        Plant(lambda: _skip("linear"), lambda: _skip("repeat_interleave"), raises=FrontendError),
        Plant(lambda: _repeated(REPEATS["another shape"]), lambda: _repeated(REPEATS["clean"]),
              raises=FrontendError)),
    "tensor_engine.fx_rewrites:parameter_splits_as_indexing": Plant(
        lambda: _split("empty_read"), lambda: _split("split"), raises=FrontendError),
    "tensor_engine.fx_rewrites:slice_writes_as_cat": (
        Plant(_pooled, lambda: _latent_rules(_written), raises=FrontendError),
        Plant(lambda: _latent_rules(_scalar_written), lambda: _latent_rules(_joined), raises=FrontendError)),
    "tensor_engine.calculus:Rotated._unmodelled": (
        Plant(lambda: Rotated(right=False, rank="one")._unmodelled("full"),
              lambda: Rotated(rank="one", spread=HALF)._unmodelled("one")),
        Plant(lambda: Rotated(rank="one", spread=HALF)._unmodelled("full"),
              lambda: Rotated(rank="one", spread=HALF)._unmodelled("one"))),
    "tensor_engine.liveness:executed.<locals>.axes": guards(
        lambda layout: executed(_layout_graph(), layouts={"x": layout}), ((0, 1),), [((0, 1, 2, 3),)], Unexecuted),
    "tensor_engine.parameterization:parameterize": (
        *guards(_named, (None,), [(NO_RULE,)], DerivationError),
        *guards(lambda optimizer: parameterize(_mlp_derived(), optimizer), (ADAM,), [("adam",)], raises=TypeError),
        *guards(_misfiled, (False,), [(True,)], EngineBug)),
    "tensor_engine.primitives.residual:Residual.residual": guards(_residual_layout, ("scores", "stream"),
                                                                  [("x", "scores"), ("scores", "x")], ValueError),
    "tensor_engine.primitives.residual:Residual.defn.<locals>.execute": guards(_residual_run, ((2, 2, 2, 5),), [
        ((2, 2, 5),), ((2, 2, 5), (2, 2, 2, 5), "permuted scores"), ((2, 2, 2, 5), (2, 2, 5), "x", "permuted scores")],
                                                             UnsupportedMeasurementError),
    "tensor_engine.primitives.route:executed_bias": guards(_bias, (False,), [(True,)]),
    "tensor_engine.primitives.route:Run.__post_init__": guards(Run, (Fraction(5, 4), math.floor), [
        (Fraction(5, 4), round), (Fraction(5, 4), math.trunc)], ValueError),
    "tensor_engine.primitives.route:SelectionTail.refusal": tuple(
        Plant(lambda f=fault: _tail_refusal(**f), _tail_refusal, fired=lambda r: r is not None,
              silent=lambda r: r is None)
        for fault in ({"steps": (10 ** 60,) * 2}, {"steps": None}, {"steps": Fraction(1)}, {"why": "coupled"},
                      {"blind": ("seq",)})),
    "tensor_engine.rules_data:_load_claims": guards(_load_claims, (["sign_update_coherence"], "W"), [
        ("sign_update_coherence", "W"), ([1], "W")]),
    "tensor_engine.rules_data:_load_contract": guards(_load_contract, ({"optimizer": "adam", "update": ["u"]}, "W"), [
        ({"optimizer": "adam"}, "W"), ({"optimizer": "adam", "update": "u"}, "W"),
        ({"optimizer": "adam", "update": []}, "W"), ({"optimizer": "adam", "update": [""]}, "W"), ({"optimizer": "", "update": ["u"]}, "W"), ("adam", "W")]),
    "tensor_engine.rules_data:_load_refused": guards(_load_refused, (["why"], "W"), [
        ("why", "W"), ([""], "W"), ([1], "W")]),
    "tensor_engine.rules_data:_load_refuted": guards(_load_refuted, ([["y", "p"]], "W"), [
        ("why", "W"), ([["y"]], "W"), ([["y", 1]], "W")]),
    "tensor_engine.primitives.act:Act.first_step": guards(_act_first_step, ([1., 1.],), [([1., 4.],)],
                                                          FirstStepRefused),
    "tensor_engine.solve:SolveLog.of": guards(_logged, (True,), [(False,)]),
    "tensor_engine.solve:maxima_alone": guards(_maxima, (False,), [(True,)], EngineBug),
}
