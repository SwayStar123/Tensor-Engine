"""Planted faults of the scalar, certified-rounding, depth-law, stream-finding, rewrite, depth-read and kappa refusals."""
from __future__ import annotations

import functools
import math
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import fx, nn

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine._scalar import finite_real, full_rank_rms_width, integer_count
from tensor_engine.calculus import Elementwise
from tensor_engine import certified
from tensor_engine.certified import BEYOND, LARGEST, directed, nearest, sign
from tensor_engine.coverage import _cell
from tensor_engine.decay_reading import DecayReading, DecayRun
from tensor_engine.depth_law import RunCoherence
from tensor_engine.effective_positions import declared
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import canonical_graph, stream_inputs, stream_positions
from tensor_engine.fx_rewrites import narrows_as_slices, stacks_as_cat, summed_stacks_promote_nothing
from tensor_engine.init_law import InitLaw
from tensor_engine.primitives.depth_read import key_share, query_moments
from tensor_engine.primitives.expand import check_repeat
from tensor_engine.rules_data import _load_conformance
from tensor_engine.sde import Undetermined
from tensor_engine.solve import state_reads
from tensor_engine.torch_bridge import _decay_range
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tests.frontend_cases import Carried, carried_example
from tests.plants import Plant, guards
from tests.test_depthmix import _unwritten_read
from tests.test_frontend_cases import block_of
from tests.test_frontend_reach import _recorded
from tests.tp_kappa_helpers import MLP_BASE, _model, mlp


# ---- scalars, rounding, the depth law -----------------------------------------------------------------------------
P_EFF = declared(50.0, "a plant's declared P_eff")


def _interval(low: int, high: int, is_exactly=None, run: bool = True):
    """`certified.nearest` of the interval [low, high] at every precision (``run``: else the interval itself)."""
    def value(a):
        return Decimal(low), Decimal(high)
    return nearest(value, is_exactly) if run else value


SCALARS = {
    "tensor_engine._scalar:integer_count": guards(functools.partial(integer_count, minimum=1), (3,),
                                                  {(True,): TypeError, (0,): ValueError}),
    "tensor_engine._scalar:full_rank_rms_width": guards(full_rank_rms_width, (2, 3), [(0, 3)]),
    "tensor_engine._scalar:finite_real": guards(finite_real, (1.5,), {("1.5",): TypeError, (math.inf,): ValueError}),
    "tensor_engine.certified:nearest": guards(_interval, (3, 3), [
        (10 ** 400, 10 ** 400), (int(LARGEST), int(BEYOND), lambda middle: True), (1, 2)], slow=True),
    "tensor_engine.certified:directed": guards(lambda low, high: directed(_interval(low, high, run=False), True),
                                               (3, 3), [(1, 2)], slow=True),
    "tensor_engine.certified:sign": guards(lambda low, high: sign(_interval(low, high, run=False)), (1, 2),
                                           [(-1, 1)], slow=True),
    "tensor_engine.certified:_floor": guards(   # 10^6000.5: no precision up to CAP brings it within a few integers
        lambda g: certified._floor([(Fraction(10), g)]), (Fraction(5, 2),), [(Fraction(12001, 2),)], slow=True),
    "tensor_engine.calculus:Elementwise.action_law": (
        Plant(lambda: Elementwise().action_law(None, P_EFF),
              lambda: Elementwise().action_law(None, P_EFF, damping=0.5), raises=ValueError),
        Plant(lambda: Elementwise(damped=False).action_law(None, P_EFF, damping=0.5),
              lambda: Elementwise(damped=False).action_law(None, P_EFF), raises=ValueError)),
    "tensor_engine.coverage:_cell": guards(
        lambda why: _cell("W", "lr", [("q", "n")], {}, 0.05, why, None), ({("q", "n"): "not measured here"},),
        [({},)]),
    "tensor_engine.decay_reading:DecayRun.__post_init__": guards(
        DecayRun, (1e-2, 0.1, 40), {(1e-2, 0.1, 40, 1): TypeError, (0.0, 0.1, 40): ValueError}),
    "tensor_engine.depth_law:RunCoherence._operands": guards(
        RunCoherence(Fraction(3, 4), Fraction(1))._operands, (8, 4), [(0, 4), (math.inf, 4)]),
    "tensor_engine.depth_law:RunCoherence.admit": guards(
        RunCoherence(Fraction(3, 4), Fraction(1)).admit, (8, 4), [(2, 4)]),     # rho_T = 3/4 (2/4)^-1 = 3/2
    "tensor_engine.primitives.expand:check_repeat": guards(
        lambda grown, have, want: check_repeat("expand x", _dims()[grown], _dims()[False], have, want),
        (False, 2, 4), [(True, None, None), (False, 2, 3)]),
    "tensor_engine.rules_data:_load_conformance": guards(
        _load_conformance, ([{"axis": "width", "outcome": "passed", "why": "measured"}], "W.lr"),
        [("passed", "W.lr"), ([{"axis": "width", "outcome": "nowhere", "why": "measured"}], "W.lr")]),
}


@functools.cache
def _dims():
    """By growing: a dim growing with width and a constant one."""
    g = Graph()
    return {True: g.dim("grown", width=1), False: g.dim("fixed")}


# ---- the frontend and its rewrites --------------------------------------------------------------------------------
class _Padded(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        return F.pad(x, self.pad)


def _canonical(pad):
    return canonical_graph(_Padded(pad), (torch.randn(2, 3, 4, 5),))


@functools.cache
def _nodes(depth: int, memory_first: bool = False, mixed: bool = False) -> tuple:
    """`Carried`'s canonical nodes at ``depth``; ``mixed``: its second block alone adds ``memory`` first."""
    model = Carried(32, depth, memory_first)
    if mixed:
        model.blocks[1].memory_first = True
    return tuple(canonical_graph(model, carried_example(model))[0].graph.nodes)


def _carried(depth: int = 1, deeper=None):
    """`stream_inputs` of `Carried` at ``depth``, the stream's positions read from the ``deeper`` build (None: none)."""
    return stream_inputs(_nodes(depth), block_of, {} if deeper is None else stream_positions(_nodes(*deeper), block_of))


def _narrow(bounds):
    return narrows_as_slices(fx.symbolic_trace(bounds))


def _summed(dtype):
    gm = stacks_as_cat(fx.symbolic_trace(lambda a, b: torch.stack([a, b]).sum(0)))
    values = [torch.tensor([v], dtype=dtype) for v in (2, 1)]
    return summed_stacks_promote_nothing(gm, _recorded(gm, *values))


FRONTEND = {
    "tensor_engine.frontend:_canonical": guards(_canonical, ((1, 1),), [((1, True),)], raises=FrontendError),
    "tensor_engine.frontend:stream_positions": Plant(
        lambda: stream_positions(_nodes(2, mixed=True), block_of), lambda: stream_positions(_nodes(2), block_of),
        raises=FrontendError),
    "tensor_engine.frontend:stream_inputs": guards(_carried, (1, (2,)), [(1, (2, True)), (1, None)],
                                                    raises=FrontendError),
    "tensor_engine.fx_rewrites:narrows_as_slices": guards(_narrow, (lambda x, n: torch.narrow(x, -1, 1, n),), [
        (lambda x, n: torch.narrow(x, n, 0, 1),), (lambda x, n: torch.narrow(x, -1, n, 2),)],
        raises=FrontendError),
    "tensor_engine.fx_rewrites:summed_stacks_promote_nothing": guards(_summed, (torch.float32,), [(torch.uint8,)],
                                                                      raises=FrontendError),
}


# ---- depth reads, the state reading, the decay range, kappa ------------------------------------------------------
def _read_stack(after: int = 1) -> tuple[Graph, dict]:
    """A depth stack whose block reads it twice (the second with the first branch's write as its partial), pushes the
    branches' sum and is read ``after`` times after the block; with the tensor names `query_moments` reads."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    embed = g.linear(g.input("tokens", vocab), d, "embed")
    stack = g.depth_stack(embed, "stack", depth=Mono.of(depth=1))
    y = g.linear(g.norm(g.depth_read(stack, "read"), "ln"), d, "W_1")
    z = g.linear(g.norm(g.depth_read(stack, "read_partial", partial=y), "ln_partial"), d, "W_2")
    written = g.add(y, z, "sum")
    pushed = g.depth_push(stack, written, "push")
    outs = [g.depth_read(pushed, f"read_out{i}") for i in range(after)]
    out = outs[0] if after == 1 else g.add(*outs, "outs")
    g.loss(g.linear(g.norm(out, "ln_f"), vocab, "unembed"))
    return g, {"start": stack.producer, "embed": embed.name, "partial": y.name, "written": written.name}


def _moments(after: int = 1, partial: float = 1.0, written: float = 2.0):
    """`query_moments` at the predicted RMS of the partial and the written sum given (growing: ``written`` above it)."""
    g, names = _read_stack(after)
    rms = {names["embed"]: [1.0], names["partial"]: [partial], names["written"]: [written]}
    model = SimpleNamespace(graph=g, predicted_rms=lambda seq: rms, ctx=SimpleNamespace(numel=lambda dims: 4))
    return query_moments(model, names["start"], 8, cosines=False)


def _share(rms, features):
    with np.errstate(invalid="ignore", divide="ignore"):    # a zero share's control variate is 0 / 0
        return key_share(rms, features)


@functools.cache
def _partial_read():
    return derive_for(_unwritten_read(partial=True), ADAM, Assumptions(gradient_scale="init"))


@functools.cache
def _underived():
    model = _model(mlp(), ADAM, MLP_BASE)
    model.derivation = None
    return model


def _estimate(replicas: int = 12, virtual: int = 8):
    """`kappa.estimate` on a model carrying no derivation (refused as undetermined before any run)."""
    return kappa.estimate(_underived(), _underived(), "W_in", "W_h", ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=4,
                          data=DataLaw(), run=kappa.Run(), replicas=replicas, pilot=replicas, virtual=virtual)


def _unrun(derivation=object(), unit=False, init_law=InitLaw.GAUSSIAN):
    return kappa._unrun(SimpleNamespace(derivation=derivation, unit=unit, init_law=init_law,
                                        graph=SimpleNamespace(params={})))


def _range(reading=DecayReading.HORIZON, ratios=None, lr=1e-2):
    return _decay_range(SimpleNamespace(decay_reading=reading, step_share=Undetermined("not derived")),
                        ratios or {"width": 1.0}, lr, 1e-2, 0.1, 100)


DEPTH_READS = {
    # one feature: the keys are signs, so two equal sources cancel in some draw; 1 + 2 never does, but its share is 0
    "tensor_engine.primitives.depth_read:key_share": guards(_share, ([2.0, 2.0], 4), [([1.0, 1.0], 1),
                                                                                      ([1.0, 2.0], 1)]),
    "tensor_engine.primitives.depth_read:query_moments": guards(_moments, (), [(2,), (1, 2.0, 1.0)]),
    "tensor_engine.solve:state_reads": Plant(
        lambda: state_reads(_unwritten_read(), SimpleNamespace(assumptions=Assumptions())),
        lambda: state_reads(_partial_read().graph, _partial_read()), raises=DerivationError),
    "tensor_engine.torch_bridge:_decay_range": (
        Plant(lambda: _range(None), _range), Plant(lambda: _range(lr=20.0), _range),
        Plant(lambda: _range(ratios={"width": 2.0}), _range)),
    "tensor_engine.tp.kappa:_unrun": (
        Plant(lambda: _unrun(None), _unrun), Plant(lambda: _unrun(unit=True), _unrun),
        Plant(lambda: _unrun(init_law=next(law for law in InitLaw if law is not InitLaw.GAUSSIAN)), _unrun)),
    "tensor_engine.tp.kappa:estimate": guards(_estimate, (), [(1,), (12, 0)]),
}

PLANTS = SCALARS | FRONTEND | DEPTH_READS
