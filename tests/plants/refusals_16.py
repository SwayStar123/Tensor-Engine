"""Planted faults of the architecture fuzzer's referee and spec typing, and of kappa's stencil and width guards."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import torch

from experiments.archfuzz import fixtures, gate, synth
from tensor_engine.errors import LimitRefusal
from tensor_engine.tp import kappa, nulltest
from tensor_engine.tp.series import Saturated
from tensor_engine.tp.width import Limit
from tensor_engine.validate import Check
from tests.plants import Plant, guards
from tests.test_archfuzz import _checks

KEY = ("width", "forward", "h")
LEVEL = gate.ALPHA


# ---- the referee ------------------------------------------------------------------------------------------------
def _confirmed(error: float, se: float = 0.01) -> Check:
    return Check("forward", "h", 0.0, error, se, gate.CONFIRM)


def _measured(error: float):
    """A `gate.referee` look whose every measurement has ``error`` on the suspect."""
    return lambda *args, seeds, first_seed, scale=1: _checks(error, seeds=seeds)


def _found(verdict: str) -> gate.Verdict:
    return gate.Verdict(2, 0, 0, (gate.Finding(KEY, verdict, 0.0, 0.5, 0.01),))


def _verdict_is(kind: str):
    return lambda verdict: verdict.kind == kind


def _delta() -> gate.Look:
    return gate.Look({("width", "delta", "h"): Check("delta", "h", 0.0, 0.5, 0.01, gate.PILOT)})


def _donor(pilot: gate.Look, earlier: gate.Look) -> gate.Looks | None:
    return gate._donor(pilot, list(pilot), [gate.Looks(earlier)])


def _undetermined() -> gate.Look:
    return gate.Look({KEY: Check("forward", "h", float("nan"), 0.3, 0.01, gate.PILOT, undetermined="crossover")})


GATE = {
    "experiments.archfuzz.gate:Verdict.of": Plant(lambda: _found("miss").of("miss"), lambda: _found("pass").of("miss"),
                                                  fired=bool),
    "experiments.archfuzz.gate:gated": (
        Plant(lambda: gate.gated(_undetermined()), lambda: gate.gated(_checks(0.0)), fired=lambda found: not found),
        Plant(lambda: gate.gated(gate.Look({("heads", *KEY[1:]): _confirmed(0.0)})), lambda: gate.gated(_checks(0.0)),
              fired=lambda found: not found)),
    "experiments.archfuzz.gate:excess": Plant(lambda: gate.excess(_confirmed(0.5)),
                                              lambda: gate.excess(_confirmed(0.0)), fired=lambda beyond: beyond > 0),
    "experiments.archfuzz.gate:suspects": Plant(lambda: gate.suspects(_checks(0.5, seeds=gate.PILOT), gate.BAND),
                                                lambda: gate.suspects(_checks(0.1, seeds=gate.PILOT), gate.BAND),
                                                fired=bool),
    "experiments.archfuzz.gate:_powered": Plant(lambda: gate._powered(_confirmed(0.0, float("nan")), gate.BAND, LEVEL),
                                                lambda: gate._powered(_confirmed(0.0), gate.BAND, LEVEL)),
    "experiments.archfuzz.gate:_verdict": Plant(
        lambda: gate._verdict(_confirmed(0.5), _confirmed(0.5), gate.BAND, LEVEL),
        lambda: gate._verdict(_confirmed(0.1), None, gate.BAND, LEVEL),
        fired=lambda verdict: verdict == "miss", silent=lambda verdict: verdict == "pass"),
    "experiments.archfuzz.gate:judge": Plant(
        lambda: gate.judge(_checks(0.5, seeds=gate.PILOT), lambda: _checks(0.5), lambda: _checks(0.5), gate.BAND),
        lambda: gate.judge(_checks(0.1, seeds=gate.PILOT), lambda: _checks(0.1), lambda: _checks(0.1), gate.BAND),
        fired=_verdict_is("miss"), silent=_verdict_is("pass")),
    "experiments.archfuzz.gate:referee": Plant(
        lambda: gate.referee(None, None, None, None, None, look=_measured(0.5)),
        lambda: gate.referee(None, None, None, None, None, look=_measured(0.1)),
        fired=_verdict_is("miss"), silent=_verdict_is("pass")),
    # a donor is refused where the earlier pilot differs or a suspect is an update (measured after a step)
    "experiments.archfuzz.gate:_donor": tuple(
        Plant(fault, lambda: _donor(_checks(0.5, seeds=gate.PILOT), _checks(0.5, seeds=gate.PILOT)),
              fired=lambda donor: donor is None, silent=lambda donor: donor is not None)
        for fault in (lambda: _donor(_checks(0.5, seeds=gate.PILOT), _checks(0.4, seeds=gate.PILOT)),
                      lambda: _donor(_delta(), _delta()))),
}


# ---- the synthesizer's spec typing ------------------------------------------------------------------------------
BASE = synth.from_json(fixtures._module("tokens", fixtures._layer(fixtures._piece("linear")), axes=("width", "depth")))


def _block(*pieces: synth.Piece, **layer) -> dict:
    return {"block": (fixtures._layer(*pieces, **layer),)}


LINEAR = fixtures._piece("linear")
SPECS = [_block(LINEAR, style="pre"), _block(LINEAR, style="pre", norm=fixtures._norm("group")), _block(),
         _block(fixtures._piece("conv")), _block(fixtures._piece("attn", kv=2, fused=True)),
         _block(fixtures._piece("attn", form="mha", rope=True)), _block(fixtures._piece("attn", form="masked")),
         {"final_norm": fixtures._norm("group")}, {"head": BASE.head.having(pool="gap")},
         {"head": BASE.head.having(tied=True, pool="mean")},
         {"stem": BASE.stem.having(kind="vector", positions=True)}, _block(LINEAR, style="plain"),
         {"axes": ("width", "depth", "heads")}, {"axes": ("width",)}, {"writing": ((("block", 0, 0), "einsum"),)}]
SYNTH = {"experiments.archfuzz.synth:_check": guards(synth._check, (BASE,), [(replace(BASE, **f),) for f in SPECS],
                                                     raises=synth.SpecError)}


# ---- kappa's stencil --------------------------------------------------------------------------------------------
def _running(saturates: bool) -> float:
    """`_Line.running` on a forward that saturates a bounded map, or one recording nothing: a stand-in line, so only
    its saturation guard is exercised, not the running-error estimate."""
    def forward(tokens, step, inputs):
        if saturates:
            raise Saturated("input grows like r^1")
    loss = SimpleNamespace(name="y")
    limit = SimpleNamespace(tape=SimpleNamespace(entries=[], clear=lambda: None), forward=forward, params={},
                            graph=SimpleNamespace(loss_inputs=(loss,)), _final_layer=lambda t: 0,
                            values={("y", 0): torch.zeros(4, 2)}, dtype=torch.float64,
                            backward=lambda targets, loss_grads: None)
    line = SimpleNamespace(limit=limit, _at=lambda c: None, joint=(None, None, None), held=2)
    return kappa._Line.running(line, 1e-3)


def _stencil(stuck: bool) -> float:
    """`_within` on a line whose rho is linear in c, or stays put."""
    limit = SimpleNamespace(smooth_reach={})
    line = SimpleNamespace(limit=limit, forward=lambda c: limit.smooth_reach.update(n=1.0 if stuck else abs(c)))
    return kappa._within(line, 1.0)


def _noise(quantised: bool) -> tuple[float, float]:
    """ECnoise on logits constant over the window (one rounding cell), or linear in c."""
    base = torch.arange(1.0, 5.0, dtype=torch.float64)
    line = SimpleNamespace(forward=lambda c: base if quantised else c * base)
    return kappa._noise(line, 1e-3, base, None)


ONES = torch.ones(4, dtype=torch.float64)
BOX = kappa._Box(1.0, 2.0)
KAPPA = {
    "tensor_engine.tp.kappa:_Box.__truediv__": guards(kappa._Box.__truediv__, (BOX, BOX),
                                                      [(BOX, kappa._Box(-1.0, 1.0))], raises=LimitRefusal),
    "tensor_engine.tp.kappa:_Line.running": Plant(lambda: _running(True), lambda: _running(False),
                                                  raises=LimitRefusal),
    "tensor_engine.tp.kappa:_checked": guards(kappa._checked, (1e-300,), [(0.0,)], raises=LimitRefusal),
    "tensor_engine.tp.kappa:_noise.<locals>.level": Plant(lambda: _noise(True), lambda: _noise(False),
                                                          raises=LimitRefusal),
    "tensor_engine.tp.kappa:_resolved": guards(kappa._resolved, (ONES, kappa.RESOLUTION * ONES, 1e-3, "logits"),
                                               [(ONES, 2 * kappa.RESOLUTION * ONES, 1e-3, "logits")],
                                               raises=LimitRefusal),
    "tensor_engine.tp.kappa:_within": Plant(lambda: _stencil(True), lambda: _stencil(False), raises=LimitRefusal),
    "tensor_engine.tp.nulltest:threshold": guards(nulltest.threshold, (10, 0.05), [(1, 3.0)]),
    "tensor_engine.tp.width:Limit.__post_init__": guards(Limit, (0.0, 1.0, "derived"), [(1.0, 0.0, "derived")]),
}

PLANTS = GATE | SYNTH | KAPPA
