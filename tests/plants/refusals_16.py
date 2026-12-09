"""Planted faults of the architecture fuzzer's referee and spec typing, and of the TP null test's threshold."""
from __future__ import annotations

from dataclasses import replace


from experiments.archfuzz import fixtures, gate, synth
from tensor_engine.tp import nulltest
from tensor_engine.validate import Check, Finding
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


def _undetermined() -> gate.Look:
    return gate.Look({KEY: Check("forward", "h", float("nan"), 0.3, 0.01, gate.PILOT, undetermined="crossover")})


GATE = {
    "experiments.archfuzz.gate:Verdict.of": Plant(lambda: _found("miss").of("miss"), lambda: _found("pass").of("miss"),
                                                  fired=bool),
    "experiments.archfuzz.gate:gated": (
        Plant(lambda: gate.gated(_undetermined()), lambda: gate.gated(_checks(0.0)), fired=lambda found: not found),
        Plant(lambda: gate.gated(gate.Look({("heads", *KEY[1:]): _confirmed(0.0)})), lambda: gate.gated(_checks(0.0)),
              fired=lambda found: not found),
        Plant(lambda: gate.gated(gate.Look({("width", "damped", "h"): replace(_confirmed(0.0), quantity="damped")})),
              lambda: gate.gated(_checks(0.0)), fired=lambda found: not found)),
    "experiments.archfuzz.gate:excess": Plant(lambda: gate.excess(_confirmed(0.5)),
                                              lambda: gate.excess(_confirmed(0.0)), fired=lambda beyond: beyond > 0),
    "experiments.archfuzz.gate:suspects": Plant(lambda: gate.suspects(_checks(0.5, seeds=gate.PILOT), gate.BAND),
                                                lambda: gate.suspects(_checks(0.1, seeds=gate.PILOT), gate.BAND),
                                                fired=bool),
    "experiments.archfuzz.gate:failed": Plant(
        lambda: gate.failed({KEY: Finding("forward", "h", "RMS 0 along width", "zero", True)}, zero=True),
        lambda: gate.failed({KEY: Finding("forward", "h", "RMS 0 along width", None, True)}, zero=True), fired=bool,
        silent=lambda keys: not keys),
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
TP = {
    "tensor_engine.tp.nulltest:threshold": guards(nulltest.threshold, (10, 0.05), [(1, 3.0)]),
}

PLANTS = GATE | SYNTH | TP
