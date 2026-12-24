"""Planted faults of the concrete soundness oracle: each probe refutes `tests.test_soundness`'s wrong declaration."""
from __future__ import annotations

import contextlib
import functools
from unittest import mock

import torch

from tensor_engine import parameterize, soundness
from tensor_engine.calculus import ADAM
from tensor_engine.index_maps import IndexMap, Map
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _inputs, at_measurement, derive_for
from tests.plants import Plant
from tests.test_soundness import PLANTED, _corpus, keyed_mix_site, plain_softmax_site

# fact -> its first planted wrong declaration (kind, `Primitive` attribute, value)
FAULTS = {}
for fact, kind, attribute, value in PLANTED:
    FAULTS.setdefault(fact, (kind, attribute, value))
# corpus graphs searched first: the only one executing the planted kind, or the one declaring the fact; else the
# graph of the first refuted (fault) and first probed (clean) site in corpus order, so neither search builds the
# graphs before it (`unchecked_extent`: the first with an output whose extent cannot be compared)
FIRST = {"noise_channel": ("conformance dropout",),
         "entry_ceiling": ("nonpositive entries",),
         "changes": ("mlp2_relu", "eps-free norms"),
         "fixed_sums": ("mlp2_relu", "post_norm"),
         "unchecked_extent": ("conformance spatial_pool",)}


@functools.cache
def _entries() -> dict:
    """Corpus name -> (graph builder, base sizes, base depths, positions), in `_corpus`'s order."""
    return {name: rest for name, *rest in _corpus()}


@functools.cache
def _built(name: str) -> list:
    """The executed sites of corpus graph ``name`` (float64, batch 2), as `tests.test_soundness.sites`."""
    make, base, depth, seq = _entries()[name]
    d = derive_for(at_measurement(make(), base, depth, batch=2, seq=seq), ADAM)
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, AxisRatios(), depth)).double()
    model.tape = []
    drawn = _inputs(d.graph, model.shape, 2, seq)
    model(None, inputs={k: v.double() if v.is_floating_point() else v for k, v in drawn.items()})
    return soundness.sites(model, model.tape)


@functools.cache
def _kinds(name: str) -> frozenset[str]:
    """The op kinds corpus graph ``name`` builds (nothing derived)."""
    return frozenset(op.kind for op in _entries()[name][0]().ops)


def _first(call, stop, kind=None, first=(), patch=contextlib.nullcontext):
    """``call`` on the corpus' sites (of ``kind``; graphs ``first`` first, then those building ``kind``), each graph
    built before ``patch`` is entered, until ``stop`` holds of its return: that return (else the last)."""
    found = None
    holding = (name for name in _entries() if kind is None or kind in _kinds(name))
    for name in dict.fromkeys((*first, *holding, *_entries())):
        sites = [site for site in _built(name) if kind is None or site.op.kind == kind]
        with patch():
            for site in sites:
                if stop(found := call(site)):
                    return found
    return found


def _refutes(found) -> bool:
    return isinstance(found, list) and bool(found)


def _probed(found) -> bool:
    return isinstance(found, list)


def _any_refuted(found: dict) -> bool:
    return any(map(_refutes, found.values()))


def _wrong(fact: str):
    """``fact``'s planted wrong declaration, as a patch of its kind's `Primitive` class; and the kind."""
    kind, attribute, value = FAULTS[fact]
    return functools.partial(mock.patch.object, type(PRIMITIVES[kind]), attribute, value), kind


def _probe(fact: str, check) -> Plant:
    """The fault: the first site of the planted kind ``check`` refutes; the clean case: the first site it probes
    (unrefuted on the corpus, `tests.test_soundness`)."""
    patch, kind = _wrong(fact)

    def call(site):
        with torch.no_grad():
            return check(site)
    first = FIRST.get(fact, ())
    return Plant(lambda: _first(call, _refutes, kind, first, patch), lambda: _first(call, _probed, None, first))


def _whole() -> Plant:
    """`soundness.check` of one fact refutes the planted elementwise softmax; every fact a site declares holds."""
    patch, kind = _wrong("elementwise")
    return Plant(lambda: _first(lambda site: soundness.check(site, ("elementwise",)), _any_refuted, kind, (), patch),
                 lambda: _first(soundness.check, bool), fired=_any_refuted,
                 silent=lambda found: not _any_refuted(found))


def _unchecked(comparable: bool):
    """`soundness.unchecked_extent` of the first corpus output whose derived extent it can (or cannot) compare with
    execution: None, or why not (an underived extent's)."""
    for name in dict.fromkeys((*FIRST["unchecked_extent"], *_entries())):
        for site in _built(name):
            found = soundness.unchecked_extent(site, site.op.output, site.run())
            if (found is None) == comparable:
                return found
    raise AssertionError(f"no corpus output {'with' if comparable else 'without'} a comparable extent")


def _keyed_mix(plant: bool):
    site = keyed_mix_site()
    if not plant:
        return soundness.check_index_map(site)
    with mock.patch.object(type(PRIMITIVES["mix"]), "index_map",
                           lambda self, op: IndexMap((Map(), Map(keys="all", passes=True)), None)):
        return soundness.check_index_map(site)


def _premised_key_support(plant: bool):
    site = plain_softmax_site(4, window=2)
    if not plant:
        return soundness.check_index_map(site)
    owner = type(PRIMITIVES["softmax"])
    run = owner.run

    def drop_supported_row(self, op, xs, w, ctx):
        # Row 0 has one visible key; it must not excuse a dropped read at row 1.
        y = run(self, op, xs, w, ctx)
        return torch.cat([y[:, :1], y[:, 1:2].detach(), y[:, 2:]], dim=1)

    with mock.patch.object(owner, "run", drop_supported_row):
        return soundness.check_index_map(site)


PLANTS = {f"tensor_engine.soundness:{check.__name__}": _probe(fact, check) for fact, check in soundness.CHECKS.items()}
PLANTS["tensor_engine.soundness:unchecked_extent"] = Plant(lambda: _unchecked(False), lambda: _unchecked(True),
                                                           fired=lambda why: why is not None,
                                                           silent=lambda why: why is None)
PLANTS["tensor_engine.soundness:check"] = _whole()
PLANTS["tensor_engine.soundness:check_index_map"] = (
    PLANTS["tensor_engine.soundness:check_index_map"],
    Plant(lambda: _keyed_mix(True), lambda: _keyed_mix(False), fired=_refutes,
          silent=lambda found: found == []),
    Plant(lambda: _premised_key_support(True), lambda: _premised_key_support(False), fired=_refutes,
          silent=lambda found: found == []),
)
