"""Plants of the first-step rules through index maps and sums (`tensor_engine.step_transport` and the term reader that
hands it the entry map)."""
from __future__ import annotations

from dataclasses import replace
from unittest import mock
from types import SimpleNamespace

import numpy as np

from tensor_engine import provenance
from tensor_engine.defn import diff, entry_map, term
from tensor_engine.calculus import ADAM
from tensor_engine.defn.entry_map import EntryMap
from tensor_engine.defn.linear_step import _transported, step_rule
from tensor_engine.along import Along
from tensor_engine.primitives import of
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.reshape import _pick
from tensor_engine.step_constants import Stat
from tensor_engine.step_transport import moved_rule
from tests.plants import Plant
from tensor_engine.use_kernels import Uses
from tests.step_constants_cases import _expand_graph, predict
from tests.test_first_step_respellings import IDENTITY, _core, _moved, _moves, _swap

REFUSED = UnsupportedFirstStepError
EXPAND_BASE = {"vocab": 64, "d": 64, "n": 4, "c": 64}
SOURCE = dict(rms=1.2, rho=0.2, positions=3, along=Along(0.0))
PROJECTED = dict(along=Along(0.0, np.eye(2)), projected=True)


def _rule(kind, out=lambda t: t, **source):
    op, defn, _, sc = _moved(kind, out)
    return step_rule(defn, op, [Stat(**{**SOURCE, **source})], sc)


def _back(kind, **gradient):
    return _rule(kind).backward(Stat(1.0, **gradient))


def _read(spell=lambda core: core):
    """`_transported` of the sum's core term as ``spell`` writes it."""
    op, defn, xs, sc = _moved("sum")
    return _transported(spell(_core(defn.out)), diff.adjoint(defn), op, xs, sc)


def _twice(core):
    red = next(n for n in term.walk(core) if isinstance(n, term.Red))
    return _swap(core, red, replace(red, over=(red.over[0],) * 2))


def _shuffled(core):
    labels = core.labels
    return term.move((*labels[:2], *reversed(labels[2:])), IDENTITY, core)


def _picked(core):
    return _pick(core, 1, [0, 2, 2])


def _positions(selected, variance):
    """`moved_rule` of a position pick whose positions carry ``variance``."""
    op, _, _, sc = _moved("pick")
    uses = Uses(np.full((3, 3), variance), np.zeros((3, 3)))
    emap = EntryMap(np.array(selected), None, (), ())
    return moved_rule(SimpleNamespace(uses_of=lambda stat: uses), op, Stat(1.0, positions=3), emap)


def _expand_constants():
    return predict(_expand_graph(), ADAM, EXPAND_BASE, {}, 2, 3)


def _unexamined():
    """`_expand_graph`'s first-step constants as if `provenance` examined no copy sum."""
    with mock.patch.object(provenance, "copy_sums", lambda graph: []):
        return _expand_constants()


def _copy_rule(edit=lambda features, width: features, positions=None):
    """`moved_rule` of an expand copying its growing axis twice, its entry map edited by ``edit`` (``positions``:
    the selected ones)."""
    op, _, _, sc = _moved("copies")
    width = sc.ctx.size(op.inputs[0].dims[0])
    features = edit(np.tile(np.arange(width), 2), width)
    return moved_rule(sc, op, Stat(**SOURCE), EntryMap(positions, features, (width,), (2, width)))


def _copied(roll: int):
    """A gradient with a covariance along the copies through `_copy_rule` whose copy i reads the growing axis rolled
    by ``roll`` i: rolled, no product of a fixed and a growing map."""
    rule = _copy_rule(lambda features, width: (features + roll * np.repeat(np.arange(2), width)) % width)
    return rule.backward(Stat(1.0, along=Along(0.0, np.eye(2))))


def _read_map(kind="merge", spell=lambda core: core, layout=None, op_kind=None, width=None):
    """`entry_map.read` of ``kind``'s core term as ``spell`` writes it, on ``op_kind``'s op (default: its own), at
    ``width`` (default: the fixture's)."""
    ops, sc = _moves()
    ctx = sc.ctx if width is None else replace(sc.ctx, size=lambda d: width if d.name == "width" else sc.ctx.size(d))
    op = ops[op_kind or kind]
    core = _core(of(ops[kind]).defn(ops[kind]).out)
    if layout:
        op = replace(op, inputs=(replace(op.inputs[0], layout=layout(op.inputs[0])), *op.inputs[1:]))
    return entry_map.read(spell(core), op, ctx, 3)


def _on_batch(core):
    return term.move(core.labels, term.Gat(term.B, term.B, (0,)), core)


def _out_of_range(core):
    return term.move(core.labels, term.Gat(core.ix.axes[0], core.ix.axes[0], (9,)), core.args[0])


def _padded(core):
    return replace(core, ix=replace(core.ix, lo=1, hi=-2))


def _position_swapped(core):
    """The position and the last feature exchanged: an output position reads the input position its feature names."""
    inner = core.args[0]
    swapped = list(inner.labels)
    swapped[1], swapped[-1] = swapped[-1], swapped[1]
    return term.move(tuple(swapped), term.Gat(term.P, term.P, (0, 1, 2)), term.move(tuple(swapped), IDENTITY, inner))


def _same_dims(op):
    """``op`` with an output of its input's dims, stored canonically."""
    return replace(op, output=replace(op.inputs[0], name="same", layout=None))


def _swapped_read(core_spell):
    ops, sc = _moves()
    op = ops["merge"]
    core = _core(of(op).defn(op).out)
    return entry_map.read(core_spell(core), _same_dims(op), sc.ctx, 3)


def _features_cycled(core):
    """The last feature's entries cycled: every output position reads its own input position."""
    inner = core.args[0]
    return term.move(inner.labels, term.Gat(inner.labels[-1], inner.labels[-1], (2, 0, 1)), inner)


PLANTS = {
    "tensor_engine.defn.entry_map:read": (
        Plant(lambda: _read_map(spell=_on_batch), _read_map, raises=entry_map.Unread),
        Plant(lambda: _read_map(layout=lambda x: ("batch", 1, x.dims[0])), _read_map, raises=entry_map.Unread),
        # 6 width entries at one position, against `entry_map.ENTRIES` = 2^22
        Plant(lambda: _read_map(width=1 << 20), lambda: _read_map(width=1 << 19), raises=entry_map.Unread),
        Plant(lambda: _read_map(spell=_out_of_range), _read_map, raises=entry_map.Unread),
        Plant(lambda: _read_map(op_kind="select"), _read_map, raises=entry_map.Unread),
        Plant(lambda: _read_map("select", _padded), lambda: _read_map("select"), raises=entry_map.Unread),
        Plant(lambda: _swapped_read(_position_swapped), lambda: _swapped_read(_features_cycled),
              raises=entry_map.Unread)),

    "tensor_engine.defn.linear_step:_transported": tuple(
        Plant(lambda f=fault: _read(f), _read, raises=REFUSED) for fault in (_twice, _picked)),
    "tensor_engine.defn.linear_step:_transported.<locals>.mapped": Plant(lambda: _read(_shuffled), _read,
                                                                          raises=REFUSED),
    "tensor_engine.step_transport:moved_rule": (
        # the last entry's copy reads the first: three copies of one, one of the other
        Plant(lambda: _copy_rule(lambda features, width: np.append(features[:-1], 0)), _copy_rule, raises=REFUSED),
        Plant(lambda: _copy_rule(positions=np.arange(2)), _copy_rule, raises=REFUSED)),
    "tensor_engine.step_transport:_positions": (
        Plant(lambda: _rule("pick", positions=None), lambda: _rule("pick"), raises=REFUSED),
        Plant(lambda: _positions([0, 2], 0.0), lambda: _positions([0, 2], 1.0), raises=REFUSED)),
    "tensor_engine.step_transport:_features.<locals>.features": Plant(
        lambda: _back("select", along=None, score_rows=object()), lambda: _back("select"), raises=REFUSED),
    "tensor_engine.step_transport:_copies.<locals>.backward": (
        Plant(lambda: _back("stacked", along=None), lambda: _back("stacked", along=Along(0.0)), raises=REFUSED),
        Plant(lambda: _copied(1), lambda: _copied(0), raises=REFUSED),
        Plant(_unexamined, _expand_constants, raises=REFUSED)),
    "tensor_engine.step_transport:_projected": Plant(
        lambda: _back("fixed", radial=None, **PROJECTED), lambda: _back("fixed", radial=0.5, **PROJECTED),
        raises=REFUSED),
    "tensor_engine.step_transport:summed_rule": (
        *(Plant(lambda k=k, c=change: _rule(k, **c), lambda: _rule("sum"), raises=REFUSED)
          for k, change in (("wide", {}), ("sum", {"along": None}), ("sum", {"along": Along(0.9)}),
                            ("sum", {"along": Along(0.0, np.eye(6))}), ("sum", {"kurt": 4.0}))),),
    "tensor_engine.step_transport:_zero_mean": Plant(
        lambda: _back("merge", along=Along(0.5)), lambda: _back("merge", along=Along(0.0)), raises=REFUSED),
    "tensor_engine.step_transport:summed_rule.<locals>.backward": Plant(
        lambda: _rule("sum").backward(Stat(1.0, profile=np.ones(6))), lambda: _rule("sum").backward(Stat(1.0)),
        raises=REFUSED),
}
