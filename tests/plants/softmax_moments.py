"""Planted faults of the softmax row moments' refusals (`tensor_engine.softmax_moments`)."""
from __future__ import annotations

import contextlib
from unittest import mock

import numpy as np

from tensor_engine import softmax_moments as sm
from tensor_engine.errors import QuadratureRefused
from tests.plants import Plant, guards


def _unbounded_tails(run):
    """``run`` with no tail of any integrand bounded (every tangent bound infinite)."""
    def patched():
        with mock.patch.object(sm, "_tail", lambda log_end, slope, h: np.full(np.shape(log_end), np.inf)):
            return run()
    return patched


def _lattice_read(error: float):
    """`_Lattice.read` of log values 0 at log-error ``error``, whatever the indices."""
    return lambda self, l, lo, hi: (np.zeros(hi - lo + 1), np.full(hi - lo + 1, error))


def _moment(read=None, **names):
    """A moment of three keys with `_Lattice.read` replaced by ``read`` and the module's ``names`` patched."""
    def run():
        with contextlib.ExitStack() as stack:
            if read is not None:
                stack.enter_context(mock.patch.object(sm._Lattice, "read", read))
            for name, value in names.items():
                stack.enter_context(mock.patch.object(sm, name, value))
            return sm.moment.__wrapped__(sm.Row(3, 0, 1.0), (2,))
    return run


def _tilted():
    return sm._tilted(1.0, np.array([0.0]), 1)


def _complement():
    return sm._complement(1.0, np.array([0.0]))


PLANTS = {
    "tensor_engine.softmax_moments:Certified.checked": guards(
        lambda c: c.checked("a moment"), (sm.Certified(1.0, 1e-12),), [(sm.Certified(1.0, 1e-6),)],
        raises=QuadratureRefused),
    "tensor_engine.softmax_moments:_tilted": (
        Plant(lambda: sm._tilted(30.0, np.array([0.0]), 8), _tilted, raises=QuadratureRefused),
        Plant(_unbounded_tails(_tilted), _tilted, raises=QuadratureRefused)),
    "tensor_engine.softmax_moments:_complement": (
        Plant(lambda: sm._complement(60.0, np.array([0.0])), _complement, raises=QuadratureRefused),
        Plant(_unbounded_tails(_complement), _complement, raises=QuadratureRefused)),
    "tensor_engine.softmax_moments:moment": (
        *guards(sm.moment.__wrapped__, (sm.Row(2, 0, 1.0), (2,)), {
            (sm.Row(2, 0, 1.0), (0,)): ValueError, (sm.Row(2, 0, -1.0), (1,)): ValueError,
            (sm.Row(0, 0, 1.0), (1,)): ValueError, (sm.Row(2, 0, 100.0), (1,)): QuadratureRefused}),
        Plant(_moment(read=_lattice_read(1.0)), _moment(), raises=QuadratureRefused),
        Plant(_moment(read=_lattice_read(0.0), _upper_log_f=lambda v, sigma: (0.0, 1.0)), _moment(),
              raises=QuadratureRefused)),
    "tensor_engine.softmax_moments:_expected": guards(
        sm._expected, (sm.Row(2, 0, 1.0), sm.power_sum(2, (1.0, 2.0))), [(sm.Row(2, 0, 1.0), sm.power_sum(2, (1.0,)))]),
}
