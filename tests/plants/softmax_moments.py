"""Planted faults of the softmax row moments' and the float intervals' refusals (`tensor_engine.softmax_moments`,
`tensor_engine.float_intervals`)."""
from __future__ import annotations

import dataclasses
from unittest import mock

import numpy as np

from tensor_engine import float_intervals as fi
from tensor_engine import softmax_moments as sm
from tensor_engine import softmax_pairs as sp
from tensor_engine.errors import QuadratureRefused, RoundingModeError
from tests.plants import Plant, guards

U = np.array([0.0])


def _unbounded_tails(run):
    """``run`` with no tail of any integrand bounded (every tangent bound infinite)."""
    def patched():
        with mock.patch.object(sm, "_tail", lambda log_end, slope, h: np.full(np.shape(log_end.hi), np.inf)):
            return run()
    return patched


def _tilted():
    return sm._tilted(1.0, U, 1)


def _complement():
    return sm._complement(1.0, U)


def _moment():
    return sm.moment.__wrapped__(sm.Row(3, 0, 1.0), (2,))


def _no_decay():
    """A moment whose outer right tail never decays: `_upper_log_f` with a positive slope, the lattice read as zeros."""
    with mock.patch.object(sm.Table, "read", lambda self, l, index: fi.Box.of(np.zeros(np.shape(index)))), \
            mock.patch.object(sm, "_upper_log_f", lambda v, sigma: (fi.Box.of(0.0), 1.0)):
        return _moment()


def _enclosed(strip: float):
    return sm._enclosed(fi.Box.of(np.zeros((1, 3))), 0.5, np.array([-np.inf]), fi.Box.of(np.array([strip])))


def _pair():
    return sp.pair_moment.__wrapped__(3, 1.0, 0.3, sp.OVERLAP)


def _pair_without_decay():
    """A pair moment whose outer tail majorant never decays (`_upper_log_f` with a positive slope, the outer table read
    as zeros)."""
    zeros = mock.Mock(read=lambda l, index: fi.Box.of(np.zeros(np.shape(index))))
    with mock.patch.object(sp, "_outer_table", lambda sigma: zeros), \
            mock.patch.object(sp, "_upper_log_f", lambda v, sigma: (fi.Box.of(0.0), 1.0)):
        return sp.pair_moment.__wrapped__(3, 1.0, 0.0, sp.OVERLAP)


def _cross(strip: float):
    """The c-integral's terms at logit RMS 1, correlation 0.3, its strip factor ``strip``."""
    rule = dataclasses.replace(sp._c_rule(1.0, 0.3), strip=strip)
    with mock.patch.object(sp, "_c_rule", lambda sigma, rho: rule):
        return sp._cross.__wrapped__(1.0, 0.3, -24, -20)


def _pair_patched(target, name, value):
    def run():
        with mock.patch.object(target, name, value):
            return _pair()
    return run


PLANTS = {
    "tensor_engine.softmax_moments:Certified.checked": guards(
        lambda c: c.checked("a moment"), (sm.Certified(1.0, 1.0 + 2e-12),), [(sm.Certified(1.0, 1.0 + 2e-6),)],
        raises=QuadratureRefused),
    "tensor_engine.softmax_moments:_per_row": (Plant(_unbounded_tails(_tilted), _tilted, raises=QuadratureRefused),
                                               Plant(_unbounded_tails(_complement), _complement,
                                                     raises=QuadratureRefused)),
    "tensor_engine.softmax_moments:_enclosed": Plant(lambda: _enclosed(1.0), lambda: _enclosed(1e-15),
                                                     raises=QuadratureRefused),
    "tensor_engine.softmax_moments:moment": (
        *guards(sm.moment.__wrapped__, (sm.Row(2, 0, 1.0), (2,)), {
            (sm.Row(2, 0, 1.0), (0,)): ValueError, (sm.Row(2, 0, -1.0), (1,)): ValueError,
            (sm.Row(0, 0, 1.0), (1,)): ValueError, (sm.Row(2, 0, 100.0), (1,)): QuadratureRefused}),
        Plant(_no_decay, _moment, raises=QuadratureRefused)),
    "tensor_engine.softmax_moments:_finite": guards(
        sm._finite, (fi.Box.of(1.0), sm.Row(0, 0, 1.0, -1.0), (), 1),
        [(fi.Box(np.array(1.0), np.array(np.inf)), sm.Row(0, 0, 1.0, -800.0), (), 1)], raises=QuadratureRefused),
    "tensor_engine.softmax_moments:_expected": guards(
        sm._expected, (sm.Row(2, 0, 1.0), sm.power_sum(2, (1.0, 2.0))), [(sm.Row(2, 0, 1.0), sm.power_sum(2, (1.0,)))]),
    "tensor_engine.softmax_pairs:_c_rule": guards(sp._c_rule.__wrapped__, (0.5, 0.3), [(0.5, fi.TINY)],
                                                  raises=QuadratureRefused),
    "tensor_engine.softmax_pairs:_cross": (
        Plant(lambda: _cross(1.0), lambda: _cross(1e-20), raises=QuadratureRefused),
        Plant(lambda: sp._cross.__wrapped__(0.5, 1e-300, -24, -20), lambda: sp._cross.__wrapped__(0.5, 0.3, -24, -20),
              raises=QuadratureRefused)),
    "tensor_engine.softmax_pairs:pair_moment": (
        *guards(sp.pair_moment.__wrapped__, (2, 1.0, 0.3, sp.OVERLAP), {
            (2, 1.0, 1.5, sp.OVERLAP): ValueError, (2, 2 * sm.MAX_RMS, 0.3, sp.OVERLAP): QuadratureRefused,
            (2, 1.0, 0.3, ((1, 0),)): ValueError, (19, 1.0, 0.3, ((1, 1),) * 19): QuadratureRefused}),
        Plant(_pair_without_decay, _pair, raises=QuadratureRefused),
        Plant(_pair_patched(sp, "_relative_strip", lambda log_ratio, d, h: fi.Box.of(1.0)), _pair,
              raises=QuadratureRefused)),
    "tensor_engine.float_intervals:Box.sqrt": guards(
        lambda a: a.sqrt(), (fi.Box.of(2.0),), [(fi.Box(np.array(-1.0), np.array(1.0)),)]),
    "tensor_engine.float_intervals:Box.__truediv__": guards(
        lambda a, b: a / b, (fi.Box.of(1.0), fi.Box.of(2.0)), [(fi.Box.of(1.0), fi.Box(np.array(-1.0), np.array(1.0)))]),
    "tensor_engine.float_intervals:Box.log": guards(
        lambda a: a.log(), (fi.Box.of(2.0),), [(fi.Box(np.array(-1.0), np.array(1.0)),)]),
    "tensor_engine.float_intervals:positive_sum": guards(
        fi.positive_sum, (fi.Box.of(np.ones(3)),), [(fi.Box(-np.ones(3), np.ones(3)),)]),
    "tensor_engine.float_intervals:check_round_to_nearest": guards(
        fi.check_round_to_nearest, (), [(lambda x, y: np.nextafter(np.add(x, y), np.inf),)], raises=RoundingModeError),
    "tensor_engine.float_intervals:_refuse_nan": (
        *guards(fi._refuse_nan, (fi.Box.of(1.0), "exp"), [(fi.Box(np.array(0.0), np.array(np.nan)), "exp")]),
        Plant(lambda: fi.Box(np.array(np.nan), np.array(1.0)) * 2.0, lambda: fi.Box.of(1.0) * 2.0, raises=ValueError)),
    "tensor_engine.float_intervals:one_minus_exp": guards(
        fi.one_minus_exp, (fi.Box.of(0.1),), [(fi.Box.of(-0.1),)]),
    "tensor_engine.float_intervals:log_one_minus": guards(
        fi.log_one_minus, (fi.Box.of(0.01),), [(fi.Box.of(0.5),)]),
}
