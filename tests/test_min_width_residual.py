"""The reported minimum width (`tensor_engine.min_width`) of the residual MLP against the shipped `GraphModel`'s executed
init: widths in the thousands, one 9-36 M entry matrix per block and seed, so these tests have a file of their own."""
import ctypes
import functools
import sys
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import SGD, derive_for, min_width, parameterize
from tensor_engine.claims.rates import RESIDUAL_INIT_WINDOW
from tensor_engine.torch_model import GraphModel, Shape

from .test_min_width import TOKENS, not_rejected, residual_mlp, residual_model

M_TRIM_THRESHOLD, M_TOP_PAD, M_MMAP_MAX = -1, -2, -4        # glibc mallopt parameters


@pytest.fixture(autouse=True, scope="module")
def reuse_freed_matrices():
    """Every seed frees and reallocates matrices of tens of MB; served from the heap, not fresh mmaps, the kernel does
    not zero and fault their pages in again (a third of the run time)."""
    if not sys.platform.startswith("linux"):
        yield
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.mallopt(M_MMAP_MAX, 0)
    libc.mallopt(M_TRIM_THRESHOLD, 2**31 - 1)
    yield
    libc.mallopt(M_MMAP_MAX, 65536)
    libc.mallopt(M_TRIM_THRESHOLD, 128 * 1024)


@functools.lru_cache(maxsize=None)
def residual_zoo(depth, act, alpha):
    graph = residual_mlp(depth, act, alpha)
    d = derive_for(graph, SGD)
    return graph, d, parameterize(d, SGD)


def executed_residual_rms(name, depth, act, width, seed, alpha=Fraction(1, 2)):
    """The RMS over the width of the output of parameter `name` of the residual MLP at `width` (the engine's init), one
    token."""
    graph, d, rules = residual_zoo(depth, act, alpha)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape({"in": 8, "hidden": width, "out": 4, "vocab": 50},
                                              {"width": 1.0, "depth": float(depth)}, {})).double()
    return float(model(TOKENS[1], record=True)[1][name][0].pow(2).mean().sqrt())


def rms_failures(name, depth, act, width, seeds, scale, factor, alpha=Fraction(1, 2)):
    rms = np.array([executed_residual_rms(name, depth, act, width, seed, alpha) for seed in range(seeds)])
    return int(np.sum((rms < scale / factor) | (rms > scale * factor)))


def check_reported_width(act, name, factor, delta):
    """The residual MLP (three blocks, alpha = 1/2) at the reported width and at twice it (100 seeds): the failure rate
    of the output's RMS leaving [scale / F, scale F] is consistent with <= delta (one-sided binomial; the bound is
    sufficient, so this rejects a width too small, not one too large). The embedding is a lookup, so its RMS is the
    draw's."""
    cert = min_width.min_widths(residual_model(3, act), factor, delta)[name]["init"]
    assert cert.claim == RESIDUAL_INIT_WINDOW.name
    for width in (cert.width, 2 * cert.width):
        fails = rms_failures(name, 3, act, width, 100, cert.scale, factor)
        assert not_rejected(fails, 100, delta), (act, name, width, fails)


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
@pytest.mark.parametrize("name, factor, delta", [("W1", 2.0, 0.25), ("W2", 2.0, 0.25)])
def test_reported_width_holds_on_the_executed_residual_mlp(act, name, factor, delta):
    check_reported_width(act, name, factor, delta)


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_residual_detector_can_fire(act):
    """The binomial detector rejects a width where the failure probability is above delta: block 2 of the residual MLP
    at width 2 (reported: more than a hundred), and the certified width is not a claim about that smaller one."""
    cert = min_width.min_widths(residual_model(3, act), 2.0, 0.25)["W2"]["init"]
    fails = rms_failures("W2", 3, act, 2, 200, cert.scale, 2.0)
    assert cert.width > 100 and not not_rejected(fails, 200, 0.25), (act, fails)
