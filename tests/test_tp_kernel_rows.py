"""`tp.kernel.row_kernels`: the class-free row kernel k behind the exact a and b. With the targets integrated (P115's
label-integrated contractions, `docs/research/cross_arch_conversion.md` §2), k gives `first_order_gains`' E[a] and E[b]
over the declared finite `DataLaw`, enumerated exactly (`test_tp_kernel_contractions`); k is the chain's closed-form
kernel entry by entry; a normaliser's statistic is its input's closed-form mean square; refusals."""
import math
from functools import lru_cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.assumptions import DataLaw
from tensor_engine.primitives.norm import _eps
from tensor_engine.sde import Undetermined
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import _NONLINEAR, ExactGain, RowKernels, RowStatistic, first_order_gains, row_kernels
from tensor_engine.tp.law import Num

from .test_tp_kappa import _model, _zero_branch, mlp
from .test_tp_kernel import linear_mlp, normed
from .test_tp_kernel_contractions import (BATCH, POSITIONS_BASE, ROUNDING, _chain_kernels, _close, _configs,
                                          _constants, _patch, chain, positions)

BASE = {"in": 2, "hidden": 16, "out": 2}
DATA = DataLaw(tokens=(0.75, 0.25), targets=(0.7, 0.3))
CASES = {"mlp": (mlp, BASE, DATA, 2, 1), "normed": (normed, BASE, DATA, 2, 1),
         "positions": (positions, POSITIONS_BASE | {"out": 2}, DataLaw(targets=DATA.targets), 1, 2)}


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    """(first_order_gains, row_kernels, the weights) over every probe batch of the case's law (`_configs`)."""
    build, base, data, alphabet, T = CASES[name]
    model = _model(build(), SGD, base)
    configs, weights = _configs(data, alphabet, T)
    out = []
    for fn, kw in ((first_order_gains, {"curvature": True}), (row_kernels, {})):
        with pytest.MonkeyPatch.context() as monkeypatch:
            _patch(monkeypatch, configs)
            out.append(fn(model, SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=T, data=data, replicas=len(configs),
                          **kw))
    return *out, weights, data.targets


def _integrated(rows: RowKernels, pi, weights, transpose: bool = False, cross: bool = True) -> tuple[Num, Num]:
    """The weighted mean over replicas of A = lam (|pi|^2 - 1/K) sum_a v_a sum_i q_i k_ai and
    B = (lam^2 / K) sum_a v_a [(1 - 1/K) sum_i q_i^2 k_ai^2 + (|pi|^2 - 1/K) sum_{i != j} q_i q_j k_ai k_aj], each with
    its bound from k's (``transpose``: k^T; ``cross`` False: the i != j term dropped)."""
    K = len(pi)
    c = float(np.dot(pi, pi)) - 1 / K
    a, b = Num.of(0.0), Num.of(0.0)
    for w, r in zip(weights, rows.replicas):
        k = Num(r.k, r.k_error).T if transpose else Num(r.k, r.k_error)
        mean = (k * r.q).map(lambda m: m.sum(1))
        square = (k * k * r.q ** 2).map(lambda m: m.sum(1))
        pairs = (mean * mean + -square) * c if cross else Num.of(np.zeros_like(mean.v))
        a = a + (mean * r.v).map(np.sum) * (w * r.lam * c)
        b = b + ((square * (1 - 1 / K) + pairs) * r.v).map(np.sum) * (w * r.lam ** 2 / K)
    return a, b


def _expected(found: ExactGain, weights) -> tuple[float, float, float, float]:
    """E[a], E[b] and their bounds (sum_r w_r err_r)."""
    a, b = (float(weights @ np.array(x)) for x in (found.per_replica, found.b_per_replica))
    return a, b, len(weights) * weights.max() * found.error, len(weights) * weights.max() * found.b_error


def _hits(found: ExactGain, rows: RowKernels, pi, weights, **kw) -> tuple[bool, bool]:
    a, b, a_error, b_error = _expected(found, weights)
    ia, ib = _integrated(rows, pi, weights, **kw)
    return _close(float(ia.v), a, a_error + float(ia.e)), _close(float(ib.v), b, b_error + float(ib.e))


@pytest.mark.parametrize("name", list(CASES))
def test_the_label_integrated_contractions_are_the_exact_a_and_b(name):
    """Every group (the readout's own and the hidden ones, through tanh, an RMSNorm with its gain, a gate and a residual
    add; positions coupled at T = 2): A and B from k equal E[a] and E[b] over the enumerated law within the reported
    bounds; the same groups are determined."""
    gains, rows, weights, pi = _case(name)
    assert {h for h, g in gains.items() if isinstance(g, ExactGain)} == {h for h, r in rows.items()
                                                                          if isinstance(r, RowKernels)}
    assert len(rows) >= 2 and all(isinstance(r, RowKernels) for r in rows.values()), rows
    for h, found in gains.items():
        assert _hits(found, rows[h], pi, weights) == (True, True), h


@pytest.mark.parametrize("name", ["mlp", "normed"])
def test_a_transposed_kernel_or_a_dropped_cross_term_misses(name):
    """Negative controls on every group: k^T (held-out and step rows swapped: the held-out batch repeats one sequence,
    the step batch does not) and B without its i != j term both miss E[b]."""
    gains, rows, weights, pi = _case(name)
    for h, found in gains.items():
        assert not _hits(found, rows[h], pi, weights, transpose=True)[1], h
        assert not _hits(found, rows[h], pi, weights, cross=False)[1], h


def test_the_row_kernel_is_the_chains_closed_form_entry_by_entry():
    """At T = 2 (one draw), lam k between held-out row (e, j) and step row (s, t) is the chain's kernel of their tokens
    (`_chain_kernels`, from the model's rules) for the readout and the hidden group; the closed form on the tokens with
    each row's position read at the other's misses."""
    model = _model(chain(), SGD, {"in": 3, "hidden": 16, "out": 2})
    data = DataLaw(targets=DATA.targets)
    rows = row_kernels(model, SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=2, data=data, replicas=1)
    gen = torch.Generator().manual_seed(0)
    step, held = (kappa.probe(model.graph, model.shape.base, BATCH, 2, data, gen)[0] for _ in range(2))
    for h, kern in _chain_kernels(model).items():
        (r,) = rows[h].replicas
        found = r.lam * r.k
        bound = abs(r.lam) * r.k_error + ROUNDING * np.abs(found)
        expected = np.array([[kern(held[e, j], step[s, t]) for s, t in r.train_rows] for e, j in r.held_rows])
        swapped = np.array([[kern(held[e, t], step[s, j]) for s, t in r.train_rows] for e, j in r.held_rows])
        assert np.all(np.abs(found - expected) <= bound), (h, found, expected)
        assert np.any(np.abs(found - swapped) > bound), h


def _normed_input(kind: str) -> Graph:
    """One-hot tokens through W_in + b_in (drawn), a gainless ``kind`` norm (eps 1/4), the readout."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.bias(g.linear(g.input("x", d_in), n, "W_in"), "b_in", zero_init=False)
    g.loss(g.linear(g.norm(h, "ln", gain=False, kind=kind, eps=0.25), d_out, "W_out"))
    return g


@pytest.mark.parametrize("kind", ["rms", "l2"])
def test_a_normalisers_statistic_is_its_inputs_closed_form(kind):
    """The norm's statistic on every row is its input's per-coordinate variance s_W^2 + s_b^2 (a one-hot row selects
    one column of W_in), n times it for L2 at r^1; its scale sqrt(statistic + eps) (rms, eps at its order) or
    sqrt(statistic) (l2, eps below it); the variance without the bias's part misses."""
    model = _model(_normed_input(kind), SGD, BASE)
    std, _, _ = _constants(model)
    op = next(op for op in model.graph.ops if op.output.name == "ln")
    l2 = kind == "l2"
    q = (model.shape.base["hidden"] if l2 else 1) * (std["W_in"] ** 2 + std["b_in"] ** 2)
    rows = row_kernels(model, SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=1, data=DATA, replicas=2)
    for r in rows["W_out"].replicas:
        stat = r.normalisers["ln@0"]
        assert isinstance(stat, RowStatistic) and stat.statistic.v.shape == (2 * BATCH, 1)
        assert (stat.statistic_exp, stat.scale_exp) == ((1, 0.5) if l2 else (0, 0))
        scale = math.sqrt(q if l2 else q + _eps(op))
        assert np.all(np.abs(stat.statistic.v - q) <= stat.statistic.e + ROUNDING * q)
        assert np.all(np.abs(stat.scale.v - scale) <= stat.scale.e + ROUNDING * scale)
        wrong = (model.shape.base["hidden"] if l2 else 1) * std["W_in"] ** 2
        assert np.all(np.abs(stat.statistic.v - wrong) > stat.statistic.e + ROUNDING * q)


def test_a_step_not_linear_in_the_gradient_or_a_curved_readout_is_undetermined():
    """Adam's sign step (where its a is determined) is refused for the targets' equality pattern; a readout
    followed by a scaled zero-initialised branch is not a readout's output."""
    model = _model(linear_mlp(), ADAM, BASE)
    gains = first_order_gains(model, ADAM, betas=DEFAULT_BETAS, batch=BATCH, seq_len=1, data=DATA, replicas=1)
    rows = row_kernels(model, ADAM, betas=DEFAULT_BETAS, batch=BATCH, seq_len=1, data=DATA, replicas=1)
    determined = [h for h, g in gains.items() if isinstance(g, ExactGain)]
    assert determined and all(isinstance(r, Undetermined) for r in rows.values()), (gains, rows)
    assert all(rows[h].reason == _NONLINEAR for h in determined), rows
    curved = row_kernels(_model(_zero_branch(2.0), SGD, BASE), SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=1,
                         data=DATA, replicas=1)
    assert curved and all(isinstance(r, Undetermined) and "not a readout's output" in r.reason
                          for r in curved.values()), curved
