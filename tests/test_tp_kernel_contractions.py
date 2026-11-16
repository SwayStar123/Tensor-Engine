"""`tp.kernel`'s exact a and b on SGD rows against P77b's closed-form kernel contractions (22)-(23) and their sequence
form (25) (`docs/research/cross_arch_conversion.md` §2, *Exact b_h*): with the logits 0 at init (u = 1/K) and a
scalar kernel k, A = E[k e^T e'], B = (1/K)[(1/B) E||U||^2 + ((B-1)/B) E||t||^2], e = u - pi. The models are chains of
linear maps and Gaussian-init biases on one-hot inputs, so k is the LLN covariance of their features, read off the
model's own rules (`GraphModel.weight_std`, `multiplier`, the group's lr), not off `tp.kernel`. The expectation over
the declared finite `DataLaw` is enumerated (every probe batch, `kappa.probe` patched), so the comparison is exact:
the tolerance is the kernel's own error bound plus float rounding."""
import itertools
import math

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Graph
from tensor_engine.assumptions import DataLaw
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.tp import kernel
from tensor_engine.tp.kernel import ExactGain, first_order_gains

from .test_tp_kappa import _model

BATCH = 2
DATA = DataLaw(tokens=(0.75, 0.25), targets=(0.5, 0.3, 0.2))
ROUNDING = 1e-12


def chain() -> Graph:
    """One-hot tokens, then W_in + b_in, W_h + b_h, the readout W_out (biases drawn at init: features correlate across
    tokens)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.bias(g.linear(g.input("x", d_in), n, "W_in"), "b_in", zero_init=False)
    h = g.bias(g.linear(h, n, "W_h"), "b_h", zero_init=False)
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def positions() -> Graph:
    """One-hot positions, then W_pos + b, the readout W_out: the kernel couples the positions of a sequence."""
    g = Graph()
    ctx, n, d_out = g.dim("ctx"), g.dim("hidden", width=1), g.dim("out")
    h = g.bias(g.linear(g.input("p", ctx, encoding="position_index"), n, "W_pos"), "b", zero_init=False)
    g.loss(g.linear(h, d_out, "W_out"))
    return g


CHAIN_BASE = {"in": 2, "hidden": 16, "out": 3}
POSITIONS_BASE = {"ctx": 2, "hidden": 16, "out": 3}


def _constants(model) -> tuple[dict, dict, dict]:
    """Each parameter's effective init std (multiplier x stored), multiplier, and SGD lr at base constant 1."""
    ops = {op.param.name: op for op in model.graph.ops if op.param is not None}
    lr = {g["name"].rsplit("__", 1)[0]: g["lr"]
          for g in param_groups(model, 1.0, DEFAULT_EPS, optimizer=SGD, base_betas=DEFAULT_BETAS)}
    return {k: model.weight_std(op) for k, op in ops.items()}, {k: model.multiplier(k) for k in ops}, lr


def _chain_kernels(model) -> dict:
    """k(x, x') of the chain's readout W_out and hidden W_h on token ids: the features' per-coordinate covariances are
    C1 = s_in^2 [x = x'] + s_bin^2 and C2 = n s_h^2 C1 + s_bh^2; an SGD step of W moves the logits by
    -lr m^2 sum_s w_s r_s (its input's inner product) (its output gradient's), the readout's output gradient r itself,
    W_h's W_out^T r, whose inner product tends to n s_out^2 r^T r'."""
    std, mult, lr = _constants(model)
    n = model.shape.base["hidden"]

    def c1(x, y):
        return std["W_in"] ** 2 * (x == y) + std["b_in"] ** 2

    def c2(x, y):
        return n * std["W_h"] ** 2 * c1(x, y) + std["b_h"] ** 2
    return {"W_out": lambda x, y: lr["W_out"] * mult["W_out"] ** 2 * n * c2(x, y),
            "W_h": lambda x, y: lr["W_h"] * mult["W_h"] ** 2 * n * c1(x, y) * n * std["W_out"] ** 2}


def _positions_kernel(model):
    """k(t, s) of the readout on positions: lr m^2 n (s_pos^2 [t = s] + s_b^2)."""
    std, mult, lr = _constants(model)
    n = model.shape.base["hidden"]
    return lambda t, s: lr["W_out"] * mult["W_out"] ** 2 * n * (std["W_pos"] ** 2 * (t == s) + std["b"] ** 2)


def _contractions(k, sequences, pi, batch: int, diagonal: bool = True) -> tuple[float, float]:
    """(A, B) of P77b (25) over ``sequences`` [(probability, token ids)] of length T, targets i.i.d. with law ``pi``
    (so E[r0 | x] = e = u - pi, ||r0||^2 = c_K); k(x, t, x', s) the kernel between position t of one sequence and s of
    another. With T = 1 it is (22)-(23). ``diagonal`` False drops the 1/B term (at T = 1, (23)'s c_K E k^2 / B)."""
    K = len(pi)
    e = np.full(K, 1 / K) - np.asarray(pi)
    ee, c_k = float(e @ e), (K - 1) / K
    T = len(sequences[0][1])
    mean, mean_sq, u_sq = 0.0, 0.0, 0.0
    for p, x in sequences:
        for t in range(T):
            m_t = 0.0
            for q, y in sequences:
                ks = np.array([k(x[t], t, y[s], s) for s in range(T)])
                m_t += q * ks.sum() / T
                u_sq += p * q / T * (c_k * (ks ** 2).sum() + ee * (ks.sum() ** 2 - (ks ** 2).sum())) / T ** 2
            mean += p / T * m_t
            mean_sq += p / T * m_t ** 2
    return ee * mean, ((u_sq if diagonal else 0.0) / batch + (batch - 1) / batch * ee * mean_sq) / K


def _sequences(alphabet: int, law, T: int) -> list:
    law = law or (1 / alphabet,) * alphabet
    return [(math.prod(law[i] for i in x), x) for x in itertools.product(range(alphabet), repeat=T)]


def _enumerated(model, monkeypatch, data: DataLaw, alphabet: int, T: int) -> tuple[dict, np.ndarray]:
    """`first_order_gains(curvature=True)` over every probe batch of the declared law (`_configs`), with the replicas'
    weights."""
    configs, weights = _configs(data, alphabet, T)
    _patch(monkeypatch, configs)
    found = first_order_gains(model, SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=T, data=data,
                              replicas=len(configs), curvature=True)
    return found, weights


def _configs(data: DataLaw, alphabet: int, T: int) -> tuple[list, np.ndarray]:
    """Every probe batch pair of the declared law and its weight: the step batch's B sequences enumerated; the held-out
    batch B copies of one sequence (a and b average its rows), it enumerated over its tokens with every target equal to
    y, weight pi_y (a is linear in each held-out row's r0 and b does not read it, so this mixture gives the expectation
    over its i.i.d. targets)."""
    tokens = _sequences(alphabet, data.tokens, T)
    rows = [(p * q, (x, y)) for p, x in tokens for q, y in _sequences(len(data.targets), data.targets, T)]
    held = [(p * data.targets[y], (x, (y,) * T)) for p, x in tokens for y in range(len(data.targets))]
    configs, weights = [], []
    for step in itertools.product(rows, repeat=BATCH):
        ids, targets = (torch.tensor([row[i] for _, row in step]) for i in (0, 1))
        for w, (x, y) in held:
            configs.append([(ids, targets, {}), (torch.tensor([x] * BATCH), torch.tensor([y] * BATCH), {})])
            weights.append(w * math.prod(p for p, _ in step))
    weights = np.array(weights)
    assert math.isclose(weights.sum(), 1.0, rel_tol=1e-12)
    return configs, weights


def _patch(monkeypatch, configs: list) -> None:
    """`tp.kernel`'s probe returning ``configs``' batch pairs in turn (the real one for its check that the law fits)."""
    calls = itertools.count()
    real = kernel.probe

    def probe(graph, base, batch, seq_len, data, gen):
        if gen.initial_seed() >= len(configs):     # the check that the law fits
            return real(graph, base, batch, seq_len, data, gen)
        i = next(calls)
        return configs[i // 2][i % 2]
    monkeypatch.setattr(kernel, "probe", probe)


def _expected(found: ExactGain, weights: np.ndarray) -> tuple[float, float, float, float]:
    """E[a], E[b] and their error bounds: sum_r w_r err_r <= max w * R * (the mean error `ExactGain` reports)."""
    scale = weights.max() * len(weights)
    return (float(weights @ found.per_replica), float(weights @ found.b_per_replica), scale * found.error,
            scale * found.b_error)


def _close(value: float, closed: float, error: float) -> bool:
    return abs(value - closed) <= error + ROUNDING * abs(closed)


@pytest.fixture(scope="module")
def chain_gains():
    with pytest.MonkeyPatch.context() as monkeypatch:
        model = _model(chain(), SGD, CHAIN_BASE)
        return model, *_enumerated(model, monkeypatch, DATA, CHAIN_BASE["in"], 1)


def _chain_closed(model, group: str, **kw) -> tuple[float, float]:
    k = _chain_kernels(model)[group]
    return _contractions(lambda x, t, y, s: k(x, y), _sequences(CHAIN_BASE["in"], DATA.tokens, 1), DATA.targets, BATCH,
                        **kw)


def test_the_readouts_exact_a_and_b_are_the_kernel_contractions(chain_gains):
    """The readout W_out (no premise: its kernel is its features' inner product): E[a] is (22) and E[b] is (23) within
    the kernel's error bound; (23) without its diagonal term c_K E k^2 / B misses."""
    model, found, weights = chain_gains
    a, b, a_error, b_error = _expected(found["W_out"], weights)
    closed_a, closed_b = _chain_closed(model, "W_out")
    assert _close(a, closed_a, a_error), (a, closed_a)
    assert _close(b, closed_b, b_error), (b, closed_b)
    assert not _close(b, _chain_closed(model, "W_out", diagonal=False)[1], b_error)


def test_a_hidden_groups_exact_a_and_b_are_the_kernel_contractions(chain_gains):
    """W_h, resting on the kernel premise (P77b R-B, unproved for any architecture: the group's NTK tends to k I_K; here
    W_out^T r's inner product to n s_out^2 r^T r'): E[a], E[b] are (22), (23) with its own kernel; the readout's kernel
    (a different one: b_h enters it) misses."""
    model, found, weights = chain_gains
    a, b, a_error, b_error = _expected(found["W_h"], weights)
    closed_a, closed_b = _chain_closed(model, "W_h")
    assert _close(a, closed_a, a_error), (a, closed_a)
    assert _close(b, closed_b, b_error), (b, closed_b)
    wrong_a, wrong_b = _chain_closed(model, "W_out")
    assert not _close(a, wrong_a, a_error) and not _close(b, wrong_b, b_error)


def test_the_sequence_form_averages_per_sequence(monkeypatch):
    """Positions (T = 2) through a biased embedding into the readout: E[a], E[b] are (25), U_t averaging k r0 over the
    step sequence's positions; reading the batch as B T i.i.d. rows ((23) at batch B T, uniform positions) misses."""
    model = _model(positions(), SGD, POSITIONS_BASE)
    T = POSITIONS_BASE["ctx"]
    found, weights = _enumerated(model, monkeypatch, DataLaw(targets=DATA.targets), 1, T)
    a, b, a_error, b_error = _expected(found["W_out"], weights)
    k = _positions_kernel(model)
    closed_a, closed_b = _contractions(lambda x, t, y, s: k(t, s), _sequences(1, None, T), DATA.targets, BATCH)
    assert _close(a, closed_a, a_error), (a, closed_a)
    assert _close(b, closed_b, b_error), (b, closed_b)
    rows = [(1 / T, (t,)) for t in range(T)]
    _, flat = _contractions(lambda x, t, y, s: k(x, y), rows, DATA.targets, BATCH * T)
    assert not _close(b, flat, b_error), (b, flat)
