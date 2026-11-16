"""`tp.kernel`'s exact a and b on SGD rows against P77b's closed-form kernel contractions (22)-(23) and their sequence
form (25) (`docs/research/cross_arch_conversion.md` §2, *Exact b_h*): with the logits 0 at init (u = 1/K) and a
scalar kernel k, A = E[k e^T e'], B = (1/K)[(1/B) E||U||^2 + ((B-1)/B) E||t||^2], e = u - pi. The models are chains of
linear maps and Gaussian-init biases on one-hot inputs, so k is the LLN covariance of their features, read off the
model's own rules (`GraphModel.weight_std`, `multiplier`, the group's lr), not off `tp.kernel`. The engine enumerates
the expectation over the declared finite `DataLaw` (`kernel._law_batches`), so the comparison is exact: the tolerance
is the kernel's own error bound plus float rounding. Also: an enumerated law's a is deterministic, a sampled one
reports its se under a stated normal approximation, kappa carries the quotient's error and refuses an a inside its se
band."""
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from tensor_engine import SGD, Graph
from tensor_engine.assumptions import REPLICA_NORMAL_APPROXIMATION, DataLaw
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.tp import kappa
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


def _enumerated(model, data: DataLaw, T: int, **kw) -> dict:
    """`first_order_gains(curvature=True)` over the declared law (enumerated by the engine)."""
    return first_order_gains(model, SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=T, data=data, curvature=True, **kw)


def _expected(found: ExactGain) -> tuple[float, float, float, float]:
    """E[a], E[b] and their error bounds; exact over the law (se 0)."""
    assert found.se == 0 and found.b_se == 0 and math.isclose(sum(found.weights), 1.0, rel_tol=1e-12), found
    return found.a, found.b, found.error, found.b_error


def _close(value: float, closed: float, error: float) -> bool:
    return abs(value - closed) <= error + ROUNDING * abs(closed)


@pytest.fixture(scope="module")
def chain_gains():
    model = _model(chain(), SGD, CHAIN_BASE)
    return model, _enumerated(model, DATA, 1)


def _chain_closed(model, group: str, **kw) -> tuple[float, float]:
    k = _chain_kernels(model)[group]
    return _contractions(lambda x, t, y, s: k(x, y), _sequences(CHAIN_BASE["in"], DATA.tokens, 1), DATA.targets, BATCH,
                        **kw)


def test_the_readouts_exact_a_and_b_are_the_kernel_contractions(chain_gains):
    """The readout W_out (no premise: its kernel is its features' inner product): E[a] is (22) and E[b] is (23) within
    the kernel's error bound; (23) without its diagonal term c_K E k^2 / B misses."""
    model, found = chain_gains
    a, b, a_error, b_error = _expected(found["W_out"])
    closed_a, closed_b = _chain_closed(model, "W_out")
    assert _close(a, closed_a, a_error), (a, closed_a)
    assert _close(b, closed_b, b_error), (b, closed_b)
    assert not _close(b, _chain_closed(model, "W_out", diagonal=False)[1], b_error)


def test_a_hidden_groups_exact_a_and_b_are_the_kernel_contractions(chain_gains):
    """W_h, resting on the kernel premise (P77b R-B, unproved for any architecture: the group's NTK tends to k I_K; here
    W_out^T r's inner product to n s_out^2 r^T r'): E[a], E[b] are (22), (23) with its own kernel; the readout's kernel
    (a different one: b_h enters it) misses."""
    model, found = chain_gains
    a, b, a_error, b_error = _expected(found["W_h"])
    closed_a, closed_b = _chain_closed(model, "W_h")
    assert _close(a, closed_a, a_error), (a, closed_a)
    assert _close(b, closed_b, b_error), (b, closed_b)
    wrong_a, wrong_b = _chain_closed(model, "W_out")
    assert not _close(a, wrong_a, a_error) and not _close(b, wrong_b, b_error)


def test_the_sequence_form_averages_per_sequence():
    """Positions (T = 2) through a biased embedding into the readout: E[a], E[b] are (25), U_t averaging k r0 over the
    step sequence's positions; reading the batch as B T i.i.d. rows ((23) at batch B T, uniform positions) misses."""
    model = _model(positions(), SGD, POSITIONS_BASE)
    T = POSITIONS_BASE["ctx"]
    found = _enumerated(model, DataLaw(targets=DATA.targets), T)
    a, b, a_error, b_error = _expected(found["W_out"])
    k = _positions_kernel(model)
    closed_a, closed_b = _contractions(lambda x, t, y, s: k(t, s), _sequences(1, None, T), DATA.targets, BATCH)
    assert _close(a, closed_a, a_error), (a, closed_a)
    assert _close(b, closed_b, b_error), (b, closed_b)
    rows = [(1 / T, (t,)) for t in range(T)]
    _, flat = _contractions(lambda x, t, y, s: k(x, y), rows, DATA.targets, BATCH * T)
    assert not _close(b, flat, b_error), (b, flat)


def test_an_enumerated_laws_a_is_deterministic_and_a_sampled_one_reports_its_se(chain_gains):
    """The enumerated law gives the same a and b from any seed, with se 0 and no normal approximation stated; sampled
    (``law_cap`` 0) at 16 replicas it reports se > 0, finite, states `REPLICA_NORMAL_APPROXIMATION` once, and holds
    the exact a within its error bound plus t se."""
    model, found = chain_gains
    again = _enumerated(model, DATA, 1, seed=7)
    for h, gain in found.items():
        assert (again[h].a, again[h].b, again[h].se) == (gain.a, gain.b, 0.0), h
        assert REPLICA_NORMAL_APPROXIMATION not in gain.stated, h
    sampled = _enumerated(model, DATA, 1, law_cap=0, replicas=16)
    t = float(stats.t.ppf(1 - kappa.TAIL, 15))
    for h, gain in sampled.items():
        assert 0 < gain.se < math.inf and 0 < gain.b_se < math.inf, (h, gain.se)
        assert gain.stated.count(REPLICA_NORMAL_APPROXIMATION) == 1, (h, gain.stated)
        assert abs(gain.a - found[h].a) <= gain.error + found[h].error + t * gain.se, (h, gain.a, found[h].a)


def test_kappa_refuses_an_a_inside_its_data_sampling_band(chain_gains):
    """A sampled gain whose a sits above its error bound but inside error + t se: kappa refused, naming the se; the
    same a with se 0 (enumerated) gives b / a; one sampled draw (se inf) is refused."""
    model, _ = chain_gains
    gain = _enumerated(model, DATA, 1, law_cap=0, replicas=16)["W_out"]
    t = float(stats.t.ppf(1 - kappa.TAIL, 15))
    inside = replace(gain, a=gain.error + 0.5 * t * gain.se)
    assert isinstance(inside.kappa, Undetermined) and "data-sampling se" in inside.kappa.reason, inside.kappa
    assert replace(inside, se=0.0).kappa.value == inside.b / inside.a
    single = _enumerated(model, DATA, 1, law_cap=0, replicas=1)["W_out"]
    assert single.se == math.inf and isinstance(single.kappa, Undetermined), single


def test_kappa_carries_the_quotients_error(chain_gains):
    """kappa = b / a with error (dB + |b / a| dA) / (a - dA), dA = error + t se, dB = b_error + t b_se: every ratio of
    an a within dA and a b within dB lies inside it (the farthest corner attains it); the control without dA's term
    misses that corner. The enumerated W_out given se a / 20 and b_se b / 20, as if sampled."""
    _, found = chain_gains
    exact = found["W_out"]
    gain = replace(exact, se=exact.a / 20, b_se=exact.b / 20)
    t = float(stats.t.ppf(1 - kappa.TAIL, len(gain.per_replica) - 1))
    da, db = gain.error + t * gain.se, gain.b_error + t * gain.b_se
    found = gain.kappa
    corners = [abs((gain.b + i * db) / (gain.a + j * da) - found.value) for i in (-1, 1) for j in (-1, 1)]
    assert found.value == gain.b / gain.a and max(corners) <= found.error * (1 + ROUNDING), (corners, found)
    assert max(corners) > db / (gain.a - da), corners
