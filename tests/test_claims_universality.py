"""Area Universality: the non-Gaussian-init universality theorems, tensor_engine/claims/universality.py.

No engine rule computes from these claims. The tests check what the proved statements assert on the executed ops
(`torch_ops.linear`, factor 1/sqrt(n), also transposed) with the engine's own draws (`setup_runtime.uniform_`,
`setup_runtime.orthogonal_`), float64 on CPU:
  * `netsor_general_master_univ*`, `master_univ_mix`, `netsor_general_master_univ_lip`: the averages of a program with
    transposed uses (tanh; relu at degree-1 tests) under uniform entries, and with only one of its two matrices
    uniform, agree with the Gaussian init's. Null: the same statistic between two independent Gaussian runs; the
    z-score of a mean gap is its gap over the null's spread, and the detector is shown to fire on a wrong variance;
  * `netsor_tanh_uniform`: ms(g^0) -> sigma_0^2 (nonzero limit);
  * `netsor_tanh_two_matrix_witness`, `netsor_relu_two_matrix_witness`: ms(g^1) of the two-matrix program under uniform
    entries -> sigma_1^2 E tanh(sigma_0 xi)^2 (Gauss-Hermite quadrature), resp. sigma_1^2 sigma_0^2 / 2; the Gaussian
    init meets the same bound and a wrong-variance draw does not;
  * `netsor_mlp_t_steps_network_law_univ` (t = 0 slice): the two-layer tanh network's output scaled by sqrt(n), with
    uniform hidden W and Gaussian U, v, has the Gaussian init's second moment (null: two independent Gaussian runs);
  * `entry_laws_standardised`: the engine's uniform draw, Rademacher, standardised truncated Gaussian and a standardised
    bounded asymmetric law have mean 0 and variance 1; the sub-Gaussian mgf bound of the uniform law;
  * `operator_norm_subgaussian`: ||W/sqrt(n)|| is about 2 (below 8 sqrt(c)) for uniform and Rademacher entries;
  * `haar_orthogonal_init`, `haar_transposed_witness`, `netsor_layered_haar`: the engine's orthogonal draws are
    orthogonal, right-invariant (fourth moment of an entry of O V is Haar's 3 / (n (n + 2))), an isometry; the
    transposed witness has ms = 1 exactly under Haar and mean 2 + 1/n (exact Wishart value) under Gaussian; the layered
    relu forward pass has the Gaussian init's limits 1, 1/2, 1/4 under both.
"""
import math

import numpy
import pytest
import torch

from tensor_engine import setup_runtime, torch_ops
from tests import bands
from tests.cached import cache

pytestmark = pytest.mark.on_change("tensor_engine/claims/universality.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

SEEDS = 16
Z_MAX = 5.0       # |z| bound: Student t with SEEDS - 1 dof, P(|t| > 5) = 1.6e-4 per statistic


@pytest.fixture(autouse=True)
def _float64():
    """float64 for this module's tensors, restoring the previous default (global torch state must not leak)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _draw(law: str, n: int, seed: int) -> torch.Tensor:
    """One n x n matrix at entry RMS 1, by the engine's draw."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        w = torch.empty(n, n)
        if law == "gaussian":
            return w.normal_()
        if law == "uniform":
            return setup_runtime.uniform_(w, 1.0)
        if law == "wide_uniform":                       # variance 1.15^2: the wrong law, for the detector
            return setup_runtime.uniform_(w, 1.15)
        if law == "orthogonal":
            return setup_runtime.orthogonal_(w, 1.0, 1, n)
    raise ValueError(law)


def _lin(x, w, n, transpose=False):
    return torch_ops.linear(x, w, 1, 1, factor=1 / math.sqrt(n), transpose=transpose)


def _ms(v) -> float:
    return float(v.pow(2).mean())


def _program(laws: tuple[str, str], act, n: int, seed: int) -> list[float]:
    """g0 = W0 1, g1 = W1 act(g0), g2 = W0^T act(g1), g3 = W1^T act(g2) (sigma = 1): transposed uses after forward
    uses of both matrices. Test averages: ms(g0..g3) and mean(g1 g3) (degree 1)."""
    w0, w1 = _draw(laws[0], n, 2 * seed), _draw(laws[1], n, 2 * seed + 1)
    g0 = _lin(torch.ones(n), w0, n)
    g1 = _lin(act(g0), w1, n)
    g2 = _lin(act(g1), w0, n, transpose=True)
    g3 = _lin(act(g2), w1, n, transpose=True)
    return [_ms(g0), _ms(g1), _ms(g2), _ms(g3), float((g1 * g3).mean())]


@cache
def _stats(laws, act, n, offset):
    return torch.tensor([_program(laws, act, n, offset + s) for s in range(SEEDS)])


def _z(laws, act, n, reference=("gaussian", "gaussian")) -> torch.Tensor:
    """z-scores of the mean gap between `laws` and the Gaussian init, per statistic. The spread of the gap is that of
    two independent Gaussian runs (their difference over the same number of seeds), so the null is calibrated."""
    gap = _stats(laws, act, n, 0) - _stats(reference, act, n, 1000)
    null = _stats(reference, act, n, 2000) - _stats(reference, act, n, 3000)
    sem = null.std(dim=0) / math.sqrt(SEEDS)
    return gap.mean(dim=0) / sem


ACTS = {"tanh": torch.tanh, "relu": torch.relu}


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("n", (256, 1024))
def test_uniform_hidden_matrices_have_the_gaussian_limit(act, n):
    """netsor_general_master_univ_subg (tanh) and netsor_general_master_univ_lip (relu at degree 1)."""
    z = _z(("uniform", "uniform"), ACTS[act], n)
    assert z.abs().max() < Z_MAX, z


@pytest.mark.parametrize("act", ACTS)
def test_one_uniform_matrix_among_gaussian_ones(act):
    """master_univ_mix: matrix 0 uniform, matrix 1 Gaussian (and the reverse)."""
    for laws in (("uniform", "gaussian"), ("gaussian", "uniform")):
        z = _z(laws, ACTS[act], 512)
        assert z.abs().max() < Z_MAX, (laws, z)


def test_the_null_is_calibrated_and_the_detector_fires():
    """Two independent Gaussian runs agree at the same bound, and a uniform draw of the wrong variance does not."""
    null = _z(("gaussian", "gaussian"), torch.tanh, 512, reference=("gaussian", "gaussian"))
    assert null.abs().max() < Z_MAX, null
    wrong = _z(("wide_uniform", "wide_uniform"), torch.tanh, 512)
    assert wrong.abs().max() > 2 * Z_MAX, wrong


def test_the_limit_is_not_the_trivial_one():
    """netsor_tanh_uniform (2): (1/n) sum (g0_i)^2 -> sigma_0^2, here sigma_0 = 1.7 (limit 2.89, not 0)."""
    n, sigma = 1024, 1.7
    ms = torch.tensor([_ms(sigma * _lin(torch.ones(n), _draw("uniform", n, 50 + s), n)) for s in range(SEEDS)])
    assert abs(float(ms.mean()) - sigma ** 2) < bands.mean(ms.numpy()), ms.mean()
    assert ms.mean() > 2.5


def _gaussian_expectation(f) -> float:
    """E f(xi), xi ~ N(0, 1), by Gauss-Hermite quadrature (80 nodes; machine precision for smooth f)."""
    nodes, weights = numpy.polynomial.hermite_e.hermegauss(80)
    return float((weights * f(nodes)).sum() / weights.sum())


SIGMAS = (1.3, 0.8)
TWO_MATRIX_LIMITS = {                                   # sigma_1^2 E act(sigma_0 xi)^2
    "tanh": SIGMAS[1] ** 2 * _gaussian_expectation(lambda x: numpy.tanh(SIGMAS[0] * x) ** 2),
    "relu": SIGMAS[1] ** 2 * SIGMAS[0] ** 2 / 2,
}


@cache
def _two_matrix_samples(law, n):
    """Per-seed ms(g^1) of `Programs.Univ.twoMat` for both activations on the same matrices."""
    samples = {act: [] for act in ACTS}
    for seed in range(500, 500 + 4 * SEEDS):
        g0 = SIGMAS[0] * _lin(torch.ones(n), _draw(law, n, 2 * seed), n)
        w1 = _draw(law, n, 2 * seed + 1)
        for act, fn in ACTS.items():
            samples[act].append(_ms(SIGMAS[1] * _lin(fn(g0), w1, n)))
        del w1
    return {act: torch.tensor(ms) for act, ms in samples.items()}


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("n", (256, 1024))
def test_two_matrix_witnesses_have_their_nonzero_limit(act, n):
    """netsor_tanh_two_matrix_witness / netsor_relu_two_matrix_witness (3): ms(g^1) -> sigma_1^2 E act(sigma_0 xi)^2 > 0
    under uniform entries. Gaussian entries meet the same bound (the null), the wrong variance 1.15^2 does not."""
    limit = TWO_MATRIX_LIMITS[act]
    assert limit > 0.2

    def z(law):
        ms = _two_matrix_samples(law, n)[act]
        return float((ms.mean() - limit) / (ms.std() / math.sqrt(4 * SEEDS)))

    band = bands.t(4 * SEEDS - 1, tests=2)
    assert abs(z("uniform")) < band
    assert abs(z("gaussian")) < band
    assert abs(z("wide_uniform")) > 2 * Z_MAX


def test_the_two_matrix_limits_are_the_stated_values():
    """tanh: sigma_1^2 E tanh(sigma_0 xi)^2 is below relu's sigma_1^2 sigma_0^2 / 2 and above 0; relu's E relu(xi)^2 =
    1/2 (symmetry of N(0, 1)) checked by the quadrature."""
    assert abs(_gaussian_expectation(lambda x: numpy.maximum(x, 0) ** 2) - 0.5) < 1e-3
    assert 0 < TWO_MATRIX_LIMITS["tanh"] < TWO_MATRIX_LIMITS["relu"]


def test_the_engine_draws_have_the_declared_moments():
    n = 1024
    torch.manual_seed(0)
    for std in (1.0, 0.37):
        w = setup_runtime.uniform_(torch.empty(n, n), std)
        assert float(w.abs().max()) <= math.sqrt(3) * std
        assert abs(float(w.mean())) < bands.gaussian_mean(n * n, std, tests=4)
        low, high = bands.uniform_mean_square(n * n, tests=4)
        assert low <= float(w.pow(2).mean()) / std ** 2 <= high
    # sub-Gaussian: the mgf of U(-a, a), sinh(a s) / (a s), is at most exp(s^2 / 2) when a = sqrt(3) (variance 1)
    a = math.sqrt(3)
    for s in torch.linspace(0.01, 12.0, 400).tolist():
        assert math.sinh(a * s) / (a * s) <= math.exp(s * s / 2)


def test_other_standardised_entry_laws():
    n = 400_000
    gen = torch.Generator().manual_seed(11)
    rademacher = torch.randint(0, 2, (n,), generator=gen).to(torch.float64) * 2 - 1
    assert float(rademacher.pow(2).mean()) == 1.0
    assert abs(float(rademacher.mean())) < bands.gaussian_mean(n, 1.0, tests=5)
    # the standard Gaussian truncated to [-a, a], divided by its standard deviation (std_subG_truncGauss)
    a = 1.5
    pdf = math.exp(-a * a / 2) / math.sqrt(2 * math.pi)
    mass = math.erf(a / math.sqrt(2))                    # P(|N(0, 1)| <= a)
    variance = 1 - 2 * a * pdf / mass
    z = torch.randn(3 * n, generator=gen)
    z = z[z.abs() <= a][:n] / math.sqrt(variance)
    # a bounded asymmetric mean-0 law, 2 w.p. 1/3 and -1 w.p. 2/3 (variance 2), standardised by sqrt(E x^2)
    u = (torch.rand(n, generator=gen) < 1 / 3).to(torch.float64) * 3 - 1
    u = u / math.sqrt(2)
    for law in (z, u):
        assert abs(float(law.mean())) < bands.gaussian_mean(len(law), 1.0, tests=5)     # standardised: sigma = 1
        assert abs(float(law.pow(2).mean()) - 1) < bands.mean(law.pow(2).numpy(), tests=5)
    assert float(u.abs().max()) <= 2 / math.sqrt(2)


@pytest.mark.parametrize("law", ("uniform", "gaussian"))
def test_operator_norm_of_subgaussian_matrices(law):
    """operator_norm_subgaussian: ||W / sqrt(n)|| -> 2 (variance 1) is far below 8 sqrt(c), c = 1 for these laws."""
    for n in (256, 512):
        w = _draw(law, n, n)
        op = float(torch.linalg.matrix_norm(w / math.sqrt(n), ord=2))
        assert 1.8 < op < 2.2 and op < 8, (law, n, op)


def test_operator_norm_of_rademacher_matrix():
    """The same operator-norm limit for seed-3 Rademacher entries at width 512."""
    rad = (torch.randint(0, 2, (512, 512), generator=torch.Generator().manual_seed(3)).to(torch.float64) * 2 - 1)
    assert 1.8 < float(torch.linalg.matrix_norm(rad / math.sqrt(512), ord=2)) < 2.2


def test_engine_orthogonal_draws_are_orthogonal_and_an_isometry():
    """haar_orthogonal_init (1) and (3): entries sqrt(n) O, used with 1/sqrt(n), have operator norm 1."""
    for n in (16, 128, 512):
        w = _draw("orthogonal", n, n)
        q = w / math.sqrt(n)
        assert float((q.T @ q - torch.eye(n)).abs().max()) < 1e-12
        assert abs(float(torch.linalg.matrix_norm(w / math.sqrt(n), ord=2)) - 1) < 1e-12
        # the torch initialiser the engine calls, directly
        t = torch.nn.init.orthogonal_(torch.empty(n, n))
        assert float((t.T @ t - torch.eye(n)).abs().max()) < 1e-12


def test_engine_orthogonal_draws_are_right_invariant():
    """haar_orthogonal_init (2): the fourth moment of (O V)_11 is Haar's 3 / (n (n + 2)) for a fixed orthogonal V
    that is not a coordinate permutation (the Householder reflection onto the all-ones direction), as for O itself;
    a signed permutation (orthogonal, not Haar) has 1/n^2."""
    n, draws = 6, 6000
    v = torch.ones(n) / math.sqrt(n)
    e = torch.zeros(n)
    e[0] = 1.0
    u = (e - v) / (e - v).norm()
    householder = torch.eye(n) - 2 * torch.outer(u, u)
    assert abs(float(householder[:, 0] @ householder[:, 0]) - 1) < 1e-12
    first, shifted = [], []
    with torch.random.fork_rng():
        torch.manual_seed(5)
        for _ in range(draws):
            q = setup_runtime.orthogonal_(torch.empty(n, n), 1 / math.sqrt(n), 1, n)
            first.append(q[0, 0])
            shifted.append((q @ householder)[0, 0])
    haar = 3 / (n * (n + 2))
    for entries in (torch.stack(first), torch.stack(shifted)):
        fourth = entries.pow(4)
        assert abs(float(fourth.mean()) - haar) < bands.mean(fourth.numpy(), tests=4), float(fourth.mean())
        assert abs(float(entries.pow(2).mean()) - 1 / n) < bands.mean(entries.pow(2).numpy(), tests=4)
    assert 1 / n ** 2 < haar / 2


@pytest.mark.parametrize("n", (64, 256))
def test_the_transposed_witness_separates_haar_from_gaussian(n):
    """haar_transposed_witness: g0 = W 1, g1 = W^T g0. Haar: ms(g1) = 1 at every width; Gaussian: E ms(g1) =
    2 + 1/n exactly (Wishart: E (W^T W)^2 = n (2 n + 1) I), a Wishart value the sample must match."""
    ones = torch.ones(n)

    def ms_g1(law, seed):
        w = _draw(law, n, seed)
        return _ms(_lin(_lin(ones, w, n), w, n, transpose=True))

    haar = torch.tensor([ms_g1("orthogonal", s) for s in range(SEEDS)])
    assert float((haar - 1).abs().max()) < 1e-12
    gauss = torch.tensor([ms_g1("gaussian", 100 + s) for s in range(4 * SEEDS)])
    z = (gauss.mean() - (2 + 1 / n)) / (gauss.std() / math.sqrt(4 * SEEDS))
    assert abs(z) < bands.t(4 * SEEDS - 1), z
    assert gauss.mean() - haar.mean() > 0.9


@pytest.mark.parametrize("law", ("orthogonal", "uniform", "gaussian"))
def test_layered_relu_forward_pass_has_the_gaussian_limit(law):
    """netsor_layered_haar (and netsor_layered_univ for uniform): three matrices each used once, forward, relu: the
    mean squares are 1, 1/2, 1/4 under every law; under Haar each matrix is an exact isometry (ms(g_k+1) = ms(relu g_k))
    and ms(g0) = 1, while ms(relu g) = 1/2 ms(g) holds only in the limit."""
    n = 512
    rows = []
    for s in range(SEEDS):
        g = _lin(torch.ones(n), _draw(law, n, 10 + 3 * s), n)
        out = [_ms(g)]
        for k in (1, 2):
            relu = torch.relu(g)
            g = _lin(relu, _draw(law, n, 10 + 3 * s + k), n)
            out.append(_ms(g))
            if law == "orthogonal":
                assert abs(out[-1] - _ms(relu)) < 1e-12
        rows.append(out)
    stats = torch.tensor(rows)
    if law == "orthogonal":                       # ms(g0) = 1 exactly, no spread to normalise by
        assert float((stats[:, 0] - 1).abs().max()) < 1e-12
        stats = stats[:, 1:]
    limits = torch.tensor([1.0, 0.5, 0.25])[-stats.shape[1]:]
    z = (stats.mean(dim=0) - limits) / (stats.std(dim=0) / math.sqrt(SEEDS))
    assert z.abs().max() < Z_MAX, (law, z)


@cache
def _network_second_moment(law: str, n: int, offset: int) -> torch.Tensor:
    """E_v n f(x)^2 = (1/n) sum_i tanh(h2_i)^2 for f = (1/n) sum_i v_i tanh(h2_i), h2 = W tanh(h1) / sqrt(n), h1 = U x,
    x = (1, 0), v ~ N(0, I) integrated out; U Gaussian (vector-like parameters keep their law), W drawn from `law`."""
    out = []
    for s in range(offset, offset + SEEDS):
        with torch.random.fork_rng():
            torch.manual_seed(s)
            h1 = torch.randn(n)
        h2 = _lin(torch.tanh(h1), _draw(law, n, 10_000 + s), n)
        out.append(_ms(torch.tanh(h2)))
    return torch.tensor(out)


def _network_z(law: str, n: int) -> float:
    gap = _network_second_moment(law, n, 0) - _network_second_moment("gaussian", n, 1000)
    null = _network_second_moment("gaussian", n, 2000) - _network_second_moment("gaussian", n, 3000)
    return float(gap.mean() / (null.std() / math.sqrt(SEEDS)))


def test_network_law_with_uniform_hidden_matrix_at_initialisation():
    """netsor_mlp_t_steps_network_law_univ at t = 0: the output's second moment is the same under uniform and
    Gaussian W (null: two independent Gaussian runs), and a variance change of W is detected."""
    band = bands.t(SEEDS - 1, tests=2)
    assert abs(_network_z("uniform", 1024)) < band
    assert abs(_network_z("gaussian", 1024)) < band
    assert abs(_network_z("wide_uniform", 1024)) > 2 * Z_MAX
