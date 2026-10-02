"""Area RatesPair: O(1/n) rates for K inputs through the SAME weights of an MLP at init, with an unbounded Lipschitz
activation (relu included), tensor_engine/claims/rates_pair.py (`mlp_kernel_rate`, `mlp_pair_rate_unbounded`).

Numerics, float64 on CPU with the executed torch ops (`torch_ops.linear` with the fused factor sigma/sqrt(fan_in),
`torch_ops.act`), the MLP of `Limits.pre` with K inputs as the rows of one matrix:
  * the K x K limit kernel (`RatesPair.kernelK`) by 2-D Gauss-Hermite quadrature (every entry only involves the pair
    (U_a, U_b)); the Gaussian average does not depend on the factor (Cholesky vs symmetric square root);
  * relu pairs and a 3-input kernel: the measured E ||empG_l - P_l||_F^2 is below the claim's gramConst_l / n
    (the constants are the recursion of `formal/TensorEngine/Proofs/RatesPair/Defs.lean`), the pre-activation Gram
    entries are within crossConst / n, l1-Lipschitz test functions of the K pre-activations obey testConst / n;
  * the errors decay like n^-1 in mean square (the rate is real, not only an upper bound);
  * the pair claim: the 2 x 2 specialisation is `Rates.kernel2` (same recursion in Cholesky form), and
    pairLam = det/(a + b) is below the smallest eigenvalue;
  * the training claim (`mlp_training_step_rate`): the one-hidden-layer network of `Programs.Training` trained one
    muP SGD step (torch autograd on the executed ops, logistic loss) matches the closed form (1/n) sum_i stepMap
    to 1e-12, the output at init and after the step are within the claim's L1 bounds (trainConst / sqrt n) of 0
    and of the limit f' (a Gaussian expectation by quadrature) for tanh and relu, and the error decays like n^-1/2.
"""
import math

import numpy as np
import torch

from tensor_engine import torch_ops
from tensor_engine.claims.rates_pair import MLP_KERNEL_RATE, MLP_PAIR_RATE_UNBOUNDED, MLP_TRAINING_STEP_RATE

_NUMPY_ACT = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "sigmoid": lambda z: 1 / (1 + np.exp(-z)),
              "gelu": lambda z: z * 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))),
              "silu": lambda z: z / (1 + np.exp(-z))}
# (activation, Lipschitz constant, sigma)
_ACTS = (("relu", 1.0, math.sqrt(2.0)), ("gelu", 1.1, 1.5), ("silu", 1.1, 1.5), ("tanh", 1.0, 1.5))


def _pair_avg(f, saa, sbb, sab, nodes=48):
    """E f(U, U'), (U, U') ~ N(0, [[saa, sab], [sab, sbb]]), by 2-D Gauss-Hermite (Cholesky form)."""
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    z0, z1 = np.meshgrid(z, z, indexing="ij")
    w2 = np.outer(w, w) / (2 * math.pi)
    u = math.sqrt(max(saa, 0.0)) * z0
    alpha = sab / math.sqrt(saa) if saa > 1e-14 else 0.0
    u2 = alpha * z0 + math.sqrt(max(sbb - alpha ** 2, 0.0)) * z1
    return float(np.sum(w2 * f(u, u2)))


def _kernels(sigma, act, gram0, depth):
    """RatesPair.kernelK: S_0 = sigma^2 gram0, S_(l+1)_ab = sigma^2 E phi(U_a) phi(U_b), U ~ N(0, S_l)."""
    phi = _NUMPY_ACT[act]
    s = [sigma ** 2 * gram0]
    for _ in range(depth - 1):
        cur, k = s[-1], gram0.shape[0]
        nxt = np.zeros_like(cur)
        for a in range(k):
            for b in range(k):
                nxt[a, b] = sigma ** 2 * _pair_avg(lambda u, v: phi(u) * phi(v), cur[a, a], cur[b, b], cur[a, b])
        s.append(nxt)
    return s


def _constants(sigma, act, lip, kernels, lam, n):
    """gramConst_l for l = 0..depth - 1 (Defs.lean): varC0 / varC1 / meanC at the data of S_(l-1)."""
    k = kernels[0].shape[0]
    a0 = abs(float(_NUMPY_ACT[act](np.array(0.0))))
    big_a, big_b = 2 * lip * a0, lip ** 2
    out = [0.0]
    for l in range(len(kernels) - 1):
        t = float(np.trace(kernels[l]))
        var0 = 3 * big_a ** 2 * k ** 2 * t + 12 * big_b ** 2 * k ** 4 * t ** 2
        var1 = big_a ** 2 * k ** 3 / t + 12 * big_b ** 2 * k ** 5
        cstar = 2 * math.sqrt(t / lam[l]) + 2 * math.sqrt(k)
        mean = 2 * (big_a + 2 * big_b * k * math.sqrt(t)) ** 2 * k ** 2 / lam[l] + 2 * big_b ** 2 * k ** 4 * cstar ** 2
        out.append(k ** 2 * var0 + k ** 2 * (var1 / n + mean) * sigma ** 4 * out[-1])
    return out


def _cross_const(sigma, kernels, gram_c, n, l, a, b):
    s = kernels[l]
    return 8 * (s[a, a] ** 2 + s[b, b] ** 2) + (16 / n + 2) * sigma ** 4 * gram_c[l]


def _test_const(sigma, lip_psi, kernels, lam, gram_c, n, l):
    k = kernels[0].shape[0]
    t = float(np.trace(kernels[l]))
    return (3 * lip_psi ** 2 * k ** 2 * t
            + (lip_psi ** 2 * k ** 3 / (n * t) + 2 * lip_psi ** 2 * k ** 2 / lam[l]) * sigma ** 4 * gram_c[l])


def _simulate(sigma, act, x, depth, width, gen):
    """Per layer: (pre-activations h^l (K, n), inputs of the layer a^(l-1)); all K inputs share the weights."""
    out, a = [], x
    for _ in range(depth):
        fan_in = a.shape[-1]
        w = torch.randn(width, fan_in, generator=gen, dtype=torch.float64)
        h = torch_ops.linear(a, w, 1, 1, factor=sigma / math.sqrt(fan_in))
        out.append((h, a))
        a = torch_ops.act(h, act)
    return out


def _setup(act, sigma, depth, k=3, d0=8, seed=5):
    x = torch.randn(k, d0, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    gram0 = (x @ x.T / d0).numpy()
    kernels = _kernels(sigma, act, gram0, depth + 1)
    lam = [0.999 * float(np.linalg.eigvalsh(s).min()) for s in kernels]
    assert min(lam) > 0
    return x, gram0, kernels, lam


def test_claim_names_the_constants_and_has_no_exponent_reading():
    for claim in (MLP_KERNEL_RATE, MLP_PAIR_RATE_UNBOUNDED, MLP_TRAINING_STEP_RATE):
        assert claim.terms == ()
    for name in ("RatesPair.trainConst", "RatesPair.growD", "Programs.Training.outAfter", "Programs.Training.outLimit"):
        assert name in MLP_TRAINING_STEP_RATE.lean_identity
    for name in ("RatesPair.gramConst", "RatesPair.crossConst", "RatesPair.testConst", "RatesPair.kernelK",
                 "RatesPair.gaussK", "Limits.pre", "Limits.law"):
        assert name in MLP_KERNEL_RATE.lean_identity
    assert "Rates.kernel2" in MLP_PAIR_RATE_UNBOUNDED.lean_identity


def test_gaussian_average_does_not_depend_on_the_factor():
    """gaussK_eq_factor: E f(sqrt(S) Z) = E f(C Z) for every C with C C^T = S (symmetric root vs Cholesky)."""
    rng = np.random.default_rng(0)
    b = rng.standard_normal((3, 3))
    s = b @ b.T + 0.1 * np.eye(3)
    w, v = np.linalg.eigh(s)
    root = v @ np.diag(np.sqrt(w)) @ v.T
    chol = np.linalg.cholesky(s)
    z = rng.standard_normal((400000, 3))
    f = lambda y: np.maximum(y[:, 0], 0) * np.abs(y[:, 1] - y[:, 2]) + np.sin(y[:, 2])
    assert np.allclose(root @ root.T, s) and np.allclose(chol @ chol.T, s)
    assert abs(f(z @ root.T).mean() - f(z @ chol.T).mean()) < 6e-3


def test_pair_kernel_is_kernel2_and_lambda_bound():
    """K = 2: kernelK is `Rates.kernel2` (Cholesky form) and pairLam = det/(a + b) <= smallest eigenvalue."""
    sigma, act = 1.5, "relu"
    x = torch.randn(2, 6, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    gram0 = (x @ x.T / 6).numpy()
    ks = _kernels(sigma, act, gram0, 3)
    phi = _NUMPY_ACT[act]
    a, c, b = sigma ** 2 * gram0[0, 0], sigma ** 2 * gram0[0, 1], sigma ** 2 * gram0[1, 1]
    for l in range(3):
        s = ks[l]
        assert np.allclose([s[0, 0], s[0, 1], s[1, 1]], [a, c, b], rtol=2e-2)
        det = a * b - c ** 2
        assert det > 0
        assert det / (a + b) <= np.linalg.eigvalsh(s).min() + 1e-12
        # kernel2 recursion: sigma^2 E[(phi(U)^2, phi(U) phi(U'), phi(U')^2)] with (U, U') = Cholesky image
        z, w = np.polynomial.hermite_e.hermegauss(60)
        z0, z1 = np.meshgrid(z, z, indexing="ij")
        w2 = np.outer(w, w) / (2 * math.pi)
        u, u2 = math.sqrt(a) * z0, c / math.sqrt(a) * z0 + math.sqrt(b - c ** 2 / a) * z1
        a, c, b = (sigma ** 2 * float(np.sum(w2 * phi(u) ** 2)), sigma ** 2 * float(np.sum(w2 * phi(u) * phi(u2))),
                   sigma ** 2 * float(np.sum(w2 * phi(u2) ** 2)))


def _run(act, lip, sigma, depth, seeds, widths, k=3):
    """One simulation per (width, seed): for every layer the input Gram error, the pre-activation Gram error and the
    test-function error of Psi(y) = |y_0| + |y_1 - y_2| (exact Gaussian average sqrt(2/pi) (sqrt(S_00) +
    sqrt(Var(y_1 - y_2))), L_Psi = 1). Mean squares over the seeds, with the claim's bounds."""
    x, gram0, kernels, lam = _setup(act, sigma, depth, k=k)
    post = [kernels[l] / sigma ** 2 for l in range(depth)]                    # P_l (RatesPair.postKernelK)
    res = {"gram": [], "cross": [], "test": [], "gram_b": [], "cross_b": [], "test_b": []}
    for width in widths:
        gen = torch.Generator().manual_seed(200 + width)
        gram_c = _constants(sigma, act, lip, kernels, lam, width)
        e_gram, e_cross, e_test = np.zeros(depth), np.zeros((depth, k, k)), np.zeros(depth)
        for _ in range(seeds):
            sim = _simulate(sigma, act, x, depth, width, gen)
            for l in range(depth):
                a_l, h = sim[l][1], sim[l][0]                                  # a^l (the input of layer l + 1), h^(l+1)
                e_gram[l] += float(np.sum(((a_l @ a_l.T / a_l.shape[-1]).numpy() - post[l]) ** 2)) / seeds
                e_cross[l] += ((h @ h.T / width).numpy() - kernels[l]) ** 2 / seeds
                s = kernels[l]
                lim = math.sqrt(2 / math.pi) * (math.sqrt(s[0, 0]) + math.sqrt(s[1, 1] + s[2, 2] - 2 * s[1, 2]))
                e_test[l] += ((h[0].abs() + (h[1] - h[2]).abs()).mean().item() - lim) ** 2 / seeds
        res["gram"].append(e_gram)
        res["cross"].append(e_cross)
        res["test"].append(e_test)
        res["gram_b"].append(np.array(gram_c[:depth]) / width)
        res["cross_b"].append(np.array([[[_cross_const(sigma, kernels, gram_c, width, l, a, b) / width
                                          for b in range(k)] for a in range(k)] for l in range(depth)]))
        res["test_b"].append(np.array([_test_const(sigma, 1.0, kernels, lam, gram_c, width, l) / width
                                       for l in range(depth)]))
    return {name: np.array(v) for name, v in res.items()}


def test_three_input_kernel_rates_numeric():
    """mlp_kernel_rate (1), (2), (3) for K = 3 inputs and unbounded activations (relu, silu): the measured mean-square
    errors of the input Gram, the pre-activation Gram entries and an l1-Lipschitz test function are below the claim's
    constants over n, and decay like 1/n."""
    depth, seeds, widths = 3, 12, (48, 192, 768)
    for act, lip, sigma in (_ACTS[0], _ACTS[2]):
        res = _run(act, lip, sigma, depth, seeds, widths)
        assert np.all(res["gram"][:, 1:] <= res["gram_b"][:, 1:]), (act, res["gram"] / res["gram_b"])
        assert np.all(res["cross"] <= res["cross_b"]), (act, (res["cross"] / res["cross_b"]).max())
        assert np.all(res["test"] <= res["test_b"]), (act, (res["test"] / res["test_b"]).max())
        logn = np.log(widths)
        for name, sl in (("gram", np.s_[:, 1:]), ("test", np.s_[:, :]), ("cross", np.s_[:, :, 0, 1])):
            slope = np.polyfit(logn, np.log(res[name][sl].clip(1e-30).reshape(len(widths), -1)), 1)[0]
            assert np.all(slope < -0.4) and np.all(slope > -1.8), (act, name, slope)


def test_relu_pair_numeric():
    """The unbounded case at the pair level: relu (phi(0) = 0, unbounded), the cross term <h, h'>_n against the pair
    kernel entry, E(.)^2 <= crossConst / n and decaying like 1/n; the same for the Gram diagonal."""
    sigma, depth, seeds, widths = math.sqrt(2.0), 3, 32, (48, 192, 768)
    x = torch.randn(2, 7, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    gram0 = (x @ x.T / 7).numpy()
    kernels = _kernels(sigma, "relu", gram0, depth + 1)
    lam = [0.999 * float(np.linalg.eigvalsh(s).min()) for s in kernels]
    errs, bounds = [], []
    for width in widths:
        gen = torch.Generator().manual_seed(77 + width)
        gram_c = _constants(sigma, "relu", 1.0, kernels, lam, width)
        e = np.zeros(depth)
        for _ in range(seeds):
            sim = _simulate(sigma, "relu", x, depth, width, gen)
            for l in range(depth):
                h = sim[l][0]
                e[l] += (float((h[0] * h[1]).mean()) - kernels[l][0, 1]) ** 2 / seeds
        errs.append(e)
        bounds.append(np.array([_cross_const(sigma, kernels, gram_c, width, l, 0, 1) / width for l in range(depth)]))
    errs, bounds = np.array(errs), np.array(bounds)
    assert np.all(errs <= bounds), (errs / bounds)
    slope = np.polyfit(np.log(widths), np.log(errs), 1)[0]
    assert np.all(slope < -0.6) and np.all(slope > -1.6), slope


# ---- the training claim ------------------------------------------------------------------------------------------

def _train_setup(act, n, d, seed):
    """The network of `Programs.Training`: U (n, d), v (n,), iid N(0, 1)."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(n, d, generator=gen, dtype=torch.float64), torch.randn(n, generator=gen, dtype=torch.float64))


def _train_step(act, u, v, xi, xi2, eta, y=1.0):
    """One muP SGD step (m = 1/n, lrU = lrV = eta n) by torch autograd of the logistic loss on the executed ops.
    Returns (f at init on xi, f after the step on xi2, the closed form (1/n) sum_i stepMap(chi, row i))."""
    n, d = u.shape
    u = u.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)
    h = torch_ops.linear(xi, u, 1, 1, factor=1 / math.sqrt(d))
    f = torch_ops.linear(torch_ops.act(h, act), v[None, :], 1, 1, factor=1 / n)[0]
    loss = torch.nn.functional.softplus(-y * f)                              # l(f) = log(1 + exp(-y f)), l' bounded by 1
    loss.backward()
    chi = float(-y * torch.sigmoid(-y * f.detach()))
    lr = eta * n
    u2, v2 = (u - lr * u.grad).detach(), (v - lr * v.grad).detach()
    h2 = torch_ops.linear(xi2, u2, 1, 1, factor=1 / math.sqrt(d))
    after = float(torch_ops.linear(torch_ops.act(h2, act), v2[None, :], 1, 1, factor=1 / n)[0])
    with torch.no_grad():
        h0 = torch_ops.linear(xi, u.detach(), 1, 1, factor=1 / math.sqrt(d))
        hb = torch_ops.linear(xi2, u.detach(), 1, 1, factor=1 / math.sqrt(d))
        out_init = float(f.detach())
        gram = float(xi @ xi2) / d
        dact = (lambda z: (z > 0).double()) if act == "relu" else (lambda z: 1 - torch.tanh(z) ** 2)
        closed = float(((v.detach() - eta * chi * torch_ops.act(h0, act))
                        * torch_ops.act(hb - eta * chi * gram * v.detach() * dact(h0), act)).mean())
    return out_init, after, closed


def _train_limit(act, eta, xi, xi2, chi0, nodes=48):
    """f' limit = E[(Z^v - eta chi0 phi(Z^h)) phi(Z^hbar - eta chi0 g Z^v phi'(Z^h))] by Gauss-Hermite: (Z^h, Z^hbar)
    ~ N(0, [[|xi|^2, <xi, xi'>], [., |xi'|^2]]/d), Z^v ~ N(0, 1) independent."""
    d = xi.shape[0]
    phi = _NUMPY_ACT[act]
    dphi = (lambda z: (z > 0).astype(float)) if act == "relu" else (lambda z: 1 - np.tanh(z) ** 2)
    saa, sbb, sab = float(xi @ xi) / d, float(xi2 @ xi2) / d, float(xi @ xi2) / d
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    z0, z1, zv = np.meshgrid(z, z, z, indexing="ij")
    w3 = w[:, None, None] * w[None, :, None] * w[None, None, :] / (2 * math.pi) ** 1.5
    zh = math.sqrt(saa) * z0
    alpha = sab / math.sqrt(saa)
    zb = alpha * z0 + math.sqrt(max(sbb - alpha ** 2, 0.0)) * z1
    val = (zv - eta * chi0 * phi(zh)) * phi(zb - eta * chi0 * (sab) * zv * dphi(zh))
    return float(np.sum(w3 * val))


def _mom4_maxnorm(k):
    """RatesPair.mom4 = E (1 + ||r||)^4 with ||.|| the Pi (max) norm of Lean, r ~ N(0, I_k): ||r|| = max_i |r_i| has CDF
    (2 Phi(t) - 1)^k = erf(t/sqrt 2)^k, E (1 + M)^4 = 1 + int_0^inf 4 (1 + t)^3 (1 - F(t)) dt."""
    t = np.linspace(0.0, 12.0, 200001)
    cdf = np.vectorize(math.erf)(t / math.sqrt(2)) ** k
    integrand = 4 * (1 + t) ** 3 * (1 - cdf)
    return 1 + float(np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(t)))


def _train_const(act, d, xi, xi2, eta, b_l=1.0, l_l=0.25, lip=1.0, m_phi=1.0):
    """RatesPair.trainConst (TrainDefs.lean): growD, mom4 = E (1 + max-norm of r)^4, CK, CPsi, CX."""
    phi0 = abs(float(_NUMPY_ACT[act](np.array(0.0))))
    ina = lambda x: float(np.abs(x).sum()) / math.sqrt(d)
    gram = float(xi @ xi2) / d
    grow = 1 + ina(xi) + ina(xi2) + abs(eta) * (phi0 + lip * ina(xi)) + abs(eta) * abs(gram) * m_phi
    mom4 = _mom4_maxnorm(d + 1)
    ck = 2 * (1 + b_l) * grow ** 2 * lip + grow * phi0
    cpsi = (1 + b_l) * grow * phi0 + (1 + b_l) ** 2 * grow ** 2 * lip
    cx = phi0 + lip * ina(xi)
    return (cpsi * math.sqrt(mom4) + l_l * (cx ** 2 * mom4 + 2 * ck ** 2 * mom4) / 2,
            cx * math.sqrt(mom4))                                              # (trainConst, the init constant)


def test_training_step_rate_numeric():
    """mlp_training_step_rate: (0) the executed step (torch autograd) is the closed form (1/n) sum stepMap; (1) E|f| at
    init and (2) E|f' - f'_limit| after the step are below the claim's constants / sqrt(n), and decay like n^-1/2."""
    d, eta, seeds, widths = 5, 0.8, 120, (64, 256, 1024)
    gen = torch.Generator().manual_seed(21)
    xi = torch.randn(d, generator=gen, dtype=torch.float64)
    xi2 = torch.randn(d, generator=gen, dtype=torch.float64)
    for act in ("tanh", "relu"):
        chi0 = -0.5                                                             # l'(0), y = 1
        limit = _train_limit(act, eta, xi.numpy(), xi2.numpy(), chi0)
        const, const_init = _train_const(act, d, xi.numpy(), xi2.numpy(), eta)
        errs, inits = [], []
        for width in widths:
            e, i0 = 0.0, 0.0
            for s in range(seeds):
                u, v = _train_setup(act, width, d, 1000 * width + s)
                out_init, after, closed = _train_step(act, u, v, xi, xi2, eta)
                assert abs(after - closed) < 1e-10, (act, after, closed)         # the executed step is the row average
                e += abs(after - limit) / seeds
                i0 += abs(out_init) / seeds
            errs.append(e)
            inits.append(i0)
            assert e <= const / math.sqrt(width), (act, width, e, const / math.sqrt(width))
            assert i0 <= const_init / math.sqrt(width), (act, width, i0)
        slope = np.polyfit(np.log(widths), np.log(errs), 1)[0]
        assert -0.9 < slope < -0.15, (act, slope, errs)
