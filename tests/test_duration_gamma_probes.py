"""The duration-exponent probes (experiments/duration_gamma_probes.py): the metric operator, the Adam metric against the
executed step, and both q estimators on a quadratic of known q."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from experiments.duration_gamma_probes import (adam_metric, curvature, extremes, fit_power, lanczos, gauss, setup,
                                                spectral_q)
from tensor_engine.calculus import StepForm
from tensor_engine.torch_model import loss_fn
from tensor_engine.torch_optim import EngineOptimizer

@pytest.fixture(autouse=True)
def one_thread():
    """Intra-op threads spin on a shared CPU (HVPs ~100x slower at 4 threads under load)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


Q = 1.2
LAM = np.geomspace(1e-7, 1, 3000)
MU = np.diff(np.concatenate([[0], LAM ** Q]))          # mu([0, x]) = x^q on the grid
TS = np.geomspace(10, 1e3, 8)                          # 2 lambda t spans the grid's interior


def test_operator_matches_dense_metric_curvature():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 4)).double()
    x, y = torch.randn(6, 3, 5, dtype=torch.float64), torch.randint(0, 4, (6, 3))
    names, params = zip(*net.named_parameters())
    shapes = [p.shape for p in params]
    diag = [torch.rand_like(p) + 0.1 for p in params]

    def logits(flat):
        chunks = torch.split(flat, [p.numel() for p in params])
        return functional_call(net, {n: c.reshape(s) for n, c, s in zip(names, chunks, shapes)}, (x,))

    flat = torch.cat([p.detach().reshape(-1) for p in params])
    root = torch.cat([a.reshape(-1) for a in diag]).sqrt()
    def loss(flat):
        return F.cross_entropy(logits(flat).reshape(-1, 4), y.reshape(-1))

    hessian = torch.autograd.functional.hessian(loss, flat)
    jac = torch.autograd.functional.jacobian(logits, flat).reshape(-1, 4, flat.numel())
    probs = logits(flat).reshape(-1, 4).softmax(-1).detach()
    out = (torch.diag_embed(probs) - probs[:, :, None] * probs[:, None, :]) / probs.shape[0]
    ggn = torch.einsum("nap,nab,nbq->pq", jac, out, jac)
    for kind, dense in (("hessian", hessian), ("ggn", ggn)):
        metric = root[:, None] * dense * root[None, :]
        apply, g = curvature(lambda: net(x), y, list(params), diag, kind)
        v = torch.randn(flat.numel(), dtype=torch.float64)
        torch.testing.assert_close(apply(v), metric @ v, rtol=1e-10, atol=1e-12)
        eig = torch.linalg.eigvalsh(metric)
        top, bottom = extremes(apply, flat.numel(), flat.numel())
        assert abs(top - eig[-1]) < 1e-8 * eig.abs().max() and abs(bottom - eig[0]) < 1e-8 * eig.abs().max()
    grad = torch.autograd.grad(F.cross_entropy(net(x).reshape(-1, 4), y.reshape(-1)), params)
    torch.testing.assert_close(g, root * torch.cat([q.reshape(-1) for q in grad]))


def test_adam_metric_is_the_executed_step():
    """beta1 = 0 (m_hat = g): the shipped step is exactly -eta A g in the metric read after it, and the metric folded
    from the step's gradient beforehand is that metric."""
    model, groups = setup("mup", 0.5, 0.5, 0, 8, betas=(0.0, 0.99))
    model.double()                                      # float64: the comparison is not of float32 rounding
    ratios, eta = [g["lr"] for g in groups], 1e-3
    opt = EngineOptimizer(groups)
    for g, r in zip(opt.param_groups, ratios):
        g["lr"] = eta * r
    rng = torch.Generator().manual_seed(0)
    for step in range(4):
        x = torch.randint(0, 256, (4, 9), generator=rng)
        opt.zero_grad()
        loss_fn(model(x[:, :-1])[0], x[:, 1:]).backward()
        if step == 3:
            params, _, beta1, excluded = adam_metric(opt, ratios)
            folded = adam_metric(opt, ratios, fold=[p.grad for p in params])[1]
            before = [p.detach().clone() for p in params]
        opt.step()
    assert beta1 == 0.0 and not excluded
    after = adam_metric(opt, ratios)[1]
    for p, a, b, f in zip(params, after, before, folded):
        torch.testing.assert_close(p.detach() - b, -eta * a * p.grad, rtol=1e-8, atol=1e-15)
        torch.testing.assert_close(f, a, rtol=1e-12, atol=0)


def test_non_adam_groups_are_excluded():
    model, groups = setup("hyperp", 0.5, 0.5, 0, 8)
    opt = EngineOptimizer(groups)
    x = torch.randint(0, 256, (2, 9))
    loss_fn(model(x[:, :-1])[0], x[:, 1:]).backward()
    opt.step()
    params, _, _, excluded = adam_metric(opt, [g["lr"] for g in groups])
    left_out = [g for g in opt.param_groups if g["name"] in excluded]
    assert left_out and all(g["transform"].step_form is not StepForm.ADAM or g["sphere"] for g in left_out)
    assert {id(p) for p in params}.isdisjoint(id(p) for g in left_out for p in g["params"])


def test_lanczos_laplace_recovers_q():
    lam = torch.tensor(LAM)
    g = torch.tensor(np.sqrt(2 * LAM * MU))           # g~ . u_i = lambda_i c_i, mu_i = lambda_i c_i^2 / 2
    result = spectral_q(lambda v: lam * v, g, torch.zeros_like(g), TS, 128)
    assert result["steps_needed"] <= 128
    assert abs(result["q"] - Q) < 0.01 and abs(result["q_half_steps"] - Q) < 0.05
    assert abs(spectral_q(lambda v: lam * v, g, torch.zeros_like(g), TS, 24)["q"] - Q) > 0.1    # unconverged: visible


def test_noise_subtraction_is_unbiased():
    lam, rng = torch.tensor(LAM), torch.Generator().manual_seed(0)
    g = torch.tensor(np.sqrt(2 * LAM * MU))
    exact = np.exp(-2 * np.outer(TS, LAM)) @ (2 * LAM * MU)
    sigma = 1e-3 * float(g.norm()) / np.sqrt(len(LAM))     # noise G is ~ the signal's at the last horizon
    plain, clean = [], []
    for _ in range(30):
        e1, e2 = (sigma * torch.randn(len(LAM), generator=rng, dtype=torch.float64) for _ in range(2))
        r = spectral_q(lambda v: lam * v, g + (e1 + e2) / 2, (e1 - e2) / 2, TS, 128)
        plain.append(r["G"])
        clean.append(np.array(r["G"]) - np.array(r["G_noise"]))
    clean, plain = np.array(clean) / exact, np.array(plain) / exact
    assert np.all(np.abs(clean.mean(0) - 1) < 3 * clean.std(0) / np.sqrt(30) + 1e-3)
    assert plain.mean(0)[-1] - 1 > 10 * clean.std(0)[-1] / np.sqrt(30)


def test_gauss_quadrature_is_exact_on_small_spectra():
    lam = torch.tensor([0.5, 2.0, 3.0])
    nodes, weights = gauss(*lanczos(lambda v: lam * v, torch.tensor([1.0, 2.0, 2.0]), 10))
    np.testing.assert_allclose(nodes, [0.5, 2.0, 3.0], rtol=1e-12)
    np.testing.assert_allclose(weights, [1 / 9, 4 / 9, 4 / 9], rtol=1e-10)


def test_dynamical_fit_recovers_q():
    """Small-step GD on the quadratic, loss offset 0.5: L = L_inf + C t^-q over the window."""
    eta, theta = 0.05, np.sqrt(2 * MU / LAM)
    checks, records = set(np.unique(np.geomspace(1, 2e3 / eta, 48).astype(int))), []
    for k in range(1, max(checks) + 1):
        theta = theta - eta * LAM * theta
        if k in checks:
            records.append((eta * k, 0.5 * (LAM * theta ** 2).sum() + 0.5))
    t, L = np.array(records).T
    window = (t >= TS[0]) & (t <= TS[-1])
    fit = fit_power(t[window], L[window])
    assert abs(fit["q"] - Q) < 0.03 and abs(fit["L_inf"] - 0.5) < 1e-3 and not fit["edge_of_grid"]
