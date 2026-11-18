"""The duration-exponent probes (experiments/duration_gamma_probes.py): the metric operator, the Adam metric against the
executed step, the batch glue, and both q estimators on quadratics of known q."""
import argparse
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import stats
from torch.func import functional_call

import experiments.duration_gamma_probes as P
from experiments.duration_gamma import setup
from experiments.duration_gamma_probes import (adam_metric, curvature, decay, fit_power, gauss, half_gradients, horizons,
                                                lanczos, mean_ci, slope_q, spectral_q, top_eigenvalue)
from tensor_engine.calculus import StepForm
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

Q = 1.2
LAM = np.geomspace(1e-7, 1, 3000)
MU = np.diff(np.concatenate([[0], LAM ** Q]))          # mu([0, x]) = x^q on the grid
TS = np.geomspace(10, 1e3, 8)                          # 2 lambda t spans the grid's interior
KEY = {"preset": "mup", "width": 0.5, "depth": 0.5, "seed": 0}


@pytest.fixture(autouse=True)
def one_thread():
    """Intra-op threads spin on a shared CPU (HVPs ~100x slower at 4 threads under load)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def stepped(preset, betas=(0.9, 0.99), decayed=False):
    """The sweep's model in float64 and its optimizer after one step, with ratios and a token batch; ``decayed``: every
    other group takes coupled weight decay."""
    model, _ = setup({**KEY, "preset": preset}, betas)
    optimizer = PRESETS[preset].optimizer
    groups = param_groups(model.double(), 1.0, optimizer=optimizer.with_base(betas, optimizer.base.eps))
    for g in groups[::2] if decayed else ():
        g["weight_decay"] = 0.1
    ratios, opt = [g["lr"] for g in groups], EngineOptimizer(groups)
    x = torch.randint(0, 256, (4, 9), generator=torch.Generator().manual_seed(0))
    loss_fn(model(x[:, :-1])[0], x[:, 1:]).backward()
    opt.step()
    return model, opt, ratios, x


def test_operator_matches_dense_metric_curvature():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 4)).double()
    x, y = torch.randn(6, 3, 5, dtype=torch.float64), torch.randint(0, 4, (6, 3))
    names, params = zip(*net.named_parameters())
    diag = [torch.rand_like(p) + 0.1 for p in params]

    def logits(flat):
        chunks = torch.split(flat, [p.numel() for p in params])
        return functional_call(net, {n: c.reshape(p.shape) for n, c, p in zip(names, chunks, params)}, (x,))

    def loss(flat):
        return F.cross_entropy(logits(flat).reshape(-1, 4), y.reshape(-1))

    flat = torch.cat([p.detach().reshape(-1) for p in params])
    root = torch.cat([a.reshape(-1) for a in diag]).sqrt()
    jac = torch.autograd.functional.jacobian(logits, flat).reshape(-1, 4, flat.numel())
    probs = logits(flat).reshape(-1, 4).softmax(-1).detach()
    out = (torch.diag_embed(probs) - probs[:, :, None] * probs[:, None, :]) / probs.shape[0]
    dense = {"hessian": torch.autograd.functional.hessian(loss, flat),
             "ggn": torch.einsum("nap,nab,nbq->pq", jac, out, jac)}
    for kind, C in dense.items():
        metric = root[:, None] * C * root[None, :]
        apply = curvature(lambda: net(x), y, list(params), diag, kind)
        v = torch.randn(flat.numel(), dtype=torch.float64)
        torch.testing.assert_close(apply(v), metric @ v, rtol=1e-10, atol=1e-12)
        eig = torch.linalg.eigvalsh(metric)
        top = top_eigenvalue(apply, flat.numel(), flat.numel())
        assert top["converged"] and all(abs(t - eig[-1]) < 1e-8 * eig.abs().max() for t in top["values"])


def test_adam_metric_is_the_executed_step():
    """beta1 = 0 (m_hat = g): the shipped step is exactly -eta A g in the metric read after it, and the metric folded
    from the step's gradient beforehand is that metric."""
    model, opt, ratios, x = stepped("mup", betas=(0.0, 0.99))
    eta = 1e-3
    for g, r in zip(opt.param_groups, ratios):
        g["lr"] = eta * r
    for _ in range(3):
        opt.zero_grad()
        loss_fn(model(x[:, :-1])[0], x[:, 1:]).backward()
        params, _, beta1, counts = adam_metric(opt, ratios)
        folded = adam_metric(opt, ratios, fold=[p.grad for p in params])[1]
        before = [p.detach().clone() for p in params]
        opt.step()
        x = x.roll(1, 0)
    assert beta1 == 0.0 and not counts["excluded_groups"]
    for p, a, b, f in zip(params, adam_metric(opt, ratios)[1], before, folded):
        torch.testing.assert_close(p.detach() - b, -eta * a * p.grad, rtol=1e-8, atol=1e-15)
        torch.testing.assert_close(f, a, rtol=1e-12, atol=0)


@pytest.mark.parametrize("preset, decayed", [("hyperp", False), ("mup", True)])
def test_adam_metric_includes_exactly_plain_adam_groups(preset, decayed):
    """Muon / sphere groups (hyperp) and decayed groups are excluded, every other one included."""
    _, opt, ratios, _ = stepped(preset, decayed=decayed)
    params, _, _, counts = adam_metric(opt, ratios)
    expected = [g["name"] for g in opt.param_groups if g["transform"].step_form is not StepForm.ADAM or g["sphere"]
                or g["step"] != "raw" or g["constraint"] is not None or g["weight_decay"] > 0]
    assert expected and len(expected) < len(opt.param_groups) and counts["excluded_groups"] == expected
    included = [p for g in opt.param_groups if g["name"] not in expected for p in g["params"]]
    assert [id(p) for p in params] == [id(p) for p in included]
    assert counts["included_params"] + counts["excluded_params"] == sum(p.numel() for g in opt.param_groups
                                                                        for p in g["params"])


def test_half_gradients_average_to_the_batch_gradient():
    model, opt, ratios, x = stepped("mup")
    params, diag, _, _ = adam_metric(opt, ratios)
    h0, h1 = half_gradients(model, x[:, :-1], x[:, 1:], params, diag)
    grads = torch.autograd.grad(loss_fn(model(x[:, :-1])[0], x[:, 1:]), params)
    torch.testing.assert_close((h0 + h1) / 2, torch.cat([(a.sqrt() * g).reshape(-1) for a, g in zip(diag, grads)]))
    with pytest.raises(ValueError, match="equal halves"):
        half_gradients(model, x[:3, :-1], x[:3, 1:], params, diag)


def test_horizons_are_the_summed_sweep_lr():
    """Cosine with T // 20 warmup: sum_t eta_t = 2^k ((w + 1) / 2 + (T - w) / 2 + 1 / 2) = 2^k (T / 2 + 1)."""
    np.testing.assert_allclose(horizons("1000:-7,4000:-8", "cosine"), [2 ** -7 * 501, 2 ** -8 * 2001], rtol=1e-12)
    with pytest.raises(ValueError, match="at least 2"):
        horizons("1000:-7", "cosine")
    with pytest.raises(ValueError, match="at least 2"):
        slope_q(TS[:1], np.ones(1))


def test_lanczos_laplace_recovers_q_and_flags_too_few_steps():
    lam = torch.tensor(LAM)
    g = torch.tensor(np.sqrt(2 * LAM * MU))           # g~ . u_i = lambda_i c_i, mu_i = lambda_i c_i^2 / 2
    result = spectral_q(lambda v: lam * v, g, torch.zeros_like(g), TS, 128)
    assert result["converged"] and abs(result["q"] - Q) < 0.01
    short = spectral_q(lambda v: lam * v, g, torch.zeros_like(g), TS, 24)
    assert short["steps"] < short["steps_needed"] and not short["converged"] and abs(short["q"] - Q) > 0.1


def test_ritz_residual_bounds_the_eigenvalue_error():
    lam = torch.tensor(LAM)
    nodes, weights, residuals = gauss(*lanczos(lambda v: lam * v, torch.ones(len(LAM), dtype=torch.float64), 20))
    distance = np.abs(nodes[:, None] - LAM[None, :]).min(1)
    assert np.all(distance <= residuals * (1 + 1e-9)) and residuals.max() > 1e-6
    small = torch.tensor([0.5, 2.0, 3.0])
    nodes, weights, residuals = gauss(*lanczos(lambda v: small * v, torch.tensor([1.0, 2.0, 2.0]), 10))
    np.testing.assert_allclose(nodes, [0.5, 2.0, 3.0], rtol=1e-12)
    np.testing.assert_allclose(weights, [1 / 9, 4 / 9, 4 / 9], rtol=1e-10)
    assert residuals.max() < 1e-9


@pytest.mark.parametrize("same_batch", [False, True])
def test_noise_subtraction_needs_an_independent_curvature_batch(same_batch):
    """Least squares: G(g) - G((g1 - g2) / 2) is unbiased for g_bar' f(H) g_bar when H comes from an independent batch;
    from the gradient's own batch the noise is correlated with H and the subtraction is badly biased."""
    rng, d, n, draws = np.random.default_rng(0), 40, 400, 200
    lam = np.geomspace(1e-3, 1, d)
    delta = np.sqrt(2 * np.diff(np.concatenate([[0], lam ** Q])) / lam)      # theta - theta*
    ts, g_bar = np.array([10.0, 30.0, 100.0]), lam * delta
    clean, target = [], []
    for _ in range(draws):
        X = rng.standard_normal((n, d)) * np.sqrt(lam)
        r = X @ delta + 0.3 * rng.standard_normal(n)
        X_curv = X if same_batch else rng.standard_normal((n, d)) * np.sqrt(lam)
        H = torch.tensor(X_curv.T @ X_curv / n)
        h0, h1 = (torch.tensor(X[s].T @ r[s] / (n // 2)) for s in (slice(0, n // 2), slice(n // 2, None)))
        clean.append(decay(lambda v: H @ v, (h0 + h1) / 2, ts, d)[0] - decay(lambda v: H @ v, (h0 - h1) / 2, ts, d)[0])
        w, V = np.linalg.eigh(H.numpy())
        target.append([g_bar @ V @ np.diag(np.exp(-2 * w.clip(0) * t)) @ V.T @ g_bar for t in ts])
    error = np.mean(np.array(clean) - np.array(target), 0) / np.mean(target, 0)
    se = np.std(np.array(clean) - np.array(target), 0) / np.sqrt(draws) / np.mean(target, 0)
    assert np.all(np.abs(error) > 10 * se) if same_batch else np.all(np.abs(error) < 3 * se)


def test_noise_subtraction_is_unbiased_at_fixed_curvature():
    lam, rng = torch.tensor(LAM), torch.Generator().manual_seed(0)
    g = torch.tensor(np.sqrt(2 * LAM * MU))
    exact = np.exp(-2 * np.outer(TS, LAM)) @ (2 * LAM * MU)
    sigma = 1e-3 * float(g.norm()) / np.sqrt(len(LAM))     # noise G is ~ the signal's at the last horizon
    plain, clean = [], []
    for _ in range(30):
        e1, e2 = (sigma * torch.randn(len(LAM), generator=rng, dtype=torch.float64) for _ in range(2))
        G, N = (decay(lambda v: lam * v, v, TS, 128)[0] for v in (g + (e1 + e2) / 2, (e1 - e2) / 2))
        plain.append(G / exact)
        clean.append((G - N) / exact)
    clean, plain = np.array(clean), np.array(plain)
    assert np.all(np.abs(clean.mean(0) - 1) < 3 * clean.std(0) / np.sqrt(30) + 1e-3)
    assert plain.mean(0)[-1] - 1 > 10 * clean.std(0)[-1] / np.sqrt(30)


def test_mean_ci_refuses_dropped_batches():
    assert mean_ci([1.0, 1.2, None]) == {"mean": None, "ci95": None, "n": 2, "dropped": 1}
    assert mean_ci([1.0, 1.2])["mean"] == pytest.approx(1.1)


def test_dynamical_fit_recovers_q():
    """Small-step GD on the quadratic, loss offset 0.5: L = L_inf + C t^-q over the window; a rising loss has no fit."""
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
    assert fit_power(t[window], -L[window])["q"] is None


def test_summary_gives_the_seed_interval_of_q_theorem_5_over_it_and_the_collapse_gap(tmp_path, capsys):
    t = np.geomspace(1, 100, 40)
    qs = [0.4, 0.5, 0.6]
    out = tmp_path / "q.jsonl"
    with open(out, "w") as f:
        for log2_peak, shift in ((-10.0, 0.0), (-9.0, 0.01)):
            for seed, q in enumerate(qs):
                f.write(json.dumps({"probe": "spectrum_dynamics", "window": [5.0, 80.0], "fit": {"q": q},
                                    "run": {"seed": seed, "log2_peak": log2_peak, "batch": 16},
                                    "trajectory": np.stack([t, 1.3 + shift + 0.4 * t ** -q], 1).tolist()}) + "\n")
    P.summary(argparse.Namespace(out=str(out)))
    text = capsys.readouterr().out
    half = stats.t.ppf(0.975, 2) * np.std(qs, ddof=1) / np.sqrt(3)
    assert f"0.500 [{0.5 - half:.3f}, {0.5 + half:.3f}] (3 seeds" in text
    assert f"cosine [{(3 * (0.5 - half) - 2) / (3 * (0.5 - half) + 1):.3f}," in text
    assert "collapse log2 lr -10.0, batch 16 vs log2 lr -9.0, batch 16: max |dL| 0.0100" in text
