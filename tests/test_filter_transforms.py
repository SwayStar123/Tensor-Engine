"""Transforms that change the gradient sequence's linear filter (`filter_transforms`: AdEMAMix, MARS's correction) and
the general filter form they need (`linear_filter.Filter`), checked against brute force and the executed steps."""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADEMAMIX, MARS, MARS_LION, MARS_SHAMPOO, derive_for, parameterize, step_correlation
from tensor_engine.calculus import Chain, Elementwise, Identity
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.step_constants import GradientLaw, Stat, dense_columns

BETAS = (0.9, 0.99)    # a param group's

FILTERS = {
    "ema": Filter.ema(0.9),
    "nesterov": Filter.geometric(1.95, 0.95, 0.95),
    "ademamix": AdEMAMix(memory=20.0).momentum_filter((0.9, 0.99)),
    "mars_adam": Corrected().momentum_filter((0.95, 0.99)),
    "mars_lion": Corrected(Elementwise(damped=False)).momentum_filter((0.9, 0.99)),      # two leading taps
    "mixed": Filter((0.3, -0.2, 0.5), ((0.1, 0.9), (-0.05, 0.5))),
}


@pytest.mark.parametrize("name", FILTERS)
def test_filter_statistics_are_the_brute_force_sums(name):
    """Autocorrelation, the truncated filter's Gram (`step_correlation.filter_gram`) and power sums of every filter
    shape the transforms state, against sums over its taps."""
    filt = FILTERS[name]
    h = filt(np.arange(200_000))
    power = (h * h).sum()
    rho = filt.autocorrelation()
    for d in (0, 1, 2, 3, 7, 40):
        assert rho(d) == pytest.approx((h[:len(h) - d] * h[d:]).sum() / power, rel=1e-9, abs=1e-14)
    n = 40
    coef = np.array([[h[k - i] if i <= k else 0.0 for i in range(n)] for k in range(n)])
    cov = coef @ coef.T
    expected = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    np.testing.assert_allclose(step_correlation.filter_gram(filt, 0, n), expected, atol=1e-12)
    np.testing.assert_allclose(step_correlation.filter_gram(filt, 25, n), expected[25:, 25:], atol=1e-12)
    for p in (2, 3):
        assert filt.power_sum(p) == pytest.approx((np.abs(h) ** p).sum(), rel=1e-12)
    prefilter = (1.3, -0.5, 0.2)
    np.testing.assert_allclose(filt.convolved(prefilter)(np.arange(300)), np.convolve(prefilter, h[:300])[:300],
                               atol=1e-15)


def test_ademamix_filter_is_the_executed_numerator():
    """An impulse through the executed recursion: the uncorrected fast EMA plus alpha times the slow one is the stated
    filter, a sum of two geometric tails with beta3 = 1 - (1 - beta1) / memory."""
    transform = AdEMAMix(alpha=4.0, memory=50.0)
    betas = (0.8, 0.99)
    filt = transform.momentum_filter(betas)
    assert [r for _, r in filt.tails] == pytest.approx([0.8, 1 - 0.2 / 50])
    state, numerators = {}, []
    for t in range(1, 30):
        g = torch.tensor([[1.0 if t == 1 else 0.0]], dtype=torch.float64)
        transform.execute(g, state, t, betas, 1e-8)
        numerators.append((state["inner"]["m"] + transform.alpha * state["slow"]).item())
    np.testing.assert_allclose(numerators, filt(np.arange(29)), rtol=1e-12)


def _paper_ademamix(grads, betas, alpha, beta3, warmup, eps):
    """Algorithm 1 of Pagliardini et al. (references/papers/ademamix/main.tex:314-333), schedulers with beta_start = beta1."""
    b1, b2 = betas
    m1 = m2 = nu = torch.zeros_like(grads[0])
    out = []
    for t, g in enumerate(grads, start=1):
        if warmup:
            a = min(t * alpha / warmup, alpha)
            mu = t / warmup
            b3 = min(math.exp(math.log(b1) * math.log(beta3) / ((1 - mu) * math.log(beta3) + mu * math.log(b1))), beta3)
        else:
            a, b3 = alpha, beta3
        m1 = b1 * m1 + (1 - b1) * g
        m2 = b3 * m2 + (1 - b3) * g
        nu = b2 * nu + (1 - b2) * g * g
        out.append((m1 / (1 - b1 ** t) + a * m2) / ((nu / (1 - b2 ** t)).sqrt() + eps))
    return out


@pytest.mark.parametrize("warmup", [0, 12])
def test_ademamix_executes_the_papers_algorithm(warmup):
    torch.manual_seed(0)
    grads = [torch.randn(3, 4, dtype=torch.float64) for _ in range(20)]
    betas, transform = (0.9, 0.999), AdEMAMix(alpha=8.0, memory=1000.0, warmup=warmup)
    expected = _paper_ademamix(grads, betas, 8.0, 0.9999, warmup, 1e-8)
    state = {}
    for t, (g, want) in enumerate(zip(grads, expected), start=1):
        torch.testing.assert_close(transform.execute(g, state, t, betas, 1e-8), want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("warmup", [0, 12])
def test_ademamix_first_step_is_adams_times_the_slow_emas_first_term(warmup):
    """At t = 1 the bias-corrected fast numerator is g and the uncorrected slow one (1 - beta3_1) g, so the executed
    step is (1 + alpha_1 (1 - beta3_1)) Adam's: `first_step` gives Adam's gain and size times the executed ratio."""
    g = torch.randn(3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    betas, transform = (0.9, 0.999), AdEMAMix(alpha=8.0, memory=1000.0, warmup=warmup)
    adam = Elementwise().execute(g, {}, 1, betas, 1e-8)
    executed = transform.execute(g, {}, 1, betas, 1e-8)
    factor = float(executed.norm() / adam.norm())
    assert factor > 1 + 1e-6
    torch.testing.assert_close(executed, factor * adam, rtol=1e-12, atol=0)
    x = Stat(1.0)
    law = GradientLaw(16, dense_columns(16, 8, x), 1.0, Stat(0.1), 8.0, True, x)
    step, inner = transform.first_step(law, betas), Elementwise().first_step(law, betas)
    assert step.gain == pytest.approx(factor * inner.gain, rel=1e-12)
    assert step.fro == pytest.approx(factor * inner.fro, rel=1e-12)


def test_ademamix_first_step_refuses_only_where_the_warmup_needs_beta1():
    """The beta3 warmup starts from beta1's half-life, which beta1 = 0 has not: execution and `first_step` refuse alike;
    without a warmup beta1 = 0 is a step like any other."""
    x = Stat(1.0)
    law = GradientLaw(16, dense_columns(16, 8, x), 1.0, Stat(0.1), 8.0, True, x)
    g = torch.ones(16, 16, dtype=torch.float64)
    for call in (lambda: AdEMAMix(warmup=12).first_step(law, (0.0, 0.999)),
                 lambda: AdEMAMix(warmup=12).execute(g, {}, 1, (0.0, 0.999), 1e-8)):
        with pytest.raises(ValueError, match="beta1 > 0"):
            call()
    assert AdEMAMix().first_step(law, (0.0, 0.999)).gain > Elementwise().first_step(law, (0.0, 0.999)).gain


def _paper_mars(grads, b1, gain):
    """The approximate c_t (Remark `exact-vs-approx`, references/papers/mars/main.tex:418-427; ``gain`` = gamma beta1 /
    (1 - beta1)) and its EMA m_t, which all three boxes take, without their clip of c_t; c_1 = g_1 (x_1 = x_0, :460: no
    correction at t = 1)."""
    m = previous = torch.zeros_like(grads[0])          # previous: unread at t = 1
    for t, g in enumerate(grads, start=1):
        c = g if t == 1 else g + gain * (g - previous)
        previous = g
        m = b1 * m + (1 - b1) * c
        yield t, c, m


def _paper_mars_adamw(grads, betas, gain, eps):
    """Algorithm 2 (MARS-AdamW, main.tex:455-473)."""
    b1, b2 = betas
    v, out = torch.zeros_like(grads[0]), []
    for t, c, m in _paper_mars(grads, b1, gain):
        v = b2 * v + (1 - b2) * c * c
        out.append((m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps))
    return out


def _paper_mars_lion(grads, b1, gain):
    """Algorithm 3 (MARS-Lion, main.tex:493-508): sign(m_t)."""
    return [torch.sign(m) for _, _, m in _paper_mars(grads, b1, gain)]


def _paper_mars_shampoo(grads, b1, gain, eps):
    """Algorithm 4 (MARS-Shampoo, main.tex:578-591): U V^T of m_t, by Newton-Schulz (one of the SVD solvers it
    accommodates, :593-594)."""
    from tensor_engine.newton_schulz import orthogonalise
    return [orthogonalise(m, eps=eps) for _, _, m in _paper_mars(grads, b1, gain)]


def test_mars_executes_the_papers_algorithms():
    """MARS-AdamW-approx is Adam on c_t (its second moment too); MARS-Lion is the Lion transform on c_t at betas
    (beta1, beta1); MARS-Shampoo orthogonalises the EMA of c_t (Muon's EMA form at momentum beta1). Every instance runs
    the paper's gain, gamma = 0.025 at beta1 = 0.95 (GPT-2 main.tex:2175, CIFAR :1950)."""
    torch.manual_seed(1)
    grads = [torch.randn(3, 4, dtype=torch.float64) for _ in range(20)]
    gain = MARS.transform.gain
    assert gain == MARS_LION.transform.gain == MARS_SHAMPOO.transform.gain == pytest.approx(0.025 * 0.95 / 0.05)
    assert MARS_SHAMPOO.transform.inner.momentum == 0.95
    for chain, betas, eps, box in (
            (MARS, (0.95, 0.99), 1e-8, _paper_mars_adamw(grads, (0.95, 0.99), gain, 1e-8)),
            (MARS_LION, (0.95, 0.95), 0.0, _paper_mars_lion(grads, 0.95, gain)),
            (MARS_SHAMPOO, (0.9, 0.99), 1e-7, _paper_mars_shampoo(grads, 0.95, gain, 1e-7))):
        state = {}
        for t, (g, want) in enumerate(zip(grads, box), start=1):
            got = chain.transform.execute(g, state, t, betas, eps)
            torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14, msg=f"{chain.name} step {t}")


def _impulse_response(transform, at, steps=24):
    state, out = {}, []
    for t in range(1, steps + 1):
        out.append(transform.execute(torch.tensor([[1.0 if t == at else 0.0]], dtype=torch.float64), state, t,
                                     (0.9, 0.99), 0.0).item())
    return np.array(out[at - 1:])


def test_corrected_filter_is_the_executed_prefilter(monkeypatch):
    """The inner's filter convolved with (1 + gain, -gain), against impulses at step 2 through the executed steps:
    heavy ball (linear; one tap) and Lion's sign argument (two taps: Lion's leading tap differs from its tail's). At
    step 1 there is no previous gradient: the impulse enters uncorrected, (1, -gain)."""
    gain = 0.6
    heavy = Corrected(Identity(), gain)
    filt = heavy.momentum_filter((0.9, 0.99))
    np.testing.assert_allclose(_impulse_response(heavy, 2), filt(np.arange(23)), rtol=1e-12, atol=1e-15)
    inner = Identity().momentum_filter((0.9, 0.99))(np.arange(24))
    np.testing.assert_allclose(_impulse_response(heavy, 1), inner - gain * np.r_[0.0, inner[:-1]], rtol=1e-12,
                               atol=1e-15)
    monkeypatch.setattr(torch, "sign", lambda x: x)
    lion = Corrected(Elementwise(damped=False), gain)
    filt = lion.momentum_filter((0.9, 0.99))
    assert len(filt.taps) == 2
    np.testing.assert_allclose(_impulse_response(lion, 2), filt(np.arange(23)), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("transform", [AdEMAMix(memory=10.0), Corrected()], ids=str)
def test_entries_are_order_one_at_every_width_and_gradient_scale(transform):
    """Entry exponent 0 against the executed step: the update's RMS on Gaussian gradient noise of scale s (eps scaled
    with it) does not move with s (degree 0) or the matrix size; a persistent gradient's step is AdEMAMix's 1 + alpha
    (the numerator's two EMAs both converge to it) and Adam's 1 for MARS (the correction's taps sum to 1)."""
    rms, persistent = [], []
    for n in (16, 32, 64):
        for scale in (1e-3, 1.0, 1e3):
            gen = torch.Generator().manual_seed(n)
            state, mean, last = {}, torch.randn(n, n, generator=gen, dtype=torch.float64), None
            for t in range(1, 301):
                last = transform.execute(scale * torch.randn(n, n, generator=gen, dtype=torch.float64), state, t,
                                         (0.9, 0.999), 1e-8 * scale)
            rms.append(last.pow(2).mean().sqrt().item())
            state = {}
            for t in range(1, 601):
                last = transform.execute(scale * mean, state, t, (0.9, 0.999), 1e-8 * scale)
            persistent.append(last.abs().median().item())
    assert max(rms) / min(rms) < 1.1
    # m2 is not bias-corrected: after 600 steps it holds 1 - beta3^600 of the gradient (beta3 = 0.99 here)
    expected = 1 + transform.alpha * (1 - 0.99 ** 600) if isinstance(transform, AdEMAMix) else 1.0
    assert persistent == pytest.approx([expected] * len(persistent), rel=1e-3)


def _adam_bound(b1, b2, t):
    return (1 - b1) / (1 - b1 ** t) * math.sqrt((1 - b2 ** t) / (1 - b2)) * sum((b1 / math.sqrt(b2)) ** k
                                                                                  for k in range(t))


def test_ademamix_slow_moment_bound_is_uniform_only_when_beta3_squared_is_below_beta2():
    """`ADEMAMIX_SLOW_BOUND`: at each step |u_t| <= Adam's bound + alpha (1 - b3) sqrt((1 - b2^t)/(1 - b2))
    sum_{k<t} (b3 / sqrt(b2))^k (eps = 0). A spike followed by silence: v forgets it within ~1/(1 - b2) steps, m2 within
    ~1/(1 - b3); with the paper's b3^2 > b2 the step grows without bound, with b3^2 < b2 it stays below the bound's
    t -> infinity value."""
    b1, b2, alpha = 0.9, 0.999, 5.0
    for memory, grows in ((1000.0, True), (10.0, False)):             # b3 = 0.9999 (the paper's), 0.99
        transform = AdEMAMix(alpha=alpha, memory=memory)
        b3 = 1 - (1 - b1) / memory
        state, largest, slow_sum = {}, 0.0, 0.0
        for t in range(1, 30_001):
            g = torch.tensor([[1.0 if t == 1 else 0.0]], dtype=torch.float64)
            u = abs(transform.execute(g, state, t, (b1, b2), 0.0).item())
            slow_sum += (b3 / math.sqrt(b2)) ** (t - 1)
            if t % 500 == 1:
                bound = (_adam_bound(b1, b2, t) if b1 ** 2 < b2 else math.inf) + alpha * (1 - b3) * math.sqrt(
                    (1 - b2 ** t) / (1 - b2)) * slow_sum
                assert u <= bound * (1 + 1e-9)
            largest = max(largest, u)
        uniform = ((1 - b1) / ((1 - b1 / math.sqrt(b2)) * math.sqrt(1 - b2))
                   + alpha * (1 - b3) / ((1 - b3 / math.sqrt(b2)) * math.sqrt(1 - b2)) if b3 ** 2 < b2 else math.inf)
        assert (largest > 1e3) if grows else (largest <= uniform)


def test_ademamix_without_alpha_keeps_adams_bound_at_the_papers_betas():
    """alpha = 0 at the paper's b3 = 0.9999, b2 = 0.999 (b3^2 > b2): the multiplied slow term is identically 0, so on
    the spike history that grows the alpha = 5 step the executed step is Adam's, below its uniform bound; the
    slow-moment bound (a criterion on the unmultiplied term, for alpha > 0) is not carried there."""
    from tensor_engine.filter_transforms import ADEMAMIX_CLOCK, ADEMAMIX_SLOW_BOUND
    b1, b2 = 0.9, 0.999
    transform = AdEMAMix(alpha=0.0)
    assert (1 - (1 - b1) / transform.memory) ** 2 > b2
    uniform = (1 - b1) / ((1 - b1 / math.sqrt(b2)) * math.sqrt(1 - b2))
    state, adam = {}, {}
    for t in range(1, 30_001):
        g = torch.tensor([[1.0 if t == 1 else 0.0]], dtype=torch.float64)
        u = transform.execute(g, state, t, (b1, b2), 0.0)
        assert torch.equal(u, Elementwise().execute(g, adam, t, (b1, b2), 0.0))
        assert abs(u.item()) <= uniform
    assert ADEMAMIX_SLOW_BOUND not in transform.assumes and ADEMAMIX_CLOCK not in transform.assumes  # no slow term
    assert ADEMAMIX_SLOW_BOUND in AdEMAMix().assumes


@pytest.mark.parametrize("chain", [ADEMAMIX, MARS, MARS_LION, MARS_SHAMPOO], ids=lambda c: c.name)
@pytest.mark.parametrize("graph", [mlp(), deep_transformer(modern=True)], ids=["mlp", "transformer"])
def test_rules_are_the_inner_transforms(chain, graph):
    """Entry and eps are the inner's (Adam's, Lion's, Muon's), so every parameter's derived coefficients are the inner
    transform's, with the wrapper's own assumptions reported."""
    inner = Chain(chain.transform.inner)
    plain = parameterize(derive_for(graph, inner), inner)
    rules = parameterize(derive_for(graph, chain), chain)
    for name, rule in rules.items():
        assert (rule.lr, rule.eps, rule.weight_decay, rule.init_std) == (
            plain[name].lr, plain[name].eps, plain[name].weight_decay, plain[name].init_std), name
        assert not rule.plain_step          # a stock torch optimizer would drop alpha / memory / gain: EngineOptimizer
    assert any(chain.transform.assumes[-1] in rule.assumes for rule in rules.values())


@pytest.mark.parametrize("chain,betas", [(ADEMAMIX, (0.9, 0.99)), (MARS, (0.95, 0.99)), (MARS_LION, (0.95, 0.95)),
                                         (MARS_SHAMPOO, (0.95, 0.99))], ids=lambda v: getattr(v, "name", ""))
@pytest.mark.parametrize("model", ["mlp", "transformer"])
def test_derived_groups_execute_the_papers_step(chain, betas, model):
    """Derive, build the engine's groups and train through `EngineOptimizer`; each parameter's change is the paper's
    algorithm run on the gradients it saw (per stored matrix), at its group's derived lr, eps and betas. MARS-Shampoo's
    vectors run MARS-AdamW (`Orthogonal.vectors`)."""
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    from tests.test_calculus import _tiny_model, _tiny_setup

    if model == "transformer":
        net = _tiny_model(*_tiny_setup(chain)).double()
        tokens = [torch.randint(0, 32, (4, 16), generator=torch.Generator().manual_seed(s)) for s in range(4)]
        loss = lambda step: loss_fn(net(tokens[step])[0], tokens[step])   # noqa: E731
    else:
        graph = mlp()
        d = derive_for(graph, chain)
        torch.manual_seed(0)
        net = GraphModel(graph, d, parameterize(d, chain),
                         Shape({"in": 8, "hidden": 16, "out": 4}, {"width": 2.0}, {})).double()
        xs = [torch.randint(0, 8, (5,), generator=torch.Generator().manual_seed(s)) for s in range(4)]
        loss = lambda step: net(xs[step])[0][0].pow(2).mean()              # noqa: E731
    groups = param_groups(net, 1e-2, 1e-8, optimizer=chain, base_betas=betas)
    assert {type(g["transform"]) for g in groups} == {type(chain.transform)}
    opt = EngineOptimizer(groups)
    start = {k: p.detach().clone() for k, p in net.params.items()}
    seen = {k: [] for k in net.params}
    for step in range(4):
        opt.zero_grad()
        loss(step).backward()
        for k, p in net.params.items():
            seen[k].append(p.grad.detach().clone())
        opt.step()
    by_param = {id(p): g for g in groups for p in g["params"]}
    inners = set()
    for k, p in net.params.items():
        group = by_param[id(p)]
        inner, b1 = group["transform"].inner, group["betas"][0]
        inners.add(inner.name)
        members, rows = opt.members(group, p)
        moved = []
        for member in range(members):
            grads = [g.reshape(members, rows, -1)[member] for g in seen[k]]
            if chain is ADEMAMIX:
                steps = _paper_ademamix(grads, group["betas"], chain.transform.alpha,
                                        1 - (1 - b1) / chain.transform.memory, 0, group["eps"])
            elif chain is MARS_LION:
                assert group["betas"] == (b1, b1)
                steps = _paper_mars_lion(grads, b1, chain.transform.gain)
            elif inner.name == "muon":
                steps = _paper_mars_shampoo(grads, inner.momentum, chain.transform.gain, group["eps"])
            else:
                steps = _paper_mars_adamw(grads, group["betas"], chain.transform.gain, group["eps"])
            moved.append(-group["lr"] * sum(steps))
        torch.testing.assert_close(p.detach() - start[k], torch.stack(moved).reshape(p.shape), rtol=1e-9, atol=1e-12,
                                   msg=k)
    assert inners == ({"muon", "adam"} if chain is MARS_SHAMPOO else {chain.transform.inner.name})


@pytest.mark.parametrize("memory", ["slow", "hybrid", "fixed"])
def test_slow_ema_runs_on_the_first_moment_clock(memory):
    """`ADEMAMIX_CLOCK`: the duration rules are Adam's in every memory class, and the executed beta3 keeps
    (1 - beta3) / (1 - beta1) = 1 / memory however the rules rescale beta1 (so 1 - beta3 has 1 - beta1's exponent)."""
    from tensor_engine.sde import TrainingScale, schedule
    scale = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    for transform in (AdEMAMix(Elementwise(memory_class=memory)), Corrected(Elementwise(memory_class=memory))):
        got, adam = schedule(transform, scale), schedule(Elementwise(memory_class=memory), scale)
        fields = ("steps", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
        assert [getattr(got, f) for f in fields] == [getattr(adam, f) for f in fields]
    for beta1 in (0.5, 0.9, 0.99, 0.999):
        _, beta3 = AdEMAMix(memory=400.0).mixture(10, beta1)
        assert (1 - beta3) / (1 - beta1) == pytest.approx(1 / 400.0, rel=1e-9)


@pytest.mark.parametrize("name", FILTERS)
def test_ledger_constant_is_the_brute_force_weighted_sum(name):
    """`LEDGER_BOUND`'s constant is sum_k k |h_k| over a long truncation, an upper bound only where the tails' terms mix
    signs past the taps ("mixed"); `Filter.dc_gain` is sum_k h_k."""
    from tensor_engine.claims.capture import LEDGER_BOUND
    filt = FILTERS[name]
    k = np.arange(400_000)
    h = filt(k)
    assert filt.dc_gain == pytest.approx(float(np.sum(h)), rel=1e-12)
    brute = float(np.sum(k * np.abs(h)))
    constant = LEDGER_BOUND.evaluate(filt=filt)
    if name == "mixed":
        assert constant > brute * (1 + 1e-3)
    else:
        assert constant == pytest.approx(brute, rel=1e-9)


def test_momentum_ledger_conditions_every_executed_filter():
    """The persistence ledger conditions on sum_k k |h_k| / |sum_k h_k| for each executed filter (brute force over a
    long truncation): Nesterov's mu^2 / (1 - mu) unchanged (Muon, the balanced update), an EMA's beta / (1 - beta)
    (NorMuon), MARS-corrected Muon and Lion plus their first-step term's sum_k k |e_k| / |sum_k h_k|, e the correction
    coefficient times the inner filter; vanishing drift is conditional too; a zero-DC-gain filter has no unit-gain
    output and stays undetermined."""
    from tensor_engine.calculus import Momentum, Orthogonal
    from tensor_engine.capture import MOMENTUM_LEDGER, Law, Outcome, _persistence
    from tensor_engine.update_norms import NORMUON_STEP, Balanced

    k = np.arange(400_000)

    def weighted(filt):
        return float(np.sum(k * np.abs(filt(k))))
    closed = {Orthogonal(): 0.95 ** 2 / 0.05, Balanced(): 0.95 ** 2 / 0.05, NORMUON_STEP: 0.95 / 0.05,
              Corrected(Orthogonal(form=Momentum.EMA)): None, Corrected(Orthogonal()): None,
              Corrected(Elementwise(damped=False)): None}
    betas = (0.9, 0.99)
    for transform, value in closed.items():
        filt, start = transform.momentum_filter(betas), transform.zero_state_term(betas)
        gain = abs(float(np.sum(filt(k))))
        if isinstance(transform, Corrected):
            assert np.allclose(start(k[:50]), transform.gain * transform.inner.momentum_filter(betas)(k[:50]),
                               rtol=1e-12, atol=0)
            expected = (weighted(filt) + weighted(start)) / gain
        else:
            assert start is None and value == pytest.approx(weighted(filt) / gain, rel=1e-9)
            expected = value
        for drift in ("order-one", "vanishing"):
            obligation = _persistence(Law.MEAN, drift, False, filt, start)
            assert obligation.outcome is Outcome.CONDITIONAL and obligation.stated == (MOMENTUM_LEDGER,), transform
            assert f"ledger {expected:.4g} q d / F" in obligation.reason
    for filt in (Filter((1.0, -1.0)), Filter.ema(0.9).convolved((1.0, -1.0))):
        obligation = _persistence(Law.MEAN, "order-one", False, filt, None)
        assert obligation.outcome is Outcome.UNDETERMINED and "zero DC gain" in obligation.reason
    assert _persistence(Law.MEAN, "order-one", False, Orthogonal(momentum=0.0).momentum_filter(None), None).outcome \
        is Outcome.DERIVED


@pytest.mark.parametrize("chain", [MARS, MARS_LION, MARS_SHAMPOO], ids=lambda c: c.name)
def test_corrected_first_step_is_the_inners(chain):
    """c_1 = g_1: the first step is uncorrected, so its coefficients are the inner's."""
    x = Stat(1.0)
    law = GradientLaw(16, dense_columns(16, 8, x), 1.0, Stat(0.1), 8.0, True, x)
    assert chain.transform.first_step(law, BETAS) == chain.transform.inner.first_step(law, BETAS)


def _slow_part(transform, grads, betas, eps):
    """The executed slow contribution at the last step: the alpha = 0 step (the inner's) is subtracted from it, the
    denominators being equal."""
    adam, state, plain = AdEMAMix(inner=transform.inner, alpha=0.0), {}, {}
    for t, g in enumerate(grads, 1):
        mixed = transform.execute(g, state, t, betas, eps)
        base = adam.execute(g, plain, t, betas, eps)
    return mixed - base


def test_ademamix_slow_bound_is_not_claimed_at_beta2_zero():
    """beta2 = 0 (outside `ademamix_slow_moment`'s 0 < beta2): beta3^2 < beta2 is false. At beta3 = 0 the slow part is
    g / (|g| + eps), below alpha at every gradient size; at beta3 = 1/2 (betas (1/2, 0), eps = 1) a spike A then 0
    leaves A / 4 over a divisor 1, unbounded in A. The checked statement names its domain, the remainder this case."""
    from tensor_engine.filter_transforms import ADEMAMIX_SLOW_BOUND
    transform, betas = AdEMAMix(alpha=1.0, memory=1.0), (0.0, 0.0)
    assert 1 - (1 - betas[0]) / transform.memory == 0.0 and not 0.0 ** 2 < betas[1]
    for scale in (1.0, 1e3, 1e9):
        g = torch.tensor([[scale]], dtype=torch.float64)
        assert torch.allclose(_slow_part(transform, [g], betas, 1.0), g / (g.abs() + 1.0))
    betas = (0.5, 0.0)
    assert 1 - (1 - betas[0]) / transform.memory == 0.5
    for scale in (1e3, 1e9):
        spike = [torch.tensor([[scale]], dtype=torch.float64), torch.zeros(1, 1, dtype=torch.float64)]
        assert torch.allclose(_slow_part(transform, spike, betas, 1.0),
                              torch.tensor([[scale / 4]], dtype=torch.float64))
    checked, beyond = (" ".join(s.statement.split()) for s in (ADEMAMIX_SLOW_BOUND, ADEMAMIX_SLOW_BOUND.remainder))
    assert "0 < beta2 < 1" in checked and "only at beta3 = 0" in beyond


def test_ademamix_slow_bound_does_not_cover_the_factored_estimator():
    """AdEMAMix over the factored second moment at betas (0.5, 0.75), beta3 = 0.5 (beta3^2 < beta2), eps = 1: gradients
    diag(A, 0) then diag(0, A^2). The slow numerator at entry (0, 0) is A / 4 while the factored denominator tends to
    1 + 3 / (2 sqrt 7), so the slow part grows like A, though the per-entry criterion holds."""
    from tensor_engine.filter_transforms import ADEMAMIX_SLOW_BOUND
    transform = AdEMAMix(inner=Elementwise(moment="factored", power=1), alpha=1.0, memory=1.0)
    betas = (0.5, 0.75)
    assert (1 - (1 - betas[0]) / transform.memory) ** 2 < betas[1]
    limit = 0.25 / (1 + 3 / (2 * math.sqrt(7)))
    for scale in (1e4, 1e8):
        grads = [torch.diag(torch.tensor([scale, 0.0], dtype=torch.float64)),
                 torch.diag(torch.tensor([0.0, scale ** 2], dtype=torch.float64))]
        slow = _slow_part(transform, grads, betas, 1.0)[0, 0].item()
        assert abs(slow / scale - limit) < limit / scale       # the large-scale expansion's correction is O(1/scale)
    checked, beyond = (" ".join(s.statement.split()) for s in (ADEMAMIX_SLOW_BOUND, ADEMAMIX_SLOW_BOUND.remainder))
    assert "per-entry second moment" in checked and "factored" not in checked and "factored" in beyond


def test_ademamix_at_alpha_zero_runs_no_beta3_warmup():
    """alpha = 0 is Adam's step (`own_assumptions` drops the slow term), so a declared warmup is not entered: at beta1 = 0,
    where the beta3 warmup is undefined, the executed step is the inner's."""
    g = torch.ones(1, 1, dtype=torch.float64)
    transform = AdEMAMix(alpha=0.0, warmup=2)
    assert not transform.own_assumptions
    state, adam = {}, {}
    for t in (1, 2, 3):
        assert torch.equal(transform.execute(g, state, t, (0.0, 0.9), 1.0), Elementwise().execute(g, adam, t, (0.0, 0.9), 1.0))
    with pytest.raises(ValueError, match="beta1 > 0"):
        AdEMAMix(alpha=1.0, warmup=2).execute(g, {}, 1, (0.0, 0.9), 1.0)


def test_ademamix_slow_bound_holds_on_the_executed_step_only_where_it_is_defined():
    """beta3^2 < beta2 (betas (0.5, 0.75), memory 1) at eps = 0, a zero state and gradient 0: the executed step is
    0 / 0 = nan (the Lean slow term's division is total), so `ADEMAMIX_SLOW_BOUND` and `ademamix_slow_moment` read the
    executed step at eps > 0, where it is 0."""
    from tensor_engine.claims import ADEMAMIX_SLOW_MOMENT
    transform, zero = AdEMAMix(alpha=1.0, memory=1.0), torch.zeros(1, 1, dtype=torch.float64)
    assert 0.5 ** 2 < 0.75
    assert torch.isnan(transform.execute(zero, {}, 1, (0.5, 0.75), 0.0)).all()
    assert transform.execute(zero, {}, 1, (0.5, 0.75), 1e-8).item() == 0.0
    assert "eps > 0" in " ".join(ADEMAMIX_SLOW_MOMENT.statement.split())
