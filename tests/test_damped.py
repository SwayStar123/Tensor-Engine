"""The damped statistic: what each executed step adds its eps to (`damped`, `EngineOptimizer.damped`), and the
conformance row comparing its measured scaling with the rendered eps exponent (`validate`'s "damped" quantity)."""
from fractions import Fraction

import pytest
import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import derive_for, parameterize, trace
from tensor_engine.calculus import (ADAM, LION, MUON, SHAMPOO, SOAP, Elementwise, Grafted, Identity, Kronecker,
                                    Orthogonal, Rotated, executed_transforms)
from tensor_engine.dual import Dual
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import Mono
from tensor_engine.filter_transforms import ADEMAMIX
from tensor_engine.grades import Norm
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import ADAFACTOR, NORMUON, PostSecondMoment
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, conformance, module_conformance, n_tests
from tests.known_misses import listed

TRANSFORMS = executed_transforms() + (Dual(kind="spectral"), Dual(kind="rows"), Grafted(Identity(), Elementwise()))
BETAS = (0.9, 0.99)
C = 4.0


def _sizes(transform, c: float, steps: int = 3) -> list[float]:
    """Each declared quantity's recorded size after ``steps`` steps on a fixed float64 gradient stream scaled by c."""
    torch.manual_seed(0)
    gradients = [torch.randn(6, 5, dtype=torch.double) for _ in range(steps)]
    weight = nn.Parameter(torch.randn(6, 5, dtype=torch.double))
    opt = EngineOptimizer([{"params": [weight], "transform": transform, "betas": BETAS, "eps": 1e-14, "lr": 1e-3}],
                          record_damping=True)
    for g in gradients:
        weight.grad = c * g
        opt.step()
    return [s.size() for s in opt.damped[weight]]


@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_each_step_records_its_declared_quantities_at_their_grade(transform):
    """Every executed step records exactly the quantities its transform declares (`Transform.damping`; none for an
    undamped one), and each recorded size scales with the gradient stream by c^(its declared gradient grade)."""
    base, scaled = _sizes(transform, 1.0), _sizes(transform, C)
    if transform.damping is None:
        assert base == scaled == []
        return
    assert len(base) == len(transform.damping)
    for quantity, a, b in zip(transform.damping, base, scaled):
        assert b / a == pytest.approx(C ** float(quantity.grade.gradient), rel=1e-6), quantity


def _self_weighted(x: torch.Tensor) -> float:
    x = x.abs().double()
    return (x.square().sum() / x.sum()).item()


@pytest.mark.parametrize("transform, expected", [
    (Elementwise(), lambda g: _self_weighted(g)),                                   # sqrt(v_hat) = |g| at step 1
    (Elementwise(power=2, moment="factored"), lambda g: _self_weighted(g * g)),     # eps1 on g^2
    (Kronecker(0.25, 0.25), lambda g: _self_weighted(torch.linalg.eigvalsh(g @ g.T)))],
    ids=["adam", "adafactor", "shampoo"])
def test_the_first_step_records_what_its_eps_is_added_to(transform, expected):
    """Recomputed independently at step 1 (bias-corrected moments equal the gradient's): Adam's |g|, Adafactor's g^2,
    Shampoo's left Gram G G^T's eigenvalues."""
    g = torch.randn(6, 5, dtype=torch.double, generator=torch.Generator().manual_seed(3))
    weight = nn.Parameter(torch.zeros(6, 5, dtype=torch.double))
    opt = EngineOptimizer([{"params": [weight], "transform": transform, "betas": BETAS, "eps": 1e-14, "lr": 1e-3}],
                          record_damping=True)
    weight.grad = g
    opt.step()
    assert opt.damped[weight][0].size() == pytest.approx(expected(g), rel=1e-9)


def test_a_refreshed_statistic_keeps_its_last_refresh():
    """Shampoo's inverse roots refresh every k steps: between refreshes the recorded Gram sizes are the last refresh's
    (what its eps was added to), and they move at the next refresh."""
    shampoo = Kronecker(0.25, 0.25, every=3)
    weight = nn.Parameter(torch.randn(6, 5, dtype=torch.double))
    opt = EngineOptimizer([{"params": [weight], "transform": shampoo, "betas": BETAS, "eps": 1e-14, "lr": 1e-3}],
                          record_damping=True)
    seen = []
    for t in range(4):
        weight.grad = torch.randn(6, 5, dtype=torch.double) * (t + 1)
        opt.step()
        seen.append(opt.damped[weight][0].size())
    assert seen[0] == seen[1] == seen[2] != seen[3]


def _unrecorded(monkeypatch):
    """Adam declaring a quantity its step never records."""
    declared = Elementwise.damped_quantities
    monkeypatch.setattr(Elementwise, "damped_quantities", property(
        lambda self: (*declared.fget(self), (Norm(self.divisor, "unrecorded"), None))))
    return Elementwise()


def _undeclared(monkeypatch):
    """A post-moment Muon recording its own sqrt(V) without declaring it."""
    monkeypatch.setattr(PostSecondMoment, "damped_quantities", property(lambda self: self.inner.damped_quantities))
    return PostSecondMoment(Orthogonal())


@pytest.mark.parametrize("make, match", [(_unrecorded, "never recorded"), (_undeclared, "does not declare")],
                         ids=["unrecorded", "undeclared"])
def test_a_step_its_declaration_does_not_match_raises(monkeypatch, make, match):
    weight = nn.Parameter(torch.randn(6, 5))
    opt = EngineOptimizer([{"params": [weight], "transform": make(monkeypatch), "betas": BETAS, "eps": 1e-8,
                            "lr": 1e-3}], record_damping=True)
    weight.grad = torch.randn(6, 5)
    with pytest.raises(UnsupportedMeasurementError, match=match):
        opt.step()


# hidden widths 64-1024 at batch 1 x 1 position: as tests/test_conformance.py's MLP cases
MLP = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=8)
ALLOWANCE = 0.15            # tests/test_conformance.py's MLP_SIZES
SEED_SETS = 8
FAMILIES = {"adam": (ADAM, Elementwise), "adafactor": (ADAFACTOR, Elementwise), "ademamix": (ADEMAMIX, Elementwise),
            "muon": (MUON, Orthogonal), "shampoo": (SHAMPOO, Kronecker), "soap": (SOAP, Rotated),
            "normuon": (NORMUON, PostSecondMoment)}
SHIFT = Mono.of(width=Fraction(1, 2))        # a planted eps fault: n^(1/2) per gradient power too large


def _damped(checks):
    return [c for c in checks if c.quantity == "damped"]


def _fired(checks, allowance: float = ALLOWANCE) -> set[str]:
    """The damped rows failing at their own run's level (`gate`'s: ERROR_RATE split over those rows' tests)."""
    rows = _damped(checks)
    level = ERROR_RATE / n_tests(rows)
    return {c.name for c in rows if c.failure(allowance, level)}


def test_the_damped_rows_hold_their_error_rate_under_the_null():
    """The null at the operating point: the shipped engine on an MLP, SEED_SETS disjoint seed sets of each damped
    family. Every run measures every eps parameter, and the gate (ERROR_RATE split over a run's damped rows, plus the
    finite-size allowance) fails at most the binomial 99.9% quantile of the runs at that rate."""
    runs = [conformance(mlp(), optimizer, "width", **MLP, seed_offset=MLP["seeds"] * (SEED_SETS * i + k))
            for i, (optimizer, _) in enumerate(FAMILIES.values()) for k in range(SEED_SETS)]
    assert all(_damped(checks) for checks in runs)      # every eps parameter's (`validate._checks` holds them to it)
    failed = sum(bool(_fired(checks)) for checks in runs)
    assert failed <= scipy.stats.binom.ppf(0.999, len(runs), ERROR_RATE)


@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_planted_eps_fault_fires_on_exactly_the_parameters_it_moves(monkeypatch, family, step):
    """The family's eps rule planted n^(1/2) too large per gradient power of the quantity it damps (`Transform.eps` of
    its class; its declared grade): the damped rows of exactly the parameters whose rendered eps it moves fail,
    measured after the first step and after the third (the smallest reading over the steps,
    `validate.smallest_damped`)."""
    optimizer, family_class = FAMILIES[family]
    graph = mlp()
    clean = parameterize(derive_for(graph, optimizer), optimizer)
    original = family_class.eps

    def shifted(self, g, fi, fo):
        e = original(self, g, fi, fo)
        return None if e is None else e + SHIFT * max(q.grade.gradient for q in self.damping)
    monkeypatch.setattr(family_class, "eps", shifted)
    planted = parameterize(derive_for(graph, optimizer), optimizer)
    moved = {name for name, rule in planted.items() if rule.eps != clean[name].eps}
    assert moved
    checks = conformance(graph, optimizer, "width", **MLP, step=step)
    assert _fired(checks) == moved


def test_an_undamped_optimizer_has_no_damped_rows():
    assert not _damped(conformance(mlp(), LION, "width", **{**MLP, "seeds": 2}))


# Wave 7's eps losses (results/blind/W7_summary.md on branch cl-blind-w7, N1 to N3) as their minimal repros
# (results/blind/W7_findings/repro_*.py there, Linears unbiased), with controls
HEADS, BATCH, TOKENS, FEATURES, CLASSES = 2, 4, 5, 8, 10


class Cancel(nn.Module):
    """N1: a trunk behind a small head whose output reaches the loss through two paths cancelling at init."""
    LOSSES = {"exp(u) - u": lambda u: torch.exp(u) - u, "u ** 2": lambda u: u ** 2}

    def __init__(self, width=32, loss="exp(u) - u"):
        super().__init__()
        self.loss = loss
        self.trunk = nn.Linear(16, width, bias=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        u = 5.0 * torch.tanh(self.head(torch.relu(self.trunk(x))) / 5.0)
        return self.LOSSES[self.loss](u).sum(-1)


def _attention(qkv, x):
    b, t, d = x.shape
    q, k, v = qkv(x).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)


class Fused(nn.Module):
    """N2: one attention block with a fused q, k, v projection (three row slices)."""

    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(FEATURES, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, CLASSES, bias=False)

    def forward(self, x):
        h = self.inp(x)
        return self.head((h + self.proj(_attention(self.qkv, self.norm(h))))[:, 0])


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.gamma = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        return x + self.proj(_attention(self.qkv, self.norm(x))) * self.gamma


class Prestack(nn.Module):
    """N3: an embedding before a LayerScale stack, the head reading the class token (or, the control, the mean)."""

    def __init__(self, width=32, depth=1, read="cls"):
        super().__init__()
        self.read = read
        self.emb = nn.Linear(FEATURES, width, bias=False)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES, bias=False)

    def forward(self, x):
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), self.emb(x)], dim=1)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.head(h[:, 0] if self.read == "cls" else h.mean(1))


def _tokens(_model):
    return (torch.randn(BATCH, TOKENS, FEATURES),)


WIDTH = {"width": (32, 64)}
WAVE7 = {
    "N1 exp(u) - u": (lambda width: Cancel(width), lambda _: (torch.randn(64, 16),), {"x": "BF"}, WIDTH, ADAM),
    "N1 control u ** 2": (lambda width: Cancel(width, "u ** 2"), lambda _: (torch.randn(64, 16),), {"x": "BF"}, WIDTH,
                          ADAM),
    "N2 soap": (Fused, _tokens, {"x": "BTF"}, WIDTH, SOAP),
    "N2 control muon": (Fused, _tokens, {"x": "BTF"}, WIDTH, MUON),
    "N2 control shampoo": (Fused, _tokens, {"x": "BTF"}, WIDTH, SHAMPOO),
    "N2 control adam, per slice": (Fused, _tokens, {"x": "BTF"}, WIDTH, ADAM),
    "N3 class token": (lambda width, depth: Prestack(width, depth), _tokens, {"x": "BTF"},
                       {**WIDTH, "depth": (1, 2)}, ADAM),
    "N3 control mean": (lambda width, depth: Prestack(width, depth, "mean"), _tokens, {"x": "BTF"},
                        {**WIDTH, "depth": (1, 2)}, ADAM),
}
RATIOS = {"width": (1, 4, 16), "depth": (2, 8, 32)}


@pytest.mark.parametrize("case", WAVE7)
def test_wave_7_eps_losses_fail_and_their_controls_pass(case):
    """Each of wave 7's three eps classes fails exactly its losing cells' damped rows on the user's module (8 seeds,
    the gate at `validate.SMALL_SIZES`), listed as known misses so the list only shrinks; the controls (a single-path
    loss, Muon and Shampoo on the fused matrix, Adam on its slices, a mean read) fail none. The LayerNorms' lowering
    internals are unobservable (`allow_unobservable`); no damped row is."""
    build, example, layout, axes, optimizer = WAVE7[case]
    traced = trace(build, example, None, layout, axes=axes)
    derivation = derive_for(traced.graph, optimizer)
    result = module_conformance(build, example, traced, derivation, parameterize(derivation, optimizer), optimizer,
                                ratios={axis: RATIOS[axis] for axis in axes}, seeds=8, allow_unobservable=True)
    found = set()
    for axis, checks in result.items():
        assert _damped(checks)
        found |= {(case, axis, name) for name in _fired(checks, SMALL_SIZES)}
    assert found == {key for key in listed("wave 7 eps") if key[0] == case}
