"""EngineOptimizer's state: `state_dict` / `load_state_dict` carry the lr-free algorithm, so a resumed run is the
uninterrupted one; weight decay on free groups; the anytime average retracted like the step."""
import io

import pytest
import torch

from tensor_engine import derive_for, parameterize, sampled_map
from tensor_engine.geometry import HYPERP
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

from .models import deep_transformer

ANYTIME = dict(lr_free=True, anytime=True, window=10, check_every=5, average_power=(8.0, 2.0))


class Transformer:
    """A tiny HyperP transformer (Muon hidden matrices and Adam head on spheres) on a fixed token stream."""
    steps = 16

    def __init__(self, **kwargs):
        graph = deep_transformer(modern=True)
        d = derive_for(graph, HYPERP, init_independent_of=("depth",))
        torch.manual_seed(0)
        base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        self.model = GraphModel(graph, d, parameterize(d, HYPERP), Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))
        lr = 1.0 if kwargs.get("lr_free") else 1e-2                  # lr_free: the groups' lrs are engine ratios
        self.optimizer = EngineOptimizer(param_groups(self.model, lr, 1e-8, optimizer=HYPERP), **kwargs)
        self.params = self.model.params
        generator = torch.Generator().manual_seed(1)
        self.data = [torch.randint(0, 32, (4, 16), generator=generator) for _ in range(self.steps)]

    def run(self, start, stop):
        for tokens in self.data[start:stop]:
            self.optimizer.zero_grad()
            loss_fn(self.model(tokens)[0], tokens).backward()
            self.optimizer.step()


class Restoring:
    """Three tensors (a sphere matrix, a per-row sphere, a free vector) pulled back to their init by a
    restoring force plus noise, so the anytime detector fires (at step 50 for the fixed noise)."""
    steps = 60

    def __init__(self, **kwargs):
        generator = torch.Generator().manual_seed(0)
        self.params = {"W": torch.nn.Parameter(torch.randn(8, 6, generator=generator)),
                       "V": torch.nn.Parameter(torch.randn(6, 4, generator=generator)),
                       "b": torch.nn.Parameter(torch.randn(4, generator=generator))}
        self.init = {k: p.detach().clone() for k, p in self.params.items()}
        groups = [{"params": [self.params["W"]], "lr": 1.0, "direction": "adam", "sphere": True},
                  {"params": [self.params["V"]], "lr": 1.0, "direction": "adam", "sphere": True, "per": "row",
                   "side": "out"},
                  {"params": [self.params["b"]], "lr": 0.5, "direction": "adam"}]
        self.optimizer = EngineOptimizer(groups, **kwargs)
        self.noise = [{k: torch.randn(p.shape, generator=generator) for k, p in self.params.items()}
                      for _ in range(self.steps)]

    def run(self, start, stop):
        for noise in self.noise[start:stop]:
            for k, p in self.params.items():
                p.grad = p.detach() - self.init[k] + noise[k]
            self.optimizer.step()


def fresh_process():
    """Forget the null's measured correlation maps (a process-wide cache), as a restarted process has."""
    sampled_map._NULL_MAPS.clear()


def evaluated(run):
    """The parameters the run would be evaluated with: the anytime average if there is one."""
    with run.optimizer.use_average():
        return {k: p.detach().clone() for k, p in run.params.items()}


@pytest.mark.parametrize("problem, kwargs, split, switched", [
    (Transformer, {}, 8, None),
    (Transformer, dict(lr_free=True), 8, None),
    (Restoring, ANYTIME, 30, False),
    (Restoring, ANYTIME, 55, True),
], ids=["fixed_lr", "lr_free", "anytime_before_switch", "anytime_after_switch"])
def test_resumed_run_is_the_uninterrupted_run(problem, kwargs, split, switched):
    """N steps uninterrupted == ``split`` steps, save (through torch.save and a weights_only load), a freshly
    constructed optimizer and model, N - split steps: parameters, algorithm state and the evaluation average."""
    fresh_process()
    whole = problem(**kwargs)
    whole.run(0, whole.steps)

    fresh_process()
    first = problem(**kwargs)
    first.run(0, split)
    if switched is not None:
        assert (first.optimizer.t0 is not None) == switched
    buffer = io.BytesIO()
    torch.save({"params": {k: p.detach() for k, p in first.params.items()}, "opt": first.optimizer.state_dict()}, buffer)
    saved = torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)

    fresh_process()
    resumed = problem(**kwargs)
    with torch.no_grad():
        for k, p in resumed.params.items():
            p.copy_(saved["params"][k])
    resumed.optimizer.load_state_dict(saved["opt"])
    resumed.run(split, resumed.steps)

    for k, p in whole.params.items():
        assert torch.equal(p, resumed.params[k]), k
    a, b = whole.optimizer, resumed.optimizer
    if kwargs.get("lr_free"):
        assert a.t == b.t == whole.steps and a.r_max == b.r_max
    if kwargs.get("anytime"):
        assert (a.t0, a.eta0, a.etas) == (b.t0, b.eta0, b.etas)
        # the null's sampled map is re-measured after a restart: the statistics agree to a fraction of their sd
        assert [t for t, *_ in a.checks] == [t for t, *_ in b.checks]
        for (_, x, sd), (_, y, _) in zip(a.checks, b.checks):
            assert abs(x - y) < 0.5 * sd
        resumed_average = evaluated(resumed)
        for k, p in evaluated(whole).items():
            assert torch.equal(p, resumed_average[k]), k


def test_loading_needs_an_optimizer_built_like_the_saved_one():
    anytime, plain, fixed = Restoring(**ANYTIME), Restoring(lr_free=True), Restoring()
    saved = anytime.optimizer.state_dict()
    with pytest.raises(ValueError, match="built with"):
        plain.optimizer.load_state_dict(saved)
    with pytest.raises(ValueError, match="not lr_free"):
        fixed.optimizer.load_state_dict(saved)
    with pytest.raises(ValueError, match="is lr_free"):
        anytime.optimizer.load_state_dict(fixed.optimizer.state_dict())


@pytest.mark.parametrize("side", ["in", "out"])
def test_anytime_average_is_retracted_like_the_step(side):
    """On a per-row (per-column) sphere with unequal radii and unequal rotations the average goes back to each
    row's (column's) own radius, not to the matrix's Frobenius norm."""
    generator = torch.Generator().manual_seed(0)
    scale = torch.tensor([0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    w = torch.nn.Parameter(torch.randn(6, 6, generator=generator) * (scale[:, None] if side == "in" else scale[None, :]))
    dim = 1 if side == "in" else 0
    radii = w.detach().norm(dim=dim, keepdim=True)
    opt = EngineOptimizer([{"params": [w], "lr": 1.0, "direction": "adam", "sphere": True, "per": "row", "side": side}],
                          lr_free=True, anytime=True, average_power=2.0, window=10, check_every=5)
    steady = torch.randn(6, 6, generator=generator)
    turning = (0,) if side == "in" else (slice(None), 0)
    expected = w.detach().clone()
    for t in range(1, 21):
        w.grad = steady * (-1) ** t                                # the steps of all but one vector cancel
        w.grad[turning] = steady[turning]                          # that row (column) keeps turning
        opt.step()
        c = 3 / (t + 2)
        expected = (1 - c) * expected + c * w.detach()
        expected = expected * radii / expected.norm(dim=dim, keepdim=True)
    anchor = opt.anchors[0][1]
    moved = (w.detach() / radii - anchor / radii).norm(dim=dim)       # the unit vectors' displacements
    assert moved.max() > 3 * moved.min()                         # unequal rotations
    with opt.use_average():
        average = w.detach().clone()
    assert torch.allclose(average.norm(dim=dim, keepdim=True), radii, rtol=1e-5)
    assert torch.allclose(average, expected, rtol=1e-4, atol=1e-6)


def test_weight_decay_shrinks_a_free_parameter_by_one_minus_lr_wd():
    """The engine's coupled decay (the step includes -lr wd theta, as torch.optim.AdamW applies it), on a free group;
    a zero gradient leaves only the decay. lr_free uses its current lr (ratio x angle)."""
    w = torch.nn.Parameter(torch.ones(4, 3))
    plain = torch.nn.Parameter(torch.ones(4, 3))
    opt = EngineOptimizer([{"params": [w], "lr": 0.1, "weight_decay": 1.0, "direction": "sgd"},
                           {"params": [plain], "lr": 0.1, "direction": "sgd"}])
    for p in (w, plain):
        p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.equal(w.detach(), torch.full((4, 3), 1 - 0.1 * 1.0)) and torch.equal(plain.detach(), torch.ones(4, 3))
    opt.step()
    assert torch.allclose(w.detach(), torch.full((4, 3), (1 - 0.1) ** 2))
    reference = torch.nn.Parameter(torch.ones(4, 3))
    sgd = torch.optim.AdamW([reference], lr=0.1, weight_decay=1.0)
    reference.grad = torch.zeros_like(reference)
    sgd.step()
    sgd.step()
    assert torch.allclose(w.detach(), reference.detach())


def test_weight_decay_on_a_sphere_is_refused():
    """The radius replaces decay on a sphere: a nonzero weight_decay there is an error, not silently ignored."""
    w = torch.nn.Parameter(torch.randn(4, 3))
    with pytest.raises(ValueError, match="radius replaces decay"):
        EngineOptimizer([{"params": [w], "lr": 0.1, "direction": "adam", "sphere": True, "weight_decay": 0.1}])
    EngineOptimizer([{"params": [w], "lr": 0.1, "direction": "adam", "sphere": True, "weight_decay": 0.0}])
