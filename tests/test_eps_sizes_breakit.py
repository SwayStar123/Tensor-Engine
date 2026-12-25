"""Break-it checks of `solve.size_eps` (`EPS_DAMPED_ONSET` unstated where eps sits at the run's smallest gradient
reading), executed through the shipped path (`GraphModel`, `parameterize`, `param_groups`, `EngineOptimizer`): a
parameter whose executed eps / Q grows with width at a fixed step beyond the same run's undamped parameters must carry
`EPS_DAMPED_ONSET`. Q is the damped quantity read off the optimizer state (`experiments.eps_onset_check`)."""
from tensor_engine.objectives import CROSS_ENTROPY
import math

import numpy as np
import pytest
import torch

from experiments.eps_onset_check import damped_ratio, group_states
from tensor_engine import ADAM, HYPERP, MUON, Graph, Sphere, derive_for, parameterize, solve
from tensor_engine.assumptions import EPS_DAMPED_ONSET, GradientScale
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, _classes, _inputs, mean_loss, _ratios, at_measurement

BASE = {"in": 8, "hidden": 8, "out": 4, "rank": 2, "cat": 16, "cat2": 16}
RATIOS = (2, 4, 8, 16, 32)
BATCH, SEQ, STEPS, SEEDS = 8, 4, 3, 3
EXCESS = 0.3        # a width-growing damping above the run's null (unstated, undamped parameters: |slope| <~ 0.15)


def bottleneck(between: str | None = None) -> Graph:
    """x -> W_in -> h (n) -> W_r (n -> fixed rank) -> W_e (rank -> n) = u, read beside h by one W_mix on
    concat([h, u]), directly or through one op keeping each coordinate (``between``: an activation, ``reshape`` into
    another dim of the same size, ``norm``, ``add`` of an n^-1 side term below both blocks). u is n^-1/2 per
    coordinate at both scales; W_r's gradient is n^-1/2 at init, 1 in training; W_in's and W_mix's agree at both (the
    null)."""
    g = Graph()
    d_in, n, r, out = g.dim("in"), g.dim("hidden", width=1), g.dim("rank"), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    h = g.act(g.linear(x, n, "W_in"), "relu", "h")
    u = g.linear(g.linear(h, r, "W_r"), n, "W_e")
    y = g.concat([h, u], (g.dim("cat", width=1),), "cat")
    if between == "reshape":
        y = g.reshape(y, (g.dim("cat2", width=1),), "between")
    elif between == "norm":
        y = g.norm(y, "between")
    elif between == "add":
        y = g.add(y, g.scale(g.linear(x, y.dims[0], "W_side"), Mono.from_dict({"width": -1}), "side"), "between")
    elif between is not None:
        y = g.act(y, between, "between")
    g.loss(g.linear(g.act(g.linear(y, n, "W_mix"), "relu", "y"), out, "W_out"), CROSS_ENTROPY)
    return g


def stated(d) -> set[str]:
    return {name for name, items in d.param_stated.items() if EPS_DAMPED_ONSET in items}


def eps_ratio(group, states, grads, columns):
    """eps / Q of a group's step (Adam: RMS of sqrt(v_hat) over its nonzero entries, of the last-dim fraction
    ``columns`` if given); None where the group has no damped quantity."""
    if columns is None:
        return damped_ratio(group, states, grads)
    lo, hi = columns
    roots = torch.cat([(s["v"][..., int(lo * s["v"].shape[-1]):int(hi * s["v"].shape[-1])]
                        / (1 - s["v_beta_product"])).double().sqrt().flatten() for s in states])
    roots = roots[roots > 0]
    return group["eps"] / roots.pow(2).mean().sqrt().item(), None


def slopes(d, optimizer, reads: dict[str, tuple | None]) -> dict[str, np.ndarray]:
    """Per read name ``param`` or ``param[lo:hi]`` (a last-dim block) and step, the log-log slope in width of the
    executed eps / Q, averaged over seeds."""
    torch.set_num_threads(2)
    rules = parameterize(d, optimizer)
    logs = {name: np.zeros((len(RATIOS), STEPS)) for name in reads}
    for i, ratio in enumerate(RATIOS):
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            shape = Shape(BASE, _ratios("width", ratio), {})
            model = GraphModel(d.graph, d, rules, shape)
            opt = EngineOptimizer(param_groups(model, 1e-3, BASE_EPS / SEQ, optimizer=optimizer,
                                               base_betas=DEFAULT_BETAS))
            for k in range(STEPS):
                inputs = _inputs(d.graph, shape, BATCH, SEQ)
                targets = torch.randint(0, _classes(d.graph, shape), (BATCH, SEQ))
                opt.zero_grad()
                mean_loss(d.graph, model(None, inputs=inputs)[0], targets, BATCH).backward()
                opt.step()
                for group in opt.param_groups:
                    param = group["name"].rsplit("__", 1)[0]
                    for name, columns in reads.items():
                        if name.split("[")[0] == param:
                            states, grads = group_states(opt, group)
                            logs[name][i, k] += math.log(eps_ratio(group, states, grads, columns)[0]) / SEEDS
    x = np.log(RATIOS)
    return {name: np.array([np.polyfit(x, logs[name][:, k], 1)[0] for k in range(STEPS)]) for name in reads}


@pytest.mark.parametrize("between", [None, "relu", "tanh", "reshape", "norm", "add"])
def test_a_concat_readers_small_column_block_is_eps_damped(between):
    """Counterexample. W_mix reads concat([h, u]) with h Theta(1) and u n^-1/2 per coordinate (at init and in
    training: a fixed-rank bottleneck's reconstruction). Adam's eps is per entry, and W_mix's gradient reading is the
    whole matrix's (the concat's larger part, h): its u columns' gradient is n^-1/2 below every reading `eps_readings`
    takes (row slices are read, column blocks are not), so their executed step is damped by n^1/2 at every step while
    nothing is stated. (The u block carries a vanishing share of W_mix's input energy, which `attained step magnitude`
    exempts from its attainment claim; the step itself is still damped.) So too through one op between the concat and
    W_mix that keeps each coordinate in its part's block, or adds a term below both blocks (`axis_links` to two
    inputs: the sum's blocks join both inputs', which was read as "no unequal blocks")."""
    d = derive_for(at_measurement(bottleneck(between), BASE, {}, batch=BATCH, seq=SEQ), ADAM)
    s = slopes(d, ADAM, {"W_mix[0.5:1]": (0.5, 1.0), "W_mix[0:0.5]": (0.0, 0.5), "W_in": None})
    excess = s["W_mix[0.5:1]"] - np.maximum(s["W_mix[0:0.5]"], s["W_in"])
    assert excess.min() > EXCESS, s         # the damping is real and grows with width at every step
    assert "W_mix" in stated(d), f"W_mix's u columns are eps-damped (eps / Q slope excess {excess}) but unstated"


def test_a_normalised_sphere_steps_eps_is_sized():
    """Was a counterexample: under `Sphere(ADAM)` W_r and W_e take a normalised step (gradient degree 0, no
    `below_damping_degree`), and their eps stayed at the training gradient (W_r's: 1), above the init-scale one
    (n^-1/2) the first steps run at: the executed eps / Q grew like n^1/2, unstated. Every step with an eps is now sized
    (`solve.eps_params`): W_r's eps sits at its smallest reading, its executed eps / Q does not grow beyond the null,
    and nothing is stated on it (nor under Muon's sphere or HyperP)."""
    for optimizer in (Sphere(MUON, edge=ADAM), HYPERP):
        d = derive_for(at_measurement(bottleneck(), BASE, {}, batch=BATCH, seq=SEQ), optimizer)
        assert "W_r" not in stated(d) and d.params["W_r"].eps_gradient.strictly_below(d.params["W_r"].grad)
    d = derive_for(at_measurement(bottleneck(), BASE, {}, batch=BATCH, seq=SEQ), Sphere(ADAM))
    assert "W_r" not in stated(d) and d.params["W_r"].eps_gradient.strictly_below(d.params["W_r"].grad)
    s = slopes(d, Sphere(ADAM), {"W_r": None, "W_in": None, "W_mix": None})
    assert (s["W_r"] - np.maximum(s["W_in"], s["W_mix"])).max() < EXCESS / 2, s


def test_a_refused_init_reading_states_a_real_damping(monkeypatch):
    """Executed negative control: the init-scale reading refused, eps stays at W_r's training gradient (1), above its
    init one (n^-1/2): the engine states the onset, and the executed eps / Q grows with width beyond the null."""
    real = solve.evaluate_resolved

    def refused(graph, scales, assumptions, factors, unsettled=False):
        if assumptions.gradient_scale is GradientScale.INIT:
            raise DerivationError("planted refusal")
        return real(graph, scales, assumptions, factors, unsettled)

    monkeypatch.setattr(solve, "evaluate_resolved", refused)
    d = derive_for(at_measurement(bottleneck(), BASE, {}, batch=BATCH, seq=SEQ), ADAM)
    assert "W_r" in stated(d)
    s = slopes(d, ADAM, {"W_r": None, "W_in": None, "W_mix": None})
    assert (s["W_r"] - np.maximum(s["W_in"], s["W_mix"])).min() > EXCESS, s


def test_the_sized_bottleneck_is_undamped():
    """The control of the two above: Adam, eps sized at W_r's init-scale reading: W_r's executed eps / Q does not grow
    beyond the null (W_mix's u columns aside, the first test)."""
    d = derive_for(at_measurement(bottleneck(), BASE, {}, batch=BATCH, seq=SEQ), ADAM)
    assert "W_r" not in stated(d)
    s = slopes(d, ADAM, {"W_r": None, "W_in": None, "W_mix": None})
    assert (s["W_r"] - np.maximum(s["W_in"], s["W_mix"])).max() < EXCESS / 2, s
