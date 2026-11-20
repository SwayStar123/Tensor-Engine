"""Adam's eps where a zero-init matrix gates a gradient at init (blind test P155, HDiT): a conditioning vector every
block reads through a zero-init matrix (AdaRMSNorm's), and a lerp factor read out through a zero-init readout. The
init (CLT) reading of those gradients rests on the gate's randomness, which a zero-init matrix lacks: its value is its
updates, built from what it reads (`solve.built_read`, `provenance.read_out`). Each case has a random-init negative
control, where the init reading is the first steps' regime and sets eps, and an executed check of the gradient's width
and depth exponents against the derived eps on the shipped path."""
import math
import numpy as np
import pytest
import torch

from experiments.eps_onset_check import group_states
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, solve
from tensor_engine.assumptions import BUILT_READ_COHERENCE
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, _ratios, at_measurement, mean_loss

BASE = {"c_in": 8, "in": 8, "hidden": 16, "out": 4}
STREAMS = {"enc": 1, "dec": 1}
BATCH, SEQ, STEPS, LR = 8, 4, 8, 1e-3
# per axis checked: the base width, the ratios it is executed at and the seeds (fac's width sum leaves its finite-width
# mix of the two readings from n ~ 100; the depth sum is clean from width 32)
RUNS = {"depth": (32, (1, 2, 4, 8, 16), 32), "width": (128, (1, 2, 4, 8), 32)}
# calibrated over three disjoint seed sets: zero gates' slopes within 0.06 of the derived eps; random gates' at
# -0.29..-0.35 (W_c) and -0.39..-0.53 (fac), short of the CLT asymptote (-1/2) at these sizes for W_c
TOL = 0.15
# the classes: a fixed linear teacher of x, so the loss gradient keeps its direction across steps
TEACHER = torch.randn(BASE["in"], BASE["out"], generator=torch.Generator().manual_seed(0))


def conditioned(zero: bool) -> Graph:
    """HDiT's skeleton: an encoder and a decoder stream whose blocks read a conditioning vector c through AdaRMSNorm
    (rms(h) (1 + W_mod c)), joined by a learned lerp between the encoder's output and a projection of its relu, then a
    normalised readout. ``zero``: W_mod and the readout W_out zero at init (HDiT's), else random (the negative
    control)."""
    g = Graph()
    n, out = g.dim("hidden", width=1), g.dim("out")
    c = g.norm(g.linear(g.input("c", g.dim("c_in"), encoding="dense"), n, "W_c"), "c_norm")

    def stream(h, name):
        h = g.stream(h, name, depth=Mono.of(depth=1))
        scale = g.offset(g.linear(c, n, f"{name}.W_mod", zero_init=zero), f"{name}.one_plus", 1.0)
        a = g.mul(g.norm(h, f"{name}.rms", gain=False), scale, f"{name}.ada")
        branch = g.linear(g.act(g.linear(a, n, f"{name}.W_up"), "relu", f"{name}.u"), n, f"{name}.W_down")
        return g.residual(h, branch, f"{name}.res")

    enc = stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "W_in"), "enc")
    dec = stream(g.lerp(enc, g.linear(g.act(enc, "relu", "r"), n, "W_mix"), "skip", "fac"), "dec")
    g.loss(g.linear(g.norm(dec, "out_norm"), out, "W_out", zero_init=zero))
    return g


def derived(zero: bool, base=BASE):
    return derive_for(at_measurement(conditioned(zero), base, STREAMS, batch=BATCH, seq=SEQ), ADAM)


def test_zero_gated_eps_tracks_the_trained_gradient():
    """Gated by zero-init matrices, the conditioning network's and fac's init readings are their trained gradients:
    eps sits there, and the coherence the conditioning's depth sums read at init is stated."""
    d = derived(True)
    at_init = solve._at_other_scale(d)      # the init-scale reading eps reads
    for name in ("W_c", "c_norm", "fac"):
        r = d.params[name]
        assert r.eps_gradient == r.grad == at_init.params[name].grad, name
    assert BUILT_READ_COHERENCE in d.stated


def test_random_gates_keep_the_init_reading():
    """Negative control: W_mod and the readout random. The conditioning's depth sum is a CLT sum at init (depth^-1/2
    below its trained gradient) and fac's width sum too (width^-1/2, Stein's mean zero through the random readout):
    eps sits at the init reading."""
    d = derived(False)
    at_init = solve._at_other_scale(d)      # the init-scale reading eps reads
    for name, axis in (("W_c", "depth"), ("c_norm", "depth"), ("fac", "width")):
        r = d.params[name]
        assert r.eps_gradient == at_init.params[name].grad, name
        assert r.grad - r.eps_gradient == Mono.of(**{axis: "1/2"}), name
    assert BUILT_READ_COHERENCE not in d.stated


def slopes(zero: bool, name: str, axis: str) -> tuple[float, float]:
    """The log-log slopes along ``axis`` (`RUNS`) of ``name``'s executed eps and, after `STEPS` steps, of the quantity
    Adam adds it to (the RMS of sqrt(v_hat) over entries and seeds), on the shipped path."""
    torch.set_num_threads(2)
    hidden, ratios, seeds = RUNS[axis]
    base = BASE | {"hidden": hidden}
    d = derived(zero, base)
    rules = parameterize(d, ADAM)
    eps, q = [], []
    for ratio in ratios:
        shape, v = Shape(base, _ratios(axis, ratio), STREAMS), 0.0
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(d.graph, d, rules, shape)
            opt = EngineOptimizer(param_groups(model, LR, BASE_EPS / SEQ, optimizer=ADAM, base_betas=DEFAULT_BETAS))
            (group,) = [g for g in opt.param_groups if g["name"].rsplit("__", 1)[0] == name]
            for _ in range(STEPS):
                inputs = _inputs(d.graph, shape, BATCH, SEQ)
                opt.zero_grad()
                mean_loss(d.graph, model(None, inputs=inputs)[0], (inputs["x"] @ TEACHER).argmax(-1), BATCH).backward()
                opt.step()
            states, _ = group_states(opt, group)
            v += torch.cat([(s["v"] / (1 - s["v_beta_product"])).flatten() for s in states]).mean().item() / seeds
        eps.append(math.log(group["eps"]))
        q.append(0.5 * math.log(v))
    x = np.log(ratios)
    return np.polyfit(x, eps, 1)[0], np.polyfit(x, q, 1)[0]


@pytest.mark.slow
@pytest.mark.parametrize("name, axis", [("W_c", "depth"), ("fac", "width")])
def test_executed_gradient_exponents_match_the_derived_eps(name, axis):
    """Over the first `STEPS` steps (v_hat pools them), the executed gradient's exponent along the axis the gates' init
    reading differs on is the derived eps's with zero-init gates. With random gates it falls clearly below that (the
    detector fires) and stays above the CLT eps derived for them (that eps damps no step)."""
    eps, measured = slopes(True, name, axis)
    assert abs(measured - eps) < TOL, (eps, measured)
    random_eps, random_measured = slopes(False, name, axis)
    assert random_eps - TOL < random_measured < eps - TOL, (random_eps, random_measured)
