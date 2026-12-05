"""Break-it tests of SGD's peak-sized steps and of `TRAINED_ALIGNMENT` dropped where only a gradient rests on the
training-built alignment (`onset.alignment_params`). Each counterexample fails, with its mechanism; the negative control
(a gradient-coupled L2 decay, which keeps the statement) passes. Executed through the shipped path (`derive_for`,
`parameterize`, `GraphModel`, `param_groups`, `EngineOptimizer`), beta1 = 0 so step k reads g_k alone."""
from tensor_engine.objectives import CROSS_ENTROPY
import functools
import math
from fractions import Fraction

import numpy as np
import torch

from tensor_engine import ADAM, SGD, Graph, compounding, derive_for, parameterize
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.model_zoo import models as M
from tensor_engine.onset import TRAINED_ALIGNMENT, orders
from tensor_engine.claims.core import Bounds
from tensor_engine.precision.range import Kind, Regime, stored_tensors
from tensor_engine.sde import TrainingScale, Undetermined
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _classes, _inputs, mean_loss, _ratios, at_measurement
from tests import bands

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

WIDTH = {"width": Fraction(1)}
TRANSFORMER = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
PROJECTION = {"vocab": 32, "d_model": 16, "k": 8}
RATIOS, SEEDS, STEPS, BATCH, SEQ = (1, 2, 4, 8), 3, 4, 8, 16
# an exponent gap of 1/2 against a seed sd of 0.03-0.1 per step: the detector fires at 0.3, and the W_v null below
# (its gradient on no alignment) is calibrated not to
GAP = 0.3
PEAK_SEEDS = 16     # the peak's seed spread (sd ~0.1 per seed) brings the t-band on its mean to ~0.1


def gradient_slopes(graph: Graph, optimizer, base: dict, lr: float, seeds: int = SEEDS) -> dict[str, np.ndarray]:
    """Per parameter, the [seed, step] width slopes of its stored gradient's RMS (NaN where it is exactly zero)."""
    d = derive_for(at_measurement(graph, base, {}, batch=BATCH, seq=SEQ), optimizer)
    rules = parameterize(d, optimizer)
    rms: dict[str, dict] = {}
    for ratio in RATIOS:
        for seed in range(seeds):
            torch.manual_seed(seed)
            shape = Shape(base, _ratios("width", ratio), {})
            model = GraphModel(d.graph, d, rules, shape)
            # a measurement, run past the crossovers it checks (`torch_model._measuring_param_groups`)
            opt = EngineOptimizer(_measuring_param_groups(model, lr, BASE_EPS / SEQ, optimizer=optimizer,
                                                          base_betas=(0.0, 0.99)))
            rows: dict[str, list[float]] = {}
            for _ in range(STEPS):
                targets = torch.randint(0, _classes(d.graph, shape), (BATCH, SEQ))
                opt.zero_grad()
                logits, _ = model(None, inputs=_inputs(d.graph, shape, BATCH, SEQ))
                mean_loss(d.graph, logits, targets, BATCH).backward()
                for key, p in model.params.items():
                    g = 0.0 if p.grad is None else p.grad.detach().double().pow(2).mean().sqrt().item()
                    rows.setdefault(key.rsplit("__", 1)[0], []).append(g)
                opt.step()
            for name, row in rows.items():
                rms.setdefault(name, {}).setdefault(ratio, []).append(row)
    x = np.log(np.array(RATIOS, dtype=float))

    def slope(values):
        return np.polyfit(x, [math.log(v) for v in values], 1)[0] if min(values) > 0 else math.nan
    return {name: np.array([[slope([by[r][s][k] for r in RATIOS]) for k in range(STEPS)] for s in range(seeds)])
            for name, by in rms.items()}


@functools.cache
def transformer_adam_gradients() -> dict[str, np.ndarray]:
    torch.set_num_threads(2)
    return gradient_slopes(M.transformer(), ADAM, TRANSFORMER, 0.003)


def transformer(optimizer):
    return derive_for(at_measurement(M.transformer(), TRANSFORMER, {}, batch=BATCH, seq=SEQ), optimizer)


def alone_on_alignment(d, optimizer) -> set[str]:
    rests = orders(d, optimizer).trained_alignment
    return set(rests.get("grad", ())) - set(rests.get("update", ()))


def assert_alignment_not_built(d, names):
    """Each of ``names``' executed gradient sits below the trained (aligned) order the derivation reads, at every
    measured step; W_v0 (no alignment rest) is the calibrated null."""
    measured = transformer_adam_gradients()
    for name in names:
        trained = float(d.params[name].grad.at(WIDTH))
        assert (measured[name].mean(axis=0) < trained - GAP).all(), (name, trained, measured[name].mean(axis=0))
    null = measured["W_v0"].mean(axis=0) - float(d.params["W_v0"].grad.at(WIDTH))
    assert (abs(null) < GAP).all(), null


def test_compounding_flush_reading_an_alignment_resting_gradient_states_it():
    """COUNTEREXAMPLE (statement 1). `compounding.exponents` reads each parameter's training-scale gradient ``r.grad``
    into its flush onset (one step's stored gradient RMS over the flush gradient) and takes its premises from
    ``rule.assumes``. The transformer's W_q / W_k gradients rest on the training-built alignment alone (their Adam
    updates do not), so the change dropped `TRAINED_ALIGNMENT` from their rules, and with it from the flush exponent
    that reads that gradient's order n^-1. Executed: their stored gradients sit at the unaligned n^-3/2 for steps 1-4
    (n^1/2 below the order the flush reads: v flushes at a smaller width than its onset says). Before the change
    (b277b18c4) the flush exponents stated it."""
    d = transformer(ADAM)
    alone = alone_on_alignment(d, ADAM)
    assert alone == {"W_q0", "W_k0", "W_q1", "W_k1"}
    assert_alignment_not_built(d, sorted(alone))
    exponents = compounding.exponents(d, ADAM, training=MATCHED_SCALE)
    for name in sorted(alone):
        e = exponents[name]
        assert e.flush.get("width") == d.params[name].grad.get("width")      # reads the aligned gradient's order
        assert TRAINED_ALIGNMENT.name in {s.name for s in e.assumes}, name


def normalised_projection_zero_readout() -> Graph:
    """tokens -> embed -> norm -> W_r (to a fixed k, output-like init) -> norm over k -> zero-init unembed."""
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    y = g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r")
    g.loss(g.linear(y, vocab, "unembed", zero_init=True), CROSS_ENTROPY)
    return g


def test_precision_range_rows_cover_the_runs_peak_gradient():
    """COUNTEREXAMPLE (range.py's INIT row = onset's step-1 gradient). Behind a zero-init readout W_r has no step-1
    gradient (None: no INIT row), so its only gradient row is the trained one, 1; its step-2 gradient, while ln_r's input
    is still at its init scale, is n^1/2 (the peak its SGD lr is sized at, `ParamResult.grad_peak`). The range table
    misses the largest gradient the run stores (an overflow understated by n^1/2); before the change the init-scale
    reading (`grad_init`, n^1/2) gave it a row. Executed: W_r's stored step-2 gradient grows like n^1/2."""
    torch.set_num_threads(2)
    graph = normalised_projection_zero_readout()
    d = derive_for(graph, SGD)
    peak = d.params["W_r"].grad_peak
    assert peak.get("width") == Fraction(1, 2)
    measured = gradient_slopes(graph, SGD, PROJECTION, 0.05, seeds=PEAK_SEEDS)["W_r"]
    assert np.isnan(measured[:, 0]).all()
    assert abs(measured[:, 1].mean() - float(peak.get("width"))) < bands.mean(measured[:, 1]), measured
    rows = [t.rms for t in stored_tensors(d, SGD)[0] if t.kind == Kind.GRADIENT and t.name == "W_r"]
    assert peak in rows, rows


def test_an_upper_only_gradient_is_no_flush_gradient_and_no_low_water_row():
    """Behind a zero-init readout every gradient but unembed's is only bounded above, with no lower end: the flush
    onset and the range table's LOW row read a lower end, so both are undetermined for them (the LOW row where the run
    reads a gradient besides the trained one: not ln_r's), never read off the upper end; unembed's exact gradient
    keeps both."""
    d = derive_for(normalised_projection_zero_readout(), ADAM)
    upper = {n for n, r in d.params.items() if r.reading.bound is Bounds.UPPER and r.reading.lo is None}
    assert upper == {"embed", "ln", "W_r", "ln_r"}
    exponents = compounding.exponents(d, ADAM)
    assert {n for n, e in exponents.items() if isinstance(e.flush, Undetermined)} == upper
    low = {t.name: t.rms for t in stored_tensors(d, ADAM)[0] if t.kind == Kind.GRADIENT and t.regime is Regime.LOW}
    assert {n for n, v in low.items() if isinstance(v, Undetermined)} == upper - {"ln_r"}
    assert not isinstance(low.get("unembed"), Undetermined)


def test_a_gradient_coupled_l2_keeps_the_alignment_its_decay_reads():
    """NEGATIVE CONTROL. A gradient-coupled L2 decay is sized against the gradient (wd = alpha + r.grad + ...): on the
    transformer's W_q / W_k that gradient's order rests on the training-built alignment, which the executed run does
    not build within 4 steps (their gradients stay n^1/2 below it, measured under Adam, the same transform without the
    decay), so the statement must stay: it does, on exactly them, in the parameter's premises and its rule."""
    coupled = Chain(Elementwise(), gradient_coupled_l2=True)
    d = transformer(coupled)
    alone = alone_on_alignment(d, coupled)
    assert alone == {"W_q0", "W_k0", "W_q1", "W_k1"}
    assert_alignment_not_built(d, sorted(alone))
    assert {n for n, stated in d.param_stated.items() if TRAINED_ALIGNMENT in stated} == alone
    rules = parameterize(d, coupled, training=MATCHED_SCALE)
    assert {n for n, rule in rules.items() if TRAINED_ALIGNMENT in rule.assumes} == alone
