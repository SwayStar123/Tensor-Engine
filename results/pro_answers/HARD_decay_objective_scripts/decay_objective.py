"""Validation for results/pro_answers/HARD_decay_objective.md: the shipped path (`GraphModel`, `param_groups`,
`EngineOptimizer`) run under each candidate decay objective. The objectives' wd exponents are computed from the
engine's own rules (lr, init std, the "init" reading); nothing is fitted. Validation, never the source of a rule.

    python decay_objective.py effect <case> [steps]     # function-space size of decay against the update's
    python decay_objective.py radius <case> <c> [steps] # a group's radius at lr*wd*steps = c

Cases: mlp_width, alpha_half_depth (master); postnorm_depth (needs `origin/cl-fix-postnorm`'s stream_map).
"""
import json
import sys
from fractions import Fraction
from functools import cache

import numpy as np
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, DEFAULT_BETAS, SMALL_SIZES, _classes, _inputs, _ratios, mean_loss

SEEDS = (0, 1, 2)
RATIOS = (1, 2, 4, 8)
BASE_LR = 1e-2
PROBE = 64


def _postnorm():
    from tensor_engine.primitives.stream_map import conformance_graph
    return conformance_graph(weights=True)


TRANSFORMER = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
# case -> (graph builder, base sizes, base depth, axis, batch, seq, decayed classes: label -> engine names)
CASES = {
    "mlp_width": (lambda: M.mlp(3, "tanh", biases=False), {"in": 16, "hidden": 32, "out": 8}, {}, "width", 16, 1,
                  {"hidden": ("W_h1", "W_h2")}),
    "alpha_half_depth": (lambda: M.deep_transformer(branch_scale=Mono.of(depth="-1/2")), TRANSFORMER, {"stream": 2},
                         "depth", 8, 8, {"block matrices": ("W_v", "W_o", "W_up", "W_down"),
                                         "pre-norm gains": ("ln_attn", "ln_mlp")}),
    "postnorm_depth": (_postnorm, {"in": 8, "d_model": 64, "d_ff": 128, "out": 8}, {"stream": 2}, "depth", 16, 1,
                       {"in-stream gains": ("ln1", "ln2"), "block matrices": ("W_a1", "W_b1", "W_a2", "W_b2")}),
}


def _power(mono, axis) -> Fraction:
    return Fraction(dict(mono.powers).get(axis, 0))


def decay_exponents(derivation, axis) -> dict:
    """Per objective and parameter, the exponent of lr * wd along ``axis``, from the engine's rules alone.
    T: the shipped "update" reading. E: the shipped "init" reading. P_par: step / stored entry (Adam's entries are
    Theta(1)): lr - init. P_fn: the step against the weight at its use's output: P_par along depth, T along width
    (a maximal update is aligned: its output moves as the weight's own does). A zero init has no size: T."""
    update, init = parameterize(derivation, ADAM), parameterize(derivation, ADAM, decay_radius="init")
    out = {"T": {}, "E": {}, "P_par": {}, "P_fn": {}}
    for name, rule in update.items():
        if rule.weight_decay is None:
            continue
        lr = _power(rule.lr, axis)
        out["T"][name] = lr + _power(rule.weight_decay, axis)
        out["E"][name] = lr + _power(init[name].weight_decay, axis)
        sized = rule.init_std is not None and rule.init_std != 0
        par = lr - _power(rule.init_std, axis) if sized else out["T"][name]
        out["P_par"][name] = par
        out["P_fn"][name] = par if axis == "depth" else out["T"][name]
    return out


@cache
def _derived(case):
    graph = CASES[case][0]()
    derivation = derive_for(graph, ADAM)
    return graph, derivation, parameterize(derivation, ADAM), decay_exponents(derivation, CASES[case][3])


class Run:
    def __init__(self, case, ratio, seed):
        _, base, base_depth, self.axis, self.batch, self.seq, self.classes = CASES[case]
        self.graph, self.derivation, self.rules, self.exponents = _derived(case)
        self.shape = Shape(base, _ratios(self.axis, ratio), base_depth)
        self.ratio, self.seed = ratio, seed
        self.n_classes = _classes(self.graph, self.shape)

    def _batch(self, generator_seed, batch):
        torch.manual_seed(generator_seed)
        inputs = _inputs(self.graph, self.shape, batch, self.seq)
        first = next(iter(inputs.values()))
        if first.is_floating_point():       # a fixed linear teacher of the dense input
            teacher = torch.Generator().manual_seed(7)
            A = torch.randn(first.shape[-1], self.n_classes, generator=teacher)
            targets = (first @ A).argmax(-1)
        else:                               # a fixed map of the token
            targets = (first * 5 + 3) % self.n_classes
        return inputs, targets.reshape(batch, self.seq)

    def train(self, objective, decayed, base_decay, steps, record=()):
        """``steps`` AdamW steps with lr * wd = ``base_decay`` at the base size on the ``decayed`` names, its exponent
        along the axis the ``objective``'s; returns the probe logits, and the RMS of each ``record`` name."""
        torch.manual_seed(self.seed)
        model = GraphModel(self.graph, self.derivation, self.rules, self.shape)
        groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM, base_weight_decay=1.0,
                              base_betas=DEFAULT_BETAS)
        for group in groups:
            name = group["name"].rsplit("__", 1)[0]
            if objective is None or name not in decayed:
                group["weight_decay"] = 0.0
            else:
                fraction = base_decay * self.ratio ** float(self.exponents[objective][name])
                group["weight_decay"] = fraction / group["lr"]
        optimizer = EngineOptimizer(groups)
        probe, _ = self._batch(10_000 + self.seed, PROBE)
        with torch.no_grad():
            start = model(None, inputs=probe)[0][0].clone()
        for step in range(steps):
            inputs, targets = self._batch(1000 * (self.seed + 1) + step, self.batch)
            optimizer.zero_grad()
            logits, _ = model(None, inputs=inputs)
            mean_loss(self.graph, logits, targets, self.batch).backward()
            optimizer.step()
        with torch.no_grad():
            end = model(None, inputs=probe)[0][0].clone()
        radius = {name: float(torch.cat([p.detach().flatten() for key, p in model.params.items()
                                         if key.rsplit("__", 1)[0] == name]).pow(2).mean().sqrt())
                  for name in record}
        return start, end, radius


def _rms(x):
    return float(x.pow(2).mean().sqrt())


def _slope(values):
    return float(np.polyfit(np.log(RATIOS), np.log(values), 1)[0])


def effect(case, steps):
    """Statistic: |f_decayed - f_undecayed| / |f_undecayed - f_init| on a probe batch after ``steps`` steps, the two
    arms sharing every seed (null: 0 exactly with no decay, checked). Prediction: its slope along the axis is the
    objective's lr * wd exponent for the decayed class (the decay's function-space size is Theta(lr * wd))."""
    classes = CASES[case][6]
    base_decay = 0.32 / steps
    rows = []
    for label, names in classes.items():
        for objective in ("T", "P_fn", "P_par", "E"):
            slopes, values = [], []
            for seed in SEEDS:
                found = []
                for ratio in RATIOS:
                    run = Run(case, ratio, seed)
                    start, plain, _ = run.train(None, names, 0.0, steps)
                    _, again, _ = run.train(None, names, 0.0, steps)
                    assert torch.equal(plain, again), "the null is not exactly zero"
                    _, decayed, _ = run.train(objective, names, base_decay, steps)
                    found.append(_rms(decayed - plain) / _rms(plain - start))
                slopes.append(_slope(found))
                values.append(found)
            predicted = {float(run.exponents[objective][name]) for name in names}
            rows.append({"case": case, "steps": steps, "decayed": label, "objective": objective,
                         "predicted_slope": sorted(predicted), "slope_mean": float(np.mean(slopes)),
                         "slope_sd": float(np.std(slopes, ddof=1)), "slopes": slopes,
                         "effect_mean_by_ratio": np.mean(values, axis=0).tolist(), "allowance": SMALL_SIZES})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def radius(case, c, steps):
    """The decayed class's RMS entry after ``steps`` steps at base lr * wd * steps = ``c``; only the class decays, at
    the objective's exponent. ``box_by_ratio``: lr / (lr * wd) = 1 / wd, the largest entry a unit step can hold
    (|W_t| <= (1 - lr wd)^t |W_0| + |u|_max / wd), from the rules alone."""
    classes = CASES[case][6]
    rows = []
    for label, names in classes.items():
        for objective in ("T", "P_fn", "E"):
            slopes, values = [], []
            for seed in SEEDS:
                found = []
                for ratio in RATIOS:
                    run = Run(case, ratio, seed)
                    _, _, radii = run.train(objective, names, c / steps, steps, record=names)
                    found.append(float(np.mean(list(radii.values()))))
                slopes.append(_slope(found))
                values.append(found)
            lr = float(Fraction(dict(run.rules[names[0]].lr.powers).get(run.axis, 0)))
            decay = float(run.exponents[objective][names[0]])
            boxes = [BASE_LR * ratio ** lr / (c / steps * ratio ** decay) for ratio in RATIOS]
            rows.append({"case": case, "steps": steps, "c": c, "decayed": label, "objective": objective,
                         "box_by_ratio": boxes,
                         "lr_wd_exponent": sorted({float(run.exponents[objective][name]) for name in names}),
                         "slope_mean": float(np.mean(slopes)), "slope_sd": float(np.std(slopes, ddof=1)),
                         "radius_mean_by_ratio": np.mean(values, axis=0).tolist()})
            print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode, case = sys.argv[1], sys.argv[2]
    if mode == "effect":
        effect(case, int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    else:
        radius(case, float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 400)
