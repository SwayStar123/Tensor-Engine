"""F200-X02: abc-symmetry of the engine's rendered coefficients and of their torch execution.

A gauge that puts width^theta on a parameter's multiplier must (1) move the emitted exponents as the optimizer's
symmetry says and (2) leave the function (init output and 8 executed steps) unchanged at a target width.
Usage: python fleet/X02/abc_symmetry.py [model ...]   -> prints one line per case, writes results.json beside it.
"""
import json
import random
import sys
import traceback
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn.functional as F

from tensor_engine import (ADAM, CROSS_ENTROPY, LION, MSE, MUON, SGD, EngineOptimizer, derive_for, factor_branches,
                           parameterize, trace)
from tensor_engine.exponents import ONE, Mono
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP, Llama
from tensor_engine.parameterization import Gauge

STEPS = 8
REFERENCE = None     # the build base lr / eps / wd are read at; None: the trace's base build (the multipliers' anchor)
# stored-coefficient exponent shifts per unit theta on the multiplier: (init, lr, eps, lr * wd)
#   SGD: effective step = m^2 lr g_eff          -> lr -2 theta
#   scale-invariant (Adam, sign/Lion, Muon): the stored step ignores the gradient's m factor -> lr -theta,
#   eps tracks the stored gradient (g_eff * m)  -> eps +theta;  decoupled decay: lr * wd unchanged
SYMMETRY = {"sgd": (-1, -2, None, 0), "adam": (-1, -1, 1, 0), "lion": (-1, -1, None, 0), "muon": (-1, -1, 1, 0)}
OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "lion": LION, "muon": MUON}


class Moved(Gauge):
    """width^theta[name] on each named parameter's multiplier, 1 elsewhere."""
    name = "moved"

    def __init__(self, theta):
        self.theta = theta

    def multiplier(self, r):
        t = self.theta.get(r.param.name, 0)
        return Mono.of(width=t) if t else ONE


def mse(out, y):
    return (out - y).square().mean()


def xent(out, y):
    return F.cross_entropy(out.flatten(0, 1), y.flatten())


def cases():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 32, generator=g, dtype=torch.float64)
    y = torch.randn(16, 10, generator=g, dtype=torch.float64)
    img = torch.randn(8, 3, 8, 8, generator=g, dtype=torch.float64)
    idx = torch.randint(0, 64, (4, 32), generator=g)
    tgt = torch.randint(0, 64, (4, 32), generator=g)
    return {
        "mlp": (MLP, (x,), y, {"x": "BF"}, MSE, mse, (8, 16), 24),
        "cnn": (CNN, (img,), y[:8], {"x": "BCHW"}, MSE, mse, (8, 16), 24),
        "gpt": (lambda w: GPT(w, head_dim=8), (idx,), tgt, {"idx": "BT"}, CROSS_ENTROPY, xent, (16, 32), 48),
        "llama": (lambda w: Llama(w, head_dim=8), (idx,), tgt, {"idx": "BT"}, CROSS_ENTROPY, xent, (16, 32), 48),
    }


def thetas(names, matrices):
    rng = random.Random(1)
    choices = [Fraction(-1), Fraction(-1, 2), Fraction(1, 2), Fraction(1)]
    return {
        "uniform+1/2": {n: Fraction(1, 2) for n in names},
        "matrices-1": {n: Fraction(-1) for n in matrices},
        "random": {n: rng.choice(choices) for n in names},
    }


def coefficient_findings(name, base, moved, theta):
    """Mismatches of ``moved`` against ``base`` shifted by the symmetry."""
    d_init, d_lr, d_eps, d_lrwd = SYMMETRY[name]
    out = []
    for p, r0 in base.items():
        r1, t = moved[p], theta.get(p, Fraction(0))
        shift = lambda k: Mono.of(width=k * t) if k * t else ONE  # noqa: E731

        def check(field, got, want):
            if got != want:
                out.append(f"{p}.{field}: got {got}, symmetry says {want} (theta {t}, base {getattr(r0, field, '')})")
        try:
            check("multiplier", r1.multiplier, r0.multiplier + shift(1))
            if (r0.init_std is None) != (r1.init_std is None):
                out.append(f"{p}.init_std: zero-ness changed {r0.init_std} -> {r1.init_std}")
            elif r0.init_std is not None:
                check("init_std", r1.init_std, r0.init_std + shift(d_init))
            if r0.lr is None:
                if r1.lr is not None:
                    out.append(f"{p}.lr: None -> {r1.lr}")
                continue
            check("lr", r1.lr, r0.lr + shift(d_lr))
            if (r0.eps is None) != (r1.eps is None):
                out.append(f"{p}.eps: {r0.eps} -> {r1.eps}")
            elif r0.eps is not None:
                check("eps", r1.eps, r0.eps + shift(1))     # every eps here is added to a degree-1 gradient statistic
            if r0.weight_decay is not None:
                check("lr*wd", r1.lr + r1.weight_decay, r0.lr + r0.weight_decay + shift(d_lrwd))
        except Exception as error:  # an envelope / undetermined cell the Mono arithmetic above cannot shift
            out.append(f"{p}: not compared ({type(error).__name__}: {error}); base lr {r0.lr} eps {r0.eps}, moved lr "
                       f"{r1.lr} eps {r1.eps}")
    return out


def run(traced, derivation, rules, opt, build, inputs, target, loss, width, weight_decay, reference):
    """Outputs at init and after each of STEPS steps of the rules' execution at ``width``."""
    scale = {"width": width}
    torch.manual_seed(0)
    model = build(width).double()
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
    torch.manual_seed(0)
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, base_lr=3e-2, base_eps=1e-6, base_betas=(0.9, 0.99),
                                 base_weight_decay=weight_decay, optimizer=opt, reference={"width": reference})
    optimizer = EngineOptimizer(groups)
    outs = [model(*inputs).detach().clone()]
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss(model(*inputs), target).backward()
        optimizer.step()
        outs.append(model(*inputs).detach().clone())
    return outs


def main(selected):
    results = []
    for model_name, (build, inputs, target, layouts, objective, loss, widths, width) in cases().items():
        if selected and model_name not in selected:
            continue
        traced = trace(build, lambda m: tuple(i.float() if i.is_floating_point() else i for i in inputs),
                       widths=widths, layouts=layouts, objective=objective)
        for opt_name, opt in OPTIMIZERS.items():
            derivation = derive_for(traced.graph, opt)
            base = parameterize(derivation, opt)
            matrices = [n for n, r in derivation.params.items() if len(r.param.shape) >= 2]
            reference = {}
            for theta_name, theta in thetas(list(derivation.params), matrices).items():
                row = {"model": model_name, "optimizer": opt_name, "theta": theta_name}
                try:
                    moved = parameterize(derivation, opt, Moved(theta))
                    row["coefficients"] = coefficient_findings(opt_name, base, moved, theta)
                except Exception as error:
                    row["coefficients"] = [f"parameterize raised {type(error).__name__}: {error}"]
                    moved = None
                for wd in (None, 0.1):
                    key = f"exec_wd={wd}"
                    try:
                        if wd not in reference:
                            reference[wd] = run(traced, derivation, base, opt, build, inputs, target, loss, width, wd, REFERENCE or widths[0])
                        ref = reference[wd]
                        got = run(traced, derivation, moved, opt, build, inputs, target, loss, width, wd, REFERENCE or widths[0])
                        norm = ref[0].norm().item()
                        row[key] = {
                            "init_rel": ((got[0] - ref[0]).norm() / norm).item(),
                            "step_rel": [((a - b).norm() / norm).item() for a, b in zip(got[1:], ref[1:])],
                            "moved_rel": ((ref[-1] - ref[0]).norm() / norm).item(),
                        }
                    except Exception as error:
                        row[key] = {"error": f"{type(error).__name__}: {error}",
                                    "trace": traceback.format_exc().splitlines()[-6:]}
                results.append(row)
                execs = []
                for wd in (None, 0.1):
                    e = row[f"exec_wd={wd}"]
                    execs.append(f"wd={wd}: " + (f"ERROR {e['error'][:160]}" if "error" in e else
                                 f"init {e['init_rel']:.1e} step8 {e['step_rel'][-1]:.1e} max {max(e['step_rel']):.1e} "
                                 f"(moved {e['moved_rel']:.1e})"))
                print(f"{model_name:6s} {opt_name:5s} {theta_name:12s} coeff-mismatches {len(row['coefficients'])} | "
                      + " | ".join(execs), flush=True)
                for line in row["coefficients"][:6]:
                    print("     ", line, flush=True)
    out = Path(__file__).with_name("results.json")
    previous = [r for r in (json.loads(out.read_text()) if out.exists() else []) if selected and r["model"] not in selected]
    out.write_text(json.dumps(previous + results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
