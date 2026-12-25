"""F200-X02 extras: (a) the reference-anchor effect, (c) a tied-weight GPT."""
import sys
from fractions import Fraction

import torch

import abc_symmetry as A
from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.model_zoo.torch_models import GPT


def compare(tag, traced, opt, build, inputs, target, loss, width, wd, reference, theta_of):
    derivation = derive_for(traced.graph, opt)
    base = parameterize(derivation, opt)
    theta = theta_of(derivation)
    moved = parameterize(derivation, opt, A.Moved(theta))
    for p in base:
        if base[p].lr is not None and theta.get(p):
            print(f"  {p}: theta {theta[p]} lr {base[p].lr} -> {moved[p].lr}; wd {base[p].weight_decay} -> "
                  f"{moved[p].weight_decay}; coupled_l2 {moved[p].gradient_coupled_l2}")
            break
    ref = A.run(traced, derivation, base, opt, build, inputs, target, loss, width, wd, reference)
    got = A.run(traced, derivation, moved, opt, build, inputs, target, loss, width, wd, reference)
    norm = ref[0].norm()
    print(f"{tag}: init {((got[0] - ref[0]).norm() / norm).item():.1e} step8 "
          f"{((got[-1] - ref[-1]).norm() / norm).item():.1e} (moved {((ref[-1] - ref[0]).norm() / norm).item():.1e})",
          flush=True)


half = lambda d: {n: Fraction(1, 2) for n in d.params}  # noqa: E731
build, inputs, target, layouts, objective, loss, widths, width = A.cases()["mlp"]
traced = trace(build, lambda m: tuple(i.float() for i in inputs), widths=widths, layouts=layouts, objective=objective)
which = sys.argv[1:] or ["a", "c"]
if "a" in which:
    for reference in (8, 16):
        compare(f"(a) mlp adam reference={reference} (trace base 8)", traced, ADAM, build, inputs, target, loss, width,
                None, reference, half)
if "c" in which:
    build, inputs, target, layouts, objective, loss, widths, width = A.cases()["gpt"]
    tied = lambda w: GPT(w, head_dim=8, tied=True)  # noqa: E731
    traced = trace(tied, lambda m: inputs, widths=widths, layouts=layouts, objective=objective)
    for name, opt in A.OPTIMIZERS.items():
        compare(f"(c) tied gpt {name}", traced, opt, tied, inputs, target, loss, width, 0.1, widths[0], half)
