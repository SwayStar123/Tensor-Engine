"""The certified derivations and the CLI of the coefficient certificates (`tensor_engine.claims.coefficient_certificates`).

The certificate machinery (readings, targets, the interval checker, the Lean rendering, the report) is general and
lives in the package; which derivations get certified is a choice of reference models (tests/models.py and the
solver certificates' derivations, tools/solver_certificates.py), so it lives here, outside the engine.

    python tools/coefficient_certificates.py [--write] [--report] [--tightness]
    python -m tensor_engine.claims.coefficient_certificates [--write] [--report]   # the same (the command the files name)

prints (or writes) formal/TensorEngine/Proofs/Coefficients/<Name>.lean for every derivation in `CERTIFIED`; --report
prints the per-target report; --tightness compares every certified lower end with the smallest value the same
expression takes at sampled points of its box (the box corners where there are few constants, log-uniform points).
"""
from __future__ import annotations

import argparse
import itertools
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tensor_engine.claims.coefficient_certificates import (  # noqa: E402
    CERT_DIR, certify_derivation, format_report, render_lean_file)

CERTIFIED = ("MlpSgd", "MlpAdam", "MlpMuon", "DeepTransformerAdam", "MlpTanhAdam", "MlpSiluSgd", "MlpSigmoidMuon",
             "MlpGeluAdam")
# MLPs with a bounded activation (Gaussian-moment atoms), not among the solver certificates' derivations
ACTIVATION_MLPS = {"MlpTanhAdam": "tanh", "MlpSiluSgd": "silu", "MlpSigmoidMuon": "sigmoid", "MlpGeluAdam": "gelu"}


def optimizers():
    """The optimizer descriptor of each certified derivation. Muon is the rank-one one (`Orthogonal(rank="one")`):
    the certificates' configuration is one sample and one position, a rank-one gradient (finding R1: full-rank Muon's
    entry scale is not attained there, its action is; the lr is the same)."""
    from tensor_engine import ADAM, SGD
    from tensor_engine.calculus import Chain, Orthogonal
    muon = Chain(Orthogonal(rank="one"), "muon")
    return {"MlpSgd": SGD, "MlpAdam": ADAM, "MlpMuon": muon, "DeepTransformerAdam": ADAM, "MlpTanhAdam": ADAM,
            "MlpSiluSgd": SGD, "MlpSigmoidMuon": muon, "MlpGeluAdam": ADAM}


# boxes narrower than the default, where the derivation needs it: the readout through a non-monotone activation bounds the
# shifted layer's change by its first-order term minus a Taylor remainder, which is positive only for a small step
# (silu / gelu: base lr <= 1/4; the default box goes to 10)
BOX_OVERRIDES = {"MlpSiluSgd": {"eta": (Fraction(1, 10 ** 4), Fraction(1, 4))},
                 "MlpGeluAdam": {"eta": (Fraction(1, 10 ** 4), Fraction(1, 4))}}


def certify(name: str, run=None, optimizer=None):
    """(description, derivation, targets, certificate) for one derivation. ``run`` / ``optimizer`` default to the
    solver certificates' derivation of that name (`tools.solver_certificates.derivations`), re-derived with this
    module's optimizer descriptor where it differs (Muon: rank one)."""
    from tensor_engine.solve import derive_for
    from tools.solver_certificates import derivations
    description = name
    optimizer = optimizer or optimizers()[name]
    if run is None and name in ACTIVATION_MLPS:
        from tests.models import mlp
        graph = mlp(act=ACTIVATION_MLPS[name])
        description = f"derive_for(mlp(act={ACTIVATION_MLPS[name]!r}), {optimizer.name}" + (
            ", rank one)" if optimizer.name == "muon" else ")")
        run = lambda: derive_for(graph, optimizer)    # noqa: E731
    if run is None:
        description, run = derivations()[name]
        if name == "MlpMuon":
            graph = run().graph
            description = "derive_for(mlp(), Chain(Orthogonal(rank='one'), 'muon'))"
            run = lambda: derive_for(graph, optimizer)    # noqa: E731
    return (description, *certify_derivation(run, optimizer, BOX_OVERRIDES.get(name)))


def lean_file(name: str) -> str:
    description, _, tgts, cert = certify(name)
    return render_lean_file(name, description, tgts, cert)


def files() -> dict[Path, str]:
    return {CERT_DIR / f"{name}.lean": lean_file(name) for name in CERTIFIED}


def sampled_minimum(expr, names, box, samples: int = 200, seed: int = 0) -> float:
    """The smallest float value of ``expr`` over the box's corners (all of them for up to 8 constants, else 256 random
    ones) and ``samples`` random points (log-uniform for a constant spanning a decade). An upper bound of the true
    minimum, so lower / sampled <= 1 is exact and the certified lower end is tight when it is close to 1."""
    from tensor_engine.claims.coefficient_certificates import value
    rng = random.Random(seed)
    ends = [(float(box[n][0]), float(box[n][1])) for n in names]
    points = []
    if len(names) <= 8:
        points += [dict(zip(names, corner)) for corner in itertools.product(*ends)]
    else:
        points += [dict(zip(names, (rng.choice(e) for e in ends))) for _ in range(256)]
    for _ in range(samples):
        point = {}
        for n, (lo, hi) in zip(names, ends):
            if lo > 0 and hi / lo > 10:
                point[n] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                point[n] = rng.uniform(lo, hi)
        points.append(point)
    return min(value(expr, p) for p in points)


def tightness(name: str, samples: int = 200):
    """[(label, certified lower end, sampled minimum, sampled minimum / lower end)] for the coefficients of one certificate
    (>= 1 up to sampling: how much the interval arithmetic gave away; 1 is tight)."""
    _, _, _, cert = certify(name)
    rows = []
    for label, expr, bound in cert.coefs:
        low = float(bound[0])
        sampled = sampled_minimum(expr, cert.names, cert.box, samples)
        rows.append((label, low, sampled, sampled / low if low > 0 else math.inf))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the certificate files that changed")
    ap.add_argument("--report", action="store_true", help="print the per-target report")
    ap.add_argument("--tightness", action="store_true",
                    help="certified lower end against the sampled minimum over the box, per coefficient")
    args = ap.parse_args()
    if args.tightness:
        for name in CERTIFIED:
            print(f"== {name}")
            for label, low, sampled, ratio in tightness(name):
                print(f"  {label[:72]:72s} lower {low:.3g}  sampled min {sampled:.3g}  ratio {ratio:.3g}")
        return
    if args.report:
        for name in CERTIFIED:
            _, _, tgts, cert = certify(name)
            print(format_report(name, tgts, cert))
        return
    for path, text in files().items():
        if not args.write:
            print(f"-- {path}\n{text}")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
