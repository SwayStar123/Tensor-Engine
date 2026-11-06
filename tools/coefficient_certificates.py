"""Reference derivations and CLI for coefficient certificates. --report lists targets; --tightness compares bounds
with sampled minima."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import math
import random
import sys
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from tensor_engine.calculus import Optimizer
    from tensor_engine.parameterization import Gauge
    from tensor_engine.solve import Derivation
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tensor_engine.claims.coefficient_certificates import (  # noqa: E402
    CERT_DIR, certify_derivation, format_report, render_lean_file)

@dataclass(frozen=True)
class CertificateDerivation:
    """All inputs needed to certify one derivation; names only label generated files."""
    name: str
    description: str
    run: Callable[[], Derivation]
    optimizer: Optimizer
    gauge: Gauge
    eta_range: tuple[Fraction, Fraction] = (Fraction(1, 10 ** 4), Fraction(10))


def derivations() -> tuple[CertificateDerivation, ...]:
    """The shipped reference derivations, expressed as data for the general certificate entry point."""
    from tensor_engine import ADAM, SGD, MultiplierFree, derive_for
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.model_zoo.models import deep_transformer, mlp

    gauge = MultiplierFree()
    muon = Chain(Orthogonal(rank="one"), "muon")
    def case(name, description, graph, optimizer, eta_range=(Fraction(1, 10 ** 4), Fraction(10)), **derive_args):
        return CertificateDerivation(
            name, description, lambda: derive_for(graph, optimizer, **derive_args), optimizer, gauge, eta_range)

    wide_eta = (Fraction(1, 10 ** 4), Fraction(10))
    return (
        case("MlpSgd", "derive_for(mlp(), SGD)", mlp(), SGD, eta_range=wide_eta),
        case("MlpAdam", "derive_for(mlp(), ADAM)", mlp(), ADAM, eta_range=wide_eta),
        case("MlpMuon", "derive_for(mlp(), Chain(Orthogonal(rank='one'), 'muon'))", mlp(), muon, eta_range=wide_eta),
        case("DeepTransformerAdam", "derive_for(deep_transformer(), ADAM, init_independent_of=('depth',))",
             deep_transformer(), ADAM, init_independent_of=("depth",), eta_range=wide_eta),
        case("DeepTransformerSgd", "derive_for(deep_transformer(), SGD, init_independent_of=('depth',))",
             deep_transformer(), SGD, init_independent_of=("depth",), eta_range=wide_eta),
        case("MlpTanhAdam", "derive_for(mlp(act='tanh'), adam)", mlp(act="tanh"), ADAM, eta_range=wide_eta),
        case("MlpSiluSgd", "derive_for(mlp(act='silu'), sgd)", mlp(act="silu"), SGD),
        case("MlpSigmoidMuon", "derive_for(mlp(act='sigmoid'), muon, rank one)", mlp(act="sigmoid"), muon, eta_range=wide_eta),
        case("MlpGeluAdam", "derive_for(mlp(act='gelu'), adam)", mlp(act="gelu"), ADAM,
             eta_range=(Fraction(1, 10 ** 4), Fraction(1, 4))),
    )


SHIPPED = {d.name: d for d in derivations()}
CERTIFIED = tuple(SHIPPED)


def optimizers():
    """Optimizer descriptors of the shipped data set (kept for validation helpers)."""
    return {name: d.optimizer for name, d in SHIPPED.items()}


def certify(spec: CertificateDerivation):
    """Return the rendered inputs and certificate for any fully specified derivation."""
    return (spec.description,
            *certify_derivation(spec.run, spec.optimizer, spec.gauge, spec.eta_range))


def lean_file(name: str) -> str:
    description, _, tgts, cert = certify(SHIPPED[name])
    return render_lean_file(name, description, tgts, cert)


def files() -> dict[Path, str]:
    return {CERT_DIR / f"{name}.lean": lean_file(name) for name in CERTIFIED}


def sampled_minimum(expr, names, box, samples: int = 200, seed: int = 0) -> float:
    """The smallest float value of ``expr`` over the box's corners (all of them for up to 8 constants, else 256 random
    ones) and ``samples`` random points (log-uniform for a constant spanning a decade), then refined by moving one
    constant at a time to a box end while that lowers it (a random corner rarely hits the minimum of many constants).
    An upper bound of the true minimum, so lower / sampled <= 1 is exact and the certified lower end is tight when it
    is close to 1."""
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
    best = min(points, key=lambda p: value(expr, p))
    low = value(expr, best)
    moves = [(n, end) for n, pair in zip(names, ends) for end in pair]
    while True:
        candidates = [{**best, n: end} for n, end in moves]
        found = min(((value(expr, p), i) for i, p in enumerate(candidates)), default=(low, None))
        if found[0] >= low:
            return low
        low, best = found[0], candidates[found[1]]


def tightness(name: str, samples: int = 200):
    """[(label, certified lower end, sampled minimum, sampled minimum / lower end)] for the coefficients of one certificate
    (>= 1 up to sampling: how much the interval arithmetic gave away; 1 is tight)."""
    _, _, _, cert = certify(SHIPPED[name])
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
            _, _, tgts, cert = certify(SHIPPED[name])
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
