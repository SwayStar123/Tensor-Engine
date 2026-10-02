"""The certified derivations and the CLI of the solver certificates (`tensor_engine.claims.solver_certificates`).

The certificate machinery (capture, certify, verify, the Lean rendering) is general and lives in the package;
which derivations get certified is a choice of reference models (tests/models.py, tests/test_coherence.py), so it
lives here, outside the engine.

    python tools/solver_certificates.py [--write]
    python -m tensor_engine.claims.solver_certificates [--write]     # the same (the command the files name)

prints (or writes) formal/TensorEngine/Proofs/Solver/<Name>.lean for every derivation in `CERTIFIED`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tensor_engine.claims.solver_certificates import (  # noqa: E402
    CERT_DIR, capture, certify, render_lean_file)

CERTIFIED = ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam")


def derivations():
    """Name -> (description, call of derive), on the reference models of tests/models.py."""
    from tensor_engine import ADAM, MUON, SGD, derive_for
    from tests.models import deep_transformer, mlp
    from tests.test_coherence import mlp_with_positions   # Adam's coherence envelope min(n^-1/2, sqrt(P)/n)

    return {
        "MlpSgd": ("derive_for(mlp(), SGD)", lambda: derive_for(mlp(), SGD)),
        "MlpAdam": ("derive_for(mlp(), ADAM)", lambda: derive_for(mlp(), ADAM)),
        "MlpMuon": ("derive_for(mlp(), MUON)", lambda: derive_for(mlp(), MUON)),
        "MlpPositionsAdam": ("derive_for(mlp_with_positions(), ADAM) (width x positions coupled)",
                             lambda: derive_for(mlp_with_positions(), ADAM)),
        "DeepTransformerAdam": ("derive_for(deep_transformer(), ADAM, init_independent_of=('depth',))",
                                lambda: derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))),
    }


def certificates(name: str):
    """(description, derivation, calls, certificates) for one certified derivation."""
    description, run = derivations()[name]
    result = {}
    calls = capture(lambda: result.setdefault("d", run()))
    certs = [certify(call, f"lp{k}") for k, call in enumerate(calls)]
    return description, result["d"], calls, certs


def lean_file(name: str) -> str:
    return render_lean_file(name, *certificates(name))


def files() -> dict[Path, str]:
    return {CERT_DIR / f"{name}.lean": lean_file(name) for name in CERTIFIED}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the certificate files that changed")
    args = ap.parse_args()
    for path, text in files().items():
        if not args.write:
            print(f"-- {path}\n{text}")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
