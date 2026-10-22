"""The certified derivations and the CLI of the solver certificates (`tensor_engine.claims.solver_certificates`).

The certificate machinery (capture, certify, verify, the Lean rendering) is general and lives in the package;
which derivations get certified is a choice of reference models (tensor_engine/model_zoo/models.py, tests/test_coherence.py), so it
lives here, outside the engine.

    python tools/solver_certificates.py [--write]
    python -m tensor_engine.claims.solver_certificates [--write]     # the same (the command the files name)

prints (or writes) formal/TensorEngine/Proofs/Solver/<Name>.lean for every derivation in `CERTIFIED`: the LP
certificates, sampled envelope checks and uniqueness data (order independence, trade-offs, face bounds) of each solve.

The derivations: the MLPs under SGD / Adam / Muon, an MLP with a positions axis, the
deep transformer on width and depth (also tied, with nGPT's normalised stream, and with grouped-query attention), a
shallow transformer, and an attention block over a growing sequence; and a pre-norm stack with an imposed alpha < 1, where
the solver enforced the desiderata on depth (`Derivation.enforced`): the certified point is the one `derive` returns,
the maximum over the union the desiderata make.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tensor_engine.claims.solver_certificates import CERT_DIR, capture, certify, render_lean_file  # noqa: E402
from tensor_engine.uniqueness import analyse  # noqa: E402

CERTIFIED = ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam", "TransformerAdam",
             "AttentionScaledAdam", "DeepTiedAdam", "NgptAdam", "DeepGqaAdam", "PrenormTanhHalfSgd",
             "AttentionUnitScoresAdam", "AdapterPinnedAdam", "AdapterPinnedStructuredAdam")


def derivations():
    """Name -> (description, call of derive), on the reference models of tensor_engine/model_zoo/models.py."""
    from tensor_engine import ADAM, MUON, SGD, Assumptions, Mono, derive, derive_for
    from fractions import Fraction
    from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp, prenorm_tanh_stack, transformer
    from tests.test_coherence import mlp_with_positions   # Adam's coherence envelope min(n^-1/2, sqrt(P)/n)
    from tests.test_pretrained_pins import stack
    from tests.tp_models import attention_graph, unit

    return {
        "MlpSgd": ("derive_for(mlp(), SGD)", lambda: derive_for(mlp(), SGD)),
        "MlpAdam": ("derive_for(mlp(), ADAM)", lambda: derive_for(mlp(), ADAM)),
        "MlpMuon": ("derive_for(mlp(), MUON)", lambda: derive_for(mlp(), MUON)),
        "MlpPositionsAdam": ("derive_for(mlp_with_positions(), ADAM) (width x positions coupled)",
                             lambda: derive_for(mlp_with_positions(), ADAM)),
        "DeepTransformerAdam": ("derive_for(deep_transformer(), ADAM, init_independent_of=('depth',))",
                                lambda: derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))),
        "TransformerAdam": ("derive_for(transformer(), ADAM)", lambda: derive_for(transformer(), ADAM)),
        "AttentionScaledAdam": ('derive_for(attention_block("scaled"), ADAM) (width x seq)',
                                lambda: derive_for(attention_block("scaled"), ADAM)),
        "DeepTiedAdam": ("derive_for(deep_transformer(tied=True), ADAM, init_independent_of=('depth',))",
                         lambda: derive_for(deep_transformer(tied=True), ADAM, init_independent_of=("depth",))),
        "NgptAdam": ('derive_for(deep_transformer(stream="normalized"), ADAM, init_independent_of=("depth",))',
                     lambda: derive_for(deep_transformer(stream="normalized"), ADAM, init_independent_of=("depth",))),
        "DeepGqaAdam": ("derive_for(deep_transformer(kv_groups=True), ADAM, init_independent_of=('depth',))",
                        lambda: derive_for(deep_transformer(kv_groups=True), ADAM, init_independent_of=("depth",))),
        # solves the desiderata changed (`Derivation.enforced`): the certified point is the maximum over their union
        "PrenormTanhHalfSgd": ("derive_for(prenorm_tanh_stack(1/2), SGD) (the imposed alpha = 1/2 is lazy under the pure "
                               "order: non-laziness enforced on depth)",
                               lambda: derive_for(prenorm_tanh_stack(Fraction(1, 2)), SGD)),
        # the desiderata cannot all hold (the scores' unit init makes the stream lazy): the enforced search fails
        # and the order's point is kept, so its tree has infeasible leaves
        "AttentionUnitScoresAdam": ('derive_for(unit(lambda: attention_graph(scale_heads=False), "scores")(), ADAM)',
                                    lambda: derive_for(unit(lambda: attention_graph(scale_heads=False), "scores")(),
                                                       ADAM)),
        "AdapterPinnedAdam": ("derive_for(adapter stack with frozen residual multiplier, ADAM, adapter init override)",
                              lambda: derive_for(stack(pin=True), ADAM,
                                                 init={"W_up_A": Mono.of(width="-1/2"),
                                                       "W_down_A": Mono.of(width="-1/2")})),
        "AdapterPinnedStructuredAdam": (
            "derive(adapter stack with frozen residual multiplier, adapter init and structure overrides)",
            lambda: derive(stack(pin=True), Assumptions(structures=(("W_up_A", "flat"),)),
                           init={"W_up_A": Mono.of(width="-1/2"),
                                 "W_down_A": Mono.of(width="-1/2")})),
    }


@lru_cache(maxsize=None)
def certificates(name: str):
    """(description, derivation, calls, certificates) for one certified derivation (computed once, shared)."""
    description, run = derivations()[name]
    result = {}
    calls = capture(lambda: result.setdefault("d", run()))
    certs = [certify(call, f"lp{k}") for k, call in enumerate(calls)]
    return description, result["d"], calls, certs


@lru_cache(maxsize=None)
def analyses(name: str) -> tuple:
    """`uniqueness.analyse` of every solve of one certified derivation (on `certificates(name)`)."""
    _, _, calls, certs = certificates(name)
    return tuple(analyse(call, cert) for call, cert in zip(calls, certs))


@lru_cache(maxsize=None)
def uniqueness(name: str) -> tuple:
    """The uniqueness certificates of one certified derivation (one per solve, from `analyses(name)`)."""
    return tuple(dataclasses.replace(a.certificate, label=f"u{k}") for k, a in enumerate(analyses(name)))


def lean_file(name: str) -> str:
    return render_lean_file(name, *certificates(name), uniqueness=list(uniqueness(name)))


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
