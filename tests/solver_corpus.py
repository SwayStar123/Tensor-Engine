"""The solver-certificate corpus: the derivations whose solver data the verified core's `solver` request checks
(`tensor_engine.claims.solver_certificates`), on the reference models of tensor_engine/model_zoo/models.py and tests/.

The derivations: the MLPs under SGD / Adam / Muon, an MLP with a positions axis, the deep transformer on width and depth
(also tied, with nGPT's normalised stream, and with grouped-query attention), a shallow transformer, and an attention
block over a growing sequence; and a pre-norm stack with an imposed alpha < 1, where the solver enforced the
desiderata on depth (`desiderata.enforce`): the certified point is the one `derive` returns, the maximum over the
union the desiderata make.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction
from functools import lru_cache

from tensor_engine import core, solve
from tensor_engine.claims.solver_certificates import _solve_lines, capture, certify, solver_request
from tensor_engine.uniqueness import analyse

CERTIFIED = ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam", "TransformerAdam",
             "AttentionScaledAdam", "DeepTiedAdam", "NgptAdam", "DeepGqaAdam", "PrenormTanhHalfSgd",
             "AttentionUnitScoresAdam", "AdapterPinnedAdam")


def derivations():
    """Name -> (description, call of derive), on the reference models of tensor_engine/model_zoo/models.py."""
    from tensor_engine import ADAM, MUON, SGD, Mono, derive_for
    from tensor_engine.model_zoo.models import (attention_block, deep_transformer, mlp, mlp_with_positions,
                                                prenorm_tanh_stack, transformer)
    from tests.test_pretrained_pins import stack
    from tests.tp_models import attention_graph, unit

    adapter_init = {"W_up_A": Mono.of(width="-1/2"), "W_down_A": Mono.of(width="-1/2")}

    def adapter_pinned():
        return derive_for(stack(pin=True), ADAM, init=adapter_init)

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
        # solves over the desiderata (`desiderata.enforce`): the certified point is the maximum over their union
        "PrenormTanhHalfSgd": ("derive_for(prenorm_tanh_stack(1/2), SGD) (the imposed alpha = 1/2 is lazy under the "
                               "pure order: non-laziness enforced on depth)",
                               lambda: derive_for(prenorm_tanh_stack(Fraction(1, 2)), SGD)),
        # the desiderata cannot all hold (the scores' unit init makes the stream lazy): the enforced search fails
        # and the order's point is kept, so its tree has infeasible leaves
        "AttentionUnitScoresAdam": ('derive_for(unit(lambda: attention_graph(scale_heads=False), "scores")(), ADAM)',
                                    lambda: derive_for(unit(lambda: attention_graph(scale_heads=False), "scores")(),
                                                       ADAM)),
        "AdapterPinnedAdam": ("derive_for(adapter stack with frozen residual multiplier, ADAM, adapter init override)",
                              adapter_pinned),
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


def verdict(name: str) -> str:
    """The verified core's reply to one certified derivation's solver data."""
    _, derivation, calls, _ = certificates(name)
    return core.request(solver_request(derivation, calls, list(uniqueness(name))))


NEGATIVE_DELTA = Fraction(1, 4)


def perturbed(cert, delta: Fraction):
    """Negative control: ``cert`` with its last maximised variable moved by ``delta`` in x*. Raised, x* violates
    a row (else the original was not maximal); lowered, the step's dual bound exceeds it."""
    point = list(cert.point)
    point[cert.order[-1]] += delta
    return dataclasses.replace(cert, point=point)


def certified_values(call, cert) -> dict:
    """The certified optimum of every maximised or pinned variable (to compare with the engine's)."""
    return {call.variables[i]: cert.point[i] for i in cert.pins + cert.order}


def solve_verdict(analysis) -> str:
    """The verified core's reply to one analysed solve (certificate, uniqueness data and pruning trace alone)."""
    call = analysis.call
    if call.pruning is None:      # a synthetic LP: the trace the engine would log for its desiderata
        call = dataclasses.replace(call, pruning=solve._pruned(list(call.desiderata)))
    return core.request("solver\n" + "\n".join(_solve_lines(call, analysis.certificate)))
