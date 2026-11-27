"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`): its own file, apart from
`tests/test_conformance_coverage.py`'s small models (`--dist loadfile` runs a file on one worker)."""
from fractions import Fraction
from functools import cache

import torch

from tensor_engine import ADAM, derive_for, finite_width, parameterize
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import declared
from tensor_engine.frontend import trace
from tensor_engine.validate import module_conformance
from tensor_engine.verification import Outcome
from tests.known_misses import listed

DEPTH = {"depth": (2, 4, 8)}     # the stacks held at 2 blocks while width is measured
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")


@cache
def _replica():
    from experiments.models.frontier import REPLICAS
    replica = REPLICAS["deepseek_v41"]
    example = lambda model: (torch.randint(0, 256, (2, replica.seq)),)  # noqa: E731
    traced = trace(replica.build, example, None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    return replica, example, traced, derivation, parameterize(derivation, ADAM)


def test_the_replica_fails_along_width_only_its_listed_cells():
    """The DeepSeek-V4.1 replica's coverage along width at 8 seeds: the failed cells are the listed misses (the seven
    mHC alpha lrs and the decoder router's), no other; each routed expert's down-projection lr, whose envelope's
    branches move apart along width (the coherent and incoherent sign-update branches), is undetermined, naming its
    open branch constants."""
    replica, example, traced, derivation, rules = _replica()
    result = module_conformance(replica.build, example, traced, derivation, rules, ADAM, ratios=DEPTH, seeds=8,
                                allow_unobservable=True, axes=("width",))
    cells = coverage(derivation, rules, result, ("width",))
    for name in W_DOWN:
        cell = cells[name]["lr"]["width"]
        assert cell.status is Outcome.UNDETERMINED and any(f"{name}'s lr is open" in c for c in cell.checks), cell
    assert {(name, coefficient) for name, by_coefficient in cells.items() for coefficient, by_axis in
            by_coefficient.items() if by_axis["width"].status is Outcome.FAILED} == \
        set(listed("deepseek_v41 replica width coverage"))


def test_a_declared_p_eff_decides_the_routed_down_projections_lr_branch():
    """Undeclared, each routed down-projection's lr envelope is open along width, naming the P_eff declaration that
    places its sign-coherence crossover; at a declared P_eff (`finite_width.declare`) both width builds sit on the side
    `finite_width.report` reads, and that side's branch is the one executed (`finite_width.branch`)."""
    _, _, _, derivation, rules = _replica()
    positions = declared(16.0, "a test's declared P_eff")
    sides = {r.param: {w.side for w in r.widths}
             for r in finite_width.report(derivation, ADAM, positions, "width", (1, 2), damping=0.0)}
    declared_d = finite_width.declare(derivation, ADAM, positions, damping=0.0)
    ratios = {"width": 2, "depth": 2, "experts": 1, "granularity": 1}     # the measured build over the traced base
    for name in W_DOWN:
        what, lr = f"{name}.lr", rules[name].lr
        chosen, why = finite_width.branch(derivation, name, lr, ratios, "width", what)
        assert chosen is None and "declare P_eff (finite_width.declare)" in why
        (side,) = sides[name]
        chosen, why = finite_width.branch(declared_d, name, lr, ratios, "width", what)
        ray = {"width": Fraction(1 if side == finite_width.AFTER else -1)}
        assert chosen.at(ray) == lr.at(ray) and f"sit {side}" in why and "declared positions law" in why
