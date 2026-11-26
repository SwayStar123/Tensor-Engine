"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`): its own file, apart from
`tests/test_conformance_coverage.py`'s small models (`--dist loadfile` runs a file on one worker)."""
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.coverage import coverage
from tensor_engine.frontend import trace
from tensor_engine.validate import module_conformance
from tensor_engine.verification import Outcome
from tests.known_misses import listed

DEPTH = {"depth": (2, 4, 8)}     # the stacks held at 2 blocks while width is measured


def test_the_replica_fails_along_width_only_its_listed_cells():
    """The DeepSeek-V4.1 replica's coverage along width at 8 seeds: the failed cells are the listed misses (the seven
    mHC alpha lrs and the decoder router's), no other; each routed expert's down-projection lr, whose envelope's
    branches move apart along width (the coherent and incoherent sign-update branches), is undetermined, naming its
    open branch constants."""
    from experiments.models.frontier import REPLICAS
    replica = REPLICAS["deepseek_v41"]
    example = lambda model: (torch.randint(0, 256, (2, replica.seq)),)  # noqa: E731
    traced = trace(replica.build, example, None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    result = module_conformance(replica.build, example, traced, derivation, rules, ADAM, ratios=DEPTH, seeds=8,
                                allow_unobservable=True, axes=("width",))
    cells = coverage(derivation, rules, result, ("width",))
    for name in ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down"):
        cell = cells[name]["lr"]["width"]
        assert cell.status is Outcome.UNDETERMINED and any(f"{name}'s lr is open" in c for c in cell.checks), cell
    assert {(name, coefficient) for name, by_coefficient in cells.items() for coefficient, by_axis in
            by_coefficient.items() if by_axis["width"].status is Outcome.FAILED} == \
        set(listed("deepseek_v41 replica width coverage"))

