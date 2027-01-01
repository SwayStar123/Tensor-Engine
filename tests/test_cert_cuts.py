"""The core's cuts (`Cert.decideCuts`: split reads, copy cuts of the inputs' and the parameter's own gradients) refuse
at least where the Python deciders they replaced did (`solve.reads_own_row`, `solve._mean_parts`,
`solve.copy_cut_sites`), op by op, over the derivation grid's graphs, the model zoo and the dense Llama proxy."""
import pytest

from tensor_engine import ADAM, certificate, core, derive_for, rule_memo, solve
from tensor_engine.rulecheck_fields import untoken
from tests.derivation_grid import GRAPHS
from tools.derivation_certificate import ZOO, inputs

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


def _emitted(name: str):
    """``name``'s certificates without step or trainer lines: the cuts read only its op and dim lines."""
    if name in GRAPHS:
        graph = GRAPHS[name]()
    else:
        base, trainer = inputs(name)
        graph = base.graph if trainer is None else trainer.traced.graph
    return certificate.emit(lambda: derive_for(graph, ADAM))


@needs_core
@pytest.mark.parametrize("name", [*GRAPHS, *ZOO, "llama-dense"])
def test_the_cores_cuts_cover_pythons(name):
    d, emitted = _emitted(name)
    graph, a = d.graph, d.assumptions
    with rule_memo.scope():
        inputs_cut, own_cut = solve.copy_cut_sites(graph, a)
        python = {op.output.name: (solve.reads_own_row(op, a) or solve._mean_parts(graph, op, a) is not None,
                                   op.output.name in inputs_cut, op.output.name in own_cut) for op in graph.ops}
    for e in emitted:
        cuts = {untoken(out): tuple(b == "1" for b in bits)
                for out, bits in (row.split(" ") for row in core.ask("cuts\n" + e.text).splitlines())}
        missed = {out: (py, cuts[out]) for out, py in python.items()
                  if any(p and not c for p, c in zip(py, cuts[out]))}
        assert not missed, f"(split, csum, osum) Python's vs the core's: {missed}"
