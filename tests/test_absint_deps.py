"""The abstract interpreter's sources (`AbsInt.depsRun`, which `absint_deps_run` ties to the certificates' `deps`) against
the engine's lineage (`provenance.init_provenance`): on every derivation-grid graph, the shipped Lean run (through
`tools/absint_deps.lean`) contains each tensor's lineage sources, so Lean independence never contradicts the engine's
correlation record; downstream of a dropout mask the sources are untracked."""
from pathlib import Path

import pytest

from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.provenance import init_provenance
from tests.derivation_grid import GRAPHS
from tests.lean_runner import failure, requires_lean, run_lean_file

pytestmark = requires_lean

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "absint_deps.lean"
DROPOUT = {"dropout_mlp": M.dropout_mlp, "dropout_stack": lambda: M.dropout_stack(1)}


def _export(name, graph, prov):
    """The graph's tensors (inputs first, then op outputs) and its ops as the script reads them."""
    tensors = [t for t in graph.tensors.values() if t.producer is None] + [op.output for op in graph.ops]
    index = {t.name: i for i, t in enumerate(tensors)}
    lines = [f"graph\t{name}", *(f"input\t{t.name}" for t in tensors if t.producer is None)]
    for op in graph.ops:
        p = op.param
        lines.append("\t".join(["op", op.kind, "_" if p is None else p.name,
                                "0" if p is None or p.name in prov.zero else "1",
                                ",".join(str(index[t.name]) for t in op.inputs) or "-"]))
    return tensors, [*lines, "end"]


def _parse(stdout):
    runs, current = {}, None
    for line in stdout.splitlines():
        head, *rest = line.split("\t")
        if head == "graph":
            current = runs[rest[0]] = []
        else:
            assert head in ("sources", "untracked"), line
            current.append(set(rest) if head == "sources" else None)
    return runs


@pytest.fixture(scope="module")
def runs():
    """Per graph: (tensors, provenance, Lean sources per tensor)."""
    cases, lines = {}, []
    for name, make in {**GRAPHS, **DROPOUT}.items():
        graph = make()
        prov = init_provenance(graph)
        tensors, ls = _export(name, graph, prov)
        cases[name] = (graph, tensors, prov)
        lines += ls
    proc = run_lean_file(SCRIPT, "\n".join(lines) + "\n", timeout=600)
    assert proc.returncode == 0, failure(proc)
    out = _parse(proc.stdout)
    assert set(out) == set(cases)
    for name, (_, tensors, _) in cases.items():
        assert len(out[name]) == len(tensors), name
    return {name: (graph, tensors, prov, out[name]) for name, (graph, tensors, prov) in cases.items()}


def _noisy(graph) -> set[str]:
    """Tensors at or downstream of an op with a non-parameter draw (`Primitive.noise_channel`: a dropout mask)."""
    out = set()
    for op in graph.ops:
        if of(op).noise_channel(op) is not None or any(t.name in out for t in op.inputs):
            out.add(op.output.name)
    return out


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_lean_sources_contain_lineage(runs, name):
    """Every tensor's Lean sources are tracked and contain its lineage sources. The one exception: a zero-init matrix
    (`InitProvenance.zero`), which the engine names as the source its updates build (a correlation from step one on);
    at init it draws nothing (zero, `FOp.src = some []`), so the Lean sources rightly omit it."""
    graph, tensors, prov, lean = runs[name]
    assert not _noisy(graph)
    for t, sources in zip(tensors, lean):
        assert sources is not None, t.name
        missing = set(prov.lineage[t.name]) - sources
        assert missing <= prov.zero, (t.name, sorted(missing))


def test_zero_init_exception_is_exercised(runs):
    """The exception is not vacuous: a zero-init writer's name reaches tensors whose Lean sources omit it."""
    hit = {name for name, (_, tensors, prov, lean) in runs.items() if name in GRAPHS
           for t, sources in zip(tensors, lean) if set(prov.lineage[t.name]) - sources}
    assert hit


@pytest.mark.parametrize("name", sorted(DROPOUT))
def test_sources_untracked_downstream_of_dropout(runs, name):
    """A dropout mask is refused (`drawOf`: `noise`): its output and everything downstream is untracked; upstream every
    tensor is tracked and contains its lineage."""
    graph, tensors, prov, lean = runs[name]
    noisy = _noisy(graph)
    assert noisy
    for t, sources in zip(tensors, lean):
        if t.name in noisy:
            assert sources is None, t.name
        else:
            assert sources is not None and set(prov.lineage[t.name]) - sources <= prov.zero, t.name
