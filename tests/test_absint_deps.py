"""The abstract interpreter's sources (`AbsInt.depsRun`, which `absint_deps_run` ties to the certificates' `deps`), run
through `tools/absint_deps.lean` on every derivation-grid graph. A param-draw kind's parameter (`draws()`) is random at
init when its derived init scale is not None (`ParamScales.sigma` of `derive_for(graph, ADAM)`, the shipped path
`FOp.src` mirrors). Checked:
* exact sources: each tensor's Lean sources equal the graph inputs plus the random-sigma parameters of `draws()`'s
  param kinds among its ancestors (graph reachability, computed here from the edges), so the run neither drops nor
  invents a source;
* containment: they contain the engine's lineage (`provenance.init_provenance`) sources, except a zero-init matrix
  (`InitProvenance.zero`), which the engine names as the source its updates build and which draws nothing at init
  (asserted to fire);
* downstream of a dropout mask (a `noise` draw) the sources are untracked, and upstream they are exact;
* every use `measurable.independent_of_weight` decides (behind `LINEAR_INIT_FORWARD.per_use`) has the hypotheses of
  `AbsInt.linear_init_forward_of_sources` in Lean, every graph input one data source (measurable's `DATA` atom)."""
from pathlib import Path

import pytest

from tensor_engine import ADAM, derive_for, measurable
from tensor_engine.claims.obligations import draws
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.provenance import init_provenance
from tests.derivation_grid import GRAPHS
from tests.lean_runner import failure, requires_lean, run_lean_file

pytestmark = requires_lean

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "absint_deps.lean"
DROPOUT = {"dropout_mlp": M.dropout_mlp, "dropout_stack": lambda: M.dropout_stack(1)}


def _export(name, graph, random, data: str | None = None):
    """The graph's tensors (inputs first, then op outputs) and its ops as the script reads them; ``data``: the one
    source of every input (default: each its own)."""
    tensors = [t for t in graph.tensors.values() if t.producer is None] + [op.output for op in graph.ops]
    index = {t.name: i for i, t in enumerate(tensors)}
    lines = [f"graph\t{name}", *(f"input\t{data or t.name}" for t in tensors if t.producer is None)]
    for op in graph.ops:
        p = op.param
        lines.append("\t".join(["op", op.kind, "_" if p is None else p.name,
                                "0" if p is None or p.name not in random else "1",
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


def _run(data: str | None = None) -> dict:
    """Per graph: (graph, tensors, provenance, random-init parameters, Lean sources per tensor). Every graph is derived
    by `derive_for` under ADAM and the default assumptions (a graph that cannot be derived fails here)."""
    cases, lines = {}, []
    for name, make in {**GRAPHS, **DROPOUT}.items():
        graph = make()
        random = {k for k, r in derive_for(graph, ADAM).params.items() if r.sigma is not None}
        prov = init_provenance(graph)
        tensors, ls = _export(name, graph, random, data)
        cases[name] = (graph, tensors, prov, random)
        lines += ls
    proc = run_lean_file(SCRIPT, "\n".join(lines) + "\n", timeout=600)
    assert proc.returncode == 0, failure(proc)
    out = _parse(proc.stdout)
    assert set(out) == set(cases)
    for name, (_, tensors, _, _) in cases.items():
        assert len(out[name]) == len(tensors), name
    return {name: (graph, tensors, prov, random, out[name]) for name, (graph, tensors, prov, random) in cases.items()}


@pytest.fixture(scope="module")
def runs():
    return _run()


@pytest.fixture(scope="module")
def one_data_source():
    """`_run` with every graph input the one source `measurable.DATA`."""
    return _run(measurable.DATA)


def _expected_sources(graph, random) -> dict[str, set[str]]:
    """Per tensor, the graph inputs and the random-init parameters of param-draw kinds among its ancestors (itself
    included), by reachability over the graph's edges."""
    param_kinds = {kind for kind, d in draws().items() if d == "param"}
    out = {t.name: {t.name} for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        own = {op.param.name} if op.kind in param_kinds and op.param is not None and op.param.name in random else set()
        out[op.output.name] = own.union(*(out[t.name] for t in op.inputs))
    return out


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
    graph, tensors, prov, random, lean = runs[name]
    assert not _noisy(graph)
    expected = _expected_sources(graph, random)
    for t, sources in zip(tensors, lean):
        assert sources == expected[t.name], (t.name, sources, expected[t.name])
        missing = set(prov.lineage[t.name]) - sources
        assert missing <= prov.zero, (t.name, sorted(missing))


def test_zero_init_exception_is_exercised(runs):
    """The exception is not vacuous: a zero-init writer's name reaches tensors whose Lean sources omit it."""
    hit = {name for name, (_, tensors, prov, _, lean) in runs.items() if name in GRAPHS
           for t, sources in zip(tensors, lean) if set(prov.lineage[t.name]) - sources}
    assert hit


@pytest.mark.parametrize("name", sorted(DROPOUT))
def test_sources_untracked_downstream_of_dropout(runs, name):
    """A dropout mask is refused (`drawOf`: `noise`): its output and everything downstream is untracked; upstream every
    tensor's sources are exact and contain its lineage."""
    graph, tensors, prov, random, lean = runs[name]
    noisy = _noisy(graph)
    assert noisy
    expected = _expected_sources(graph, random)
    for t, sources in zip(tensors, lean):
        if t.name in noisy:
            assert sources is None, t.name
        else:
            assert sources == expected[t.name], t.name
            assert set(prov.lineage[t.name]) - sources <= prov.zero, t.name


def _decided(graph) -> list:
    """The uses whose weight `measurable.independent_of_weight` decides a draw its input does not depend on."""
    facts = measurable.analyse(graph)
    return [op for op in graph.ops if measurable.independent_of_weight in of(op).certificates(op).values()
            and measurable.independent_of_weight(facts, op)]


@pytest.mark.parametrize("name", sorted({**GRAPHS, **DROPOUT}))
def test_lean_confirms_each_use_decided_independent_of_its_weight(one_data_source, name):
    """At each decided use Lean marks the weight a random draw and leaves it out of the input's sources (the hypotheses
    `SrcRows` and `p ∉ D` of `AbsInt.linear_init_forward_of_sources`), except where the input is downstream of a
    dropout mask, whose sources Lean does not track (`drawOf`: `noise`): there measurable alone decides."""
    graph, tensors, _, random, lean = one_data_source[name]
    sources = {t.name: found for t, found in zip(tensors, lean)}
    noisy, decided = _noisy(graph), _decided(graph)
    assert decided
    for op in decided:
        x = op.inputs[0].name
        if sources[x] is None:
            assert x in noisy, (op.output.name, x)
        else:
            assert op.param.name in random and op.param.name not in sources[x], (op.output.name, sources[x])


def test_lean_leaves_decided_uses_downstream_of_dropout_unconfirmed(one_data_source):
    """The dropout exception above is exercised: measurable decides uses Lean leaves untracked."""
    assert any(sources is None and t.name in {op.inputs[0].name for op in _decided(graph)}
               for graph, tensors, _, _, lean in (one_data_source[name] for name in DROPOUT)
               for t, sources in zip(tensors, lean))
