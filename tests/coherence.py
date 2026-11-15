"""`Assumptions.init_coherent` entries for tests."""
from tensor_engine.provenance import init_coherence


def coherent(graph, *names: str) -> tuple:
    """Entries reading each named contraction coherent along every growing dim it sums over (its
    `provenance.Contraction.over`)."""
    over = {c.op: c.over for c in init_coherence(graph)}
    return tuple((graph.tensors[name], tuple(d.name for d in over[name])) for name in names)
