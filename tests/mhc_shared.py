"""mHC's mixing-only parameters, generated from the graph (shared by the mHC tests)."""
from tensor_engine.solve import upstream_params


def mixing_only_params(graph):
    """Per hyper_residual op in graph order, the parameters upstream of its Sinkhorn's logits and of none of its
    stream, write or branch inputs (sorted); ops without any are left out."""
    found = []
    for op in (op for op in graph.ops if op.kind == "hyper_residual"):
        stream, mixing, write, branch = op.inputs
        params = upstream_params(list(mixing.producer.inputs)) - upstream_params([stream, write, branch])
        if params:
            found.append(tuple(sorted(params)))
    return found
