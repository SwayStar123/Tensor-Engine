"""Explicit broadcast-mean assumptions for unrelated derivation regression tests."""
from dataclasses import replace

from tensor_engine import Assumptions, derive_for as _derive_for
from tensor_engine.assumptions import BroadcastMean
from tensor_engine.provenance import broadcast_parameter_means


def square_root_broadcast_means(graph):
    inferred = dict(broadcast_parameter_means(graph))
    return Assumptions(broadcast_means=tuple(
        (op.output.name, BroadcastMean(None) if inferred[op.output.name].statistic is None else
         BroadcastMean(-(op.output.size - op.param.fan_out) / 2, inferred[op.output.name].statistic))
        for op in graph.ops if op.output.name in inferred))


def derive_for(graph, optimizer, assumptions=Assumptions(), *args, **kwargs):
    """Derive while explicitly retaining the former square-root mean premise."""
    means = square_root_broadcast_means(graph).broadcast_means
    return _derive_for(graph, optimizer, replace(assumptions, broadcast_means=means), *args, **kwargs)
