"""Graphs and expectations for a loss reducing the batch by a sum or a mean."""
import math

from tensor_engine import Graph, Mono
from tensor_engine.objectives import Objective, batch_scale


def routed_graph(batch: str, route: bool = True) -> Graph:
    """One grouped weight read through a top-2-of-8 route (exposure k / N), or densely; the loss reduces the batch by
    ``batch``."""
    g = Graph()
    experts = g.dim("experts", base_size=8, experts=1)
    width = g.dim("width")
    values = g.grouped(g.input("x", width, encoding="dense"), experts, width, "W")
    if route:
        top = g.dim("top", base_size=2)
        values = g.route(g.input("scores", experts, encoding="dense"), values, experts, top, "routed")
    g.loss(values, Objective("cross_entropy", "sum", "mean", batch))
    return g


def reduce_batch(graph: Graph, batch: str) -> Graph:
    """``graph`` with every loss input's batch reduction replaced by ``batch``."""
    graph.objectives = {t: Objective(o.law, o.features, o.positions, batch) for t, o in graph.objectives.items()}
    return graph


def objective_factor(graph: Graph) -> Mono:
    """The exponent of the global B by which the graph's loss exceeds its batch mean, read off the executed loss's
    own factor (`objectives.batch_scale`)."""
    (factor,) = {math.log(batch_scale(graph, t, 4), 4) for t in graph.loss_inputs}
    return Mono.of(batch=round(factor))
