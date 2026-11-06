"""mHC's mixing-only parameters, generated from the graph (shared by the mHC tests)."""
from tensor_engine.solve import upstream_ops, upstream_params


def mixing_only_params(graph):
    """Per hyper_residual op in graph order, the trainable parameters upstream of its mixing that no path from the loss
    reaches without entering a hyper_residual's mixing (sorted); ops without any are left out."""
    mixings = {id(op.inputs[1]) for op in graph.ops if op.kind == "hyper_residual"}
    reached = {op.param.name for op in upstream_ops(list(graph.loss_inputs))
               if op.param is not None and not _only_through(op, graph, mixings)}
    within = {id(op) for op in graph.ops if op.kind != "hyper_residual"}      # stop at earlier blocks' residuals
    found = []
    for op in (op for op in graph.ops if op.kind == "hyper_residual"):
        params = {name for name in upstream_params([op.inputs[1]], within) - reached if graph.params[name].trainable}
        if params:
            found.append(tuple(sorted(params)))
    return found


def _only_through(op, graph, mixings):
    """Whether every consumer path from ``op``'s output to the loss enters a mixing input (forward walk)."""
    consumers = {}
    for o in graph.ops:
        for t in o.inputs:
            consumers.setdefault(id(t), []).append((o, t))
    losses, todo, seen = {id(t) for t in graph.loss_inputs}, [op.output], set()
    while todo:
        t = todo.pop()
        if id(t) in losses:
            return False
        for o, inp in consumers.get(id(t), []):
            if id(inp) in mixings and o.kind == "hyper_residual" and o.inputs[1] is inp:
                continue
            if id(o) not in seen:
                seen.add(id(o))
                todo.append(o.output)
    return True
