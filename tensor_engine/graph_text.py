"""A graph as canonical text: its axes, dims, parameters, inputs, ops with their attributes, loss and stream sides."""
from __future__ import annotations

import hashlib

import torch

from .graph import Dim, Graph
from .roles import stream_sides


def _attr(v) -> str:
    if isinstance(v, Dim):
        return v.name
    if isinstance(v, tuple) and v and all(isinstance(x, Dim) for x in v):
        return "(" + ",".join(x.name for x in v) + ")"
    return str(v)


def graph_lines(graph: Graph) -> list[str]:
    out = [f"  axes seq={graph.seq} positions={graph.positions}"]
    out += [f"  dim {d.name}: {d.size}" for d in graph.dims.values()]
    out += [f"  param {p.name}: out=({','.join(d.name for d in p.out_dims)}) in=({','.join(d.name for d in p.in_dims)})"
            f" zero={p.zero_init}" + ("" if p.trainable else " frozen") for p in graph.params.values()]
    out += [f"  input {t.name}: ({','.join(d.name for d in t.dims)}) {t.encoding}"
            + ("" if t.ids is None else f" ids={t.ids.count} at {t.ids.rows} of {t.ids.domain.name}")
            for t in graph.tensors.values() if t.producer is None]
    for op in graph.ops:
        attributes = dict(op.attrs)
        if "table_value" in attributes:
            table = torch.tensor(attributes.pop("table_value"), dtype=getattr(torch, attributes.pop("table_dtype")))
            digest = hashlib.sha256(table.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
            attributes["table_contents"] = f"{tuple(table.shape)}:{table.dtype}:{digest}"
        attrs = " ".join(f"{k}={_attr(v)}" for k, v in sorted(attributes.items()))
        out.append(f"  op {op.kind} ({', '.join(t.name for t in op.inputs)}) -> {op.output.name}"
                   f"[{','.join(d.name for d in op.output.dims)}] param={op.param.name if op.param else None} {attrs}")
    out.append(f"  loss {[t.name for t in graph.loss_inputs]} unit {[t.name for t in graph.unit_tensors]}")
    out.append(f"  sides {sorted(stream_sides(graph).items())}")
    return out
