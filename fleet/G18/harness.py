"""Drive the prototype reader (origin/cl-smarter-index-map, experiments/index_map/reader.py) on one function of a
"BTF" input, without the frontend: fx.symbolic_trace, a recording interpreter, `Reader.run`.

    python -m fleet.G18.cases            (needs experiments/index_map from origin/cl-smarter-index-map checked out)
"""
from __future__ import annotations

import torch
from torch import fx

from experiments.index_map.reader import Reader, part_roles

ROLES = {"B": "batch", "T": "pos", "F": "feat"}


class Fn(torch.nn.Module):
    def __init__(self, fn, state=None):
        super().__init__()
        self.fn = fn
        for name, value in (state or {}).items():
            self.register_buffer(name, value)

    def forward(self, x):
        return self.fn(self, x)


class Recording(fx.Interpreter):
    def __init__(self, gm):
        super().__init__(gm)
        self.record = {}

    def run_node(self, node):
        self.record[node.name] = super().run_node(node)
        return self.record[node.name]


def role(root) -> str:
    return ROLES["BTF"[root[2]]] if root[0] == "in" else "feat"


def short(relation) -> str:
    return relation[0] if len(relation) == 1 else f"{relation[0]}{list(relation[1:])}"


def read(fn, shape=(2, 6, 8), state=None, x=None, verbose=True) -> list:
    """Per call node: (name, target, output shape, role parts per axis, relations from each operand axis, note)."""
    module = Fn(fn, state)
    gm = fx.symbolic_trace(module)
    torch.manual_seed(7)
    x = torch.randn(*shape) if x is None else x
    recording = Recording(gm)
    recording.run(x)
    reader = Reader(gm, recording.record, {}).run()
    rows = []
    for node in gm.graph.nodes:
        labels = reader.labels.get(node.name)
        value = recording.record.get(node.name)
        if node.op in ("placeholder", "output") or not isinstance(value, torch.Tensor):
            continue
        parts = [part_roles(label, role, reader.found) for label in labels[0]]
        maps = {}
        if node.name in reader.maps:
            operands = [arg.name for arg in node.all_input_nodes]
            for (k, axis, b), relation in reader.maps[node.name][0].items():
                if relation[0] not in ("none", "unit"):
                    maps[f"op{k}.{axis}->{b}"] = short(relation)
        rows.append((node.name, tuple(value.shape), parts, maps, reader.notes.get(node.name)))
        if verbose:
            print(f"    {node.name:<18}{str(tuple(value.shape)):<16}{parts}")
            print(f"        maps {maps}" + (f"   NOTE {reader.notes[node.name]}" if node.name in reader.notes else ""))
    return rows
